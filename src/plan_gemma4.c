// Gemma 4 memory plan (src/gemma4.c state(), src/gemma4_moe.c): typed
// binding copies every unaligned tensor; scratch has a closed form.
#include "gemma4_config.h"
#include "model_plan_internal.h"

#include <stdlib.h>

#include <stdio.h>
#include <string.h>

enum { PARTS = 256, GLOBAL_RECORD = 512 + 2, ARGMAX_SPAN = 4096, COPY_LIMIT = 7 };

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  (void)o;
  qd_bind_bytes b;
  if (qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 1, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  return 0;
}

static uint64_t grouped_cap(uint64_t slots, uint64_t experts) {
  uint64_t active = qd_min64(slots, experts);
  return qd_round_up(slots + active * 31, 32);
}

static void scratch(qd_memory_plan *p, uint64_t bytes) {
  if (!bytes)
    return;
  qd_plan_add(p, &p->scratch, qd_pg(bytes));
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *types = json_object_get(t, "layer_types");
  uint64_t layers = json_array_size(types), full = qd_plan_count(types, "full_attention");
  uint64_t H = qd_plan_uint(t, "hidden_size", 0), FF = qd_plan_uint(t, "intermediate_size", 0),
           V = qd_plan_uint(t, "vocab_size", 0), heads = qd_plan_uint(t, "num_attention_heads", 0),
           hd = qd_plan_uint(t, "head_dim", 0), ghd = qd_plan_uint(t, "global_head_dim", hd),
           kvh = qd_plan_uint(t, "num_key_value_heads", 0),
           gkvh = qd_plan_uint(t, "num_global_key_value_heads", kvh),
           window = qd_plan_uint(t, "sliding_window", 0),
           positions = qd_plan_uint(t, "max_position_embeddings", 0);
  if (!layers || !H || !FF || !V || !heads || !hd || !kvh || !window) {
    snprintf(error, size, "%s: incomplete Gemma 4 text_config", s->directory);
    return -1;
  }
  if (positions && positions < p->max_capacity)
    p->max_capacity = (uint32_t)positions;
  uint64_t c = o->capacity, k = qd_min64(o->chunk, o->capacity); // gemma4.c clamps
  uint64_t ring = window + k - 1, sliding_slots = qd_min64(c, ring);
  uint64_t full_kv = qd_pg(c * ghd * gkvh * 2), sliding_kv = qd_pg(sliding_slots * hd * kvh * 2);
  p->kv = 2 * full * full_kv;
  p->state = 2 * (layers - full) * sliding_kv; // sliding rings stop growing at the window
  p->per_position = 2 * full * ghd * gkvh * 2 + (c < ring ? 2 * (layers - full) * hd * kvh * 2 : 0);
  p->largest_buffer = qd_max64(p->largest_buffer, qd_max64(full_kv, sliding_kv));
  uint64_t m = qd_round_up(k, 16), max_d = qd_max64(hd, ghd), max_q = heads * max_d;
  uint64_t max_kv = qd_max64(kvh * hd, gkvh * ghd), limit = o->copy_gram ? COPY_LIMIT : 0;
  p->scratch = 0;
  scratch(p, m * 4), scratch(p, m * 4);
  for (int i = 0; i < 3; ++i)
    scratch(p, m * H * 2);
  for (int i = 0; i < 3; ++i)
    scratch(p, m * max_q * 2);
  for (int i = 0; i < 4; ++i)
    scratch(p, m * max_kv * 2);
  scratch(p, m * FF * 2), scratch(p, m * FF * 2), scratch(p, H * 2);
  scratch(p, c > 128 ? PARTS * heads * GLOBAL_RECORD * 4 : 4);
  scratch(p, V * 2 * (limit + 1)), scratch(p, V / ARGMAX_SPAN * 8), scratch(p, 4 * (limit + 1));
  const json_t *moe = json_object_get(t, "enable_moe_block");
  if (json_is_true(moe)) {
    uint64_t E = qd_plan_uint(t, "num_experts", 0), top = qd_plan_uint(t, "top_k_experts", 0),
             MF = qd_plan_uint(t, "moe_intermediate_size", 0);
    uint64_t slots = k * top, small = qd_min64(k, 8) * top;
    scratch(p, m * H * 2), scratch(p, m * E * 2), scratch(p, slots * 4), scratch(p, slots * 4);
    scratch(p, m * H * 2), scratch(p, m * H * 2), scratch(p, small * MF * 2);
    if (k > 8) {
      uint64_t cap = grouped_cap(slots, E), bound = cap / 64 + qd_min64(slots, E);
      scratch(p, slots * 4), scratch(p, cap / 32 * 4), scratch(p, (bound + 1) * 4);
      scratch(p, cap * H * 2), scratch(p, cap * MF * 2), scratch(p, cap * MF * 2);
      scratch(p, cap * H * 2);
    }
  }
  p->state += 1u << 20; // small buffers (measured residual)
  return 0;
}

static int validate(const char *directory, char *error, size_t size) {
  gemma4_config *c = calloc(1, sizeof *c);
  int st = !c ? (snprintf(error, size, "out of memory"), -1)
              : gemma4_parse_config(directory, c, error, size);
  free(c);
  return st;
}

const qd_family_planner qd_plan_gemma4 = {weights, runtime, validate};
