// Inkling-2 memory plan (src/inkling2.c, src/inkling2_config.c, src/dspark.c).
#include "dspark.h"
#include "inkling2_config.h"
#include "model_plan_internal.h"
#include "provider_policy.h"

#include <stdlib.h>

#include <stdio.h>
#include <string.h>

static int dspark_rule(const char *name, uint64_t offset, int quantized, void *context) {
  (void)quantized, (void)context;
  size_t n = strlen(name);
  int ctx = (n >= 18 && !strcmp(name + n - 18, ".k_proj_ctx.weight")) ||
            (n >= 18 && !strcmp(name + n - 18, ".v_proj_ctx.weight"));
  return offset % (ctx ? 16 : 8) == 0;
}

// dspark.c decode_config: text_config.mtp_config, else the root's.
static const json_t *mtp_config(const qd_plan_source *s) {
  const json_t *m = json_object_get(s->text, "mtp_config");
  return json_is_object(m) ? m : json_object_get(s->config, "mtp_config");
}

static int has_dspark(const qd_plan_source *s, char *path, size_t size) {
  snprintf(path, size, "%s/mtp.safetensors", s->directory);
  FILE *f = fopen(path, "rb");
  if (f)
    fclose(f);
  return f != NULL && json_is_object(mtp_config(s));
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  qd_bind_bytes b;
  if (qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 0, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  char path[4096];
  if (!o->dspark)
    return 0;
  if (!has_dspark(s, path, sizeof path)) {
    if (!o->depth)
      return 0; // batch verification without a sidecar decodes plainly
    snprintf(error, size, "Inkling2 --mtp requires mtp.safetensors and mtp_config in %s",
             s->directory);
    return -1;
  }
  // The loader's own checks first (src/dspark_check.c): an unusable sidecar
  // stops the engine from opening, so it is an error rather than a plan.
  ink_config *cfg = calloc(1, sizeof *cfg);
  const qd_provider_policy *pol = qd_provider_policy_for_arch(QD_ARCH_INKLING2);
  if (!cfg || ink_config_load(cfg, s->directory, pol ? pol->default_chunk : 2048, error, size)) {
    if (!cfg)
      snprintf(error, size, "out of memory");
    free(cfg);
    return -1;
  }
  qd_dspark_lm lm = {.k = cfg->hidden, .vocab = cfg->unpadded_vocab, .last_tap = cfg->num_visits};
  free(cfg);
  if (qd_dspark_check(s->directory, &lm, error, size) < 0)
    return -1;
  qd_plan_tensor *t;
  uint32_t n, kept = 0;
  if (qd_plan_read_safetensors(path, &t, &n, error, size))
    return -1;
  int status;
  for (uint32_t i = 0; i < n; ++i) // fuse_weight is read on the CPU
    if (strcmp(t[i].name, "fuse_weight")) {
      qd_plan_tensor keep = t[kept];
      t[kept++] = t[i];
      t[i] = keep;
    }
  status = qd_plan_bind_file(t, kept, dspark_rule, NULL, &b);
  qd_plan_free_tensors(t, n);
  if (status) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->draft_weights = b.total;
  p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  return 0;
}

// inkling2_config.c: local_layer_ids, else every layer but each sixth slides.
static int is_local(const json_t *ids, uint64_t layer) {
  if (!json_is_array(ids))
    return (layer + 1) % 6 != 0;
  size_t i;
  const json_t *v;
  json_array_foreach(ids, i, v) if (json_is_integer(v) && (uint64_t)json_integer_value(v) == layer) return 1;
  return 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *loop = json_object_get(t, "loop_config");
  const json_t *local = json_object_get(t, "local_layer_ids");
  uint64_t layers = qd_plan_uint(t, "num_hidden_layers", 0),
           hidden = qd_plan_uint(t, "hidden_size", 0),
           nkv = qd_plan_uint(t, "num_key_value_heads", 0),
           hd = qd_plan_uint(t, "head_dim", 0),
           window = qd_plan_uint(t, "sliding_window_size", 0),
           vocab = qd_plan_uint(t, "unpadded_vocab_size", qd_plan_uint(t, "vocab_size", 0)),
           start = qd_plan_uint(loop, "core_start", 0),
           end = qd_plan_uint(loop, "core_end", 0),
           passes = qd_plan_uint(loop, "num_passes", 1),
           inter = qd_plan_uint(t, "intermediate_size", 0),
           gate_rank = qd_plan_uint(loop, "gate_rank", 64);
  if (!layers || !hidden || !nkv || !hd || !vocab || end < start || end > layers) {
    snprintf(error, size, "%s: incomplete Inkling-2 text_config", s->directory);
    return -1;
  }
  uint64_t sliding = 0, global = 0, visits = 0;
  for (uint64_t l = 0; l < layers; ++l) {
    uint64_t repeats = l >= start && l < end ? passes : 1;
    visits += repeats;
    *(is_local(local, l) ? &sliding : &global) += repeats;
  }
  uint64_t c = o->capacity, rows = qd_max64(o->chunk, 8);
  uint64_t row = o->nvfp4 ? hd / 2 + hd / 8 : 2 * hd;
  uint64_t layer_kv = qd_pg(nkv * c * row);
  p->kv = 2 * global * layer_kv;
  p->per_position = 2 * global * nkv * row;
  p->largest_buffer = qd_max64(p->largest_buffer, layer_kv);
  // Sliding rings use the same heads and row as global layers (kv_row_bytes).
  uint64_t state = 2 * sliding * qd_pg(nkv * (window + rows) * row);
  state += 2 * visits * (qd_pg(12 * nkv * hd) + qd_pg(12 * hidden)); // short convs
  if (o->batch_verify)
    state += 2 * visits * (qd_pg(8 * 12 * nkv * hd) + qd_pg(8 * 12 * hidden));
  state += qd_pg(4 * rows) + qd_pg(8 * vocab * 2);
  char path[4096];
  if (o->dspark && has_dspark(s, path, sizeof path)) {
    const json_t *m = mtp_config(s);
    const json_t *m_local = json_object_get(m, "local_layer_ids");
    uint64_t m_layers = qd_plan_uint(m, "num_hidden_layers", 0),
             m_kv = qd_plan_uint(m, "num_key_value_heads", 0),
             m_window = qd_plan_uint(m, "sliding_window_size", 0),
             m_heads = qd_plan_uint(m, "num_attention_heads", 0),
             m_hidden = qd_plan_uint(m, "hidden_size", hidden),
             block = qd_plan_uint(m, "block_size", 8),
             taps = json_array_size(json_object_get(m, "target_layer_ids"));
    uint64_t m_sliding = json_array_size(m_local), m_global = m_layers - m_sliding;
    uint64_t m_row = o->nvfp4 ? 80 : 256;
    state += 2 * m_sliding * qd_pg(m_kv * m_window * 256);
    p->kv += 2 * m_global * qd_pg(m_kv * c * m_row);
    p->per_position += 2 * m_global * m_kv * m_row;
    state += qd_pg(vocab * 272) + qd_pg(vocab * 2); // folded Q8 head
    state += qd_pg(rows * taps * m_hidden * 2) + qd_pg((block - 1) * vocab * 2) +
             qd_pg(block * m_heads * 64 * 130 * 4) + qd_pg(vocab * 2);
  }
  p->state = state + (1u << 20); // small buffers (measured residual)
  // Graph scratch fitted at chunks 1,024 and 2,048 on Inkling-2-Mini
  // (docs/memory-planning.md). ink_config_load pins the hidden, head and
  // expert counts; per row, wider experts add one top-8 MLP buffer and a
  // wider loop gate three message buffers (src/inkling2.c).
  double scratch = 12243584.0 + 282688.0 * (double)o->chunk;
  if (inter > 1152)
    scratch += (double)o->chunk * 8 * 2 * (double)(inter - 1152);
  if (gate_rank > 64)
    scratch += (double)o->chunk * 3 * 4 * (double)(gate_rank - 64);
  p->scratch = (uint64_t)scratch;
  return 0;
}

static int validate(const char *directory, char *error, size_t size) {
  ink_config *c = calloc(1, sizeof *c);
  const qd_provider_policy *pol = qd_provider_policy_for_arch(QD_ARCH_INKLING2);
  int st = !c ? (snprintf(error, size, "out of memory"), -1)
              : ink_config_load(c, directory, pol ? pol->default_chunk : 2048, error, size);
  free(c);
  return st;
}

const qd_family_planner qd_plan_inkling2 = {weights, runtime, validate};
