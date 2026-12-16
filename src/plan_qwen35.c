// Qwen3.5 memory plan (src/qwen35.c): its own binder maps 8-byte aligned
// tensors in spans of at most 1 GiB that need not be contiguous.
#include "model_plan_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const char *shard;
  uint64_t offset, bytes;
} item;

static int by_place(const void *a, const void *b) {
  const item *x = a, *y = b;
  int s = strcmp(x->shard, y->shard);
  return s ? s : (x->offset > y->offset) - (x->offset < y->offset);
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  (void)o;
  uint32_t total = qd_checkpoint_count(s->checkpoint), n = 0;
  item *t = malloc((total ? total : 1) * sizeof *t);
  if (!t) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *x = qd_checkpoint_tensor(s->checkpoint, i);
    if (x->component == QD_BACKBONE && x->bytes)
      t[n++] = (item){qd_checkpoint_shard(s->checkpoint, x->shard), x->offset, x->bytes};
  }
  qsort(t, n, sizeof *t, by_place);
  for (uint32_t i = 0; i < n;) {
    uint32_t first = i;
    uint64_t start = t[i].offset, end = start + t[i].bytes;
    for (++i; i < n && !strcmp(t[i].shard, t[first].shard) &&
              t[i].offset + t[i].bytes - start <= (1ull << 30);
         ++i)
      end = t[i].offset + t[i].bytes;
    int mapped = 0;
    uint64_t copied = 0;
    for (uint32_t j = first; j < i; ++j)
      if (t[j].offset % 8 == 0) {
        mapped = 1;
      } else {
        copied += qd_pg(t[j].bytes);
        p->largest_buffer = qd_max64(p->largest_buffer, qd_pg(t[j].bytes));
      }
    p->weights += copied;
    p->weight_copies += copied;
    if (mapped) {
      uint64_t span = qd_pg(start % QD_PLAN_PAGE + end - start);
      p->weights += span;
      p->weight_duplicates += copied;
      p->largest_buffer = qd_max64(p->largest_buffer, span);
    }
  }
  free(t);
  return 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *types = json_object_get(t, "layer_types");
  uint64_t linear = qd_plan_count(types, "linear_attention"),
           full = qd_plan_count(types, "full_attention");
  if (!json_is_array(types)) {
    // As the engine decides kinds without layer_types (src/qwen35_config.c):
    // layer i is full attention when (i + 1) % full_attention_interval == 0.
    uint64_t layers = qd_plan_uint(t, "num_hidden_layers", 0),
             interval = qd_plan_uint(t, "full_attention_interval", 4);
    full = interval ? layers / interval : 0;
    linear = layers - full;
  }
  uint64_t kernel = qd_plan_uint(t, "linear_conv_kernel_dim", 0),
           kh = qd_plan_uint(t, "linear_num_key_heads", 0),
           kd = qd_plan_uint(t, "linear_key_head_dim", 0),
           vh = qd_plan_uint(t, "linear_num_value_heads", 0),
           vd = qd_plan_uint(t, "linear_value_head_dim", 0),
           nkv = qd_plan_uint(t, "num_key_value_heads", 0),
           hd = qd_plan_uint(t, "head_dim", 0),
           vocab = qd_plan_uint(t, "vocab_size", 0);
  if (!full || !kernel || !kh || !kd || !vh || !vd || !nkv || !hd || !vocab) {
    snprintf(error, size, "%s: incomplete Qwen3.5 text_config", s->directory);
    return -1;
  }
  uint64_t c = o->capacity, k = o->chunk;
  uint64_t layer_kv = qd_pg(nkv * c * hd * 2);
  p->kv = 2 * full * layer_kv;
  p->per_position = 2 * full * nkv * hd * 2;
  p->largest_buffer = qd_max64(p->largest_buffer, layer_kv);
  p->state = linear * (qd_pg((kernel - 1) * (2 * kh * kd + vh * vd) * 2) +
                       qd_pg(vh * vd * kd * 4)) +
             2 * qd_pg(4 * k) + qd_pg(256) + qd_pg(2 * vocab) +
             qd_pg((vocab + 4095) / 4096 * 8) + qd_pg(64) + qd_pg((vocab + 31) / 32 * 4) +
             (1u << 20);
  // Graph scratch fitted at chunks 512 and 2,048 (docs/memory-planning.md).
  p->scratch = (uint64_t)(636203.0 + 149674.7 * (double)k);
  return 0;
}

const qd_family_planner qd_plan_qwen35 = {weights, runtime};
