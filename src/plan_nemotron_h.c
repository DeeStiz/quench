// Nemotron-H memory plan (src/nemotron_h.c).
#include "model_plan_internal.h"

#include <stdio.h>

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  (void)o;
  qd_bind_bytes b;
  if (qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 0, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  return 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *types = json_object_get(t, "layers_block_type");
  uint64_t mamba = qd_plan_count(types, "mamba"), attention = qd_plan_count(types, "attention");
  uint64_t heads = qd_plan_uint(t, "mamba_num_heads", 0),
           head_dim = qd_plan_uint(t, "mamba_head_dim", 0),
           groups = qd_plan_uint(t, "n_groups", 0),
           ssm = qd_plan_uint(t, "ssm_state_size", 0),
           kernel = qd_plan_uint(t, "conv_kernel", 0),
           nkv = qd_plan_uint(t, "num_key_value_heads", 0),
           hd = qd_plan_uint(t, "head_dim", 0),
           vocab = qd_plan_uint(t, "vocab_size", 0);
  if (!mamba || !attention || !heads || !head_dim || !ssm || !kernel || !nkv || !hd || !vocab) {
    snprintf(error, size, "%s: incomplete Nemotron-H config.json", s->directory);
    return -1;
  }
  uint64_t c = o->capacity, k = o->chunk;
  uint64_t conv = heads * head_dim + 2 * groups * ssm;
  uint64_t row = o->nvfp4 ? hd / 2 + hd / 8 : 2 * hd;
  uint64_t layer_kv = qd_pg(nkv * c * row);
  p->kv = 2 * attention * layer_kv;
  p->per_position = 2 * attention * nkv * row;
  p->largest_buffer = qd_max64(p->largest_buffer, layer_kv);
  p->state = mamba * (qd_pg((kernel - 1) * conv * 2) + qd_pg(heads * head_dim * ssm * 4)) +
             qd_pg(4 * k) + qd_pg(256) + qd_pg(2 * vocab) + qd_pg((vocab + 255) / 256 * 4) +
             qd_pg(64) + (1u << 20);
  // Graph scratch fitted at chunks 512 and 2,048 (docs/memory-planning.md).
  double scratch = 72725116.0 + 206511.8 * (double)k;
  if (!o->nvfp4)
    scratch += 2662400.0;
  p->scratch = (uint64_t)scratch;
  return 0;
}

const qd_family_planner qd_plan_nemotron_h = {weights, runtime};
