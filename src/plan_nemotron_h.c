// Nemotron-H memory plan (src/nemotron_h.c).
#include "model_plan_internal.h"
#include "nemotron_h.h"

#include <stdlib.h>

#include <stdio.h>
#include <string.h>

// Block kinds as the engine reads them (src/nemotron_h_config.c): 'M' Mamba,
// '*' attention, 'E' MoE; 0 for anything it does not run.
static char block_kind(const char *s) {
  if (!strcmp(s, "M") || !strcmp(s, "mamba") || !strcmp(s, "linear_attention") ||
      !strcmp(s, "conv"))
    return 'M';
  if (!strcmp(s, "*") || !strcmp(s, "attention") || !strcmp(s, "full_attention"))
    return '*';
  if (!strcmp(s, "E") || !strcmp(s, "moe"))
    return 'E';
  return 0;
}

// Counts Mamba and attention blocks from hybrid_override_pattern,
// layers_block_type or layer_types, as a string of letters or an array of
// names. Returns -1 when the list is missing or names an unsupported block.
static int count_blocks(const json_t *t, uint64_t *mamba, uint64_t *attention) {
  const json_t *pat = json_object_get(t, "hybrid_override_pattern");
  if (!pat || json_is_null(pat))
    pat = json_object_get(t, "layers_block_type");
  if (!pat || json_is_null(pat))
    pat = json_object_get(t, "layer_types");
  *mamba = *attention = 0;
  size_t n = json_is_string(pat) ? strlen(json_string_value(pat))
             : json_is_array(pat) ? json_array_size(pat)
                                  : 0;
  if (!n)
    return -1;
  for (size_t i = 0; i < n; ++i) {
    char one[2] = {0, 0};
    const char *name = one;
    if (json_is_string(pat))
      one[0] = json_string_value(pat)[i];
    else
      name = json_string_value(json_array_get(pat, i));
    char kind = name ? block_kind(name) : 0;
    if (!kind)
      return -1;
    *mamba += kind == 'M';
    *attention += kind == '*';
  }
  return 0;
}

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
  p->weight_buffers = b.buffers;
  return 0;
}

// The scratch pool of src/nemotron_h.c build_forward: buffers of one byte
// size are shared, and each layer visit restores the cursors, so each size
// needs the four residual buffers plus the most any layer kind takes.
typedef struct {
  uint64_t H, I, SI, E, K, di, cd, ip, Q, KV;
} nh_widths;

enum { NH_SIZES = 32 };
typedef struct {
  uint64_t size[NH_SIZES];
  uint32_t count[4][NH_SIZES]; // base, then Mamba, attention, MoE visits
  int n;
} nh_pool;

static void take(nh_pool *p, int kind, uint64_t bytes, uint32_t count) {
  bytes = bytes < 64 ? 64 : (bytes + 63) & ~63ull;
  int i = 0;
  while (i < p->n && p->size[i] != bytes)
    ++i;
  if (i == p->n) {
    if (p->n == NH_SIZES)
      return;
    p->size[p->n++] = bytes;
  }
  p->count[kind][i] += count;
}

static uint64_t pool_bytes(const nh_widths *w, uint32_t rows) {
  nh_pool p = {0};
  uint64_t P = rows <= 8 ? rows : (rows + 31u) & ~31u;
  take(&p, 0, P * w->H * 2, 4);
  take(&p, 1, P * w->ip * 2, 1), take(&p, 1, rows * w->cd * 2, 1);
  take(&p, 1, rows * w->di * 2, 1), take(&p, 1, P * w->di * 2, 1);
  take(&p, 1, P * w->H * 2, 1);
  take(&p, 2, P * w->Q * 2, 2), take(&p, 2, P * w->KV * 2, 2), take(&p, 2, P * w->H * 2, 1);
  uint64_t S = (uint64_t)rows * w->K, active = S < w->E ? S : w->E;
  take(&p, 3, S * 4, 2), take(&p, 3, rows * w->H * 2, 1), take(&p, 3, P * w->SI * 2, 2);
  take(&p, 3, P * w->H * 2, 1);
  if (rows > 8 && w->H % 64 == 0 && w->I % 64 == 0 && w->E <= 256) {
    uint64_t cap = (S + active * 31 + 31) & ~31ull, bound = cap / 64 + active;
    take(&p, 3, S * 4, 1), take(&p, 3, cap / 32 * 4, 1), take(&p, 3, (bound + 1) * 4, 1);
    take(&p, 3, cap * w->H * 2, 2), take(&p, 3, cap * w->I * 2, 2);
  } else {
    take(&p, 3, S * w->I * 2, 1);
  }
  uint64_t total = 0;
  for (int i = 0; i < p.n; ++i) {
    uint32_t most = qd_max64(p.count[1][i], qd_max64(p.count[2][i], p.count[3][i]));
    total += p.size[i] * (p.count[0][i] + most);
  }
  return total;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text;
  uint64_t mamba, attention;
  if (count_blocks(t, &mamba, &attention)) {
    snprintf(error, size, "%s: config.json has no supported Nemotron-H block list", s->directory);
    return -1;
  }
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
  // Graph scratch fitted at chunks 512 and 2,048 on Lightning 30B
  // (docs/memory-planning.md), scaled by the forward pass's pooled buffers.
  // nh_config_load (validate) requires these keys; a missing one keeps the
  // calibrated width.
  static const nh_widths lightning = {2688, 1856, 3712, 128, 6, 4096, 6144, 10304, 4096, 256};
  uint64_t di = heads * head_dim, cd = di + 2 * groups * ssm;
  nh_widths w = {qd_plan_uint(t, "hidden_size", lightning.H),
                 qd_plan_uint(t, "moe_intermediate_size", lightning.I),
                 qd_plan_uint(t, "moe_shared_expert_intermediate_size", lightning.SI),
                 qd_plan_uint(t, "n_routed_experts", lightning.E),
                 qd_plan_uint(t, "num_experts_per_tok", lightning.K),
                 di, cd, di + cd + heads,
                 qd_plan_uint(t, "num_attention_heads", 32) * hd, nkv * hd};
  double scratch = (72725116.0 + 206511.8 * (double)k) * (double)pool_bytes(&w, (uint32_t)k) /
                   (double)pool_bytes(&lightning, (uint32_t)k);
  if (!o->nvfp4)
    scratch += 2662400.0;
  p->scratch = (uint64_t)scratch;
  return 0;
}

static int validate(const char *directory, char *error, size_t size) {
  nh_config *c = calloc(1, sizeof *c);
  int st = !c ? (snprintf(error, size, "out of memory"), -1)
              : nh_config_load(directory, c, error, size);
  free(c);
  return st;
}

const qd_family_planner qd_plan_nemotron_h = {weights, runtime, validate};
