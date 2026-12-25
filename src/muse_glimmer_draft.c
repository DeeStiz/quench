// Validate the released packed INT4 assistant before either planning or binding.
#include "muse_glimmer_draft.h"

#include <jansson.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

enum { MGDF_FIRST = 65536, MGDF_TAIL = 199936 };

// Keep the first 64K vocabulary rows, the protocol range starting at
// 200000 (rounded down to a 128-ID boundary), and every group seen in
// this prompt. Each bit covers four rows, emitted in token order so
// the selector's tie break is unchanged among the retained candidates.
// The target still scores all 202048 tokens for every verified row.
uint32_t mgdf_channels(const uint32_t *token, uint32_t count, uint32_t *out) {
  enum { first = MGDF_FIRST, tail = MGDF_TAIL, span = (tail - first) / 128 };
  static_assert(first % 128 == 0 && tail % 128 == 0 && MGDF_VOCAB % 4 == 0);
  uint32_t seen[span] = {0};
  for (uint32_t j = 0; j < count; j++) {
    uint32_t t = token[j];
    if (t >= first && t < tail)
      seen[(t - first) >> 7] |= 1u << ((t >> 2) & 31u);
  }
  uint32_t n = 0;
  for (uint32_t t = 0; t < first; t += 4u)
    out[n++] = t;
  for (uint32_t i = 0; i < span; i++) {
    for (uint32_t bits = seen[i]; bits; bits &= bits - 1u)
      out[n++] = first + i * 128u + (uint32_t)__builtin_ctz(bits) * 4u;
  }
  for (uint32_t t = tail; t < MGDF_VOCAB; t += 4u)
    out[n++] = t;
  return n * 4u;
}

// A change of language or topic may put the answer outside the
// vocabulary of the prompt. Revert for the rest of this request if
// eight of the last 64 tokens fell outside the projected groups.
int mgdf_covered(const uint32_t *groups, uint32_t count, uint32_t token,
                 uint64_t *misses) {
  *misses <<= 1;
  if (token < MGDF_FIRST || token >= MGDF_TAIL)
    return 1;
  uint32_t first = MGDF_FIRST / 4u, last = count / 4u;
  uint32_t id = token & ~3u;
  while (first < last) {
    uint32_t i = first + (last - first) / 2u;
    if (groups[i] < id)
      first = i + 1u;
    else if (groups[i] > id)
      last = i;
    else
      return 1;
  }
  *misses |= 1u;
  return __builtin_popcountll(*misses) < 8;
}

// Narrow blocks use the vector kernels. From MGDF_TILE rows the projections
// cost the same up to 16 rows, and each row adds attention over the visible keys.
const mgdf_costs mgdf_m5_max = {
    {0.0, 0.0, 43.0, 47.0, 54.0, 64.0, 62.0, 62.5, 63.0, 63.5, 64.0, 64.5, 65.0, 65.5, 66.0, 66.5,
     67.0},
    0.062};

int mgdf_read_costs(const char *path, mgdf_costs *costs) {
  mgdf_costs c;
  FILE *f = fopen(path, "rb");
  if (!f)
    return -1;
  int ok = fread(&c, sizeof c, 1, f) == 1 && fgetc(f) == EOF && c.context >= 0.0 && c.context < 1e3;
  fclose(f);
  for (uint32_t i = 2; ok && i <= MGDF_MAX_VERIFY; ++i)
    ok = c.ms[i] > 0.0 && c.ms[i] < 1e6; // false for a NaN too
  if (ok)
    *costs = c;
  return ok ? 0 : -1;
}

int mgdf_save_costs(const char *path, const mgdf_costs *costs) {
  char part[1024];
  int n = snprintf(part, sizeof part, "%s.XXXXXX", path);
  int fd = n > 0 && (size_t)n < sizeof part ? mkstemp(part) : -1;
  if (fd < 0)
    return -1;
  int ok = write(fd, costs, sizeof *costs) == (ssize_t)sizeof *costs;
  if (close(fd) || !ok || rename(part, path)) {
    unlink(part);
    return -1;
  }
  return 0;
}

static double block_ms(const mgdf_costs *costs, uint32_t rows, uint32_t position) {
  double context = rows < MGDF_TILE ? 0.0 : costs->context * (position / 1024.0);
  return costs->ms[rows] + rows * context;
}

// The share of proposals the target accepts at a given confidence, fitted to
// 781 recorded blocks. The assistant is well calibrated only near certainty:
// a confidence of 0.75 was accepted 45% of the time.
static double accept_rate(double confidence) {
  return 0.65 * confidence + 0.34 * pow(confidence, 48.0);
}

// Choose the width with the most expected progress per unit of time. Only the
// full target sampler consumes random draws.
uint32_t mgdf_verify_rows(const mgdf_costs *costs, const float *confidence, uint32_t limit,
                          uint32_t position) {
  if (limit <= 2u)
    return limit;
  double reach = 1.0, expected = 1.0, best_rate = 0;
  uint32_t best = 2;
  for (uint32_t i = 0; i < MGDF_MAX_VERIFY - 1u && i + 2u <= limit; ++i) {
    reach *= accept_rate(confidence[i]);
    expected += reach;
    double rate = expected / block_ms(costs, i + 2u, position);
    if (rate > best_rate) {
      best_rate = rate;
      best = i + 2u;
    }
  }
  return best;
}

static int bad(char *error, size_t size, const char *field) {
  if (size)
    snprintf(error, size, "Muse Glimmer INT4 DFlash-2: invalid or missing %s", field);
  return -1;
}

static int equals(const json_t *v, const char *s) {
  const char *text = json_string_value(v);
  return text && !strcmp(text, s);
}

int mgdf_config(const json_t *root, char *error, size_t size) {
  const json_t *arch = json_object_get(root, "architectures");
  const json_t *cfg = json_object_get(root, "dflash_config");
  const json_t *quant = json_object_get(root, "quantization_config");
  const json_t *rope = json_object_get(root, "rope_parameters");
  const json_t *types = json_object_get(root, "layer_types");
  const json_t *taps = json_object_get(cfg, "target_layer_ids");
  if (json_array_size(arch) != 1 || !equals(json_array_get(arch, 0), "DFlash2DraftModel") ||
      !equals(json_object_get(root, "model_type"), "qwen3") ||
      !equals(json_object_get(root, "hidden_act"), "silu") ||
      !equals(json_object_get(root, "dtype"), "bfloat16") ||
      !json_is_false(json_object_get(root, "tie_word_embeddings")) ||
      json_integer_value(json_object_get(root, "max_position_embeddings")) < 131072 ||
      !json_is_false(json_object_get(root, "is_causal")) ||
      !json_is_true(json_object_get(root, "use_sliding_window")) ||
      !json_is_false(json_object_get(root, "attention_bias")) ||
      json_number_value(json_object_get(root, "rms_norm_eps")) != 1e-5 ||
      !equals(json_object_get(rope, "rope_type"), "default") ||
      json_number_value(json_object_get(rope, "rope_theta")) != 500000.0)
    return bad(error, size, "assistant architecture, normalization or RoPE");
  if (!equals(json_object_get(quant, "quant_method"), "fractional_q4") ||
      !equals(json_object_get(quant, "format"), "packed"))
    return bad(error, size, "packed fractional_q4");
#define REQUIRE(OBJ, NAME, VALUE)                                             \
  if (json_integer_value(json_object_get(OBJ, NAME)) != (VALUE))              \
    return bad(error, size, NAME)
  REQUIRE(quant, "bits", 4);
  REQUIRE(quant, "group_size", MG15_GROUP_SIZE);
  REQUIRE(root, "hidden_size", MGDF_H);
  REQUIRE(root, "intermediate_size", MGDF_FF);
  REQUIRE(root, "vocab_size", MGDF_VOCAB);
  REQUIRE(root, "num_hidden_layers", MGDF_LAYERS);
  REQUIRE(root, "num_target_layers", 52);
  REQUIRE(root, "num_attention_heads", 32);
  REQUIRE(root, "num_key_value_heads", 8);
  REQUIRE(root, "head_dim", 128);
  REQUIRE(root, "sliding_window", MGDF_WINDOW);
  REQUIRE(root, "max_window_layers", MGDF_LAYERS);
  REQUIRE(cfg, "block_size", MGDF_BLOCK);
  REQUIRE(cfg, "mask_token_id", MGDF_MASK);
  REQUIRE(cfg, "conv_kernel_size", 2);
  REQUIRE(cfg, "conv_group_size", 16);
  REQUIRE(cfg, "selector_rank", MGDF_RANK);
  REQUIRE(cfg, "selector_top_k", MGDF_TOP);
#undef REQUIRE
  if (json_array_size(types) != MGDF_LAYERS || json_array_size(taps) != MGDF_TAPS)
    return bad(error, size, "layer_types or target_layer_ids");
  for (unsigned i = 0; i < MGDF_LAYERS; ++i)
    if (!equals(json_array_get(types, i), "sliding_attention"))
      return bad(error, size, "layer_types");
  for (unsigned i = 0; i < MGDF_TAPS; ++i)
    if (json_integer_value(json_array_get(taps, i)) != 1 + 12 * i)
      return bad(error, size, "target_layer_ids");
  return 0;
}

typedef struct {
  const qd_checkpoint *ck;
  mgdf_resolver resolve;
  void *context;
  char *error;
  size_t size;
  uint32_t count;
} loader;

static int tensor(loader *b, uint32_t *handle, const char *prefix, const char *name,
                  uint8_t dtype, uint32_t n, uint32_t k, uint32_t depth) {
  char key[192];
  snprintf(key, sizeof key, "%s%s", prefix, name);
  for (uint32_t i = 0; i < qd_checkpoint_count(b->ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(b->ck, i);
    if (strcmp(t->name, key))
      continue;
    // For rank three the index stores two dimensions and the validated byte
    // count, so the latter also checks the trailing convolution dimension.
    uint64_t bytes = (uint64_t)n * (k ? k : 1) * (depth ? depth : 1) *
                     (dtype == QD_TYPE_U8 ? 1u : 2u);
    if (t->dtype != dtype || t->component != QD_BACKBONE ||
        t->rank != (depth ? 3u : k ? 2u : 1u) || t->rows != n ||
        t->columns != k || t->bytes != bytes || t->offset % 8)
      break;
    *handle = b->resolve ? b->resolve(b->context, key) : 1;
    if (!*handle)
      break;
    ++b->count;
    return 0;
  }
  return bad(b->error, b->size, key);
}

static int matrix(loader *b, mg15_matrix *w, const char *p, const char *name,
                  uint32_t n, uint32_t k) {
  char prefix[128];
  snprintf(prefix, sizeof prefix, "%s%s.", p, name);
  return tensor(b, &w->packed, prefix, "weight_packed", QD_TYPE_U8, n, k / 2, 0) ||
         tensor(b, &w->scale, prefix, "weight_scale", QD_TYPE_F16, n, k / 256, 0) ||
         tensor(b, &w->offset, prefix, "weight_offset", QD_TYPE_F16, n, k / 256, 0);
}

int mgdf_tensors(const qd_checkpoint *ck, mg15_draft *d, mgdf_resolver resolve,
                 void *context, char *error, size_t size) {
  loader b = {ck, resolve, context, error, size, 0};
  const uint32_t h = MGDF_H, ff = MGDF_FF, q = MGDF_Q, kv = MGDF_KV;
  char p[32] = "";
#define BF(HANDLE, NAME, N, K, D) \
  tensor(&b, &(HANDLE), p, NAME, QD_TYPE_BF16, N, K, D)
  if (matrix(&b, &d->fc, p, "fc", h, h * MGDF_TAPS) ||
      BF(d->norm, "norm.weight", h, 0, 0) ||
      BF(d->hidden_norm, "hidden_norm.weight", h, 0, 0) ||
      BF(d->hidden_projection, "candidate_selector.hidden_projection.weight",
         MGDF_RANK, h, 0) ||
      BF(d->predecessor, "candidate_selector.predecessor_codebook",
         MGDF_VOCAB, MGDF_RANK, 0) ||
      BF(d->successor, "candidate_selector.successor_codebook",
         MGDF_VOCAB, MGDF_RANK, 0))
    return -1;
  for (uint32_t i = 0; i < MGDF_LAYERS; ++i) {
    mgdf_layer *l = &d->layer[i];
    snprintf(p, sizeof p, "layers.%u.", i);
    if (BF(l->in_norm, "input_layernorm.weight", h, 0, 0) ||
        BF(l->mid_norm, "post_attention_layernorm.weight", h, 0, 0) ||
        BF(l->q_norm, "self_attn.q_norm.weight", 128, 0, 0) ||
        BF(l->k_norm, "self_attn.k_norm.weight", 128, 0, 0) ||
        BF(l->attn_conv.base, "attention_conv.base_kernel", 2, 2, h) ||
        BF(l->mlp_conv.base, "mlp_conv.base_kernel", 2, 2, h) ||
        BF(l->attn_conv.projection, "attention_conv.kernel_projection.weight",
           MGDF_CONV, h, 0) ||
        BF(l->mlp_conv.projection, "mlp_conv.kernel_projection.weight",
           MGDF_CONV, h, 0) ||
        matrix(&b, &l->q, p, "self_attn.q_proj", q, h) ||
        matrix(&b, &l->k, p, "self_attn.k_proj", kv, h) ||
        matrix(&b, &l->v, p, "self_attn.v_proj", kv, h) ||
        matrix(&b, &l->o, p, "self_attn.o_proj", h, q) ||
        matrix(&b, &l->gate, p, "mlp.gate_proj", ff, h) ||
        matrix(&b, &l->up, p, "mlp.up_proj", ff, h) ||
        matrix(&b, &l->down, p, "mlp.down_proj", h, ff))
      return -1;
  }
#undef BF
  return b.count == qd_checkpoint_count(ck) ? 0 : bad(error, size, "tensor count");
}

qd_checkpoint *mgdf_checkpoint(const char *directory, const mg15_config *target,
                               char *error, size_t size) {
  if (target->hidden != MGDF_H || target->vocab != MGDF_VOCAB ||
      target->intermediate != MGDF_FF || target->heads != 32 ||
      target->kv_heads != 2 || target->head_dim != MG15_HEAD_DIM ||
      target->layers != 52 || target->sliding_window != MGDF_WINDOW) {
    bad(error, size, "target dimensions");
    return NULL;
  }
  char path[4096];
  int len = snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *root = len < 0 || (size_t)len >= sizeof path
                     ? NULL : json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  int rc = mgdf_config(root, error, size);
  json_decref(root);
  if (rc)
    return NULL;
  qd_checkpoint *ck = qd_checkpoint_open_draft(directory, error, size);
  mg15_draft d = {0};
  if (!ck || mgdf_tensors(ck, &d, NULL, NULL, error, size)) {
    qd_checkpoint_close(ck);
    return NULL;
  }
  return ck;
}
