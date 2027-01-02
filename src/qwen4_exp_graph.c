// Qwen4-Exp (Qwen3.8-Flash-Next) config reader, SSD expert mapper, and pure-C
// forward graph builder. See qwen4_exp_graph.h.
#include "qwen4_exp_graph.h"

#include "affine_format.h"
#include "checkpoint.h"
#include "gguf_model.h"
#include "step_ops.h"

#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static uint32_t get_u32(const json_t *o, const char *key, uint32_t fallback) {
  const json_t *v = o ? json_object_get(o, key) : NULL;
  return json_is_integer(v) && json_integer_value(v) >= 0 &&
                 json_integer_value(v) <= (json_int_t)UINT32_MAX
             ? (uint32_t)json_integer_value(v)
             : fallback;
}

static float get_f32(const json_t *o, const char *key, float fallback) {
  const json_t *v = o ? json_object_get(o, key) : NULL;
  return json_is_number(v) ? (float)json_number_value(v) : fallback;
}

static int gguf_source(const char *directory) {
  char path[4096], file[NAME_MAX + 1], why[1];
  struct stat info;
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", directory);
  if (!stat(path, &info))
    return 0;
  snprintf(path, sizeof path, "%s/model.safetensors", directory);
  return stat(path, &info) && qd_gguf_find(directory, file, why, sizeof why);
}

int q4x_config_load(const char *directory, q4x_config *c, char *error, size_t size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = qd_load_model_json(path, 0, &je);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, size, "cannot read %s: %s", path, je.text);
  }
  const json_t *tc = json_object_get(root, "text_config");
  if (!json_is_object(tc))
    tc = root;
  const char *mt = json_string_value(json_object_get(tc, "model_type"));
  if (!mt || (strcmp(mt, "qwen4_exp") && strcmp(mt, "qwen4_exp_text"))) {
    json_decref(root);
    return fail(error, size, "%s: model_type is not qwen4_exp", path);
  }
  c->gguf = gguf_source(directory);
  c->hidden = get_u32(tc, "hidden_size", 0);
  c->vocab = get_u32(tc, "vocab_size", 0);
  c->hc_count = get_u32(tc, "hc_count", 4);
  c->hc_lowrank = get_u32(tc, "hc_lowrank", 0);
  c->heads = get_u32(tc, "num_attention_heads", 0);
  c->kv_heads = get_u32(tc, "num_key_value_heads", 0);
  c->head_dim = get_u32(tc, "head_dim", 256);
  c->lin_key_heads = get_u32(tc, "linear_num_key_heads", 0);
  c->lin_key_dim = get_u32(tc, "linear_key_head_dim", 128);
  c->lin_val_heads = get_u32(tc, "linear_num_value_heads", 0);
  c->lin_val_dim = get_u32(tc, "linear_value_head_dim", 128);
  c->lin_conv_kernel = get_u32(tc, "linear_conv_kernel_dim", 4);
  c->indexer_budget = get_u32(tc, "indexer_budget", 0);
  c->indexer_ratio = get_u32(tc, "indexer_compress_ratio", 4);
  c->indexer_heads = get_u32(tc, "indexer_n_heads", 4);
  c->indexer_kv_heads = get_u32(tc, "indexer_kv_heads", 1);
  c->indexer_head_dim = get_u32(tc, "indexer_head_dim", 128);
  c->has_indexer = c->indexer_budget > 0;
  c->experts = get_u32(tc, "num_experts", 0);
  c->top_k = get_u32(tc, "num_experts_per_tok", 0);
  c->moe_inter = get_u32(tc, "moe_intermediate_size", 0);
  c->shared_inter = get_u32(tc, "shared_expert_intermediate_size", 0);
  c->max_positions = get_u32(tc, "max_position_embeddings", 262144);
  c->eps = get_f32(tc, "rms_norm_eps", 1e-6f);
  const json_t *norm_topk = json_object_get(tc, "norm_topk_prob");
  if (norm_topk && !json_is_null(norm_topk) && !json_is_true(norm_topk)) {
    json_decref(root);
    return fail(error, size, "qwen4_exp requires norm_topk_prob: true");
  }
  c->norm_topk = 1;

  const json_t *rp = json_object_get(tc, "rope_parameters");
  if (!json_is_object(rp))
    rp = json_object_get(tc, "rope_scaling");
  c->rope_theta = get_f32(rp, "rope_theta", get_f32(tc, "rope_theta", 10000000.0f));
  c->partial_rotary =
      get_f32(rp, "partial_rotary_factor", get_f32(tc, "partial_rotary_factor", 0.25f));

  const json_t *ple_ids = json_object_get(tc, "ple_layer_ids");
  if (json_is_array(ple_ids) && json_array_size(ple_ids) == 1) {
    json_int_t id = json_integer_value(json_array_get(ple_ids, 0));
    if (id >= 1) {
      c->has_ple = 1;
      c->ple_layer = (uint32_t)(id - 1);
      c->ple_embed_dim = get_u32(tc, "ple_embed_dim", c->hidden);
      c->ple_conv_kernel = get_u32(tc, "ple_conv_kernel_size", 4);
      c->ple_ngram = get_u32(tc, "ngram_size", 3);
      c->ple_heads_per_ngram = get_u32(tc, "heads_per_ngram", 8);
    }
  } else if (ple_ids && !json_is_null(ple_ids)) {
    json_decref(root);
    return fail(error, size, "qwen4_exp supports at most one PLE layer");
  }

  const json_t *types = json_object_get(tc, "layer_types");
  size_t nl = json_is_array(types) ? json_array_size(types) : 0;
  uint32_t declared = get_u32(tc, "num_hidden_layers", (uint32_t)nl);
  if (!nl || nl > Q4X_MAX_LAYERS || declared != nl) {
    json_decref(root);
    return fail(error, size, "invalid qwen4_exp layer_types (%zu layers, declared %u)", nl,
                declared);
  }
  c->layers = (uint32_t)nl;
  for (uint32_t i = 0; i < c->layers; ++i) {
    const char *k = json_string_value(json_array_get(types, i));
    if (k && !strcmp(k, "linear_attention")) {
      c->kinds[i] = QD_LINEAR;
      ++c->linear_layers;
    } else if (k && !strcmp(k, "full_attention")) {
      c->kinds[i] = QD_ATTENTION;
      ++c->attention_layers;
    } else {
      json_decref(root);
      return fail(error, size, "unsupported qwen4_exp layer_types[%u]", i);
    }
  }

  const json_t *eos = json_object_get(tc, "eos_token_id");
  if (!eos || json_is_null(eos))
    eos = json_object_get(root, "eos_token_id");
  if (json_is_integer(eos)) {
    c->eos[c->eos_count++] = (uint32_t)json_integer_value(eos);
  } else if (json_is_array(eos)) {
    for (size_t i = 0; i < json_array_size(eos) && c->eos_count < Q4X_EOS_MAX; ++i)
      if (json_is_integer(json_array_get(eos, i)))
        c->eos[c->eos_count++] = (uint32_t)json_integer_value(json_array_get(eos, i));
  }
  json_decref(root);

  if (!c->hidden || c->hidden % 128 || c->hidden > 4096 || !c->vocab)
    return fail(error, size, "unsupported qwen4_exp hidden_size %u / vocab %u", c->hidden,
                c->vocab);
  if (c->hc_count != 4 || !c->hc_lowrank || c->hc_lowrank % 32)
    return fail(error, size, "unsupported qwen4_exp hyper-connection (%u streams, lowrank %u)",
                c->hc_count, c->hc_lowrank);
  if (!c->linear_layers || !c->attention_layers)
    return fail(error, size, "qwen4_exp requires both linear_attention and full_attention layers");
  if (c->head_dim != 256 || !c->kv_heads || !c->heads || c->heads % c->kv_heads)
    return fail(error, size, "unsupported qwen4_exp attention (%u/%u heads, head_dim %u)",
                c->heads, c->kv_heads, c->head_dim);
  if (!c->lin_key_heads || !c->lin_val_heads || c->lin_val_heads % c->lin_key_heads ||
      c->lin_key_dim != 128 || c->lin_val_dim != 128 || c->lin_conv_kernel != 4)
    return fail(error, size, "unsupported qwen4_exp GatedDeltaNet geometry");
  if (!c->experts || c->experts > QD_EXPERTS_MAX || !c->top_k || c->top_k > QD_EXPERTS_TOP_MAX ||
      c->top_k > c->experts || !c->moe_inter || c->moe_inter % 64 || !c->shared_inter ||
      c->shared_inter % 64)
    return fail(error, size, "unsupported qwen4_exp MoE (%u experts, top %u, width %u/%u)",
                c->experts, c->top_k, c->moe_inter, c->shared_inter);
  if (c->has_indexer && (c->indexer_budget != 2048 || c->indexer_ratio != 4 ||
                         c->indexer_heads != 4 || c->indexer_kv_heads != 1 ||
                         c->indexer_head_dim != 128))
    return fail(error, size, "unsupported qwen4_exp sparse indexer configuration");
  if (c->has_ple && (c->ple_layer >= c->layers || c->ple_conv_kernel != 4 || c->ple_ngram != 3 ||
                     c->ple_heads_per_ngram != 8 || !c->ple_embed_dim || c->ple_embed_dim % 512))
    return fail(error, size, "unsupported qwen4_exp PLE configuration");
  return 0;
}

int q4x_moe_map(const q4x_config *c, const qd_checkpoint *ck, const char *prefix,
                qd_moe_map *m, char *error, size_t size) {
  memset(m, 0, sizeof *m);
  if (!c->experts)
    return 0;
  const char *p = prefix;
  if (!p) {
    p = "model.layers.";
    for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
      if (!strncmp(qd_checkpoint_tensor(ck, i)->name, "language_model.model.layers.", 28)) {
        p = "language_model.model.layers.";
        break;
      }
  }
  qd_moe_spec spec = {
      .kind = c->gguf ? QD_MOE_GGML_3 : QD_MOE_MLX_3,
      .layers = c->layers,
      .experts = c->experts,
      .prefix = p,
      .bank = "mlp.switch_mlp",
  };
  return qd_moe_map_open(ck, &spec, m, error, size);
}

// ---- Kernel signatures -----------------------------------------------------

#define BIT(i) (1u << (i))
static const qd_signature k_q4x_sigs[] = {
    {"q4x_embed_repeat", 2, BIT(1), 0},
    {"q4x_hc_norm", 3, BIT(2), 0},
    {"q4x_hc_low", 2, BIT(1), 0},
    {"q4x_hc_mix", 3, BIT(2), 0},
    {"q4x_hc_inject", 2, BIT(1), 0},
    {"q4x_hc_low_inject", 3, BIT(1) | BIT(2), 0},
    {"q4x_residual_write", 4, BIT(3), 0},
    {"q4x_ple_dequant", 3, BIT(2), 0},
    {"q4x_ple_rows_bf16", 2, BIT(1), 0},
    {"q4x_ple_rows_q8_0", 2, BIT(1), 0},
    {"q4x_ple_gate", 4, BIT(3), 0},
    {"q4x_ple_conv", 6, BIT(5), 0},
    {"q4x_ple_save_conv", 2, BIT(1), 0},
    {"q4x_index_append", 3, BIT(1) | BIT(2), 0},
    {"q4x_index_q_rope", 3, BIT(2), 0},
    {"q4x_pool_normalize_bank", 4, BIT(3), 0},
    {"q4x_attn_selected_bf16", 5, BIT(4), 0},
    {"q4x_attn_selected_q4", 5, BIT(4), 0},
};
#undef BIT

static const char *const k_q4x_kernels[] = {
    "q4x_embed_repeat",        "q4x_hc_norm",            "q4x_hc_low",
    "q4x_hc_mix",              "q4x_hc_inject",          "q4x_hc_low_inject",
    "q4x_residual_write",
    "q4x_ple_dequant",         "q4x_ple_rows_bf16",      "q4x_ple_rows_q8_0",
    "q4x_ple_gate",            "q4x_ple_conv",           "q4x_ple_save_conv",
    "q4x_index_append",        "q4x_index_q_rope",       "q4x_pool_normalize_bank",
    "q4x_attn_selected_bf16",  "q4x_attn_selected_q4",   "index_scores_reduced_32x128",
    "select_blocks_512",
};

const char *const *q4x_kernels(uint32_t *count) {
  if (count)
    *count = (uint32_t)(sizeof k_q4x_kernels / sizeof *k_q4x_kernels);
  return k_q4x_kernels;
}

int q4x_ops_register(void) {
  return qd_ops_register() || qd_step_register() || qd_expert_register() ||
         qd_affine_register() ||
         qd_register_signatures(k_q4x_sigs,
                                (uint32_t)(sizeof k_q4x_sigs / sizeof *k_q4x_sigs));
}

// ---- Forward graph builder -------------------------------------------------

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static uint32_t alloc_s(q4x_graph *g, uint64_t bytes) {
  return qd_scratch_alloc(&g->scratch, bytes, g->error, sizeof g->error);
}

#define BUFS(...) ((const uint32_t[]){__VA_ARGS__})
#define PARAMS(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(lg, k, b, p, gx, gy, gz, w)                                       \
  qd_emit((lg), (k), b, (uint32_t)(sizeof(b) / sizeof(uint32_t)), p,           \
          (uint32_t)(sizeof(p) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

static uint32_t linear(q4x_graph *g, qd_graph *lg, uint32_t x, qd_matrix w,
                       uint32_t K, uint32_t N, uint32_t rows, uint32_t w_row, uint32_t dst) {
  uint32_t y = dst ? dst : alloc_s(g, (uint64_t)rows * N * 2u);
  if (w_row || qd_matrix_staged(lg, x, w, y, K, N, rows, N, 0))
    qd_matrix_project(lg, x, w, y, K, N, rows, w_row, N, 0);
  return y;
}

static void emit_hyper(q4x_graph *g, qd_graph *lg, const q4x_hyper *h, uint32_t x,
                       uint32_t rows, uint32_t *mixed_out, uint32_t *inject_out) {
  const q4x_config *c = &g->c;
  uint32_t H = c->hidden, C = c->hc_count, S = q4x_streams(c), L = c->hc_lowrank;
  uint32_t norm = alloc_s(g, (uint64_t)rows * S * 2u);
  EMIT(lg, "q4x_hc_norm", BUFS(x, h->norm, norm),
       PARAMS(H, C, (uint32_t)g->norm_offset, qd_f32_bits(c->eps)), C, rows, 1, 256);
  // On decode and small verify steps (below QD_STAGED_ROWS, where staged 64-col
  // tiles do not apply), fuse the contiguous [L + C] down+inject projection into
  // one read of norm and one activation/split dispatch.
  if (h->has_inject && inject_out && rows < QD_STAGED_ROWS && h->inject_w_row == L &&
      h->down.bits < QD_TYPE_GGML && h->inject.weight == h->down.weight &&
      h->inject.scales == h->down.scales && h->inject.biases == h->down.biases &&
      h->inject.bits == h->down.bits && h->inject.group == h->down.group) {
    uint32_t both = linear(g, lg, norm, h->down, S, L + C, rows, 0, 0);
    uint32_t low = alloc_s(g, (uint64_t)rows * L * 2u);
    uint32_t inj = alloc_s(g, (uint64_t)rows * C * 2u);
    EMIT(lg, "q4x_hc_low_inject", BUFS(both, low, inj), PARAMS(L, C, rows),
         up(rows * (L + C), 256), 1, 1, 256);
    uint32_t mix = linear(g, lg, low, h->up, L, S, rows, 0, 0);
    uint32_t mixed = alloc_s(g, (uint64_t)rows * H * 2u);
    EMIT(lg, "q4x_hc_mix", BUFS(mix, norm, mixed), PARAMS(H, C, rows),
         up(rows * H, 256), 1, 1, 256);
    *mixed_out = mixed;
    *inject_out = inj;
    return;
  }
  uint32_t low_raw = linear(g, lg, norm, h->down, S, L, rows, 0, 0);
  uint32_t low = alloc_s(g, (uint64_t)rows * L * 2u);
  EMIT(lg, "q4x_hc_low", BUFS(low_raw, low), PARAMS(rows * L), up(rows * L, 256), 1, 1, 256);
  uint32_t mix = linear(g, lg, low, h->up, L, S, rows, 0, 0);
  uint32_t mixed = alloc_s(g, (uint64_t)rows * H * 2u);
  EMIT(lg, "q4x_hc_mix", BUFS(mix, norm, mixed), PARAMS(H, C, rows), up(rows * H, 256), 1, 1, 256);
  *mixed_out = mixed;
  if (h->has_inject && inject_out) {
    uint32_t inj_raw = linear(g, lg, norm, h->inject, S, C, rows, h->inject_w_row, 0);
    uint32_t inj = alloc_s(g, (uint64_t)rows * C * 2u);
    EMIT(lg, "q4x_hc_inject", BUFS(inj_raw, inj), PARAMS(rows * C), up(rows * C, 256), 1, 1, 256);
    *inject_out = inj;
  }
}

static uint32_t emit_ple(q4x_graph *g, qd_graph *lg, uint32_t hidden, uint32_t start,
                         uint32_t rows) {
  const q4x_config *c = &g->c;
  const q4x_ple *p = &g->ple;
  uint32_t H = c->hidden, C = c->hc_count, S = q4x_streams(c);
  uint32_t dim = c->ple_embed_dim, hd = q4x_ple_head_dim(c);
  uint32_t emb = alloc_s(g, (uint64_t)rows * dim * 2u);
  if (p->format == 0)
    EMIT(lg, "q4x_ple_dequant", BUFS(p->packed, p->scale, emb),
         PARAMS(rows, dim, hd, p->row_bytes), up(rows * dim, 256), 1, 1, 256);
  else
    EMIT(lg, p->format == 1 ? "q4x_ple_rows_bf16" : "q4x_ple_rows_q8_0", BUFS(p->packed, emb),
         PARAMS(rows * dim), up(rows * dim, 256), 1, 1, 256);
  uint32_t key = linear(g, lg, emb, p->key, dim, S, rows, 0, 0);
  uint32_t val = linear(g, lg, emb, p->value, dim, H, rows, 0, 0);
  uint32_t keys = alloc_s(g, (uint64_t)rows * S * 2u);
  EMIT(lg, "q4x_hc_norm", BUFS(key, p->norm_key, keys),
       PARAMS(H, C, (uint32_t)g->norm_offset, qd_f32_bits(c->eps)), C, rows, 1, 256);
  uint32_t queries = alloc_s(g, (uint64_t)rows * S * 2u);
  EMIT(lg, "q4x_hc_norm", BUFS(hidden, p->norm_query, queries),
       PARAMS(H, C, (uint32_t)g->norm_offset, qd_f32_bits(c->eps)), C, rows, 1, 256);
  uint32_t gated = alloc_s(g, (uint64_t)rows * S * 2u);
  EMIT(lg, "q4x_ple_gate", BUFS(keys, queries, val, gated),
       PARAMS(H, C, qd_f32_bits(1.0f / sqrtf((float)H))), C, rows, 1, 256);
  uint32_t normed = alloc_s(g, (uint64_t)rows * S * 2u);
  EMIT(lg, "q4x_hc_norm", BUFS(gated, p->norm_conv, normed),
       PARAMS(H, C, (uint32_t)g->norm_offset, qd_f32_bits(c->eps)), C, rows, 1, 256);
  uint32_t out = alloc_s(g, (uint64_t)rows * S * 2u);
  EMIT(lg, "q4x_ple_conv", BUFS(hidden, gated, normed, p->conv_state, p->conv1d, out),
       PARAMS(rows, start, S), up(rows * S, 256), 1, 1, 256);
  EMIT(lg, "q4x_ple_save_conv", BUFS(normed, p->conv_state),
       PARAMS(rows, start, S), up(rows * S, 256), 1, 1, 256);
  return out;
}

static uint32_t emit_linear_layer(q4x_graph *g, qd_graph *lg, const q4x_layer *L, uint32_t x,
                                  uint32_t rows) {
  const q4x_config *c = &g->c;
  uint32_t H = c->hidden, Cqkv = q4x_delta_qkv(c), Dv_all = q4x_delta_val(c);
  uint32_t qkv = linear(g, lg, x, L->qkv, H, Cqkv, rows, 0, 0);
  uint32_t z = linear(g, lg, x, L->z, H, Dv_all, rows, 0, 0);
  uint32_t a = linear(g, lg, x, L->a, H, c->lin_val_heads, rows, 0, 0);
  uint32_t b = linear(g, lg, x, L->b, H, c->lin_val_heads, rows, 0, 0);
  uint32_t conv = alloc_s(g, (uint64_t)rows * Cqkv * 2u);
  uint32_t y = alloc_s(g, (uint64_t)rows * Dv_all * 2u);
  if (rows >= 8 && !qd_op_gdn_prefill(lg, qkv, L->conv_w, L->conv_state, conv, a, b, L->a_log,
                                      L->dt_bias, L->rec_state, y, rows, c->lin_key_heads,
                                      c->lin_val_heads, c->lin_key_dim, c->lin_val_dim,
                                      c->lin_conv_kernel, c->eps)) {
    // Fused chunked GDN prefill emitted.
  } else {
    qd_op_conv_silu(lg, qkv, L->conv_w, L->conv_state, conv, rows, Cqkv, c->lin_conv_kernel, Cqkv);
    qd_op_gdn_recur(lg, conv, a, b, L->a_log, L->dt_bias, L->rec_state, y, rows, c->lin_key_heads,
                    c->lin_val_heads, c->lin_key_dim, c->lin_val_dim, Cqkv, c->eps);
  }
  uint32_t gn = alloc_s(g, (uint64_t)rows * Dv_all * 2u);
  qd_op_gated_rmsnorm(lg, y, z, L->lin_norm, gn, c->lin_val_dim, c->eps, c->lin_val_heads, Dv_all,
                      rows);
  return linear(g, lg, gn, L->lin_out, Dv_all, H, rows, 0, 0);
}

static uint32_t emit_attention_layer(q4x_graph *g, qd_graph *lg, const q4x_layer *L, uint32_t x,
                                     uint32_t start, uint32_t rows) {
  const q4x_config *c = &g->c;
  uint32_t H = c->hidden, D = c->head_dim, Qw = c->heads * D, KVw = c->kv_heads * D;
  uint32_t nflags = g->norm_offset ? QD_NORM_OFFSET : 0u;
  uint32_t rot = (uint32_t)(c->partial_rotary * (float)D + 0.5f);
  float scale = 1.0f / sqrtf((float)D);
  uint32_t total = start + rows;
  int sparse = c->has_indexer && (total / 4u) > 512u;

  uint32_t qg = linear(g, lg, x, L->q, H, 2u * Qw, rows, 0, 0);
  uint32_t k = linear(g, lg, x, L->k, H, KVw, rows, 0, 0);
  uint32_t v = linear(g, lg, x, L->v, H, KVw, rows, 0, 0);
  uint32_t q = alloc_s(g, (uint64_t)rows * Qw * 2u);
  uint32_t kn = alloc_s(g, (uint64_t)rows * KVw * 2u);
  qd_op_rmsnorm(lg, qg, L->q_norm, q, D, c->eps, nflags, rows * c->heads, c->heads, 2u * Qw,
                2u * D, Qw, D);
  qd_op_rmsnorm(lg, k, L->k_norm, kn, D, c->eps, nflags, rows * c->kv_heads, c->kv_heads, KVw, D,
                KVw, D);
  qd_op_rope_prefix(lg, q, c->heads, D, Qw, rot, D, start, c->rope_theta, rows);
  qd_op_rope_prefix(lg, kn, c->kv_heads, D, KVw, rot, D, start, c->rope_theta, rows);
  if (g->kv_cache_q4)
    qd_op_kv_append_q4(lg, kn, v, L->k_cache, L->v_cache, start, g->capacity, c->kv_heads, D, rows);
  else
    qd_op_kv_append(lg, kn, v, L->k_cache, L->v_cache, start, g->capacity, c->kv_heads, D, rows);

  uint32_t att = alloc_s(g, (uint64_t)rows * Qw * 2u);
  if (c->has_indexer) {
    uint32_t idx_raw = linear(g, lg, x, L->index_qk, H, 640u, rows, 0, 0);
    EMIT(lg, "q4x_index_append", BUFS(idx_raw, L->index_cache, L->positions),
         PARAMS(start, rows, 640u, 512u), up(rows * 128u, 256), 1, 1, 256);
    uint32_t first_blk = start / 4u, end_blk = total / 4u;
    if (end_blk > first_blk && L->bank) {
      EMIT(lg, "q4x_pool_normalize_bank",
           BUFS(L->index_cache, L->positions, L->idx_k_norm, L->bank),
           PARAMS(end_blk, first_blk, (uint32_t)g->norm_offset, qd_f32_bits(c->eps),
                  qd_f32_bits(c->rope_theta)),
           end_blk - first_blk, 1, 1, 32);
    }
    if (sparse && L->bank) {
      uint32_t width = up(end_blk, 32u) * 32u;
      uint32_t count = up(rows * 4u, 32u) * 32u;
      uint32_t iq = alloc_s(g, (uint64_t)(count / 4u) * 512u * 2u);
      EMIT(lg, "q4x_index_q_rope", BUFS(idx_raw, L->idx_q_norm, iq),
           PARAMS(start, (uint32_t)g->norm_offset, qd_f32_bits(c->eps), qd_f32_bits(c->rope_theta)),
           4, rows, 1, 32);
      uint32_t scores = alloc_s(g, (uint64_t)rows * width * 4u);
      uint32_t picks = alloc_s(g, (uint64_t)rows * 512u * 4u);
      EMIT(lg, "index_scores_reduced_32x128", BUFS(iq, L->bank, scores),
           PARAMS(count, width, rows, 0u), up(width, 128u), count / 32u, 1, 128);
      EMIT(lg, "select_blocks_512", BUFS(scores, picks), PARAMS(start, width, 0u), rows, 1, 1, 512);
      if (g->kv_cache_q4)
        EMIT(lg, "q4x_attn_selected_q4", BUFS(q, L->k_cache, L->v_cache, picks, att),
             PARAMS(start, rows, g->capacity, c->heads, c->kv_heads, qd_f32_bits(scale)),
             c->heads, rows, 1, 32);
      else
        EMIT(lg, "q4x_attn_selected_bf16", BUFS(q, L->k_cache, L->v_cache, picks, att),
             PARAMS(start, rows, g->capacity, c->heads, c->kv_heads, qd_f32_bits(scale)),
             c->kv_heads * up(c->heads / c->kv_heads, 16u), rows, 1, 64);
      goto gate_out;
    }
  }
  if (g->kv_cache_q4) {
    qd_op_attention_q4(lg, q, L->k_cache, L->v_cache, att, start, rows, g->capacity, c->heads,
                       c->kv_heads, scale);
  } else if (rows <= QD_STEP_ROWS && D == 256u && c->heads / c->kv_heads == 12u) {
    uint32_t rec = alloc_s(g, qd_step_record_bytes_for(rows, c->heads, c->kv_heads, g->gpu_cores));
    uint32_t gated = alloc_s(g, (uint64_t)rows * Qw * 2u);
    qd_step_attention_for(lg, q, L->k_cache, L->v_cache, rec, qg, gated, start, rows, g->capacity,
                          c->heads, c->kv_heads, scale, g->gpu_cores);
    return linear(g, lg, gated, L->o, Qw, H, rows, 0, 0);
  } else if (qd_op_attention_prefill(lg, q, L->k_cache, L->v_cache, att, start, rows, g->capacity,
                                     c->heads, c->kv_heads, D, scale)) {
    qd_op_attention(lg, q, L->k_cache, L->v_cache, att, start, rows, g->capacity, c->heads,
                    c->kv_heads, D, scale, 0);
  }
gate_out:;
  uint32_t gated = alloc_s(g, (uint64_t)rows * Qw * 2u);
  qd_op_gate_mul(lg, att, qg, gated, Qw, D, 2u * Qw, 2u * D, D, rows);
  return linear(g, lg, gated, L->o, Qw, H, rows, 0, 0);
}

int q4x_graph_build(q4x_graph *g, uint32_t start, uint32_t rows, int output,
                    qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  g->error[0] = 0;
  g->cut_count = 0;
  const q4x_config *c = &g->c;
  uint32_t H = c->hidden, C = c->hc_count, S = q4x_streams(c);
  qd_graph lg = {.ops = ops, .max = max_ops, .error = g->error, .error_size = sizeof g->error};

  qd_scratch_reset(&g->scratch);
  uint32_t res_a = alloc_s(g, (uint64_t)rows * S * 2u);
  uint32_t res_b = alloc_s(g, (uint64_t)rows * S * 2u);
  qd_expert_shape es = {
      .hidden = H,
      .inter = c->moe_inter,
      .experts = c->experts,
      .top_k = c->top_k,
      .scale = 1.0f,
      .softmax = 1,
  };
  qd_expert_work ew = {0};
  if (g->split) {
    if (qd_expert_take_chunk(&ew, &es, &g->scratch, rows, g->error, sizeof g->error))
      return -1;
    g->expert_owner = ew.owner;
    g->expert_runs = ew.runs;
  }
  qd_scratch_save(&g->scratch);

  uint32_t emb = alloc_s(g, (uint64_t)rows * H * 2u);
  qd_matrix_embed(&lg, g->io_ids, g->embed, emb, H, rows);
  EMIT(&lg, "q4x_embed_repeat", BUFS(emb, res_a), PARAMS(H, C, rows), up(rows * S, 256), 1, 1, 256);
  uint32_t res = res_a;

  for (uint32_t l = 0; l < c->layers && !lg.failed; ++l) {
    qd_scratch_restore(&g->scratch);
    const q4x_layer *L = &g->layer[l];
    if (c->has_ple && l == c->ple_layer) {
      uint32_t next = res == res_a ? res_b : res_a;
      uint32_t pout = emit_ple(g, &lg, res, start, rows);
      qd_op_copy(&lg, pout, next, rows * S, 0, 0);
      res = next;
    }

    // 1. Attention / GatedDeltaNet branch with hyper-connection mix + inject.
    uint32_t mixed = 0, inject = 0;
    emit_hyper(g, &lg, &L->attn_hc, res, rows, &mixed, &inject);
    uint32_t branch = c->kinds[l] == QD_LINEAR
                          ? emit_linear_layer(g, &lg, L, mixed, rows)
                          : emit_attention_layer(g, &lg, L, mixed, start, rows);
    uint32_t next = res == res_a ? res_b : res_a;
    EMIT(&lg, "q4x_residual_write", BUFS(res, branch, inject, next), PARAMS(H, C, rows),
         up(rows * S, 256), 1, 1, 256);
    res = next;

    // 2. MoE branch: shared gated SwiGLU expert + routed experts (with optional SSD cut).
    qd_scratch_restore(&g->scratch);
    emit_hyper(g, &lg, &L->mlp_hc, res, rows, &mixed, &inject);
    uint32_t sh_g = linear(g, &lg, mixed, L->sh_gate, H, c->shared_inter, rows, 0, 0);
    uint32_t sh_u = linear(g, &lg, mixed, L->sh_up, H, c->shared_inter, rows, 0, 0);
    uint32_t sh_act = alloc_s(g, (uint64_t)rows * c->shared_inter * 2u);
    qd_op_swiglu(&lg, sh_g, sh_u, sh_act, rows * c->shared_inter);
    uint32_t sh_raw = linear(g, &lg, sh_act, L->sh_down, c->shared_inter, H, rows, 0, 0);
    uint32_t sh_sig = linear(g, &lg, mixed, L->sh_gate_w, H, 1u, rows, 0, 0);
    uint32_t moe_out = alloc_s(g, (uint64_t)rows * H * 2u);
    qd_op_head_gate(&lg, sh_raw, sh_sig, moe_out, 1u, H, rows);

    qd_expert_work lw = ew;
    if (!g->split && qd_expert_take_chunk(&lw, &es, &g->scratch, rows, g->error, sizeof g->error)) {
      lg.failed = 1;
      break;
    }
    if (g->split) {
      qd_expert_chunk_route(&lg, &es, &L->moe, &lw, mixed, rows);
      g->cuts[g->cut_count] = lg.count;
      g->cut_layer[g->cut_count] = l;
      ++g->cut_count;
      qd_expert_chunk_run(&lg, &es, &L->moe, &lw, mixed, rows);
    } else {
      qd_expert_chunk(&lg, &es, &L->moe, &lw, mixed, rows);
    }
    uint32_t sum = alloc_s(g, (uint64_t)rows * H * 2u);
    qd_op_add_rmsnorm(&lg, lw.out, moe_out, 0, g->dummy, sum, 0, g->dummy, H, c->eps, 0, rows);
    moe_out = sum;
    next = res == res_a ? res_b : res_a;
    EMIT(&lg, "q4x_residual_write", BUFS(res, moe_out, inject, next), PARAMS(H, C, rows),
         up(rows * S, 256), 1, 1, 256);
    res = next;
  }

  if (output && !lg.failed) {
    qd_scratch_restore(&g->scratch);
    uint32_t final_in = res;
    if (rows > 1u) {
      final_in = alloc_s(g, (uint64_t)S * 2u);
      qd_op_copy(&lg, res, final_in, S, (rows - 1u) * S, 0);
    }
    uint32_t final_h = 0;
    emit_hyper(g, &lg, &g->final_hc, final_in, 1u, &final_h, NULL);
    linear(g, &lg, final_h, g->head, H, c->vocab, 1u, 0, g->logits);
    qd_op_argmax(&lg, g->logits, 0, g->pairs, g->token, g->dummy, c->vocab, 0, 0, 0);
  }

  if (lg.failed) {
    if (!g->error[0])
      fail(g->error, sizeof g->error, "cannot build Qwen4-Exp graph");
    return -1;
  }
  *out_count = lg.count;
  return 0;
}

int q4x_graph_prime(q4x_graph *g, uint32_t chunk, qd_op *ops, uint32_t max_ops) {
  uint32_t rows = chunk < g->capacity ? chunk : g->capacity, count = 0;
  uint32_t start = g->capacity > rows ? g->capacity - rows : 0;
  if (q4x_graph_build(g, start, rows, 1, ops, max_ops, &count))
    return -1;
  return q4x_graph_build(g, g->capacity > 1 ? g->capacity - 1u : 0, 1u, 1, ops, max_ops, &count);
}
