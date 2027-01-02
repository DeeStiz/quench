// Qwen4-Exp (Qwen3.8-Flash-Next, model_type qwen4_exp / qwen4_exp_text)
// configuration, SSD MoE mapper and forward graph builder. Pure C23 without
// Metal, shared by the adapter (src/qwen4_exp.c) and memory planner
// (src/plan_qwen4_exp.c). Reuses layer_ops, step_ops, expert_layer,
// moe_experts, and sparse.metal's 4-head indexer without touching Qwen4-35B's
// benchmarked path.
#ifndef QUENCH_QWEN4_EXP_GRAPH_H
#define QUENCH_QWEN4_EXP_GRAPH_H

#include "decode_graph.h"
#include "expert_layer.h"
#include "layer_ops.h"
#include "moe_experts.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum {
  Q4X_MAX_LAYERS = 64,
  Q4X_MAX_OPS = 4096,
  Q4X_EOS_MAX = 8,
};

typedef struct {
  uint32_t hidden, layers, vocab;
  uint32_t hc_count, hc_lowrank;
  uint32_t heads, kv_heads, head_dim;
  uint32_t lin_key_heads, lin_key_dim, lin_val_heads, lin_val_dim, lin_conv_kernel;
  uint32_t indexer_budget, indexer_ratio, indexer_heads, indexer_kv_heads, indexer_head_dim;
  uint32_t experts, top_k, moe_inter, shared_inter;
  uint32_t ple_layer, ple_embed_dim, ple_conv_kernel, ple_ngram, ple_heads_per_ngram;
  uint32_t max_positions;
  float eps, rope_theta, partial_rotary;
  int norm_topk, has_indexer, has_ple, gguf;
  uint32_t eos[Q4X_EOS_MAX], eos_count;
  uint8_t kinds[Q4X_MAX_LAYERS]; // QD_LINEAR or QD_ATTENTION
  uint32_t linear_layers, attention_layers;
} q4x_config;

static inline uint32_t q4x_streams(const q4x_config *c) { return c->hc_count * c->hidden; }
static inline uint32_t q4x_delta_qkv(const q4x_config *c) {
  return 2u * c->lin_key_heads * c->lin_key_dim + c->lin_val_heads * c->lin_val_dim;
}
static inline uint32_t q4x_delta_val(const q4x_config *c) {
  return c->lin_val_heads * c->lin_val_dim;
}
static inline uint32_t q4x_ple_head_dim(const q4x_config *c) {
  return c->ple_embed_dim / 16u;
}

typedef struct {
  uint32_t norm;
  qd_matrix down, up, inject;
  uint32_t inject_w_row; // nonzero when inject rows sit at the end of down (mlx-lm)
  uint8_t has_inject;
} q4x_hyper;

typedef struct {
  q4x_hyper attn_hc, mlp_hc;
  // Linear attention (GatedDeltaNet)
  qd_matrix qkv, z, a, b, lin_out;
  uint32_t conv_w, a_log, dt_bias, lin_norm;
  uint32_t conv_state, rec_state;
  // Full / QSA sparse attention
  qd_matrix q, k, v, o, index_qk;
  uint32_t q_norm, k_norm, idx_q_norm, idx_k_norm;
  uint32_t k_cache, v_cache, index_cache, positions, bank;
  // Routed MoE (reuses qd_expert_layer) + gated shared expert
  qd_expert_layer moe;
  qd_matrix sh_gate_w, sh_gate, sh_up, sh_down;
} q4x_layer;

typedef struct {
  uint32_t packed, scale, conv_state, conv1d;
  qd_matrix key, value;
  uint32_t norm_key, norm_query, norm_conv;
  uint32_t row_bytes; // bytes per head row in packed (e.g. 100 for 4-bit g32 hd=160)
  int format;         // 0: 4-bit g32, 1: BF16, 2: Q8_0
} q4x_ple;

typedef struct {
  q4x_config c;
  uint32_t capacity;
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  int kv_cache_q4;
  int norm_offset; // 1 for oQ/HF/GGUF (1 + w), 0 for folded mlx-lm norms
  int split;       // SSD-paged experts: split ops after routing/planning
  qd_matrix embed, head;
  q4x_hyper final_hc;
  q4x_ple ple;
  q4x_layer layer[Q4X_MAX_LAYERS];
  uint32_t io_ids, dummy, logits, pairs, token;
  // SSD expert cuts recorded by q4x_graph_build when split is set.
  uint32_t cut_count, cuts[Q4X_MAX_LAYERS], cut_layer[Q4X_MAX_LAYERS];
  uint32_t expert_owner, expert_runs;
  qd_scratch_pool scratch;
  char error[512];
} q4x_graph;

struct qd_checkpoint;

int q4x_config_load(const char *directory, q4x_config *c, char *error, size_t size);
int q4x_moe_map(const q4x_config *c, const struct qd_checkpoint *ck, const char *prefix,
                qd_moe_map *m, char *error, size_t size);
int q4x_ops_register(void);
const char *const *q4x_kernels(uint32_t *count);

// output: QD_ROWS_STATE (0) or QD_ROWS_LAST (1).
int q4x_graph_build(q4x_graph *g, uint32_t start, uint32_t rows, int output,
                    qd_op *ops, uint32_t max_ops, uint32_t *out_count);
int q4x_graph_prime(q4x_graph *g, uint32_t chunk, qd_op *ops, uint32_t max_ops);

#endif
