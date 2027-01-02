// Forward graph of the shared decoder: the ops and scratch requests of one
// step, recorded without Metal. The adapter runs what is recorded, and the
// memory planner runs the same builder on a counting pool.
#ifndef QUENCH_DECODER_GRAPH_H
#define QUENCH_DECODER_GRAPH_H

#include "affine_format.h"
#include "decoder_config.h"
#include "expert_layer.h"
#include "kv_cache.h"
#include "latent_attention.h"
#include "step_ops.h"
#include "scratch_pool.h"

#include <stdint.h>

enum {
  QD_DECODER_MAX_OPS = 34 * QD_DECODER_MAX_LAYERS + 16, // packed EXL3 router and experts
  QD_DECODER_VERIFY_ROWS = QD_STEP_ROWS, // most rows of a verify block
};

typedef enum {
  QD_DECODER_STATE,  // only the keys and values
  QD_DECODER_LAST,   // also the last row's logits and greedy ID
  QD_DECODER_VERIFY, // every row's
} qd_decoder_output;

// MLX affine, BF16, F16, packed GGML or EXL3. Packed banks repeat their
// single handle. EXL3 uses trellis words and the two Hadamard diagonals.
typedef struct {
  uint32_t weight, scales, biases;
  qd_affine format;
  uint8_t exl3_bits2, exl3_book; // twice the bits per weight, and 3inst/MCG/mul1
  bool half_weight;
} qd_decoder_matrix;

// The same matrix for the emitters of src/layer_ops.h.
static inline qd_matrix qd_decoder_shared_matrix(qd_decoder_matrix w) {
  return (qd_matrix){.weight = w.weight, .scales = w.scales, .biases = w.biases,
                     .bits = w.format.bits, .group = w.format.group};
}

typedef struct {
  uint32_t attention_norm, mlp_norm;
  qd_decoder_matrix q, k, v, o;
  qd_decoder_matrix gate, up, down; // the MLP, or the one beside the experts
  uint32_t q_norm, k_norm;          // 0 without qk_norm
  uint32_t q_bias, k_bias, v_bias, o_bias, sinks; // BF16, with sliding/full attention
  uint32_t alpha, scale, ring_k, ring_v; // LastKV only
  uint32_t k_cache, v_cache;        // BF16 [capacity, kv_heads, head_dim]
  qd_latent_layer latent;           // latent attention: instead of q, k, v and theirs
  qd_expert_layer experts;          // of qd_decoder_has_experts() layers
} qd_decoder_layer;

// Buffer handles are filled in by whoever builds: the adapter or the planner.
typedef struct {
  qd_decoder_config c;
  bool paired_step; // measured fused KV + terminal inverse RMS combination
  bool int8_prefill; // opt-in 8-bit prompt projections (--prefill int8)
  bool split;       // routed experts paged from SSD: record graph cuts after each router
  bool step_mode;   // set by build: true for step/verify, false for chunk
  uint32_t cut_count;
  uint32_t cuts[QD_DECODER_MAX_LAYERS];
  uint32_t cut_layer[QD_DECODER_MAX_LAYERS]; // MoE layer index 0..moe_layers-1
  uint32_t expert_ids, expert_owner, expert_runs;
  int kv_mode;      // qd_kv_mode (0 BF16, 2 Q8, 3 K8V4 for head_dim=128 GQA)
  uint32_t capacity;
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  qd_decoder_matrix embed, head; // the same matrix when tied
  uint32_t exl3_input, exl3_product; // FP32 scratch shared across all projections
  uint32_t norm;
  uint32_t frequencies; // qd_decoder_rope_frequencies(), FP32
  qd_decoder_layer layer[QD_DECODER_MAX_LAYERS];
  uint32_t deep_k, deep_v;
  uint32_t io_ids, dummy, logits, pairs, token;
  uint32_t row_values, row_ids, row_tokens; // QD_DECODER_VERIFY
  qd_scratch_pool scratch;
  char error[512];
} qd_decoder_graph;

// Single-stream experiment. The caller supplies a chunk-aligned capacity.
int qd_lastkv_run(const char *directory, const char *metallib, const uint32_t *ids,
                  uint32_t n, uint32_t steps, uint32_t chunk, uint32_t capacity);

int qd_decoder_register(void); // kernel signatures (idempotent)
const char *const *qd_decoder_kernels(uint32_t *count);

// One layer's caches: keys and values, or the one of latent attention.
static inline uint32_t qd_decoder_caches(const qd_decoder_config *c) { return c->latent ? 1u : 2u; }
// Whether the shared decoder runs this KV mode on checkpoint c.
static inline int qd_decoder_kv_supported(const qd_decoder_config *c, int mode) {
  if (mode == QD_KV_BF16)
    return 1;
  if (mode != QD_KV_Q8 && mode != QD_KV_K8V4)
    return 0;
  return !c->latent && !c->sliding_window && !c->lastkv &&
         c->head_dim == 128u && c->kv_heads && c->heads / c->kv_heads <= 16u;
}
// Bytes of one K or V position across all kv_heads for mode.
static inline uint32_t qd_decoder_cache_k_row(const qd_decoder_config *c, int mode) {
  return c->latent ? qd_latent_row_dim(c->latent_dim) * 2u
                   : c->kv_heads * qd_kv_k_row_bytes(mode, c->head_dim);
}
static inline uint32_t qd_decoder_cache_v_row(const qd_decoder_config *c, int mode) {
  return c->latent ? 0u : c->kv_heads * qd_kv_v_row_bytes(mode, c->head_dim);
}
// Bytes of one of them, and of a position in it.
uint32_t qd_decoder_cache_row(const qd_decoder_config *c);
uint64_t qd_decoder_cache_bytes(const qd_decoder_config *c, uint32_t capacity);

uint32_t qd_decoder_exl3_drafts(uint32_t start, uint32_t drafts);
uint32_t qd_decoder_exl3_drafts_for(uint32_t start, uint32_t drafts, uint32_t gpu_cores);

// Record rows starting at start. Rejected rows of a verify block need no
// undo: the next step starts at an earlier position and overwrites them.
int qd_decoder_graph_build(qd_decoder_graph *f, uint32_t start, uint32_t rows,
                           qd_decoder_output output, qd_op *ops, uint32_t max_ops,
                           uint32_t *count);

// Build the largest graphs once so later ones find their scratch in the pool.
int qd_decoder_graph_prime(qd_decoder_graph *f, uint32_t chunk, uint32_t verify_rows, qd_op *ops,
                           uint32_t max_ops);

#endif
