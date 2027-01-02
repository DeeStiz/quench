// Muse Glimmer 1.5 forward graph builder (pure C23, no Metal).
// Shared by the adapter (src/muse_glimmer.c) and memory planner
// (src/plan_muse_glimmer.c) on qd_scratch_pool so planned scratch equals
// engine scratch.
#ifndef QUENCH_MUSE_GLIMMER_GRAPH_H
#define QUENCH_MUSE_GLIMMER_GRAPH_H

#include "decode_graph.h"
#include "muse_glimmer_config.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum {
  MG15_MAX_OPS = 2048,
  MG15_VERIFY = 2, // Compute target logits for every verification input.
  MG15_BULK = 3,   // Run the prefill backbone for a wide copied block into bulk_x.
  MG15_BULK_MIN = 32,
  MG15_BULK_MID = 64,
  MG15_BULK_MAX = 128,
  MG15_ARGMAX_SPAN = 4096,
  MG15_NORM_OFFSET = 1u,    // (1 + w) centered RMSNorm
  MG15_NORM_NO_WEIGHT = 2u, // weightless RMSNorm (qk_norm, embed_norm)
  MG15_NORM_ROPE = 4u,      // half-split RoPE (sliding layers only)
  MG15_NORM_QK_SCALE = 8u,  // multiply BF16-rounded norm output by qk_scale
  MG15_NORM_PAIRS = 16u,    // RoPE from adjacent halves of a pair to split ones
};

// A weight matrix: the handles of weight_packed, weight_scale and
// weight_offset in packed INT4, or of .weight, .scales and .biases in the MLX
// affine format that format names. A packed type of ggml has .weight in all three.
typedef struct {
  uint32_t packed, scale, offset;
  qd_affine format; // zero for packed INT4
} mg15_matrix;

typedef struct {
  uint32_t input_norm, post_attn_norm, pre_ff_norm, post_ff_norm;
  mg15_matrix q, k, v, gate, o;
  mg15_matrix mlp_gate, mlp_up, mlp_down;
  uint32_t kc, vc;
  uint32_t slots;
} mg15_layer_handles;

typedef struct {
  mg15_config cfg;
  uint32_t capacity;
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  mg15_matrix embed, head;
  uint32_t final_norm;
  uint32_t io_ids, logits, token, dummy;
  // Optional wide copied-block residual staging buffer [MG15_BULK_MAX, H] BF16.
  uint32_t bulk_x;
  // Nonzero when multi-row verification (DFlash-2 or copied drafts) is enabled.
  int can_verify;
  // Optional debug tap buffer (0 = disabled): [layers, hidden] BF16 storing
  // the residual stream of the last row after each decoder layer.
  uint32_t tap;
  struct mg15_draft *draft;
  // Prompt batches multiply 8-bit inputs (src/int8_prefill.h) if the weights
  // are packed INT4. Decoding, verification, the assistant and the last row's
  // logits stay in BF16.
  int int8_prefill;
  mg15_layer_handles layers[MG15_MAX_LAYERS];
  qd_scratch_pool scratch;
  // Called before positions up to `end` are written, so that the global caches
  // have memory there. NULL when they always do, as in the planner.
  int (*reserve)(void *ctx, uint32_t end);
  void *reserve_ctx;
  char error[512];
} mg15_graph;

static inline int mg15_reserve(const mg15_graph *g, uint32_t end) {
  return g->reserve ? g->reserve(g->reserve_ctx, end) : 0;
}

// Register mg15_* and affine kernel signatures with qd_register_signatures
// (idempotent).
int mg15_ops_register(void);

// A layer's matrix by its MG15_* index.
mg15_matrix *mg15_layer_matrix(mg15_layer_handles *l, uint32_t which);

// Copy the formats of cfg to the matrices. Every graph depends on them, so
// the engine and the planner call this before they build one.
void mg15_graph_formats(mg15_graph *g);

// Whether prompt batches take the 8-bit kernels with this checkpoint.
int mg15_graph_int8(const mg15_graph *g);

// The kernels this checkpoint's graphs use, without duplicates: fills names
// (MG15_MAX_KERNELS) and returns their number.
enum { MG15_MAX_KERNELS = 256 };
uint32_t mg15_graph_kernels(const mg15_graph *g, const char **names);

// Number of key partitions for GQA-grouped decode attention (rows < 16).
uint32_t mg15_decode_parts(uint32_t span, uint32_t rows, int is_sliding,
                           uint32_t window);
uint32_t mg15_decode_parts_for(uint32_t span, uint32_t rows, int is_sliding,
                               uint32_t window, uint32_t gpu_cores);

// Record a forward pass for `rows` tokens at positions [pos0, pos0 + rows).
// When `want_logits` is nonzero, projects the last row through lm_head,
// applies output_multiplier + tanh softcap, and writes greedy argmax to token.
// MG15_VERIFY projects all rows (2..MGDF_MAX_VERIFY); MG15_BULK copies all
// post-backbone rows (MG15_BULK_MIN..MG15_BULK_MAX) into g->bulk_x.
int mg15_graph_build(mg15_graph *g, uint32_t pos0, uint32_t rows,
                     int want_logits, qd_op *ops, uint32_t max_ops,
                     uint32_t *out_count);

// Project `count` (1..MGDF_MAX_VERIFY) rows from g->bulk_x starting at `offset`
// through final_norm, lm_head, softcap and argmax into g->logits and g->token.
int mg15_head_graph_build(mg15_graph *g, uint32_t offset, uint32_t count,
                          qd_op *ops, uint32_t max_ops, uint32_t *out_count);

// Prime the scratch pool with the largest chunk graph and worst-case decode
// partition buffer so subsequent calls never allocate scratch.
int mg15_graph_prime(mg15_graph *g, uint32_t chunk, qd_op *ops,
                     uint32_t max_ops);

#endif
