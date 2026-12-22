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
  MG15_ARGMAX_SPAN = 4096,
  MG15_NORM_OFFSET = 1u,    // (1 + w) centered RMSNorm
  MG15_NORM_NO_WEIGHT = 2u, // weightless RMSNorm (qk_norm, embed_norm)
  MG15_NORM_ROPE = 4u,      // half-split RoPE (sliding layers only)
  MG15_NORM_QK_SCALE = 8u,  // multiply BF16-rounded norm output by qk_scale
};

typedef struct {
  uint32_t packed, scale, offset;
} mg15_q4;

typedef struct {
  uint32_t input_norm, post_attn_norm, pre_ff_norm, post_ff_norm;
  mg15_q4 q, k, v, gate, o;
  mg15_q4 mlp_gate, mlp_up, mlp_down;
  uint32_t kc, vc;
  uint32_t slots;
} mg15_layer_handles;

typedef struct {
  mg15_config cfg;
  uint32_t capacity;
  mg15_q4 embed, head;
  uint32_t final_norm;
  uint32_t io_ids, logits, token, dummy;
  // Optional debug tap buffer (0 = disabled): [layers, hidden] BF16 storing
  // the residual stream of the last row after each decoder layer.
  uint32_t tap;
  struct mg15_draft *draft;
  // Prompt batches multiply 8-bit inputs (src/int8_prefill.h). Decoding,
  // verification, the assistant and the last row's logits stay in BF16.
  int int8_prefill;
  mg15_layer_handles layers[MG15_MAX_LAYERS];
  qd_scratch_pool scratch;
  char error[512];
} mg15_graph;

// Register mg15_* kernel signatures with qd_register_signatures (idempotent).
int mg15_ops_register(void);
const char *const *mg15_ops_kernels(uint32_t *count);

// Number of key partitions for GQA-grouped decode attention (rows < 16).
uint32_t mg15_decode_parts(uint32_t span, uint32_t rows, int is_sliding,
                           uint32_t window);

// Record a forward pass for `rows` tokens at positions [pos0, pos0 + rows).
// When `want_logits` is nonzero, projects the last row through lm_head,
// applies output_multiplier + tanh softcap, and writes greedy argmax to token.
int mg15_graph_build(mg15_graph *g, uint32_t pos0, uint32_t rows,
                     int want_logits, qd_op *ops, uint32_t max_ops,
                     uint32_t *out_count);

// Prime the scratch pool with the largest chunk graph and worst-case decode
// partition buffer so subsequent calls never allocate scratch.
int mg15_graph_prime(mg15_graph *g, uint32_t chunk, qd_op *ops,
                     uint32_t max_ops);

#endif
