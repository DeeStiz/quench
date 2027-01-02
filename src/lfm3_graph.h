// LFM3 forward graph: the ops and scratch requests of one step, recorded
// without Metal. The adapter (src/lfm3.c) runs what is recorded; the memory
// planner (src/plan_lfm3.c) runs the same builder on a counting pool.
#ifndef QUENCH_LFM3_GRAPH_H
#define QUENCH_LFM3_GRAPH_H

#include "block_draft.h"
#include "lfm3_config.h"
#include "layer_ops.h"
#include "scratch_pool.h"
#include "vision.h"

#include <stddef.h>
#include <stdint.h>

enum {
  LFM3_MAX_OPS = 2048,
  LFM3_CONV_SLOTS = 64,  // positions a convolution ring keeps
  LFM3_VERIFY = 2,       // lfm3_graph_build: logits and greedy ID of every row
  LFM3_VERIFY_ROWS = 16, // most rows such a block may have
};

typedef struct {
  uint32_t op_norm, post_op_norm, ffn_norm, post_ffn_norm;
  qd_matrix gate, up, down;
  qd_matrix in, out; // convolution
  uint32_t conv;
  qd_matrix q, k, v, o, head_gate; // attention
  uint32_t q_norm, k_norm;
} lfm3_layer;

// Attention: K and V rings [slots, kv_heads, D]. Convolution: a holds the
// gated inputs [LFM3_CONV_SLOTS, H] and b is 0.
typedef struct {
  uint32_t a, b, slots;
} lfm3_state;

typedef struct lfm3_graph lfm3_graph;
struct lfm3_graph {
  lfm3_config c;
  uint32_t capacity;
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  qd_matrix embed;
  uint32_t norm;
  lfm3_layer layer[LFM3_MAX_LAYERS];
  lfm3_state state[LFM3_MAX_LAYERS];
  uint32_t io_ids, dummy, logits, pairs, token;
  uint32_t row_vals, row_ids, row_tokens; // LFM3_VERIFY
  const block_draft *draft; // NULL: no taps are read
  // Image input for the step (NULL for text): overlay writes the image rows
  // of x before anything is recorded.
  const qv_prompt *vision;
  int (*overlay)(lfm3_graph *g, uint32_t x, uint32_t start, uint32_t rows);
  qd_scratch_pool scratch;
  char error[512];
};

// What a DFlash2 draft for this model must fit.
static inline block_draft_target lfm3_draft_target(const lfm3_config *c) {
  return (block_draft_target){BLOCK_DRAFT_LFM3, c->hidden, c->vocab, c->layers};
}

int lfm3_ops_register(void);
const char *const *lfm3_ops_kernels(uint32_t *count);

// Positions the K and V rings of a sliding layer hold for this chunk size.
uint32_t lfm3_sliding_slots(const lfm3_config *c, uint32_t capacity, uint32_t chunk);
// Bytes of a layer's a and b state buffers.
void lfm3_state_bytes(const lfm3_config *c, uint32_t layer, uint32_t capacity, uint32_t chunk,
                      uint64_t *a, uint64_t *b);

// Record rows starting at start: with logits 0 only the state, 1 the last
// row's logits and greedy ID, LFM3_VERIFY every row's. Rejected rows of a
// verify block need no undo: the next block starts at an earlier position.
int lfm3_graph_build(lfm3_graph *g, uint32_t start, uint32_t rows, int logits, qd_op *ops,
                     uint32_t max_ops, uint32_t *count);

// Build the largest graphs once so later ones find their scratch in the pool.
int lfm3_graph_prime(lfm3_graph *g, uint32_t chunk, uint32_t verify_rows, qd_op *ops,
                     uint32_t max_ops);

#endif
