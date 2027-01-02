// Dory2.0 forward graph: the ops and scratch requests of one step, recorded
// without Metal. The adapter (src/dory2.c) runs what is recorded; the memory
// planner (src/plan_dory2.c) runs the same builder on a counting pool.
//
// The residual stream, the loop state and the input block's output are F32, since
// a token adds more than a hundred updates to them. Everything between kernels is BF16.
#ifndef QUENCH_DORY2_GRAPH_H
#define QUENCH_DORY2_GRAPH_H

#include "dory2_weights.h"
#include "scratch_pool.h"

enum {
  DORY2_MAX_OPS = 6144,
  DORY2_MAX_VISITS = 448,
  DORY2_VERIFY_ROWS = 16,
};

typedef enum {
  DORY2_STATE,  // only the caches
  DORY2_LAST,   // also the last row's logits and greedy ID
  DORY2_VERIFY, // every row's, with the GDP state left as it was
} dory2_output;

// One run of an attention or GDP layer. Attention: a and b are K and V, [capacity,
// kv_heads * 128]. GDP: a is the convolution window [3, channels] and b the state,
// F32 [value heads, 32, 64]. rows and logits hold a verify block's projections, from
// which dory2_graph_commit moves the state over the rows that were accepted.
typedef struct {
  uint32_t layer;
  uint32_t a, b;
  uint32_t rows, logits;
} dory2_visit;

typedef struct {
  dory2_config c;
  dory2_weights w;
  uint32_t capacity;
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  uint32_t visits;
  dory2_visit visit[DORY2_MAX_VISITS];
  uint32_t io_ids, dummy, logits, pairs, token;
  uint32_t row_vals, row_ids, row_tokens; // DORY2_VERIFY
  uint32_t spare_a, spare_b;              // where a verify block leaves its GDP state
  qd_scratch_pool scratch;
  char error[512];
} dory2_graph;

int dory2_ops_register(void);
const char *const *dory2_ops_kernels(uint32_t *count);

// Fill visit[].layer and visits from the config. -1 when there are too many.
int dory2_graph_visits(dory2_graph *g);
// Bytes of a visit's a and b, and of its rows and logits.
void dory2_visit_bytes(const dory2_config *c, uint32_t layer, uint32_t capacity, uint64_t *a,
                       uint64_t *b);
void dory2_verify_bytes(const dory2_config *c, uint64_t *rows, uint64_t *logits);

int dory2_graph_build(dory2_graph *g, uint32_t start, uint32_t rows, int output, qd_op *ops,
                      uint32_t max_ops, uint32_t *count);
// After a verify block: move the GDP state over its first rows.
int dory2_graph_commit(dory2_graph *g, uint32_t rows, qd_op *ops, uint32_t max_ops,
                       uint32_t *count);
// Build the largest graphs once so later ones find their scratch in the pool.
int dory2_graph_prime(dory2_graph *g, uint32_t chunk, int verify, qd_op *ops, uint32_t max_ops);

#endif
