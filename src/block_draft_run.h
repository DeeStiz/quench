// Loading a block DFlash2 draft (block_draft.h) onto the stage device and
// running one pass of it, for the adapters that draft with one.
#ifndef QUENCH_BLOCK_DRAFT_RUN_H
#define QUENCH_BLOCK_DRAFT_RUN_H

#include "block_draft.h"
#include "graph_cache.h"
#include "weights_bind.h"

// Bind the stored tensors of the open checkpoint, pack the projections, and
// allocate the rings and the pass's inputs and outputs. The rings must be
// sized. The caller sets the target's handles and frees *weights.
int block_draft_load(block_draft *d, const qd_checkpoint *ck, qd_weights **weights, char *error,
                     size_t size);

// What one pass runs on: the adapter's own pool, cache and op array.
typedef struct {
  qd_scratch_pool *scratch;
  qd_graph_cache *cache;
  qd_op *ops;
  uint32_t max_ops;
  double *gpu_seconds;
  char *error;
  size_t error_size;
} block_draft_runner;

// The selector's greedy choices for the first slots tokens after the
// unconsumed ID anchor at position start, and its confidence in each. They
// are accepted only when the target draws the same ID, which keeps the
// target's distribution, so what to verify may depend on the confidence.
int block_draft_propose(const block_draft *d, const block_draft_runner *run, uint32_t start,
                        uint32_t anchor, uint32_t slots, uint32_t *proposal, float *confidence);

#endif
