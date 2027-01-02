// Loading Gemma 4's draft model (gemma4_draft.h) onto the stage device, and
// drafting with it between the decode steps of src/gemma4.c.
#ifndef QUENCH_GEMMA4_DRAFT_RUN_H
#define QUENCH_GEMMA4_DRAFT_RUN_H

#include "gemma4_draft.h"
#include "graph_cache.h"

typedef struct gemma4_drafter gemma4_drafter;

// steps: the most tokens to draft at a time. step_kernels: as in
// gemma4_draft_cost. c and r are the target's and must outlive the drafter. NULL
// with the reason.
gemma4_drafter *gemma4_drafter_open(const char *directory, const gemma4_config *c,
                                    const gemma4_roles *r, uint32_t steps, int step_kernels,
                                    char *error, size_t size);
void gemma4_drafter_close(gemma4_drafter *d);
uint64_t gemma4_drafter_bytes(const gemma4_drafter *d); // of its buffers besides the weights

// What one run of draft steps uses of the adapter.
typedef struct {
  qd_graph_cache *cache;
  qd_op *ops;
  uint32_t max_ops, parts;
  double *gpu_seconds;
  char *error;
  size_t error_size;
} gemma4_draft_runner;

// The ops of a run of steps, for compiling their kernels. The count, or -1.
int gemma4_drafter_ops(const gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t steps);

void gemma4_drafter_begin(gemma4_drafter *d); // a request
// The steps worth running now where room tokens can be checked, 0 for a plain step.
uint32_t gemma4_drafter_steps(gemma4_drafter *d, uint32_t room);
// Runs that many steps after id, the token at pos, and returns how many of their
// tokens in out are worth checking, or -1. Row `row` of tap has the target's residual
// for the position before. The target accepts a token only when it draws the same
// one, so its distribution stays.
int gemma4_drafter_propose(gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t tap,
                           uint32_t row, uint32_t pos, uint32_t id, uint32_t steps, uint32_t *out);
void gemma4_drafter_observe(gemma4_drafter *d, uint32_t checked, uint32_t accepted);
void gemma4_drafter_set_gpu_cores(gemma4_drafter *d, uint32_t gpu_cores);
void gemma4_drafter_set_costs(gemma4_drafter *d, gemma4_draft_costs costs);
int gemma4_drafter_time(gemma4_drafter *d, const gemma4_draft_runner *run, uint32_t tap,
                        uint32_t row, uint32_t pos, uint32_t id, uint32_t steps);

#endif
