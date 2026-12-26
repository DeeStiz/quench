#ifndef QUENCH_GRAPH_CACHE_H
#define QUENCH_GRAPH_CACHE_H

// Shared LRU cache of saved Metal 4 op graphs across token adapters.
//
// Each entry hashes the op sequence shape (kernel pointer, buffer handles,
// threadgroup counts, and threadgroup width), records it once via
// stage_save_range / stage_resave_range, plans dispatch barriers once via
// qd_plan_ops, and on subsequent hits patches only changed u32 parameter words
// in-place via stage_patch_saved_u32 before replaying directly through
// stage_run_saved or stage_encode_saved_slot.

#include "graph_ir.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
  uint64_t key;
  uint64_t used;
  qd_op *ops;
  uint32_t *bank_params[2]; // 8 * count u32 words per independent constant bank
  uint8_t *plan;
  uint32_t count;
  int32_t saved[2];
  int32_t reuse[2];
} qd_graph_variant;

typedef struct {
  qd_graph_variant *entries;
  uint32_t capacity;
  uint64_t tick;
  uint64_t evictions;
  qd_graph_variant *in_flight;         // slot 0 in-flight (compatibility alias)
  qd_graph_variant *slot_in_flight[2]; // active variant per command-buffer slot
  uint8_t slot_bank[2];                // bank (0 or 1) used by in-flight slot
  uint8_t last_bank[2];                // bank most recently encoded into slot
} qd_graph_cache;

int qd_graph_cache_init(qd_graph_cache *c, uint32_t capacity);
void qd_graph_cache_free(qd_graph_cache *c);
uint32_t qd_graph_cache_count(const qd_graph_cache *c);

// Record/patch ops in the cache without executing them (for prewarming).
int qd_graph_cache_prepare(qd_graph_cache *c, const qd_op *ops, uint32_t count,
                           char *error, size_t error_size);

// Synchronously prepare/patch and run ops via saved-graph execution.
// Adds stage_gpu_seconds() to *gpu_seconds when non-NULL.
int qd_graph_cache_run(qd_graph_cache *c, const qd_op *ops, uint32_t count,
                       double *gpu_seconds, char *error, size_t error_size);

// Encode ops into split command-buffer slot (0 or 1).
// When c->in_flight != NULL, returns 1 if encoding would touch/evict/create a
// variant while slot 0 is executing on the GPU (caller then falls back to
// synchronous submission after waiting). Returns 0 on success and -1 on error.
int qd_graph_cache_encode_slot(qd_graph_cache *c, uint32_t slot,
                               const qd_op *ops, uint32_t count,
                               qd_graph_variant **out_variant, char *error,
                               size_t error_size);

void qd_graph_cache_set_in_flight(qd_graph_cache *c, qd_graph_variant *v);
void qd_graph_cache_set_slot_in_flight(qd_graph_cache *c, uint32_t slot,
                                       qd_graph_variant *v);
int qd_graph_cache_wait_slot(qd_graph_cache *c, uint32_t slot,
                             double *gpu_seconds, char *error,
                             size_t error_size);

// One-row decode steps, the next one encoded into the other command buffer while
// the current one runs. A zeroed pipeline is empty.
typedef struct {
  int ready;
  uint32_t slot, pos, next_slot;
  qd_graph_variant *variant;
} qd_step_pipeline;

// Record the ops of the row at pos.
typedef int (*qd_step_build)(void *engine, uint32_t pos, qd_op *ops, uint32_t *count);

// Drop the step that was encoded early, if there is one.
void qd_step_discard(qd_step_pipeline *p);
// Run the row at pos, whose input is in place. With more, the row after it is
// encoded meanwhile. On failure nothing stays encoded.
int qd_step_run(qd_graph_cache *c, qd_step_pipeline *p, uint32_t pos, int more,
                qd_step_build build, void *engine, qd_op *ops, double *gpu_seconds,
                char *error, size_t error_size);

#endif
