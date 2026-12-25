// The memory of a block DFlash2 draft (src/block_draft.h) in a family's plan.
#ifndef QUENCH_PLAN_BLOCK_DRAFT_H
#define QUENCH_PLAN_BLOCK_DRAFT_H

#include "block_draft.h"
#include "model_plan_internal.h"

// Its weights as block_draft_load binds and packs them.
int qd_plan_draft_weights(const char *directory, const block_draft_target *target,
                          qd_memory_plan *p, char *error, size_t size);
// Its rings and buffers for a target of this capacity and largest append.
// Fills *d for the graph builder.
int qd_plan_draft_state(const char *directory, const block_draft_target *target, uint32_t capacity,
                        uint32_t chunk, block_draft *d, qd_memory_plan *p, char *error,
                        size_t size);

#endif
