// NemoChonk keeps one live stream and its prompt checkpoint. The GPU
// caches are append-only during decode. A retry can reuse every attention
// row up to the prompt by restoring only the GDP state, logits and top ID.
#ifndef QUENCH_NEMOCHONK_PREFIX_H
#define QUENCH_NEMOCHONK_PREFIX_H
#include "engine.h"
#include "nemochonk_graph.h"

typedef void *(*nk_data_fn)(unsigned handle);

typedef struct {
  uint32_t *ids;
  uint32_t prompt, length, capacity;
  unsigned char *snapshot;
} nk_prefix;

void nk_prefix_clear(nk_prefix *p);

// Positions of ids[0..count) that p can resume: all of p, else its prompt
// (from the snapshot), else 0. Raises *shared (when given) to the longest
// common prefix.
uint32_t nk_prefix_match(const nk_prefix *p, const uint32_t *ids, uint32_t count,
                         uint32_t *shared);
// Called only after validating input IDs and capacity. The caller zeros
// GDP when r->reused is zero, then processes the remaining input.
void nk_prefix_resume(const nk_prefix *p, const nk_forward *f, nk_data_fn data,
                      const uint32_t *ids, uint32_t count, qd_engine_result *r);
void nk_prefix_save(nk_prefix *p, const nk_forward *f, nk_data_fn data,
                    const uint32_t *ids, uint32_t count, uint32_t reused);
// Record decoded inputs only after the forward step consumed them.
void nk_prefix_push(nk_prefix *p, uint32_t id);

#endif
