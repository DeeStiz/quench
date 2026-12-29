// NemoChonk keeps one live stream and its prompt checkpoint: the GDP state,
// conv windows, logits and greedy ID at the end of the last prompt, and with
// MTP the last row the head reads. A later
// request that starts with that prompt resumes there and replays the rest as
// prefill, so its IDs and logits equal a cold request's. It never resumes
// from state that decode steps or copied-draft blocks wrote for the reply.
// The attention caches are append-only, so the rows below the prompt stay.
#ifndef QUENCH_NEMOCHONK_PREFIX_H
#define QUENCH_NEMOCHONK_PREFIX_H
#include "engine.h"
#include "nemochonk_graph.h"

typedef void *(*nk_data_fn)(unsigned handle);

typedef struct {
  uint32_t *ids;
  uint32_t prompt, length, capacity; // length: IDs the device state covers
  unsigned char *snapshot;
} nk_prefix;

void nk_prefix_clear(nk_prefix *p);

// Bytes of the last normalized row (nk_forward.tail), 0 without MTP.
static inline size_t nk_tail_bytes(const nk_forward *f) {
  return f->tail ? (size_t)f->d.res.dim * 2u : 0;
}

// Positions of ids[0..count) that p can resume: its prompt when ids start
// with it (and the snapshot exists), else 0. Raises *shared (when given) to
// the longest common prefix with all of p's IDs.
uint32_t nk_prefix_match(const nk_prefix *p, const uint32_t *ids, uint32_t count,
                         uint32_t *shared);
// Puts the device's GDP state, conv windows, logits and greedy ID back to
// the end of the prompt from the snapshot and sets length to prompt.
void nk_prefix_rewind(nk_prefix *p, const nk_forward *f, nk_data_fn data);
// Called only after validating input IDs and capacity. Sets r->reused to the
// positions actually kept (the prompt, or 0) and rewinds p. The caller zeros
// GDP when r->reused is zero, then processes the remaining input.
void nk_prefix_resume(nk_prefix *p, const nk_forward *f, nk_data_fn data, const uint32_t *ids,
                      uint32_t count, qd_engine_result *r);
void nk_prefix_save(nk_prefix *p, const nk_forward *f, nk_data_fn data,
                    const uint32_t *ids, uint32_t count, uint32_t reused);
// Record decoded inputs only after the forward step consumed them.
void nk_prefix_push(nk_prefix *p, uint32_t id);

#endif
