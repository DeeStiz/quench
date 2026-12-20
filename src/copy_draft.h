// Copied drafts for adapters that verify a block of rows in one forward
// (Nemotron-H, Qwen3.5, NemoChonk): propose the continuation of the latest
// earlier occurrence of the last gram IDs, as Gemma 4 does, and back off
// after blocks that copied nothing useful, as Inkling-2 does. Pure C, no
// state beyond the counters here; the caller owns the ID history.
#ifndef QUENCH_COPY_DRAFT_H
#define QUENCH_COPY_DRAFT_H

#include <stdint.h>
#include <string.h>

enum {
  QD_COPY_MISSES = 2, // consecutive blocks with no accepted copy before a pause
  QD_COPY_PAUSE = 8,  // steps without proposals after those misses
};

typedef struct {
  uint32_t gram, limit, misses, pause;
} qd_copier;

// Up to min(limit, room - 1) IDs into out: the IDs that followed the latest
// earlier match of h[n - gram, n). room counts the IDs still to be produced
// after h[n - 1]; a block of k drafts can yield k + 1 of them.
static inline uint32_t qd_copy_propose(qd_copier *c, const uint32_t *h, uint32_t n,
                                       uint32_t room, uint32_t *out) {
  uint32_t gram = c->gram;
  if (!gram || n <= gram || room < 2)
    return 0;
  if (c->pause) {
    --c->pause;
    return 0;
  }
  uint32_t limit = c->limit < room - 1 ? c->limit : room - 1;
  for (uint32_t j = n - 1; j >= gram; --j) {
    if (h[j - 1] != h[n - 1] || memcmp(h + j - gram, h + n - gram, gram * sizeof *h))
      continue;
    if (limit > n - j)
      limit = n - j;
    memcpy(out, h + j, limit * sizeof *h);
    return limit;
  }
  return 0;
}

// After a block of proposed copies, accepted of them matched.
static inline void qd_copy_observe(qd_copier *c, uint32_t proposed, uint32_t accepted) {
  if (!proposed)
    return;
  c->misses = accepted ? 0 : c->misses + 1;
  if (c->misses >= QD_COPY_MISSES) {
    c->misses = 0;
    c->pause = QD_COPY_PAUSE;
  }
}

#endif
