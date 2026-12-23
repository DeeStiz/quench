// Copied drafts for adapters that verify a block of rows in one forward
// (Gemma 4, Nemotron-H, Qwen3.5, NemoChonk): O(1)-amortized 4-way exact-gram
// suffix hash index (with collision-overflow fallback scan so proposals match
// an exact newest-occurrence linear scan bit-for-bit), plus miss backoff. Pure
// C23; the caller owns the ID history and calls qd_copy_free on close.
#ifndef QUENCH_COPY_DRAFT_H
#define QUENCH_COPY_DRAFT_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
  QD_COPY_MISSES = 2,      // consecutive blocks with no accepted copy before a pause
  QD_COPY_PAUSE = 8,       // steps without proposals after those misses
  QD_COPY_BUCKETS = 1 << 15, // 32,768 hash buckets
  QD_COPY_WAYS = 4,        // 4 most recent positions per bucket (512 KiB total)
};

typedef struct {
  uint32_t gram, limit, misses, pause;
  int32_t *buckets; // QD_COPY_BUCKETS * QD_COPY_WAYS continuation starts, -1 empty
  uint32_t indexed; // history length already indexed into buckets
  uint32_t key_len; // indexed n-gram length == gram
  uint32_t head_tok, mid_tok, tail_tok; // fast fingerprint to detect history reset
} qd_copier;

static inline void qd_copy_free(qd_copier *c) {
  if (!c)
    return;
  free(c->buckets);
  c->buckets = NULL;
  c->indexed = 0;
  c->key_len = 0;
}

static inline uint32_t qd_copy_hash(const uint32_t *p, uint32_t len) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < len; ++i)
    h = (h ^ (uint64_t)p[i]) * 1099511628211ull;
  return (uint32_t)(h ^ (h >> 32)) & (QD_COPY_BUCKETS - 1u);
}

static inline void qd_copy_index_advance(qd_copier *c, const uint32_t *h,
                                         uint32_t n) {
  uint32_t klen = c->gram;
  if (!klen || n <= klen)
    return;
  uint32_t target = n - 1u; // index all endpoints <= n - 2 (continuations <= n - 1)
  int reset = !c->buckets || c->key_len != klen || n < c->indexed;
  if (!reset && c->indexed > 1u) {
    if (h[0] != c->head_tok || h[(c->indexed - 1u) >> 1] != c->mid_tok ||
        h[c->indexed - 2u] != c->tail_tok)
      reset = 1;
  }
  if (!c->buckets) {
    c->buckets = malloc((size_t)QD_COPY_BUCKETS * QD_COPY_WAYS * sizeof *c->buckets);
    if (!c->buckets)
      return;
    reset = 1;
  }
  if (reset) {
    memset(c->buckets, 0xff,
           (size_t)QD_COPY_BUCKETS * QD_COPY_WAYS * sizeof *c->buckets);
    c->indexed = 0;
    c->key_len = klen;
  }
  uint32_t start = c->indexed > klen ? c->indexed : klen;
  for (uint32_t pos = start; pos <= target; ++pos) {
    // pos is the continuation index; the n-gram ends at pos - 1.
    uint32_t b = qd_copy_hash(h + pos - klen, klen);
    int32_t *slot = c->buckets + (size_t)b * QD_COPY_WAYS;
    slot[3] = slot[2];
    slot[2] = slot[1];
    slot[1] = slot[0];
    slot[0] = (int32_t)pos;
  }
  c->indexed = n;
  c->head_tok = h[0];
  c->mid_tok = h[(n - 1u) >> 1];
  c->tail_tok = h[n - 2u];
}

// Up to min(limit, room - 1) IDs into out: the IDs that followed the latest
// earlier exact match of h[n - gram, n) whose continuation starts before
// src_limit (and does not cross src_limit). Passing src_limit == n searches
// the full history; passing src_limit == prompt_count matches only prompt text.
static inline uint32_t qd_copy_propose_prefix(qd_copier *c, const uint32_t *h,
                                              uint32_t n, uint32_t src_limit,
                                              uint32_t room, uint32_t *out) {
  uint32_t gram = c->gram;
  if (src_limit > n)
    src_limit = n;
  if (!gram || n <= gram || src_limit <= gram || room < 2u)
    return 0;
  if (c->pause) {
    --c->pause;
    return 0;
  }
  uint32_t limit = c->limit < room - 1u ? c->limit : room - 1u;
  if (!limit)
    return 0;
  qd_copy_index_advance(c, h, src_limit);
  uint32_t fallback_from = src_limit - 1u;
  if (c->buckets) {
    uint32_t b = qd_copy_hash(h + n - gram, gram);
    const int32_t *slot = c->buckets + (size_t)b * QD_COPY_WAYS;
    for (uint32_t w = 0; w < QD_COPY_WAYS; ++w) {
      int32_t cand = slot[w];
      if (cand < (int32_t)gram || (uint32_t)cand >= src_limit)
        return 0; // empty way: no older entry could have been evicted
      uint32_t pos = (uint32_t)cand;
      if (h[pos - 1u] == h[n - 1u] &&
          !memcmp(h + pos - gram, h + n - gram, gram * sizeof *h)) {
        if (limit > src_limit - pos)
          limit = src_limit - pos;
        memcpy(out, h + pos, limit * sizeof *h);
        return limit;
      }
    }
    // All 4 ways were occupied by distinct colliding n-grams: scan older hits.
    int32_t oldest = slot[QD_COPY_WAYS - 1u];
    if (oldest <= (int32_t)gram)
      return 0;
    fallback_from = (uint32_t)oldest - 1u;
  }
  for (uint32_t j = fallback_from; j >= gram; --j) {
    if (h[j - 1u] != h[n - 1u] ||
        memcmp(h + j - gram, h + n - gram, gram * sizeof *h))
      continue;
    if (limit > src_limit - j)
      limit = src_limit - j;
    memcpy(out, h + j, limit * sizeof *h);
    return limit;
  }
  return 0;
}

static inline uint32_t qd_copy_propose(qd_copier *c, const uint32_t *h, uint32_t n,
                                       uint32_t room, uint32_t *out) {
  return qd_copy_propose_prefix(c, h, n, n, room, out);
}

// After a block of proposed copies, accepted of them matched.
static inline void qd_copy_observe_cost(qd_copier *c, uint32_t proposed, uint32_t accepted,
                                        int two_hits) {
  if (!proposed)
    return;
  // A full verify can cost more than two single steps. Back off after
  // two consecutive unprofitable blocks, then sample again after the pause.
  uint32_t floor = proposed == 7 && two_hits ? 2u : 1u;
  c->misses = accepted >= floor ? 0 : c->misses + 1u;
  if (c->misses >= QD_COPY_MISSES) {
    c->misses = 0;
    c->pause = QD_COPY_PAUSE;
  }
}

static inline void qd_copy_observe(qd_copier *c, uint32_t proposed, uint32_t accepted) {
  const char *mode = getenv("QUENCH_COPY_COST");
  qd_copy_observe_cost(c, proposed, accepted, mode && !strcmp(mode, "2"));
}

#endif
