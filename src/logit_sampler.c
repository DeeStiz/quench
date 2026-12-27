// CPU logit sampler. See logit_sampler.h.
#include "sampler_internal.h"
#include "token_mask.h"

#include <math.h>
#include <stdlib.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

qs_sampler *qs_open(uint32_t vocab) {
  qs_sampler *s = calloc(1, sizeof *s);
  if (!s)
    return NULL;
  s->vocab = vocab;
  s->c = malloc((size_t)vocab * sizeof *s->c);
  s->classes = calloc(vocab, sizeof *s->classes);
  if (!s->c || !s->classes) {
    qs_close(s);
    return NULL;
  }
  return s;
}

void qs_close(qs_sampler *s) {
  if (!s)
    return;
  free(s->c);
  free(s->bins);
  free(s->classes);
  free(s->count);
  free(s->memo);
  free(s->stamp);
  free(s->merge);
  free(s);
}

double qs_uniform(uint64_t *rng) {
  uint64_t z = (*rng += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return (double)(z >> 11) * 0x1.0p-53;
}

// Min-heap on "before" (the worst candidate at the root).
static void sift(cand *h, size_t n, size_t i) {
  cand value = h[i];
  while (i < n / 2) {
    size_t child = 2 * i + 1;
    if (child + 1 < n && before(&h[child], &h[child + 1]))
      ++child;
    if (!before(&value, &h[child]))
      break;
    h[i] = h[child];
    i = child;
  }
  h[i] = value;
}

// Largest signed 16-bit code among 32 BF16 logits. Positive BF16 bit
// patterns order like their values; every negative encoding is below them.
#if defined(__ARM_NEON)
static inline int16x8_t block_max(const uint16_t *p) {
  const int16_t *q = (const int16_t *)p;
  int16x8_t a = vmaxq_s16(vld1q_s16(q), vld1q_s16(q + 8));
  int16x8_t b = vmaxq_s16(vld1q_s16(q + 16), vld1q_s16(q + 24));
  return vmaxq_s16(a, b);
}
#endif

static inline int16_t max_code32(const uint16_t *p) {
#if defined(__ARM_NEON)
  return vmaxvq_s16(block_max(p));
#else
  int16_t high = INT16_MIN;
  for (unsigned i = 0; i < 32; ++i) {
    int16_t code = (int16_t)p[i];
    high = high > code ? high : code;
  }
  return high;
#endif
}

// The stream score of one finite logit, exactly as the reference loop in
// sample() computes it (no windowed penalty).
// Without a penalty l is unchanged, so skip the class lookup.
static inline float stream_score(const qs_sampler *s, float l, uint32_t id) {
  if (penalized(&s->options) && s->classes[id])
    l = penalize(&s->options, l, s->classes[id]);
  float t = s->options.temperature;
  return t == 1 ? l : l / t; // l / 1 == l exactly
}

// Repetition never raises a score. Negative presence can raise it by at
// most bonus. Find the last positive BF16 code whose upper bound cannot
// beat the heap root. Even zero must be tested before skipping negatives.
static int32_t search_limit(double root, float t, uint16_t hint, float bonus) {
  if (!(root >= (bonus > 0 ? bonus / t : 0)))
    return INT32_MIN;
  enum { TOP = 0x7f7f };
  int32_t c = hint & 0x8000 ? 0 : hint > TOP ? TOP : hint, lo, hi, step = 1;
#define OK(code) ((bf16((uint16_t)(code)) + bonus) / t <= root)
  if (OK(c)) { // OK(lo) holds; OK(hi) fails or hi is past TOP
    lo = c;
    hi = TOP + 1;
    while (lo + step <= TOP) {
      if (!OK(lo + step)) {
        hi = lo + step;
        break;
      }
      lo += step;
      step *= 2;
    }
  } else { // OK(0) holds by the initial check
    hi = c;
    lo = 0;
    while (hi - step > 0) {
      if (OK(hi - step)) {
        lo = hi - step;
        break;
      }
      hi -= step;
      step *= 2;
    }
  }
  while (hi - lo > 1) {
    int32_t mid = lo + (hi - lo) / 2;
    if (OK(mid))
      lo = mid;
    else
      hi = mid;
  }
#undef OK
  return lo;
}

static inline int32_t skip_limit(double root, float t, uint16_t hint, float bonus) {
  if (bonus == 0 && t == 1 && hint <= 0x7f7f && bf16(hint) == root)
    return hint;
  return search_limit(root, t, hint, bonus);
}

// Keep the same top-k heap as the reference path without writing a candidate
// for each token. IDs arrive in ascending order, so ties cannot beat the
// current minimum.
static size_t stream_topk(qs_sampler *s, const uint16_t *logits, size_t k,
                          const uint32_t *allowed, float *best) {
  size_t n = 0;
  qs_ids ids = {.mask = allowed, .vocab = s->vocab};
  uint32_t id = qs_next(&ids);
  for (; id < s->vocab; id = qs_next(&ids)) {
    float l = bf16(logits[id]);
    if (!isfinite(l))
      continue;
    if (n == k)
      break;
    l = stream_score(s, l, id);
    s->c[n++] = (cand){l, id};
    if (l > *best)
      *best = l;
  }
  // Do not reorder a row with <= k valid entries, including when top_p=1.
  if (id >= s->vocab)
    return n;
  for (size_t i = k / 2; i-- > 0;)
    sift(s->c, k, i);
  const float t = s->options.temperature;
  const float bonus = s->options.presence < 0 ? -s->options.presence : 0;
  int32_t limit = skip_limit(s->c[0].p, t, logits[s->c[0].id], bonus);
  while (id < s->vocab) {
    // The upper bound (max + bonus) / t is monotone in max. Positive
    // NaN and infinity codes fall through to the exact loop.
#if defined(__ARM_NEON)
    while (s->vocab - id >= 128) {
      int16x8_t hi = vmaxq_s16(block_max(logits + id), block_max(logits + id + 32));
      int16x8_t next = vmaxq_s16(block_max(logits + id + 64), block_max(logits + id + 96));
      if (vmaxvq_s16(vmaxq_s16(hi, next)) > limit)
        break;
      id += 128;
    }
#endif
    while (s->vocab - id >= 32 && max_code32(logits + id) <= limit)
      id += 32;
    if (allowed && id < s->vocab && !allowed[id >> 5]) {
      uint32_t word = (id >> 5) + 1;
      while (word <= (s->vocab - 1) / 32 && !allowed[word])
        ++word;
      if (word > (s->vocab - 1) / 32)
        break;
      id = word * 32;
    }
    uint32_t width = s->vocab - id < 32 ? s->vocab - id : 32;
    int moved = 0;
    for (uint32_t end = id + width; id < end; ++id) {
      // The same bound per ID (a stale limit is only more conservative).
      if ((int16_t)logits[id] <= limit || (allowed && !(allowed[id >> 5] >> (id & 31) & 1u)))
        continue;
      float l = bf16(logits[id]);
      if (!isfinite(l))
        continue;
      l = stream_score(s, l, id);
      if (l > s->c[0].p) {
        s->c[0] = (cand){l, id};
        if (l > *best)
          *best = l;
        sift(s->c, k, 0);
        moved = 1;
      }
    }
    if (moved)
      limit = skip_limit(s->c[0].p, t, logits[s->c[0].id], bonus);
  }
  return n;
}

// Cache exp(score - best) by BF16 bits and penalty class without
// changing the order in which the probabilities are added.
static int memo_begin(qs_sampler *s) {
  if (!s->memo) {
    s->memo = malloc(SCORE_KEYS * sizeof *s->memo);
    s->stamp = calloc(SCORE_KEYS, sizeof *s->stamp);
    if (!s->memo || !s->stamp) {
      free(s->memo);
      free(s->stamp);
      s->memo = NULL;
      s->stamp = NULL;
      return 0;
    }
  }
  if (!++s->epoch) {
    memset(s->stamp, 0, SCORE_KEYS * sizeof *s->stamp);
    s->epoch = 1;
  }
  return 1;
}

// First prefix strictly above the draw, or n when none is.
static size_t first_above(const cand *c, size_t n, double u) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (u < c[mid].p)
      hi = mid;
    else
      lo = mid + 1;
  }
  return lo;
}

static inline double ordered_mass(qs_sampler *s, uint16_t bits, uint32_t bank, float best) {
  uint32_t key = bits | (bank << 16);
  if (s->stamp[key] != s->epoch) {
    s->stamp[key] = s->epoch;
    const qd_engine_sampling *o = &s->options;
    double p = isfinite(bf16(bits)) ? exp((double)scaled(o, key) - best) : 0;
    s->memo[key] = p >= o->min_p ? p : 0;
  }
  return s->memo[key];
}

// With no top-k or top-p truncation, the reference CDF is in ID order.
// Save only the end of each block. Replay the selected block from that
// exact prefix, with the same rounding at every addition.
static int64_t draw_in_order(qs_sampler *s, const uint16_t *logits, uint64_t *rng) {
  float best = -INFINITY;
  if (!stream_topk(s, logits, 1, NULL, &best) || !isfinite(best) || !memo_begin(s))
    return -1;
  const qd_engine_sampling *o = &s->options;
  const uint8_t *classes = penalized(o) ? s->classes : NULL;
  const uint32_t block = 512;
  uint32_t n = 0;
  double total = 0;
  for (uint32_t base = 0; base < s->vocab;) {
    uint32_t len = s->vocab - base < block ? s->vocab - base : block;
    if (classes) {
      for (uint32_t i = base; i < base + len; ++i)
        total += ordered_mass(s, logits[i], classes[i], best);
    } else {
      for (uint32_t i = base; i < base + len; ++i)
        total += ordered_mass(s, logits[i], UNSEEN, best);
    }
    s->c[n++].p = total;
    base += len;
  }
  double u = qs_uniform(rng) * total;
  uint32_t b = (uint32_t)first_above(s->c, n, u);
  if (b == n)
    return -1;
  double partial = b ? s->c[b - 1].p : 0;
  for (uint32_t id = b * block; id < s->vocab; ++id) {
    partial += s->memo[score_key(s, logits, id)];
    if (u < partial)
      return id;
  }
  return -1;
}

// Both the bounded heap and the full scan feed the same filters and RNG.
static int64_t draw_candidates(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed,
                               const qs_params *p, uint64_t *rng, int stream, size_t n,
                               float best) {
  if (!n)
    return -1;
  // The stream path can prune on logits before exponentiating the shortlist.
  // Keep the original exp-before-ranking order for ACE reproducibility.
  if (!stream)
    for (size_t i = 0; i < n; ++i)
      s->c[i].p = exp(s->c[i].p - (double)best);
  // Top-k: keep the k best (heap), then order them.
  size_t keep = n;
  if (p->top_k && p->top_k < n) {
    size_t k = p->top_k;
    for (size_t i = k / 2; i-- > 0;)
      sift(s->c, k, i);
    for (size_t i = k; i < n; ++i)
      if (before(&s->c[i], &s->c[0])) {
        s->c[0] = s->c[i];
        sift(s->c, k, 0);
      }
    keep = k;
  }
  if (stream) {
    size_t n_valid = 0;
    if (!allowed && keep >= 4096 && memo_begin(s)) {
      const uint32_t epoch = s->epoch;
      for (size_t i = 0; i < keep; ++i) {
        cand c = s->c[i];
        uint32_t key = score_key(s, logits, c.id);
        if (s->stamp[key] != epoch) {
          s->stamp[key] = epoch;
          s->memo[key] = exp(c.p - best);
        }
        c.p = s->memo[key];
        if (c.p >= s->options.min_p)
          s->c[n_valid++] = c;
      }
    } else {
      for (size_t i = 0; i < keep; ++i) {
        cand c = s->c[i];
        c.p = exp(c.p - best);
        if (c.p >= s->options.min_p)
          s->c[n_valid++] = c;
      }
    }
    keep = n_valid;
    if (!keep)
      return -1;
  }
  if (!stream || p->top_p < 1.0f)
    qsort(s->c, keep, sizeof *s->c, compare);
  // Replace each mass by the running sum. Every later loop recomputed the
  // same sequential sums from the first candidate, so read them instead.
  // Without NaNs they are nondecreasing and can be bisected.
  double total = 0;
  for (size_t i = 0; i < keep; ++i)
    s->c[i].p = total += s->c[i].p;
  const int sorted = !isnan(total);
  if (p->top_p < 1.0f) {
    // Take the shortest prefix whose sum reaches the limit (at least one).
    double limit = (double)p->top_p * total;
    size_t taken = 0;
    if (0 < limit) {
      if (sorted) {
        size_t lo = 0, hi = keep; // first i with prefix >= limit, or keep
        while (lo < hi) {
          size_t mid = lo + (hi - lo) / 2;
          if (s->c[mid].p < limit)
            lo = mid + 1;
          else
            hi = mid;
        }
        taken = lo < keep ? lo + 1 : keep;
      } else {
        taken = 1;
        while (taken < keep && s->c[taken - 1].p < limit)
          ++taken;
      }
    }
    keep = taken ? taken : 1;
    total = s->c[keep - 1].p;
  }
  double u = qs_uniform(rng) * total;
  size_t lo = 0;
  if (sorted) {
    lo = first_above(s->c, keep, u);
  } else {
    while (lo < keep && !(u < s->c[lo].p))
      ++lo;
  }
  return s->c[lo < keep ? lo : keep - 1].id;
}

static int64_t sample(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed,
                      const qs_params *p, const uint32_t *history, size_t history_count,
                      uint64_t *rng, int stream) {
  if (!s || !logits || !p || !rng || !(p->temperature > 0) || !(p->top_p > 0) ||
      p->top_p > 1 || !(p->penalty >= 1))
    return -1;
  // Penalty: counts over the last `window` history IDs.
  size_t first = p->window && history_count > p->window ? history_count - p->window : 0;
  const int windowed = p->penalty != 1.0f && p->window && history_count;
  if (windowed && !s->count) {
    s->count = calloc(s->vocab, sizeof *s->count);
    if (!s->count)
      return -1;
  }
  if (windowed)
    for (size_t i = first; i < history_count; ++i)
      if (history[i] < s->vocab)
        ++s->count[history[i]];
  size_t n = 0;
  float best = -INFINITY;
  qs_ids ids = {.mask = allowed, .vocab = s->vocab};
  for (uint32_t id = qs_next(&ids); id < s->vocab; id = qs_next(&ids)) {
    float l = bf16(logits[id]);
    if (!isfinite(l))
      continue;
    if (stream && s->classes[id])
      l = penalize(&s->options, l, s->classes[id]);
    if (windowed && s->count[id]) {
      float m = powf(p->penalty, (float)s->count[id]);
      l = l < 0 ? l * m : l / m;
    }
    l /= p->temperature;
    s->c[n].id = id;
    s->c[n].p = l;
    if (l > best)
      best = l;
    ++n;
  }
  if (windowed)
    for (size_t i = first; i < history_count; ++i)
      if (history[i] < s->vocab)
        s->count[history[i]] = 0;
  return draw_candidates(s, logits, allowed, p, rng, stream, n, best);
}

int64_t qs_sample(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed,
                  const qs_params *p, const uint32_t *history, size_t history_count,
                  uint64_t *rng) {
  return sample(s, logits, allowed, p, history, history_count, rng, 0);
}

int qs_begin(qs_sampler **slot, uint32_t vocab, const qd_engine_sampling *p,
             const uint32_t *prompt, uint32_t prompt_count) {
  if (!slot || !vocab || !p || !isfinite(p->temperature) || p->temperature <= 0 ||
      !(p->top_p >= 0 && p->top_p <= 1) || !(p->min_p >= 0 && p->min_p <= 1) ||
      !isfinite(p->presence) || !isfinite(p->repetition) ||
      (p->repetition != 0 && p->repetition < 1) || (prompt_count && !prompt))
    return -1;
  if (!*slot)
    *slot = qs_open(vocab);
  qs_sampler *s = *slot;
  if (!s || s->vocab != vocab)
    return -1;
  memset(s->classes, UNSEEN, vocab);
  s->options = *p;
  if (p->repetition == 0)
    s->options.repetition = 1;
  if (s->options.repetition != 1) {
    uint8_t bank = p->presence != 0 ? PROMPT_ONLY : SEEN;
    for (uint32_t i = 0; i < prompt_count; ++i)
      if (prompt[i] < vocab)
        s->classes[prompt[i]] = bank;
  }
  s->rng = p->seed;
  return 0;
}

void qs_record(qs_sampler *s, uint32_t id) {
  if (s && id < s->vocab)
    s->classes[id] = SEEN;
}

uint32_t qs_best(const uint16_t *logits, uint32_t vocab, const uint32_t *allowed) {
  uint32_t best = vocab;
  float peak = -INFINITY;
  int32_t limit = INT32_MIN;
  for (uint32_t word = 0; word < vocab / 32 + (vocab % 32 != 0); ++word) {
    uint32_t base = word * 32, bits = allowed[word];
    // The block maximum bounds every allowed logit in it. Later ties lose.
    if (!bits || (vocab - base >= 32 && max_code32(logits + base) <= limit))
      continue;
    while (bits) {
      uint32_t id = base + qs_take(&bits);
      if (id >= vocab)
        break;
      float value = bf16(logits[id]);
      if (value > peak && value < INFINITY) {
        peak = value;
        best = id;
        if (value >= 0)
          limit = logits[id] & 0x7fff;
      }
    }
  }
  return best;
}

uint32_t qs_hold(const qd_constraint *c, uint32_t id, const uint16_t *logits,
                 uint32_t vocab, qs_sampler *s) {
  if (!c || id >= vocab || c->accept(c->context, id))
    return id;
  const uint32_t *allowed = logits ? c->mask(c->context, vocab) : NULL;
  if (!allowed)
    return vocab;
  int64_t drawn = s ? qs_draw(s, logits, allowed) : (int64_t)qs_best(logits, vocab, allowed);
  if (drawn < 0 || drawn >= (int64_t)vocab)
    return vocab;
  c->accept(c->context, (uint32_t)drawn);
  return (uint32_t)drawn;
}

uint64_t qs_rng(const qs_sampler *s) { return s ? s->rng : 0; }

int qs_restore(qs_sampler **slot, uint32_t vocab, const qd_engine_sampling *p,
               uint64_t rng, const uint32_t *ids, uint32_t prompt_count,
               uint32_t generated) {
  if (qs_begin(slot, vocab, p, ids, prompt_count))
    return -1;
  qs_sampler *s = *slot;
  for (uint32_t i = 0; i < generated; ++i)
    qs_record(s, ids[prompt_count + i]);
  s->rng = rng;
  return 0;
}

int64_t qs_draw(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed) {
  const qd_engine_sampling *o = &s->options;
  qs_params p = {o->temperature, o->top_k, o->top_p != 0 ? o->top_p : 1, 1, 0};
  if (logits && !allowed && !p.top_k && s->vocab >= 4096 && s->vocab < UINT32_MAX) {
    uint64_t rng = s->rng;
    int64_t result = p.top_p < 1 ? qs_draw_by_score(s, logits, &rng)
                                 : draw_in_order(s, logits, &rng);
    if (result >= 0) {
      s->rng = rng;
      return result;
    }
  }
  if (logits && p.top_k && p.top_k <= 256 && s->vocab >= 4096) {
    float best = -INFINITY;
    size_t n = stream_topk(s, logits, p.top_k, allowed, &best);
    return draw_candidates(s, logits, allowed, &p, &s->rng, 1, n, best);
  }
  return sample(s, logits, allowed, &p, NULL, 0, &s->rng, 1);
}
