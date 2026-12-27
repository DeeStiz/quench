// CPU logit sampler. See logit_sampler.h.
#include "logit_sampler.h"
#include "token_mask.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

typedef struct {
  double p;
  uint32_t id;
} cand;

// Where a stream ID has occurred (qs_sampler.count).
enum { SEEN_REPLY = 1u, SEEN_PROMPT = 2u };

struct qs_sampler {
  uint32_t vocab;
  qd_engine_sampling options;
  uint64_t rng;
  cand *c;
  uint32_t *bins; // lazy histogram for unrestricted streaming top-p
  uint32_t *count; // penalty occurrences per ID (sparse reset)
  double *memo;    // lazy exp(score - best) per score key, valid where
  uint32_t *stamp; // stamp[key] == epoch
  uint32_t epoch;
  cand *merge;     // per-bank group lists when a penalty splits keys
};

// Whether seen IDs score differently from the rest.
static inline int penalized(const qd_engine_sampling *o) {
  return o->presence != 0 || o->repetition != 1;
}

// With both penalties, prompt-only IDs form a third group of scores, so the
// paths that keep one extra group per logit value do not apply.
static inline int two_groups(const qd_engine_sampling *o) {
  return o->presence == 0 || o->repetition == 1;
}

// The logit of an ID that has occurred. It never rises when presence >= 0.
static inline float penalize(const qd_engine_sampling *o, float l, uint32_t seen) {
  if (o->repetition != 1)
    l = l < 0 ? l * o->repetition : l / o->repetition;
  return seen & SEEN_REPLY ? l - o->presence : l;
}

qs_sampler *qs_open(uint32_t vocab) {
  qs_sampler *s = calloc(1, sizeof *s);
  if (!s)
    return NULL;
  s->vocab = vocab;
  s->c = malloc((size_t)vocab * sizeof *s->c);
  s->count = calloc(vocab, sizeof *s->count);
  if (!s->c || !s->count) {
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

static float bf16(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// Descending probability, then ascending ID.
static int before(const cand *a, const cand *b) {
  return a->p > b->p || (a->p == b->p && a->id < b->id);
}

static int compare(const void *x, const void *y) {
  const cand *a = x, *b = y;
  return before(a, b) ? -1 : before(b, a) ? 1 : 0;
}

// Min-heap on "before" (the worst candidate at the root).
static void sift(cand *h, size_t n, size_t i) {
  for (;;) {
    size_t l = 2 * i + 1, r = l + 1, w = i;
    if (l < n && before(&h[w], &h[l]))
      w = l;
    if (r < n && before(&h[w], &h[r]))
      w = r;
    if (w == i)
      return;
    cand t = h[i];
    h[i] = h[w];
    h[w] = t;
    i = w;
  }
}

// Largest signed 16-bit code among 32 BF16 logits. Positive BF16 bit
// patterns order like their values; every negative encoding is below them.
static inline int16_t max_code32(const uint16_t *p) {
#if defined(__ARM_NEON)
  const int16_t *q = (const int16_t *)p;
  int16x8_t a = vmaxq_s16(vld1q_s16(q), vld1q_s16(q + 8));
  int16x8_t b = vmaxq_s16(vld1q_s16(q + 16), vld1q_s16(q + 24));
  return vmaxvq_s16(vmaxq_s16(a, b));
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
// Without a penalty l is unchanged, so skip the count lookup.
static inline float stream_score(const qs_sampler *s, float l, uint32_t id) {
  if (penalized(&s->options) && s->count[id])
    l = penalize(&s->options, l, s->count[id]);
  float t = s->options.temperature;
  return t == 1 ? l : l / t; // l / 1 == l exactly
}

// Largest BF16 code c in [0, 0x7f7f] with c / t <= root, or INT32_MIN when
// root < 0 (then no block can be skipped). Division by t > 0 is monotonic,
// so gallop from the root's own logit code, then bisect. A block whose
// largest signed code is <= the limit scores <= root everywhere.
static int32_t skip_limit(double root, float t, uint16_t hint) {
  if (!(root >= 0))
    return INT32_MIN;
  enum { TOP = 0x7f7f };
  int32_t c = hint & 0x8000 ? 0 : hint > TOP ? TOP : hint, lo, hi, step = 1;
  if (t == 1 && bf16((uint16_t)c) == root)
    return c; // the next code is a larger finite value or past TOP
#define OK(code) (bf16((uint16_t)(code)) / t <= root)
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
  } else { // OK(0) always holds since root >= 0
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

// A top-k draw with a nonnegative presence penalty can keep the
// same heap as the reference path without materializing one candidate per
// vocabulary entry. IDs arrive in ascending order, so ties cannot beat the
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
  int32_t limit = skip_limit(s->c[0].p, t, logits[s->c[0].id]);
  while (id < s->vocab) {
    // Skip blocks whose largest logit cannot beat the root. With
    // presence >= 0, penalize(l) / t <= max / t for every l <= max
    // (IEEE arithmetic is monotonic and repetition >= 1). An all-negative block
    // scores <= -0. Positive NaN or infinity codes exceed the limit and
    // fall through to the exact loop.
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
      limit = skip_limit(s->c[0].p, t, logits[s->c[0].id]);
  }
  return n;
}

enum { BF16_VALUES = 1u << 16 };

// BF16 logits repeat heavily on large vocabularies. A penalty can
// split each BF16 value into two distinct scores. Visit each distinct key
// once for temperature, exp and sorting.
static uint32_t score_key(const qs_sampler *s, const uint16_t *logits, uint32_t id) {
  return logits[id] | (penalized(&s->options) && s->count[id] ? BF16_VALUES : 0u);
}

// exp(score - best) is a function of the score key alone (BF16 bits plus
// the seen flag), so an unfiltered row computes it once per distinct key.
// The values and the summation order are unchanged.
static int memo_begin(qs_sampler *s) {
  if (!s->memo) {
    s->memo = malloc(2u * BF16_VALUES * sizeof *s->memo);
    s->stamp = calloc(2u * BF16_VALUES, sizeof *s->stamp);
    if (!s->memo || !s->stamp) {
      free(s->memo);
      free(s->stamp);
      s->memo = NULL;
      s->stamp = NULL;
      return 0;
    }
  }
  if (!++s->epoch) {
    memset(s->stamp, 0, 2u * BF16_VALUES * sizeof *s->stamp);
    s->epoch = 1;
  }
  return 1;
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
    if (!allowed && keep >= 4096 && two_groups(&s->options) && memo_begin(s)) {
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
  size_t lo = 0, hi = keep; // first i with u < prefix, or keep
  if (sorted) {
    while (lo < hi) {
      size_t mid = lo + (hi - lo) / 2;
      if (u < s->c[mid].p)
        hi = mid;
      else
        lo = mid + 1;
    }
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
    if (stream && s->count[id])
      l = penalize(&s->options, l, s->count[id]);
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
  memset(s->count, 0, (size_t)vocab * sizeof *s->count);
  s->options = *p;
  if (p->repetition == 0)
    s->options.repetition = 1;
  if (s->options.repetition != 1)
    for (uint32_t i = 0; i < prompt_count; ++i)
      if (prompt[i] < vocab)
        s->count[prompt[i]] = SEEN_PROMPT;
  s->rng = p->seed;
  return 0;
}

void qs_record(qs_sampler *s, uint32_t id) {
  if (s && id < s->vocab)
    s->count[id] |= SEEN_REPLY;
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

// Only the drawn mass needs an ID tie-break. Tag *all* keys with that
// mass (signed zero, rounded logits, penalties), then find the chosen rank
// in ascending token order, even when top-p cut the tie in the middle.
static int64_t tied_token(qs_sampler *s, const uint16_t *logits, size_t first,
                          size_t groups, uint32_t rank) {
  size_t last = first;
  while (last + 1 < groups && s->c[last + 1].p == s->c[first].p)
    ++last;
  if (last == first && s->c[first].id < BF16_VALUES && !penalized(&s->options)) {
    // One plain BF16 code: count matches 32 IDs at a time.
    const uint16_t code = (uint16_t)s->c[first].id;
    uint32_t id = 0;
    for (; s->vocab - id >= 32; id += 32) {
      uint32_t hits = 0;
      for (unsigned i = 0; i < 32; ++i)
        hits += logits[id + i] == code;
      if (rank >= hits) {
        rank -= hits;
        continue;
      }
      break;
    }
    for (; id < s->vocab; ++id)
      if (logits[id] == code && !rank--)
        return id;
    return -1;
  }
  for (size_t i = first; i <= last; ++i)
    s->bins[s->c[i].id] = UINT32_MAX; // larger than any count
  for (uint32_t id = 0; id < s->vocab; ++id) {
    if (s->bins[score_key(s, logits, id)] != UINT32_MAX)
      continue;
    if (!rank)
      return id;
    --rank;
  }
  return -1;
}

// Exactly n sequential `*acc += p` (0 <= p <= 1, *acc >= 0, both finite),
// stopping right after the first add that makes *acc > stop (strict) or
// *acc >= stop. The caller guarantees the condition is false on entry.
// Returns the number of adds done.
//
// While acc = k * u stays in one binade [2^(E-1), 2^E) with ulp u, each add
// rounds to acc + r * u with r = p / u rounded to nearest, unless p / u is
// exactly halfway (round-half-even then depends on k). Such runs advance in
// closed form; every other add is done one at a time.
static uint32_t add_repeat(double *acc, double p, uint32_t n, double stop,
                           int strict) {
  double a = *acc;
  uint32_t done = 0;
  if (p == 0) { // a + 0 == a for a >= 0
    *acc = a;
    return n;
  }
  while (done < n) {
    if (a >= 0x1p-900 && p < a && n - done >= 2) {
      int e;
      (void)frexp(a, &e); // a in [2^(e-1), 2^e)
      // p < a < 2^e, so q < 2^53; scaling by a power of two is exact.
      double u = ldexp(1, e - 53), q = p / u, whole = floor(q), frac = q - whole;
      if (frac != 0.5) {
        uint64_t r = (uint64_t)whole + (frac > 0.5);
        if (!r) { // no add changes a
          done = n;
          break;
        }
        uint64_t k = (uint64_t)(a / u); // in [2^52, 2^53)
        // Keep k + t * r + 1 <= 2^53 so every partial sum stays in the binade.
        uint64_t room = ((1ull << 53) - 1 - k) / r;
        if (room >= 2) {
          uint64_t t = n - done < room ? n - done : room;
#define AT(steps) ((double)(k + (steps) * r) * u)
#define REACHED(steps) (strict ? AT(steps) > stop : AT(steps) >= stop)
          if (!REACHED(t)) {
            a = AT(t);
            done += (uint32_t)t;
            continue;
          }
          uint64_t lo = 0, hi = t; // !REACHED(lo), REACHED(hi)
          while (hi - lo > 1) {
            uint64_t mid = lo + (hi - lo) / 2;
            if (REACHED(mid))
              hi = mid;
            else
              lo = mid;
          }
          a = AT(hi);
          done += (uint32_t)hi;
#undef REACHED
#undef AT
          break;
        }
      }
    }
    a += p;
    ++done;
    if (strict ? a > stop : a >= stop)
      break;
  }
  *acc = a;
  return done;
}

// Order keys by descending mass, then ascending key, exactly as qsort with
// compare() would. Mass is a monotonic function of each bank's BF16 value,
// so visit codes from the largest value down: positive codes descending,
// then negative codes ascending. Within a run of equal mass that leaves the
// positive codes in descending key order, so reverse them. Returns the
// number of groups, or SIZE_MAX if the masses were not monotonic.
typedef struct {
  uint32_t pos_lo, pos_hi, neg_lo, neg_hi; // empty: lo > hi
} code_range;

static void reverse(cand *c, size_t n) {
  for (size_t i = 0; i < n / 2; ++i) {
    cand t = c[i];
    c[i] = c[n - 1 - i];
    c[n - 1 - i] = t;
  }
}

static size_t enumerate_bank(const qs_sampler *s, uint32_t bank, code_range r,
                             float best, cand *out) {
  const qd_engine_sampling *o = &s->options;
  size_t n = 0, run = 0;
  for (int side = 0; side < 2; ++side) {
    uint32_t lo = side ? r.neg_lo : r.pos_lo, hi = side ? r.neg_hi : r.pos_hi;
    for (uint32_t i = 0; lo <= hi && i <= hi - lo; ++i) {
      uint32_t code = side ? lo + i : hi - i, key = code | bank;
      if (!s->bins[key])
        continue;
      float l = bf16((uint16_t)code);
      if (bank)
        l = penalize(o, l, SEEN_REPLY);
      l /= o->temperature;
      double p = exp((double)l - best); // in double, as sample() does
      if (!(p >= o->min_p))
        continue;
      if (n && p != out[n - 1].p) {
        if (p > out[n - 1].p)
          return SIZE_MAX;
        if (!side)
          reverse(out + run, n - run);
        run = n;
      }
      out[n++] = (cand){p, key};
    }
    // The current run's positive codes are complete; its negative codes
    // (larger keys, ascending) may follow.
    if (!side)
      reverse(out + run, n - run);
  }
  return n;
}

static size_t order_groups(qs_sampler *s, const code_range *range, float best) {
  if (!penalized(&s->options))
    return enumerate_bank(s, 0, range[0], best, s->c);
  if (!s->merge) {
    s->merge = malloc((size_t)s->vocab * sizeof *s->merge);
    if (!s->merge)
      return SIZE_MAX;
  }
  size_t a = enumerate_bank(s, 0, range[0], best, s->merge);
  if (a == SIZE_MAX)
    return SIZE_MAX;
  size_t b = enumerate_bank(s, BF16_VALUES, range[1], best, s->merge + a);
  if (b == SIZE_MAX)
    return SIZE_MAX;
  const cand *x = s->merge, *y = s->merge + a;
  size_t i = 0, j = 0, n = 0;
  while (i < a && j < b)
    s->c[n++] = before(&y[j], &x[i]) ? y[j++] : x[i++];
  while (i < a)
    s->c[n++] = x[i++];
  while (j < b)
    s->c[n++] = y[j++];
  return n;
}

static int64_t draw_by_score(qs_sampler *s, const uint16_t *logits, uint64_t *rng) {
  const qd_engine_sampling *o = &s->options;
  if (!s->bins)
    s->bins = malloc(2u * BF16_VALUES * sizeof *s->bins);
  if (!s->bins)
    return -1; // fall back to sorting tokens
  uint32_t *bins = s->bins;
  memset(bins, 0, (penalized(o) ? 2u : 1u) * BF16_VALUES * sizeof *bins);
  float best = -INFINITY;
  code_range range[2] = {{0x7fff, 0, 0xffff, 0x8000}, {0x7fff, 0, 0xffff, 0x8000}};
  for (uint32_t id = 0; id < s->vocab; ++id) {
    float l = bf16(logits[id]);
    if (!isfinite(l))
      continue;
    uint32_t key = score_key(s, logits, id);
    if (bins[key]++)
      continue;
    code_range *r = &range[key >> 16];
    uint32_t code = key & 0xffffu;
    if (code & 0x8000u) {
      r->neg_lo = code < r->neg_lo ? code : r->neg_lo;
      r->neg_hi = code > r->neg_hi ? code : r->neg_hi;
    } else {
      r->pos_lo = code < r->pos_lo ? code : r->pos_lo;
      r->pos_hi = code > r->pos_hi ? code : r->pos_hi;
    }
    if (key >= BF16_VALUES)
      l = penalize(o, l, SEEN_REPLY);
    l /= o->temperature;
    if (l > best)
      best = l;
  }
  if (!isfinite(best))
    return -1;
  size_t groups = order_groups(s, range, best);
  if (groups == SIZE_MAX) {
    // exp was not monotonic here: rank the distinct keys by sorting.
    groups = 0;
    for (uint32_t key = 0; key < 2u * BF16_VALUES; ++key) {
      if (!bins[key] || (key >= BF16_VALUES && !penalized(o)))
        continue;
      float l = bf16((uint16_t)key);
      if (key >= BF16_VALUES)
        l = penalize(o, l, SEEN_REPLY);
      l /= o->temperature;
      cand c = {exp((double)l - best), key};
      if (c.p >= o->min_p)
        s->c[groups++] = c;
    }
    qsort(s->c, groups, sizeof *s->c, compare);
  }
  if (!groups)
    return -1;
  // Add one mass at a time (add_repeat is exact). Multiplying by the number
  // of identical IDs would round differently near the top-p boundary and
  // the sampled ID.
  double total = 0;
  for (size_t i = 0; i < groups; ++i)
    add_repeat(&total, s->c[i].p, bins[s->c[i].id], INFINITY, 1);
  double limit = total * o->top_p;
  total = 0;
  uint32_t taken = 0;
  for (size_t i = 0; i < groups && total < limit; ++i)
    taken += add_repeat(&total, s->c[i].p, bins[s->c[i].id], limit, 0);
  uint32_t rank = 0;
  double target = qs_uniform(rng) * total, run = 0;
  size_t first = 0;
  for (size_t i = 0; i < groups; ++i) {
    if (s->c[i].p != s->c[first].p) {
      first = i;
      rank = 0;
    }
    uint32_t budget = bins[s->c[i].id] < taken ? bins[s->c[i].id] : taken;
    uint32_t done = add_repeat(&run, s->c[i].p, budget, target, 1);
    taken -= done;
    if (run > target || !taken)
      return tied_token(s, logits, first, groups, rank + done - 1);
    rank += done;
  }
  return -1;
}

int64_t qs_draw(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed) {
  const qd_engine_sampling *o = &s->options;
  qs_params p = {o->temperature, o->top_k, o->top_p != 0 ? o->top_p : 1, 1, 0};
  if (logits && !allowed && !p.top_k && p.top_p > 0 && p.top_p < 1 && two_groups(o) &&
      s->vocab >= 4096 && s->vocab < UINT32_MAX) {
    uint64_t rng = s->rng;
    int64_t result = draw_by_score(s, logits, &rng);
    if (result >= 0) {
      s->rng = rng;
      return result;
    }
  }
  if (logits && o->presence >= 0 && p.top_k && p.top_k <= 256 && s->vocab >= 4096) {
    float best = -INFINITY;
    size_t n = stream_topk(s, logits, p.top_k, allowed, &best);
    return draw_candidates(s, logits, allowed, &p, &s->rng, 1, n, best);
  }
  return sample(s, logits, allowed, &p, NULL, 0, &s->rng, 1);
}
