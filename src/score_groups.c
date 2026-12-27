// Exact top-p sampling for large BF16 rows with no top-k limit.
#include "sampler_internal.h"

#include <math.h>
#include <stdlib.h>

static inline float scaled(const qd_engine_sampling *o, uint32_t key) {
  float l = bf16((uint16_t)key);
  if (key >= BF16_VALUES)
    l = penalize(o, l, key >> 16);
  return l / o->temperature;
}

// Only the drawn mass needs an ID tie-break. Tag *all* keys with that
// mass (signed zero, rounded logits, penalties), then find the chosen rank
// in ascending token order, even when top-p cut the tie in the middle.
static int64_t tied_token(qs_sampler *s, const uint16_t *logits, size_t first,
                          size_t groups, uint32_t rank) {
  size_t last = first;
  while (last + 1 < groups && s->c[last + 1].p == s->c[first].p)
    ++last;
  if (last == first) {
    // One code and penalty class. Count matches 32 IDs at a time.
    uint32_t key = s->c[first].id;
    uint16_t code = (uint16_t)key;
    uint8_t bank = key >> 16;
    const uint8_t *classes = penalized(&s->options) ? s->classes : NULL;
    uint32_t id = 0;
    for (; s->vocab - id >= 32; id += 32) {
      uint32_t hits = 0;
      if (classes) {
        for (unsigned i = 0; i < 32; ++i)
          hits += (logits[id + i] == code) & (classes[id + i] == bank);
      } else {
        for (unsigned i = 0; i < 32; ++i)
          hits += logits[id + i] == code;
      }
      if (rank >= hits) {
        rank -= hits;
        continue;
      }
      break;
    }
    for (; id < s->vocab; ++id)
      if (score_key(s, logits, id) == key && !rank--)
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
uint32_t qs_add_repeat(double *acc, double p, uint32_t n, double stop, int strict) {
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
      float l = scaled(o, key);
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

// Each penalty class preserves score order. Merge at most three sorted
// lists by probability. Tied IDs are resolved only on the selected mass.
static size_t order_groups(qs_sampler *s, const code_range *range, unsigned banks,
                           float best) {
  if (banks == 1)
    return enumerate_bank(s, 0, range[0], best, s->c);
  if (!s->merge) {
    size_t capacity = s->vocab < SCORE_KEYS ? s->vocab : SCORE_KEYS;
    s->merge = malloc(capacity * sizeof *s->merge);
    if (!s->merge)
      return SIZE_MAX;
  }
  size_t at[SCORE_BANKS], end[SCORE_BANKS], total = 0;
  for (unsigned b = 0; b < banks; ++b) {
    at[b] = total;
    size_t n = enumerate_bank(s, b * BF16_VALUES, range[b], best, s->merge + total);
    if (n == SIZE_MAX)
      return SIZE_MAX;
    total += n;
    end[b] = total;
  }
  for (size_t i = 0; i < total; ++i) {
    unsigned next = 0;
    for (unsigned b = 1; b < banks; ++b)
      if (at[b] < end[b] && (at[next] == end[next] ||
                             before(&s->merge[at[b]], &s->merge[at[next]])))
        next = b;
    s->c[i] = s->merge[at[next]++];
  }
  return total;
}

int64_t qs_draw_by_score(qs_sampler *s, const uint16_t *logits, uint64_t *rng) {
  const qd_engine_sampling *o = &s->options;
  if (!s->bins)
    s->bins = malloc(SCORE_KEYS * sizeof *s->bins);
  if (!s->bins)
    return -1; // fall back to sorting tokens
  uint32_t *bins = s->bins;
  unsigned banks = score_banks(o);
  memset(bins, 0, banks * BF16_VALUES * sizeof *bins);
  float best = -INFINITY;
  code_range range[SCORE_BANKS];
  for (unsigned i = 0; i < banks; ++i)
    range[i] = (code_range){0x7fff, 0, 0xffff, 0x8000};
  for (uint32_t id = 0; id < s->vocab; ++id) {
    if (!isfinite(bf16(logits[id])))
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
    float l = scaled(o, key);
    if (l > best)
      best = l;
  }
  if (!isfinite(best))
    return -1;
  size_t groups = order_groups(s, range, banks, best);
  if (groups == SIZE_MAX) {
    // Rank distinct keys by sorting when there is no monotonic merge.
    groups = 0;
    for (uint32_t key = 0; key < banks * BF16_VALUES; ++key) {
      if (!bins[key])
        continue;
      float l = scaled(o, key);
      cand c = {exp((double)l - best), key};
      if (c.p >= o->min_p)
        s->c[groups++] = c;
    }
    qsort(s->c, groups, sizeof *s->c, compare);
  }
  if (!groups)
    return -1;
  // Add one mass at a time (qs_add_repeat is exact). Multiplying by the number
  // of identical IDs would round differently near the top-p boundary and
  // the sampled ID.
  double total = 0;
  for (size_t i = 0; i < groups; ++i)
    qs_add_repeat(&total, s->c[i].p, bins[s->c[i].id], INFINITY, 1);
  double limit = total * o->top_p;
  total = 0;
  uint32_t taken = 0;
  for (size_t i = 0; i < groups && total < limit; ++i)
    taken += qs_add_repeat(&total, s->c[i].p, bins[s->c[i].id], limit, 0);
  uint32_t rank = 0;
  double target = qs_uniform(rng) * total, run = 0;
  size_t first = 0;
  for (size_t i = 0; i < groups; ++i) {
    if (s->c[i].p != s->c[first].p) {
      first = i;
      rank = 0;
    }
    uint32_t budget = bins[s->c[i].id] < taken ? bins[s->c[i].id] : taken;
    uint32_t done = qs_add_repeat(&run, s->c[i].p, budget, target, 1);
    taken -= done;
    if (run > target || !taken)
      return tied_token(s, logits, first, groups, rank + done - 1);
    rank += done;
  }
  return -1;
}
