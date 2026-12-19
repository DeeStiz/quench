// CPU logit sampler. See logit_sampler.h.
#include "logit_sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  double p;
  uint32_t id;
} cand;

struct qs_sampler {
  uint32_t vocab;
  qd_engine_sampling options;
  uint64_t rng;
  cand *c;
  uint32_t *bins; // lazy histogram for unrestricted streaming top-p
  uint32_t *count; // penalty occurrences per ID (sparse reset)
};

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

// A top-k draw at T=1 with no penalties can keep the same heap as the
// reference path without materializing one candidate per vocabulary entry.
// IDs arrive in ascending order, so ties cannot beat the current minimum.
static size_t stream_topk(qs_sampler *s, const uint16_t *logits, size_t k,
                          float *best) {
  size_t n = 0;
  uint32_t id = 0;
  for (; id < s->vocab; ++id) {
    float l = bf16(logits[id]);
    if (!isfinite(l))
      continue;
    if (n == k)
      break;
    s->c[n++] = (cand){l, id};
    if (l > *best)
      *best = l;
  }
  // Do not reorder a row with <= k valid entries, including when top_p=1.
  if (id == s->vocab)
    return n;
  for (size_t i = k / 2; i-- > 0;)
    sift(s->c, k, i);
  while (id < s->vocab) {
    uint32_t width = s->vocab - id;
    if (width >= 32) {
      width = 32;
      if (s->c[0].p >= 0) {
        // Positive BF16 bit patterns are ordered. Negative encodings are
        // signed-negative and cannot beat a nonnegative root. NaNs and
        // infinities that pass this filter are checked below.
        int16_t high = 0;
        for (unsigned i = 0; i < 32; ++i) {
          int16_t code = (int16_t)logits[id + i];
          high = high > code ? high : code;
        }
        if (high <= (int16_t)(logits[s->c[0].id] & 0x7fff)) {
          id += width;
          continue;
        }
      }
    }
    for (uint32_t end = id + width; id < end; ++id) {
      float l = bf16(logits[id]);
      if (l > s->c[0].p && isfinite(l)) {
        s->c[0] = (cand){l, id};
        if (l > *best)
          *best = l;
        sift(s->c, k, 0);
      }
    }
  }
  return n;
}

static int64_t sample(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed,
                  const qs_params *p, const uint32_t *history, size_t history_count,
                  uint64_t *rng, int stream) {
  if (!s || !logits || !p || !rng || !(p->temperature > 0) || !(p->top_p > 0) ||
      p->top_p > 1 || !(p->penalty >= 1))
    return -1;
  // Penalty: counts over the last `window` history IDs.
  size_t first = p->window && history_count > p->window ? history_count - p->window : 0;
  const int penalize = p->penalty != 1.0f && p->window && history_count;
  if (penalize)
    for (size_t i = first; i < history_count; ++i)
      if (history[i] < s->vocab)
        ++s->count[history[i]];
  size_t n = 0;
  float best = -INFINITY;
  if (stream && !allowed && p->temperature == 1 && !s->options.presence &&
      p->top_k && p->top_k <= 256 && s->vocab >= 4096) {
    n = stream_topk(s, logits, p->top_k, &best);
  } else {
    for (uint32_t id = 0; id < s->vocab; ++id) {
      if (allowed && !(allowed[id >> 5] >> (id & 31) & 1u))
        continue;
      float l = bf16(logits[id]);
      if (!isfinite(l))
        continue;
      if (stream && s->count[id])
        l -= s->options.presence;
      if (penalize && s->count[id]) {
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
  }
  if (penalize)
    for (size_t i = first; i < history_count; ++i)
      if (history[i] < s->vocab)
        s->count[history[i]] = 0;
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
    for (size_t i = 0; i < keep; ++i) {
      cand c = s->c[i];
      c.p = exp(c.p - best);
      if (c.p >= s->options.min_p)
        s->c[n_valid++] = c;
    }
    keep = n_valid;
    if (!keep)
      return -1;
  }
  if (!stream || p->top_p < 1.0f)
    qsort(s->c, keep, sizeof *s->c, compare);
  double total = 0;
  for (size_t i = 0; i < keep; ++i)
    total += s->c[i].p;
  if (p->top_p < 1.0f) {
    double limit = (double)p->top_p * total, run = 0;
    size_t taken = 0;
    while (taken < keep && run < limit)
      run += s->c[taken++].p;
    keep = taken ? taken : 1;
    total = 0;
    for (size_t i = 0; i < keep; ++i)
      total += s->c[i].p;
  }
  double u = qs_uniform(rng) * total, run = 0;
  for (size_t i = 0; i < keep; ++i) {
    run += s->c[i].p;
    if (u < run)
      return s->c[i].id;
  }
  return s->c[keep - 1].id;
}

int64_t qs_sample(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed,
                  const qs_params *p, const uint32_t *history, size_t history_count,
                  uint64_t *rng) {
  return sample(s, logits, allowed, p, history, history_count, rng, 0);
}

int qs_begin(qs_sampler **slot, uint32_t vocab, const qd_engine_sampling *p) {
  if (!slot || !vocab || !p || !isfinite(p->temperature) || p->temperature <= 0 ||
      !(p->top_p >= 0 && p->top_p <= 1) || !(p->min_p >= 0 && p->min_p <= 1) ||
      !isfinite(p->presence))
    return -1;
  if (!*slot)
    *slot = qs_open(vocab);
  qs_sampler *s = *slot;
  if (!s || s->vocab != vocab)
    return -1;
  memset(s->count, 0, (size_t)vocab * sizeof *s->count);
  s->options = *p;
  s->rng = p->seed;
  return 0;
}

void qs_record(qs_sampler *s, uint32_t id) {
  if (s && id < s->vocab)
    s->count[id] = 1;
}

enum { BF16_VALUES = 1u << 16 };

// BF16 logits repeat heavily on large vocabularies. A presence penalty can
// split each BF16 value into two distinct scores. Visit each distinct key
// once for temperature, exp and sorting.
static uint32_t score_key(const qs_sampler *s, const uint16_t *logits, uint32_t id) {
  return logits[id] | (s->options.presence != 0 && s->count[id] ? BF16_VALUES : 0u);
}

// Only the drawn mass needs an ID tie-break. Tag *all* keys with that
// mass (signed zero, rounded logits, penalties), then find the chosen rank
// in ascending token order, even when top-p cut the tie in the middle.
static int64_t tied_token(qs_sampler *s, const uint16_t *logits, size_t first,
                          size_t groups, uint32_t rank) {
  for (size_t i = first; i < groups && s->c[i].p == s->c[first].p; ++i)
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

static int64_t draw_by_score(qs_sampler *s, const uint16_t *logits, uint64_t *rng) {
  const qd_engine_sampling *o = &s->options;
  if (!s->bins)
    s->bins = malloc(2u * BF16_VALUES * sizeof *s->bins);
  if (!s->bins)
    return -1; // fall back to sorting tokens
  uint32_t *bins = s->bins;
  memset(bins, 0, (o->presence != 0 ? 2u : 1u) * BF16_VALUES * sizeof *bins);
  size_t unique = 0;
  float best = -INFINITY;
  for (uint32_t id = 0; id < s->vocab; ++id) {
    float l = bf16(logits[id]);
    if (!isfinite(l))
      continue;
    uint32_t key = score_key(s, logits, id);
    if (bins[key]++)
      continue;
    if (key >= BF16_VALUES)
      l -= o->presence;
    l /= o->temperature;
    if (l > best)
      best = l;
    s->c[unique++] = (cand){l, key};
  }
  if (!isfinite(best))
    return -1;
  size_t groups = 0;
  for (size_t i = 0; i < unique; ++i) {
    cand c = s->c[i];
    c.p = exp(c.p - best);
    if (c.p >= o->min_p)
      s->c[groups++] = c;
  }
  if (!groups)
    return -1;
  qsort(s->c, groups, sizeof *s->c, compare);
  // Add one mass at a time. Multiplying by the number of identical IDs
  // would round differently near the top-p boundary and the sampled ID.
  double total = 0;
  for (size_t i = 0; i < groups; ++i)
    for (uint32_t j = 0; j < bins[s->c[i].id]; ++j)
      total += s->c[i].p;
  double limit = total * o->top_p;
  total = 0;
  uint32_t taken = 0;
  for (size_t i = 0; i < groups && total < limit; ++i) {
    for (uint32_t j = 0; j < bins[s->c[i].id] && total < limit; ++j) {
      total += s->c[i].p;
      ++taken;
    }
  }
  uint32_t rank = 0;
  double target = qs_uniform(rng) * total, run = 0;
  size_t first = 0;
  for (size_t i = 0; i < groups; ++i) {
    if (s->c[i].p != s->c[first].p) {
      first = i;
      rank = 0;
    }
    for (uint32_t j = 0; j < bins[s->c[i].id]; ++j, ++rank) {
      run += s->c[i].p;
      --taken;
      if (run > target || !taken)
        return tied_token(s, logits, first, groups, rank);
    }
  }
  return -1;
}

int64_t qs_draw(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed) {
  const qd_engine_sampling *o = &s->options;
  qs_params p = {o->temperature, o->top_k, o->top_p != 0 ? o->top_p : 1, 1, 0};
  if (logits && !allowed && !p.top_k && p.top_p > 0 && p.top_p < 1 &&
      s->vocab >= 4096 && s->vocab < UINT32_MAX) {
    uint64_t rng = s->rng;
    int64_t result = draw_by_score(s, logits, &rng);
    if (result >= 0) {
      s->rng = rng;
      return result;
    }
  }
  return sample(s, logits, allowed, &p, NULL, 0, &s->rng, 1);
}
