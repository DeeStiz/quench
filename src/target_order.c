// Rank and normalize Qwen4 and Inkling target rows, including masked rows.
#include "target_sampling.h"
#include "sampling_math.h"
#include "token_mask.h"
#include <float.h>
#include <math.h>
#include <string.h>

static inline int earlier(qd_candidate a, qd_candidate b) {
  return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

static void order_all(qd_candidate *c, qd_candidate *scratch, uint32_t n,
                      int penalized) {
  // Without a penalty the low 16 bits of every logit are
  // zero. Sort by the high bytes only, preserving the full BF16 order.
  for (unsigned shift = penalized ? 0 : 16; shift < 32; shift += 8) {
    uint32_t offsets[256] = {0};
    for (uint32_t i = 0; i < n; ++i)
      ++offsets[(order_key(c[i].logit) >> shift) & 255];
    uint32_t start = 0;
    for (unsigned i = 0; i < 256; ++i) {
      uint32_t count = offsets[i];
      offsets[i] = start;
      start += count;
    }
    for (uint32_t i = 0; i < n; ++i)
      scratch[offsets[(order_key(c[i].logit) >> shift) & 255]++] = c[i];
    qd_candidate *swap = c;
    c = scratch;
    scratch = swap;
  }
}

// A reply ID gets both adjustments, even if it also appeared in the
// prompt. Prompt-only IDs get the repetition penalty just once.
static inline int marked(const uint8_t *bits, uint32_t id) {
  return bits && (bits[id >> 3] & (1u << (id & 7)));
}

static inline uint32_t target_key(const uint16_t *logits, const uint8_t *seen,
                                  const uint8_t *prompt, uint32_t i) {
  uint32_t shift = i & 7;
  uint32_t bank = seen ? (seen[i >> 3] >> shift) & 1u : 0;
  if (prompt) {
    uint32_t present = (prompt[i >> 3] >> shift) & 1u;
    bank += (present & ~bank) * PROMPT_ONLY;
  }
  return logits[i] | (bank << 16);
}

static inline double weight(float logit, float best, float temperature) {
  return exp((double)(logit - best) / temperature);
}

static uint32_t prefix_mass(qd_target_row row, uint32_t groups, uint32_t k, double *mass) {
  const qd_engine_sampling *s = row.sample;
  const qd_candidate *c = row.c, *bins = c + row.vocab;
  double *p = row.probs;
  // Use the same float difference, double exponential and sequential
  // additions as filtered(). Multiplying by the count can change top-p.
  double total = 0;
  uint32_t left = k;
  for (uint32_t i = 0; i < groups && left; ++i) {
    uint32_t n = bins[c[i].id].id;
    p[i] = weight(c[i].logit, c[0].logit, s->temperature);
    left -= qs_add_repeat(&total, p[i], n < left ? n : left, INFINITY, 0);
  }
  double stop = s->top_p > 0 && s->top_p < 1 ? s->top_p * total : INFINITY;
  uint32_t kept = 0;
  for (uint32_t i = 0; i < groups && kept < k && *mass < stop; ++i) {
    if (p[i] < s->min_p)
      break;
    uint32_t n = bins[c[i].id].id;
    kept += qs_add_repeat(mass, p[i], n < k - kept ? n : k - kept, stop, 0);
  }
  return kept;
}

static void scatter(qd_target_row row, const uint8_t *seen, uint32_t groups, uint32_t kept) {
  uint32_t v = row.vocab;
  qd_candidate *c = row.c, *bins = c + v;
  double *p = row.probs; // reuse the group weights as exact integer cursors
  // Different raw codes may tie after the adjustment, including signed
  // zeros. Give all of them a common cursor even when the cut splits a tie.
  uint32_t start = 0, cursor = 0, lo = UINT16_MAX, hi = 0;
  for (uint32_t i = 0; i < groups; ++i) {
    qd_candidate *bin = &bins[c[i].id];
    uint32_t count = bin->id;
    if (!i || c[i].logit != c[i - 1].logit) {
      cursor = start < kept ? i : UINT32_MAX;
      if (start < kept)
        p[i] = start;
    }
    if (cursor != UINT32_MAX) {
      uint32_t code = (uint16_t)c[i].id;
      lo = code < lo ? code : lo;
      hi = code > hi ? code : hi;
    }
    *bin = (qd_candidate){c[i].logit, cursor};
    start += count;
  }
  // Narrow nuclei leave most blocks with no score in the retained
  // range. Test raw codes in parallel before reading the history.
  for (uint32_t at = 0; at < v;) {
    uint32_t end = v;
    if (kept < v / 32 && v - at >= 32) {
      uint32_t hits = 0;
      for (uint32_t j = 0; j < 32; ++j)
        hits |= (uint16_t)(row.logits[at + j] - lo) <= hi - lo;
      if (!hits) {
        at += 32;
        continue;
      }
      end = at + 32;
    }
    for (; at < end; ++at) {
      qd_candidate bin = bins[target_key(row.logits, seen, row.prompt, at)];
      if (bin.id == UINT32_MAX)
        continue;
      uint32_t pos = (uint32_t)p[bin.id]++;
      if (pos < kept)
        c[pos] = (qd_candidate){bin.logit, at};
    }
  }
}

// Ignore padding in the last byte, including any bits set by a caller.
static inline uint32_t history_word(const uint8_t *bits, uint32_t left) {
  if (left >= 32)
    return bits[0] | (uint32_t)bits[1] << 8 | (uint32_t)bits[2] << 16 |
           (uint32_t)bits[3] << 24;
  uint32_t word = 0;
  for (uint32_t i = 0; i < left; i += 8)
    word |= (uint32_t)*bits++ << i;
  return word & ((1u << left) - 1);
}

// Tally just the marked IDs of a 32-token block in one penalty class.
static inline void count_marked(qd_candidate *bins, const uint16_t *logits, uint32_t mask) {
  if (mask == UINT32_MAX) {
    for (uint32_t i = 0; i < 32; ++i)
      ++bins[logits[i]].id;
    return;
  }
  while (mask)
    ++bins[logits[qs_take(&mask)]].id;
}

// Start with one total per raw BF16 code. Split out reply and prompt-only
// counts by walking the two bitsets. Only codes present in this row need
// counters in the other banks. At most 'keys' distinct entries fit in c.
static uint32_t count_scores(qd_target_row row, const uint8_t *seen, uint32_t keys) {
  uint32_t v = row.vocab;
  qd_candidate *c = row.c, *bins = c + v;
  memset(bins, 0, BF16_VALUES * sizeof *bins);
  uint32_t groups = 0;
  for (uint32_t i = 0; i < v; ++i) {
    uint32_t key = row.logits[i];
    if (!bins[key].id++)
      c[groups++].id = key;
  }
  if (seen) {
    for (uint32_t g = 0; g < groups; ++g) {
      uint32_t key = c[g].id;
      bins[key + SEEN * BF16_VALUES].id = 0;
      if (row.prompt)
        bins[key + PROMPT_ONLY * BF16_VALUES].id = 0;
    }
    for (uint32_t i = 0; i < v;) {
      uint32_t n = v - i < 32 ? v - i : 32;
      uint32_t reply = history_word(seen + (i >> 3), n);
      count_marked(bins + SEEN * BF16_VALUES, row.logits + i, reply);
      if (row.prompt) {
        uint32_t prompt = history_word(row.prompt + (i >> 3), n);
        count_marked(bins + PROMPT_ONLY * BF16_VALUES, row.logits + i, prompt & ~reply);
      }
      i += n;
    }
    // Subtract each class once per code. A raw count can fall to zero.
    uint32_t distinct = groups;
    for (uint32_t g = 0; g < distinct; ++g) {
      uint32_t key = c[g].id;
      for (uint32_t j = key + BF16_VALUES; j < keys; j += BF16_VALUES) {
        if (bins[j].id) {
          c[groups++].id = j;
          bins[key].id -= bins[j].id;
        }
      }
    }
  }
  return groups;
}

// Rank distinct scores, compute the exact retained length, then scatter
// just those IDs. Unlike the stream sampler a draft may need the entire
// normalized prefix for a residual draw. Return zero to use the full sort.
static uint32_t grouped(qd_target_row row, uint32_t k) {
  const qd_engine_sampling *s = row.sample;
  uint32_t v = row.vocab;
  uint32_t keys = row.prompt ? SCORE_KEYS : (1 + (s->presence != 0)) * BF16_VALUES;
  if (v < keys || s->min_p > 1)
    return 0;
  const uint8_t *seen = penalized(s) ? row.seen : NULL;
  qd_candidate *c = row.c, *bins = c + v;
  double *p = row.probs;
  // Sorting the groups needs two lists of at most v/2 candidates.
  // The unused half of probs holds a private bitset until scatter().
  if (seen && row.intra_n) {
    uint8_t *copy = (uint8_t *)(p + v / 2);
    memcpy(copy, seen, ((size_t)v + 7) / 8);
    for (uint32_t i = 0; i < row.intra_n; ++i) {
      uint32_t id = row.intra[i];
      if (id < v)
        copy[id >> 3] |= (uint8_t)(1u << (id & 7));
    }
    seen = copy;
  }
  uint32_t groups = count_scores(row, seen, keys);
  uint32_t active = 0;
  for (uint32_t g = 0; g < groups; ++g) {
    uint32_t key = c[g].id;
    if (!bins[key].id)
      continue;
    float score = bf16((uint16_t)key);
    if (key >= BF16_VALUES)
      score = penalize(s, score, key >> 16);
    if (!isfinite(score))
      return 0;
    c[active++] = (qd_candidate){score, key};
  }
  groups = active;
  if (groups > v / 2)
    return 0;
  order_all(c, c + groups, groups, penalized(s));

  double mass = 0;
  uint32_t kept = prefix_mass(row, groups, k, &mass);
  if (!kept)
    return 0;
  scatter(row, seen, groups, kept);
  double inv = 1.0 / mass;
  for (uint32_t i = 0; i < kept; ++i)
    p[i] = i && c[i].logit == c[i - 1].logit
               ? p[i - 1]
               : weight(c[i].logit, c[0].logit, s->temperature) * inv;
  return kept;
}

static inline int contains(const uint32_t *ids, uint32_t n, uint32_t id) {
  for (uint32_t i = 0; i < n; ++i)
    if (ids[i] == id)
      return 1;
  return 0;
}

// Insertion into a small sorted list. A full list rejects any item that
// ranks below its last entry without shifting the array.
static inline uint32_t insert(qd_candidate *c, uint32_t n, uint32_t limit,
                              qd_candidate item) {
  if (n == limit && !earlier(item, c[n - 1]))
    return n;
  if (n < limit)
    ++n;
  uint32_t i = n - 1;
  while (i && earlier(item, c[i - 1])) {
    c[i] = c[i - 1];
    --i;
  }
  c[i] = item;
  return n;
}

static uint32_t filtered(const qd_engine_sampling *s, const qd_candidate *c,
                         double *probs, uint32_t n, uint32_t k) {
  if (!n)
    return 0;

  double total = 0;
  for (uint32_t i = 0; i < n; ++i) {
    probs[i] = i && c[i].logit == c[i - 1].logit
                   ? probs[i - 1]
                   : weight(c[i].logit, c[0].logit, s->temperature);
    total += probs[i];
  }
  if (s->top_p > 0 && s->top_p < 1) {
    // A sorted prefix of n is sufficient only if even giving all k-n
    // unknown entries the last known weight cannot move the cutoff.
    // Allow for rounding in the full row's sequential sum.
    double upper = total;
    if (n < k)
      upper = (total + (k - n) * probs[n - 1]) * (1 + 2.0 * k * DBL_EPSILON);
    double run = 0;
    for (uint32_t i = 0; i < n; ++i)
      if ((run += probs[i]) >= s->top_p * total) {
        if (run < s->top_p * upper)
          return 0;
        n = i + 1;
        total = run;
        break;
      }
  } else if (n < k && probs[n - 1] >= s->min_p) {
    return 0;
  }
  if (s->min_p > 0) {
    uint32_t keep = 1;
    double run = probs[0];
    while (keep < n && probs[keep] >= s->min_p * probs[0])
      run += probs[keep++];
    n = keep;
    total = run;
  }
  double inv = 1.0 / total;
  for (uint32_t i = 0; i < n; ++i)
    probs[i] *= inv;
  return n;
}

// For a single ID include the accepted part of the current block without
// changing the history that the other rows and the GPU still use.
static inline float adjust(qd_target_row row, float value, uint32_t id) {
  if (marked(row.seen, id) || contains(row.intra, row.intra_n, id))
    return penalize(row.sample, value, SEEN);
  if (marked(row.prompt, id))
    return penalize(row.sample, value, PROMPT_ONLY);
  return value;
}

enum { SMALL = 256 };

// A grammar restricts the candidate set before every probability filter.
static uint32_t allowed_dist(qd_target_row row) {
  const qd_engine_sampling *s = row.sample;
  uint32_t n = 0;
  if (!row.logits || (penalized(s) && !row.seen))
    return 0;
  const uint32_t k = s->top_k;
  qs_ids ids = {.mask = row.allowed, .vocab = row.vocab};
  for (uint32_t i = qs_next(&ids); i < row.vocab; i = qs_next(&ids)) {
    float value = bf16(row.logits[i]);
    if (penalized(s))
      value = adjust(row, value, i);
    if (!isfinite(value))
      return 0;
    if (k && k <= SMALL)
      n = insert(row.c, n, k, (qd_candidate){value, i});
    else
      row.c[n++] = (qd_candidate){value, i};
  }
  if (!k || k > SMALL) {
    order_all(row.c, row.c + row.vocab, n, penalized(s));
    if (k && k < n)
      n = k;
  }
  return filtered(s, row.c, row.probs, n, n);
}

uint32_t qd_target_dist(qd_target_row row) {
  const qd_engine_sampling *s = row.sample;
  if (!(s->temperature > 0) || !isfinite(s->temperature) ||
      !isfinite(s->presence) || !row.vocab || !isfinite(s->repetition) ||
      (s->repetition != 0 && s->repetition < 1))
    return 0;
  if (s->repetition > 1) {
    if (!row.prompt || !row.seen)
      return 0;
  } else {
    row.prompt = NULL;
  }
  if (row.allowed)
    return allowed_dist(row);
  uint32_t vocab = row.vocab, intra_n = row.intra_n;
  const uint16_t *logits = row.logits;
  const uint32_t *intra = row.intra, *ids = row.ids;
  const float *values = row.values;
  qd_candidate *c = row.c;
  double *probs = row.probs;
  const float penalty = s->presence;
  const uint32_t k = s->top_k && s->top_k < vocab ? s->top_k : vocab;
  // Keep only a small winning set when k is bounded. This also avoids
  // sorting a full row when an intra-block adjustment needs a rescan.
  uint32_t n = 0;
  // At most intra_n entries can drop below the GPU cutoff. A negative
  // penalty could promote an ID from anywhere outside the shortlist.
  uint32_t reserve = penalty ? intra_n : 0;
  if (values && ids && qd_use_shortlist(s) && vocab >= 64 &&
      reserve < 64 && (!reserve || penalty > 0)) {
    uint32_t known = k < 64 - reserve ? k : 64 - reserve;
    uint32_t examined = known + reserve;
    for (uint32_t i = 0; i < examined; ++i) {
      if (ids[i] >= vocab || !isfinite(values[i]))
        return 0;
      float value = values[i];
      if (penalty && contains(intra, intra_n, ids[i])) {
        value -= penalty;
        if (!isfinite(value))
          return 0;
      }
      n = insert(c, n, known, (qd_candidate){value, ids[i]});
    }
    uint32_t kept = filtered(s, c, probs, n, k);
    if (kept)
      return kept;
    n = 0;
  }
  if (!logits || (penalty && !row.seen))
    return 0;
  if (k > SMALL) {
    uint32_t kept = grouped(row, k);
    if (kept)
      return kept;
  }
  for (uint32_t i = 0; i < vocab;) {
    uint32_t end = vocab - i >= 32 ? i + 32 : vocab;
    if (k <= SMALL && n == k && penalty >= 0 && c[n - 1].logit > 0 && end - i == 32) {
      // Later ties lose. Include both signs of nonfinite scores in the
      // scalar check even if no positive value can beat the cutoff.
      uint16_t floor = (uint16_t)(order_key(c[n - 1].logit) >> 16) ^ 0x7fff;
      uint32_t needed = 0;
      for (uint32_t j = 0; j < 32; ++j) {
        uint16_t b = logits[i + j];
        needed |= ((int16_t)b > floor) | (b >= 0xff80);
      }
      if (!needed) {
        i = end;
        continue;
      }
    }
    for (; i < end; ++i) {
      float value = bf16(logits[i]);
      if (!isfinite(value))
        return 0;
      // IDs arrive in increasing order. A nonnegative penalty cannot
      // make a tie or a lower score outrank an existing winner.
      if (k <= SMALL && n == k && penalty >= 0 && value <= c[n - 1].logit)
        continue;
      if (penalized(s)) {
        value = adjust(row, value, i);
        if (!isfinite(value))
          return 0;
      }
      if (k <= SMALL)
        n = insert(c, n, k, (qd_candidate){value, i});
      else
        c[n++] = (qd_candidate){value, i};
    }
  }
  if (k > SMALL) {
    order_all(c, c + vocab, n, penalized(s));
    if (n > k)
      n = k;
  }
  return filtered(s, c, probs, n, k);
}
