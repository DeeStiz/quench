// Exercise the production Qwen4 sampler with host-backed Metal results.
// Dead stripping removes unused decoder entry points and GPU dependencies.
#include "../src/decode_loop.c"
#include "../src/decode_loop_speculate.c"
#include <assert.h>

static uint16_t logits[VOCAB];
static uint32_t ids[64];
static float scores[64];
static uint8_t seen[VOCAB / 8 + 1];
static qd_candidate candidates[2 * VOCAB];
static double probs[VOCAB];

void *stage_data(unsigned index) {
  switch (index) {
  case 1: return logits;
  case 2: return scores;
  case 3: return ids;
  default: return NULL;
  }
}

static uint16_t pack(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  return (uint16_t)(bits >> 16);
}

// These are the sorted GPU results before applying the current block.
static void uniform(float value) {
  for (uint32_t i = 0; i < VOCAB; ++i)
    logits[i] = pack(value);
  for (uint32_t i = 0; i < 64; ++i) {
    scores[i] = value;
    ids[i] = i;
  }
}

// Independent oracle. Rank a complete irregular vocabulary with qsort,
// then apply all three filters. Compare both paths, including order ties.
static int descending(const void *x, const void *y) {
  const qd_candidate *a = x, *b = y;
  if (a->logit != b->logit)
    return a->logit > b->logit ? -1 : 1;
  return (a->id > b->id) - (a->id < b->id);
}

static void compare_filters(void) {
  enum { V = 521 };
  qd_candidate all[V];
  uint32_t state = 911;
  const uint32_t widths[] = {0, 1, 20, 56, 57, 63, 64, 65, 125, V, V + 1};
  const float penalties[] = {0, 1.123f, -0.837f};
  for (uint32_t i = 0; i < V; ++i) {
    state = state * 1664525u + 1013904223u;
    logits[i] = pack(((int)(state % 79) - 39) / 8.f);
  }
  logits[3] = pack(-0.f);
  logits[4] = pack(0.f);
  memset(seen, 0x80, sizeof seen);
  const uint32_t intra[] = {19, 32, 100, 286, 257, 25, 70};
  for (unsigned a = 0; a < sizeof widths / sizeof *widths; ++a)
    for (unsigned b = 0; b < sizeof penalties / sizeof *penalties; ++b)
      for (unsigned m = 0; m <= 7; ++m) {
        qd_sampling s = {.top_k = widths[a], .temperature = .8f,
                         .presence = penalties[b], .top_p = m % 2 ? .93f : 1,
                         .min_p = m % 3 ? .01f : 0};
        for (uint32_t i = 0; i < V; ++i)
          all[i] = (qd_candidate){bf16(logits[i]) -
                                      ((i & 7) == 7 ? s.presence : 0), i};
        qsort(all, V, sizeof *all, descending);
        for (uint32_t j = 0; j < 64; ++j) {
          scores[j] = all[j].logit;
          ids[j] = all[j].id;
        }
        for (uint32_t i = 0; i < V; ++i)
          for (unsigned j = 0; j < m; ++j)
            if (all[i].id == intra[j])
              all[i].logit -= s.presence;
        qsort(all, V, sizeof *all, descending);
        uint32_t k = s.top_k && s.top_k < V ? s.top_k : V;
        double w[V], sum = 0;
        for (uint32_t i = 0; i < k; ++i)
          sum += w[i] = exp((double)(all[i].logit - all[0].logit) / s.temperature);
        uint32_t keep = 0;
        double mass = 0;
        while (keep < k && mass < sum * s.top_p && w[keep] >= s.min_p)
          mass += w[keep++];
        for (int gpu = 0; gpu <= 1; ++gpu) {
          uint32_t n = qd_target_dist(&s, V, logits, seen, intra, m,
                                      gpu ? scores : NULL, gpu ? ids : NULL,
                                      candidates, probs);
          assert(n == keep);
          for (uint32_t i = 0; i < n; ++i) {
            assert(candidates[i].id == all[i].id);
            assert(fabs(probs[i] - w[i] / mass) < 1e-12);
          }
        }
      }
  puts("528 CPU and GPU-shortlist comparisons matched the full-sort oracle");
}

// Check the unrestricted histogram against the materialized distribution.
// The proposal includes two equal scores and a third, differently ranked ID.
static void compare_draws(uint32_t vocab, uint32_t k) {
  qd_sampling s = {.temperature = .75f, .top_p = 1, .top_k = k};
  for (uint32_t i = 0; i < vocab; ++i)
    logits[i] = pack(((int)(i % 43) - 21) * .125f);
  logits[3] = pack(-0.f);
  logits[4] = pack(0.f);
  uint32_t offered[] = {42, 85, 7};
  const float weights[] = {.5f, .25f, .25f};
  qd_proposal q = {42, 3, offered, weights};
  qd_target_row row = {.sample = &s, .vocab = vocab, .logits = logits,
                       .seen = seen, .c = candidates, .probs = probs};
  qd_candidate *sorted = malloc(2 * (size_t)vocab * sizeof *sorted);
  double *w = malloc((size_t)vocab * sizeof *w);
  assert(sorted && w);
  uint32_t n = qd_target_dist(&s, vocab, logits, seen, NULL, 0, NULL, NULL,
                              sorted, w);
  assert(n == (k ? k : vocab));
  assert(qd_target_pick(row, &q, .87, 0) == 42);
  for (int residual = 0; residual <= 1; ++residual) {
    double sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (residual)
        for (unsigned j = 0; j < 3; ++j)
          if (offered[j] == sorted[i].id)
            w[i] = fmax(0, w[i] - weights[j]);
      sum += w[i];
    }
    for (unsigned j = 0; j < 101; ++j) {
      // Direct draws already have normalized probabilities. Keep the
      // comparison points off CDF boundaries shared by many equal IDs.
      double u = (j + .3713) / 101, p = residual ? u * sum : u;
      uint32_t i = 0;
      while (i < n && (p -= w[i]) >= 0)
        ++i;
      assert(i < n);
      uint32_t got = qd_target_pick(row, residual ? &q : NULL, u, .99);
      if (got != sorted[i].id)
        fprintf(stderr, "v=%u k=%u residual=%d j=%u u=%.17g sum=%.17g got=%u expected=%u rank=%u\n",
                vocab, k, residual, j, u, sum, got, sorted[i].id, i);
      assert(got == sorted[i].id);
    }
  }
  free(sorted);
  free(w);
}

int main(void) {
  qd_decoder *d = calloc(1, sizeof *d);
  assert(d);
  d->seen = seen;
  d->candidates = candidates;
  d->probs = probs;
  d->sampling = 1;
  d->scores = 1;
  d->topk_vals = 2;
  d->topk_ids = 3;
  d->sample = (qd_sampling){.temperature = 1, .top_k = 1, .seed = 7};

  // A wide plateau can put the best ID past any fixed shortlist.
  uniform(0);
  logits[VOCAB - 1] = pack(1);
  uint32_t winner = qd_decoder_draw(d, logits, 0);
  printf("top-1 on a flat row: %u (expected %u)\n", winner, VOCAB - 1);
  uint32_t n;
  uniform(0);
  d->sample.top_k = 0;
  n = qd_target_dist(&d->sample, VOCAB, logits, seen, NULL, 0, scores, ids,
                     candidates, probs);
  printf("unrestricted support: %u (expected %u)\n", n, VOCAB);
  assert(winner == VOCAB - 1 && n == VOCAB);
  assert(probs[0] == 1.0 / VOCAB && probs[n - 1] == probs[0]);

  // A long low-probability tail changes the nucleus even with a 13-logit gap.
  uniform(-13);
  logits[0] = pack(0);
  scores[0] = 0;
  d->sample.top_p = .8f;
  n = qd_target_dist(&d->sample, VOCAB, logits, seen, NULL, 0, scores, ids,
                     candidates, probs);
  double mass = 1 + (VOCAB - 1) * exp(-13.);
  uint32_t nucleus = 1 + (uint32_t)ceil((d->sample.top_p * mass - 1) / exp(-13.));
  assert(n == nucleus && candidates[n - 1].id == n - 1);
  d->sample.min_p = .01f;
  n = qd_target_dist(&d->sample, VOCAB, logits, seen, NULL, 0, scores, ids,
                     candidates, probs);
  assert(n == 1 && fabs(probs[0] - 1) < 1e-10);

  // The known nucleus fits, even at the maximum possible tail mass.
  // Without proof, a missing full row must fail instead of silently clipping.
  d->sample = (qd_sampling){.temperature = 1, .top_p = .85f, .top_k = 100};
  assert(qd_target_dist(&d->sample, VOCAB, NULL, seen, NULL, 0, scores, ids,
                        candidates, probs) == 1);
  d->sample.top_k = 0;
  assert(!qd_target_dist(&d->sample, VOCAB, NULL, seen, NULL, 0, scores, ids,
                         candidates, probs));

  // Penalizing the old best can promote the 65th candidate. Break ties by ID.
  uniform(-1);
  uint32_t within[] = {0};
  d->sample = (qd_sampling){.temperature = 1, .top_k = 64, .presence = 2};
  n = qd_target_dist(&d->sample, VOCAB, logits, seen, within, 1, scores, ids,
                     candidates, probs);
  assert(n == 64 && candidates[0].id == 1 && candidates[63].id == 64);

  // A negative penalty can promote a token missing from the GPU shortlist.
  d->sample.top_k = 1;
  d->sample.presence = -2;
  within[0] = VOCAB - 1;
  n = qd_target_dist(&d->sample, VOCAB, logits, seen, within, 1, scores, ids,
                     candidates, probs);
  assert(n == 1 && candidates[0].id == VOCAB - 1);
  mark_seen(d, VOCAB - 1);
  assert(qd_decoder_draw(d, logits, 1) == VOCAB - 1);
  assert(sampled_rows(d, 1, 1, 1, NULL, NULL) < 0);
  compare_draws(VOCAB, 0);
  compare_draws(VOCAB, 100);
  compare_draws(521, 20);
  logits[0] = pack(NAN);
  assert(qd_decoder_draw(d, logits, 0) == VOCAB);
  uniform(0);
  d->sample.temperature = INFINITY;
  assert(qd_decoder_draw(d, logits, 0) == VOCAB);
  d->sample.temperature = 1;
  d->sample.presence = -INFINITY;
  assert(qd_decoder_draw(d, logits, 0) == VOCAB);
  compare_filters();
  free(d);
  puts("Qwen4 sampler passed");
}
