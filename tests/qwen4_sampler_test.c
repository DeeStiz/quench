// Exercise the production Qwen4 sampler with host-backed Metal results.
// Dead stripping removes unused decoder entry points and GPU dependencies.
#include "../src/decode_loop.c"
#include "../src/decode_loop_speculate.c"
#include <assert.h>

static uint16_t logits[VOCAB];
static uint16_t block[3 * VOCAB]; // the logits of a three-row verification
static uint32_t ids[3 * 64];
static float scores[3 * 64];
static uint8_t seen[2 * (VOCAB / 8 + 1)], prompt[VOCAB / 8 + 1];
static qd_candidate candidates[2 * VOCAB];
static double probs[VOCAB];

void *stage_data(unsigned index) {
  switch (index) {
  case 1: return logits;
  case 2: return scores;
  case 3: return ids;
  case 4: return block;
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

static void compare_filters(float repetition) {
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
  memset(prompt, 0x33, sizeof prompt);
  const uint32_t intra[] = {19, 32, 100, 286, 257, 25, 70};
  for (unsigned a = 0; a < sizeof widths / sizeof *widths; ++a)
    for (unsigned b = 0; b < sizeof penalties / sizeof *penalties; ++b)
      for (unsigned m = 0; m <= 7; ++m) {
        qd_sampling s = {.top_k = widths[a], .temperature = .8f,
                         .presence = penalties[b], .top_p = m % 2 ? .93f : 1,
                         .min_p = m % 3 ? .01f : 0, .repetition = repetition};
        for (uint32_t i = 0; i < V; ++i)
          all[i] = (qd_candidate){bf16(logits[i]) -
                                      ((i & 7) == 7 ? s.presence : 0), i};
        qsort(all, V, sizeof *all, descending);
        for (uint32_t j = 0; j < 64; ++j) {
          scores[j] = all[j].logit;
          ids[j] = all[j].id;
        }
        for (uint32_t i = 0; i < V; ++i) {
          uint32_t id = all[i].id;
          int old = (id & 7) == 7;
          for (unsigned j = 0; j < m; ++j)
            old |= id == intra[j];
          float x = bf16(logits[id]);
          if (repetition > 1 && (old || id % 4 < 2))
            x = x < 0 ? x * repetition : x / repetition;
          all[i].logit = x - (old ? s.presence : 0);
        }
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
          qd_target_row row = {.sample = &s, .vocab = V, .logits = logits, .seen = seen,
                               .intra = intra, .intra_n = m, .values = gpu ? scores : NULL,
                               .ids = gpu ? ids : NULL, .c = candidates, .probs = probs,
                               .prompt = repetition > 1 ? prompt : NULL};
          uint32_t n = qd_target_dist(row);
          assert(n == keep);
          for (uint32_t i = 0; i < n; ++i) {
            assert(candidates[i].id == all[i].id);
            assert(fabs(probs[i] - w[i] / mass) < 1e-12);
          }
        }
      }
  puts("528 CPU and GPU-shortlist comparisons matched the full-sort oracle");
}

// The large-row path sorts groups of scores. Compare each retained
// candidate and its probability with an independent sort of all IDs.
static void compare_groups(float repetition) {
  // Two or three BF16 tables plus a partial block.
  const uint32_t V = (repetition > 1 ? 3u : 2u) * 65536 + 3;
  qd_candidate *all = malloc(V * sizeof *all);
  double *p = malloc(V * sizeof *p);
  assert(all && p);
  uint32_t intra[] = {3, 6, 3, V - 1};
  qd_sampling s = {.temperature = .7f, .repetition = repetition};
  qd_target_row row = {.sample = &s, .vocab = V, .logits = logits, .seen = seen,
                       .intra = intra, .intra_n = 4, .c = candidates, .probs = probs,
                       .prompt = repetition > 1 ? prompt : NULL};
  memset(prompt, 0x33, sizeof prompt);
  memset(seen, 0xaa, sizeof seen);
  const float penalties[] = {0, 1, -1, .875f};
  const uint32_t widths[] = {0, 20, 257, 2049, V};
  for (unsigned a = 0; a < sizeof penalties / sizeof *penalties; ++a) {
    s.presence = penalties[a];
    for (uint32_t i = 0; i < V; ++i) {
      // Even and odd codes tie across banks for a penalty of one.
      float value = (int)((i / 2) % 47) * .25f - 5 + (i & 1);
      logits[i] = pack(i < 2 ? (i ? 0.f : -0.f) : value);
      int hit = (i & 1) || i == 6 || i == V - 1;
      float x = bf16(logits[i]);
      if (repetition > 1 && (hit || i % 4 < 2))
        x = x < 0 ? x * repetition : x / repetition;
      all[i] = (qd_candidate){x - (hit ? s.presence : 0), i};
    }
    qsort(all, V, sizeof *all, descending);
    for (unsigned b = 0; b < sizeof widths / sizeof *widths; ++b) {
      s.top_k = widths[b];
      s.top_p = b == 4 ? 1 : b == 2 ? .5f : .95f;
      s.min_p = b == 3 ? .35f : 0;
      uint32_t k = s.top_k ? s.top_k : V;
      double sum = 0, mass = 0;
      for (uint32_t i = 0; i < k; ++i)
        sum += p[i] = exp((double)(all[i].logit - all[0].logit) / s.temperature);
      uint32_t n = 0;
      while (n < k && (s.top_p == 1 || mass < sum * s.top_p) && p[n] >= s.min_p)
        mass += p[n++];
      assert(qd_target_dist(row) == n && seen[0] == 0xaa);
      double inv = 1. / mass;
      for (uint32_t i = 0; i < n; ++i) {
        assert(candidates[i].id == all[i].id && candidates[i].logit == all[i].logit);
        assert(probs[i] == p[i] * inv);
      }
    }
  }
  if (repetition > 1) {
    // Every ID present, including padding bits outside the final partial word.
    s = (qd_sampling){.temperature = 1, .top_k = 257, .repetition = 2, .presence = .25f};
    memset(prompt, 0xff, sizeof prompt);
    for (uint32_t i = 0; i < V; ++i)
      logits[i] = pack(2);
    for (int both = 0; both < 2; ++both) {
      memset(seen, both ? 0xff : 0, sizeof seen);
      row.intra_n = 0;
      assert(qd_target_dist(row) == 257);
      for (uint32_t i = 0; i < 257; ++i) {
        assert(candidates[i].id == i && candidates[i].logit == (both ? .75f : 1));
        assert(probs[i] == 1. / 257);
      }
    }
  }
  s = (qd_sampling){.temperature = 1, .top_k = 20};
  // A raw range check must never hide either sign of nonfinite value.
  for (uint32_t i = 0; i < V; ++i)
    logits[i] = pack(i < 64 ? 5 : -1);
  logits[V - 32] = pack(-INFINITY);
  assert(!qd_target_dist(row));
  logits[V - 32] = pack(NAN);
  assert(!qd_target_dist(row));
  s.top_k = 0;
  assert(!qd_target_dist(row));
  free(p);
  free(all);
  puts("large target rows matched full-sort IDs, logits and probabilities");
}

// Draws among the allowed IDs, against a qsort of those alone.
static void compare_allowed(void) {
  enum { V = 521 };
  const uint32_t widths[] = {0, 1, 20, 256, 257, 300};
  const uint32_t steps[] = {1, 2, 7, V}; // every, each second, each seventh, one ID
  uint32_t state = 77, drawn = 0;
  for (uint32_t i = 0; i < V; ++i) {
    state = state * 1664525u + 1013904223u;
    logits[i] = pack(((int)(state % 79) - 39) / 8.f);
  }
  memset(seen, 0x80, sizeof seen);
  memset(prompt, 0x33, sizeof prompt);
  const uint32_t intra[] = {14, 32, 100};
  for (unsigned a = 0; a < sizeof widths / sizeof *widths; ++a)
    for (unsigned b = 0; b < sizeof steps / sizeof *steps; ++b)
      for (unsigned v = 0; v < 16; ++v) {
        qd_sampling s = {.top_k = widths[a], .temperature = .8f,
                         .presence = v & 1 ? 1.123f : 0, .top_p = v & 2 ? .9f : 1,
                         .min_p = v & 4 ? .02f : 0, .repetition = v & 8 ? 1.25f : 1};
        uint32_t allowed[V / 32 + 1] = {0}, n = 0, keep = 0;
        qd_candidate all[V];
        for (uint32_t i = 0; i < V; i += steps[b]) {
          allowed[i >> 5] |= 1u << (i & 31);
          int old = (i & 7) == 7 || i == 14 || i == 32 || i == 100;
          float x = bf16(logits[i]);
          if (old || i % 4 < 2)
            x = x < 0 ? x * s.repetition : x / s.repetition;
          all[n++] = (qd_candidate){x - (old ? s.presence : 0), i};
        }
        allowed[V / 32] |= UINT32_MAX << (V % 32); // unused bits past the row
        qsort(all, n, sizeof *all, descending);
        if (s.top_k && s.top_k < n)
          n = s.top_k;
        double w[V], sum = 0, mass = 0;
        for (uint32_t i = 0; i < n; ++i)
          sum += w[i] = exp((double)(all[i].logit - all[0].logit) / s.temperature);
        while (keep < n && mass < sum * s.top_p && w[keep] >= s.min_p)
          mass += w[keep++];
        qd_target_row row = {.sample = &s, .vocab = V, .logits = logits, .seen = seen,
                             .intra = intra, .intra_n = 3, .c = candidates, .probs = probs,
                             .allowed = allowed, .prompt = s.repetition > 1 ? prompt : NULL};
        for (unsigned j = 0; j < 101; ++j) {
          double u = (j + .3713) / 101, rest = u * mass;
          uint32_t i = 0;
          while (i + 1 < keep && (rest -= w[i]) >= 0)
            ++i;
          assert(qd_target_pick(row, NULL, u, 0) == all[i].id);
          ++drawn;
        }
      }
  const uint32_t none[V / 32 + 1] = {0};
  qd_sampling s = {.temperature = 1, .top_p = 1};
  qd_target_row row = {.sample = &s, .vocab = V, .logits = logits, .seen = seen,
                       .c = candidates, .probs = probs, .allowed = none};
  assert(qd_target_pick(row, NULL, .5, 0) == V);
  printf("%u draws among allowed IDs matched the full-sort oracle\n", drawn);
}

// Lets even IDs follow an even number of others and odd IDs an odd number.
typedef struct {
  uint32_t taken, masks, bits[VOCAB / 32 + 1];
} turns;
static int turns_accept(void *context, uint32_t id) {
  turns *t = context;
  if ((id ^ t->taken) & 1)
    return 0;
  ++t->taken;
  return 1;
}
static const uint32_t *turns_mask(void *context, uint32_t vocab) {
  turns *t = context;
  assert(vocab == VOCAB);
  memset(t->bits, t->taken & 1 ? 0xaa : 0x55, sizeof t->bits);
  ++t->masks;
  return t->bits;
}

// A block of three rows whose largest logits are at the IDs in best, which
// the rows' own order of even and odd IDs may refuse.
static void hold_blocks(qd_decoder *d) {
  static turns t;
  const qd_constraint c = {&t, turns_accept, turns_mask};
  const uint32_t stops[] = {500};
  assert(!qd_decoder_stream(d, NULL, NULL, stops, 1));
  d->constraint = &c;
  d->batch_scores[3] = 4;
  d->sample = (qd_sampling){.temperature = 1, .top_k = 1, .top_p = 1, .seed = 3};
  memset(seen, 0, sizeof seen);
  const struct {
    uint32_t best[3], second[3], guesses[2], want[3], rows, masks;
  } cases[] = {
      {{10, 21, 30}, {11, 20, 31}, {10, 21}, {10, 21, 30}, 3, 0}, // nothing to change
      {{10, 20, 30}, {11, 21, 31}, {10, 20}, {10, 21}, 2, 1},     // a broken guess ends it
      {{10, 20, 30}, {11, 21, 31}, {10, 21}, {10, 21, 30}, 3, 1}, // the new pick is the guess
      {{11, 21, 30}, {10, 20, 31}, {11, 21}, {10}, 1, 1},         // broken at once
      {{500, 21, 30}, {10, 20, 31}, {500, 21}, {500}, 1, 0},      // a stop ID ends it
      {{10, 21, 31}, {11, 20, 30}, {10, 21}, {10, 21, 30}, 3, 1}, // the row after the guesses
  };
  for (unsigned i = 0; i < sizeof cases / sizeof *cases; ++i)
    for (d->sampling = 0; d->sampling < 2; ++d->sampling) {
      uint32_t verified[3];
      for (uint32_t r = 0; r < 3; ++r) {
        uint16_t *row = block + (size_t)r * VOCAB;
        for (uint32_t id = 0; id < VOCAB; ++id)
          row[id] = pack(-4);
        row[cases[i].best[r]] = pack(3);
        row[cases[i].second[r]] = pack(2);
        verified[r] = cases[i].best[r]; // the GPU's greedy picks
        for (uint32_t k = 0; k < 64; ++k) // and its shortlist
          scores[r * 64 + k] = k > 1 ? -4 : 3 - (float)k, ids[r * 64 + k] = 1000 + k;
        ids[r * 64] = cases[i].best[r];
        ids[r * 64 + 1] = cases[i].second[r];
      }
      t.taken = t.masks = 0;
      assert(!(d->sampling ? sampled_rows(d, 2, 0, 1, cases[i].guesses, verified)
                           : hold_rows(d, 2, 0, cases[i].guesses, verified)));
      assert(t.taken == cases[i].rows && t.masks == cases[i].masks);
      assert(!memcmp(verified, cases[i].want, cases[i].rows * sizeof *verified));
    }
  // Two rows leave no first logits to pick from, and a row may offer nothing.
  uint32_t verified[2] = {1, 1};
  assert(hold_rows(d, 1, 0, cases[0].guesses, verified) < 0);
  d->sampling = 0;
  t.taken = 0;
  assert(qd_decoder_hold(d, 1, NULL, 0) == VOCAB);
  d->constraint = NULL;
  assert(qd_decoder_hold(d, 1, NULL, 0) == 1);
  assert(!qd_decoder_stream(d, NULL, NULL, NULL, 0));
  d->sampling = 1;
  puts("constrained blocks: greedy and sampled picks replaced where refused");
}

// All 64 GPU winners are prompt IDs. With repetition alone, each
// accepted ID must also fall behind the next one in the block.
static void repeat_blocks(qd_decoder *d) {
  uint32_t input[65], guesses[] = {64, 65}, verified[3];
  d->sample = (qd_sampling){.temperature = 1, .top_k = 1, .repetition = 2};
  d->batch_scores[3] = 4;
  assert(!qd_use_shortlist(&d->sample));
  uniform(0);
  for (uint32_t i = 0; i < 64; ++i) {
    input[i] = i;
    logits[i] = pack(4);
    ids[i] = i;
    scores[i] = 4;
  }
  input[64] = 0; // a repeated prompt ID counts once
  logits[64] = pack(3);
  logits[65] = pack(2.75f);
  logits[66] = pack(2.5f);
  for (unsigned r = 0; r < 3; ++r)
    memcpy(block + r * VOCAB, logits, sizeof logits);
  d->prompt_seen = qd_target_begin(seen, VOCAB, &d->sample, input, 65);
  assert(qd_decoder_draw(d, logits, 0) == 64);
  assert(!sampled_rows(d, 2, 0, 1, guesses, verified));
  assert(verified[0] == 64 && verified[1] == 65 && verified[2] == 66);
  assert(!seen[8]); // tentative history is local to verification
  guesses[0] = 66;
  verified[1] = VOCAB;
  assert(!sampled_rows(d, 2, 0, 1, guesses, verified));
  assert(verified[0] == 64 && verified[1] == VOCAB && !seen[8]);
  qd_decoder_seen(d, 64);
  assert(qd_decoder_draw(d, logits, 1) == 65);
  // A token in both histories gets the factor only once.
  qd_decoder_seen(d, 0);
  logits[0] = pack(6);
  d->sample.presence = .125f;
  assert(qd_decoder_draw(d, logits, 2) == 0);
  d->sample.repetition = 1;
  d->prompt_seen = qd_target_begin(seen, VOCAB, &d->sample, input, 65);
  assert(!d->prompt_seen && !seen[0] && !seen[8] && qd_use_shortlist(&d->sample));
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
  qd_target_row reference = row;
  reference.c = sorted;
  reference.probs = w;
  uint32_t n = qd_target_dist(reference);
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
  qd_target_row sample = {.sample = &d->sample, .vocab = VOCAB, .logits = logits, .seen = seen,
                          .values = scores, .ids = ids, .c = candidates, .probs = probs};
  uint32_t n;
  uniform(0);
  d->sample.top_k = 0;
  n = qd_target_dist(sample);
  printf("unrestricted support: %u (expected %u)\n", n, VOCAB);
  assert(winner == VOCAB - 1 && n == VOCAB);
  assert(probs[0] == 1.0 / VOCAB && probs[n - 1] == probs[0]);

  // A long low-probability tail changes the nucleus even with a 13-logit gap.
  uniform(-13);
  logits[0] = pack(0);
  scores[0] = 0;
  d->sample.top_p = .8f;
  n = qd_target_dist(sample);
  double mass = 1 + (VOCAB - 1) * exp(-13.);
  uint32_t nucleus = 1 + (uint32_t)ceil((d->sample.top_p * mass - 1) / exp(-13.));
  assert(n == nucleus && candidates[n - 1].id == n - 1);
  d->sample.min_p = .01f;
  n = qd_target_dist(sample);
  assert(n == 1 && fabs(probs[0] - 1) < 1e-10);

  // The known nucleus fits, even at the maximum possible tail mass.
  // Without proof, a missing full row must fail instead of silently clipping.
  d->sample = (qd_sampling){.temperature = 1, .top_p = .85f, .top_k = 100};
  sample.logits = NULL;
  assert(qd_target_dist(sample) == 1);
  d->sample.top_k = 0;
  assert(!qd_target_dist(sample));

  // Penalizing the old best can promote the 65th candidate. Break ties by ID.
  uniform(-1);
  uint32_t within[] = {0};
  sample.logits = logits;
  sample.intra = within;
  sample.intra_n = 1;
  d->sample = (qd_sampling){.temperature = 1, .top_k = 64, .presence = 2};
  n = qd_target_dist(sample);
  assert(n == 64 && candidates[0].id == 1 && candidates[63].id == 64);

  // A negative penalty can promote a token missing from the GPU shortlist.
  d->sample.top_k = 1;
  d->sample.presence = -2;
  within[0] = VOCAB - 1;
  n = qd_target_dist(sample);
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
  compare_filters(0);
  compare_filters(1.25f);
  compare_groups(0);
  compare_groups(1.125f);
  compare_allowed();
  hold_blocks(d);
  repeat_blocks(d);
  free(d);
  puts("Qwen4 sampler passed");
}
