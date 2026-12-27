// Includes the sampler source to reach its static exact-sum helper.
#include "../src/logit_sampler.c"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static uint64_t test_rng = 0x9e3779b97f4a7c15ull;
static double test_uniform(void) { return qs_uniform(&test_rng); }

// add_repeat must equal n sequential adds with the same early stop,
// including halfway roundings, binade crossings and stops inside a run.
static uint32_t naive_repeat(double *acc, double p, uint32_t n, double stop,
                             int strict) {
  uint32_t done = 0;
  while (done < n) {
    *acc += p;
    ++done;
    if (strict ? *acc > stop : *acc >= stop)
      break;
  }
  return done;
}

static void exact_repeat(void) {
  const double ulp1 = 0x1p-52;
  const double fixed[][2] = {
      {1, ulp1 / 2},         {1, ulp1 * 1.5},       {1, ulp1 * 2.5},
      {1 + ulp1, ulp1 / 2},  {0.75, 0x1p-54 * 3},   {0, 0.25},
      {0x1p-1000, 0x1p-1010}, {1, 1e-300},          {1, 0.999999},
      {0.5, 0x1p-60},         {1 - ulp1 / 2, ulp1 / 4},
  };
  for (size_t i = 0; i < sizeof fixed / sizeof *fixed; ++i)
    for (int strict = 0; strict < 2; ++strict) {
      double a = fixed[i][0], b = a, p = fixed[i][1];
      uint32_t n = 100000;
      double stop = strict ? INFINITY : a + n * p * .6;
      if (a >= stop)
        continue; // the caller never starts at the stop
      uint32_t x = qs_add_repeat(&a, p, n, stop, strict),
               y = naive_repeat(&b, p, n, stop, strict);
      assert(x == y && a == b);
    }
  size_t adds = 0;
  for (int trial = 0; trial < 4000 && adds < 40000000; ++trial) {
    double a = trial % 7 ? test_uniform() * ldexp(1, (int)(test_uniform() * 40) - 20) : 0;
    double p = exp(-test_uniform() * (trial % 3 ? 30 : 700));
    if (trial % 11 == 0) // a value with few significant bits: many ties
      p = ldexp(floor(test_uniform() * 8) + 1, -(int)(test_uniform() * 60));
    uint32_t n = (uint32_t)(test_uniform() * (trial % 5 ? 2000 : 200000)) + 1;
    int strict = trial & 1;
    double stop = trial % 4 == 0 ? INFINITY : a + test_uniform() * n * p * 1.2;
    if (!(strict ? a > stop : a >= stop)) {
      double b = a;
      uint32_t x = qs_add_repeat(&a, p, n, stop, strict),
               y = naive_repeat(&b, p, n, stop, strict);
      assert(x == y && a == b);
      adds += y;
    }
  }
}

// Use the per-ID path even for small top-k. A full mask alone now uses
// the same bounded heap as an unrestricted draw.
static int64_t full_draw(qs_sampler *s, const uint16_t *row, const uint32_t *mask) {
  const qd_engine_sampling *o = &s->options;
  qs_params p = {o->temperature, o->top_k, o->top_p != 0 ? o->top_p : 1, 1, 0};
  return sample(s, row, mask, &p, NULL, 0, &s->rng, 1);
}

// Check a sparse and a dense mask against an independent walk over every
// ID. Mark rejected entries as NaN for the full-scan stream oracle.
static void masked_stream(void) {
  enum { V = 8195 };
  const uint32_t limits[] = {0, 1, 7, 20, 64, 256, 257};
  uint16_t row[V], reference[V];
  uint32_t masks[(V + 31) / 32], all[(V + 31) / 32];
  memset(all, 0xff, sizeof all);
  qs_sampler *fast = NULL, *slow = NULL;
  uint32_t state = 75;
  for (unsigned k = 0; k < sizeof limits / sizeof *limits; ++k) {
    for (unsigned variant = 0; variant < 3; ++variant) {
      qd_engine_sampling options = {.temperature = variant == 2 ? .7f : 1,
                                    .top_k = limits[k], .top_p = variant == 1 ? 1 : .95f,
                                    .min_p = variant == 2 ? .1f : 0,
                                    .presence = variant == 0 ? -.5f : 1.f,
                                    .repetition = 1.1f, .seed = 12345};
      assert(!qs_begin(&fast, V, &options, NULL, 0) && !qs_begin(&slow, V, &options, NULL, 0));
      for (unsigned trial = 0; trial < 64; ++trial) {
        for (unsigned j = 0; j < sizeof masks / sizeof *masks; ++j) {
          state = state * 1664525u + 1013904223u;
          switch (trial % 6) {
          case 0: masks[j] = 0; break;
          case 1: masks[j] = j == 0 || j > V / 32 - 3 ? state : 0; break;
          case 2: masks[j] = 1u << (j % 32); break;
          case 3: masks[j] = UINT32_MAX; break;
          case 4: masks[j] = j & 1 ? state : 0; break;
          default: masks[j] = state; break;
          }
        }
        masks[V / 32] |= 0xfffffff8u; // the last 29 bits are outside the row
        float peak = -INFINITY;
        uint32_t best = V;
        for (uint32_t i = 0; i < V; ++i) {
          state = state * 1664525u + 1013904223u;
          switch (trial % 5) {
          case 0: row[i] = (uint16_t)(state >> 16); break;
          case 1: row[i] = i % 2 ? 0x8000 : 0; break;
          case 2: row[i] = (uint16_t)(0xbe00 + state % 512); break;
          case 3: row[i] = i % 3 ? 0x7fc0 : 0x7f80; break;
          default: row[i] = (uint16_t)(0x3f00 + state % 10); break;
          }
          reference[i] = masks[i / 32] >> (i % 32) & 1u ? row[i] : 0x7fc0;
          float value = bf16(reference[i]);
          if (isfinite(value) && value > peak) {
            peak = value;
            best = i;
          }
        }
        assert(qs_best(row, V, masks) == best);
        int64_t got = qs_draw(fast, row, masks);
        assert(got == full_draw(slow, reference, all));
        assert(qs_rng(fast) == qs_rng(slow));
        if (got >= 0) {
          qs_record(fast, (uint32_t)got);
          qs_record(slow, (uint32_t)got);
        }
      }
    }
  }
  qs_close(fast);
  qs_close(slow);
}

// Compare complete sequences, including ties across raw BF16 values,
// penalties and the top-p boundary.
static void large_stream(void) {
  enum { N = 8193 };
  uint16_t row[N];
  uint32_t mask[(N + 31) / 32];
  memset(mask, 0xff, sizeof mask);
  const uint16_t ties[] = {0x3f80, 0x0000, 0x8000, 0xbf80, 0x4000, 0x7fc0,
                           0xff80, 0x7f80, 0x0001, 0x8001, 0xc480, 0x3f00};
  const qd_engine_sampling cases[] = {
      {.temperature = 1, .top_p = .95f, .top_k = 64, .seed = 20261218},
      {.temperature = 1, .top_p = 1, .top_k = 1, .seed = 20261218},
      {.temperature = 1, .top_k = 256, .seed = 707},
      {.temperature = 1, .top_k = 63, .min_p = 0.1f, .seed = 601},
      {.temperature = .7f, .top_p = .95f, .seed = 42},
      {.temperature = 1, .top_p = .3f, .presence = 1, .seed = 314},
      {.temperature = 2, .top_p = .999999f, .min_p = .1f, .presence = -.5f},
      {.temperature = .001f, .top_p = .1f, .min_p = 1, .presence = 2},
      {.temperature = 1e30f, .top_p = .51f, .presence = -1},
      {.temperature = 1e-30f, .top_p = .95f},
      // Streamed top-k with temperature and a nonnegative presence penalty.
      {.temperature = .6f, .top_k = 20, .top_p = .95f, .presence = 1.5f, .seed = 9},
      {.temperature = .6f, .top_k = 20, .top_p = .95f, .seed = 10},
      {.temperature = 1e-30f, .top_k = 7, .seed = 11},
      {.temperature = 1e30f, .top_k = 40, .top_p = .8f, .presence = .5f, .min_p = .1f},
      {.temperature = .001f, .top_k = 256, .presence = 2, .seed = 12},
      {.temperature = 2, .top_k = 33, .top_p = 1, .presence = 1e37f, .seed = 13},
      {.temperature = .5f, .top_k = 16, .presence = -.25f, .seed = 14},
      {.temperature = .5f, .top_k = 64, .presence = -2, .top_p = .95f, .seed = 12},
      {.temperature = .6f, .top_k = 1, .presence = -2, .repetition = 1.125f, .seed = 30},
      {.temperature = 3, .top_k = 20, .presence = -1e37f, .repetition = 1e10f, .seed = 31},
      // Unfiltered rows and large top-k use the memoized exp.
      {.temperature = 1, .top_p = 1, .seed = 15},
      {.temperature = .7f, .top_p = 1, .presence = .5f, .seed = 16},
      {.temperature = 3, .min_p = .2f, .presence = -1, .seed = 17},
      {.temperature = 1e-30f, .presence = 1, .seed = 18},
      {.temperature = 1, .top_k = 5000, .top_p = .9f, .seed = 19},
      {.temperature = .8f, .top_k = 4100, .presence = 1, .seed = 20},
      // Repetition alone, then with presence, on every path.
      {.temperature = .1f, .top_k = 50, .repetition = 1.1f, .seed = 21},
      {.temperature = .7f, .top_p = .95f, .repetition = 1.3f, .seed = 22},
      {.temperature = 1, .top_p = 1, .repetition = 2, .seed = 23},
      {.temperature = 1, .top_k = 4100, .top_p = .9f, .repetition = 1.1f, .seed = 24},
      {.temperature = 1, .top_k = 50, .repetition = 1.1f, .presence = .5f, .seed = 25},
      {.temperature = .7f, .top_p = .95f, .repetition = 1.1f, .presence = .5f, .seed = 26},
      {.temperature = 1, .top_p = 1, .repetition = 1.1f, .presence = -.5f, .seed = 27},
  };
  uint32_t prompt[N / 5 + 1], prompt_count = 0;
  for (uint32_t id = 0; id < N; id += 5)
    prompt[prompt_count++] = id;
  qs_sampler *fast = NULL, *ref = NULL;
  for (size_t j = 0; j < sizeof cases / sizeof *cases; ++j) {
    assert(!qs_begin(&fast, N, &cases[j], prompt, prompt_count) &&
           !qs_begin(&ref, N, &cases[j], prompt, prompt_count));
    for (uint32_t id = 1; id < N; id += 3) {
      qs_record(fast, id);
      qs_record(ref, id);
    }
    for (uint32_t step = 0; step < 40; ++step) {
      for (uint32_t id = 0; id < N; ++id) {
        uint32_t t = id * 3917u + step * 8191u;
        switch (step % 5) {
        case 0: row[id] = 0x7fc0; break; // invalid rows must not advance the RNG
        case 1: row[id] = ties[t % (sizeof ties / sizeof *ties)]; break;
        case 2: row[id] = (uint16_t)t; break;
        case 3: row[id] = (uint16_t)(0x3b00u + t % 2048u); break;
        default: row[id] = (id & 1u) ? 0x8000 : 0; break;
        }
      }
      int64_t a = qs_draw(fast, row, NULL);
      int64_t b = full_draw(ref, row, mask);
      assert(a == b);
      if (step % 5 == 0)
        assert(a < 0);
      if (a >= 0) {
        qs_record(fast, (uint32_t)a);
        qs_record(ref, (uint32_t)b);
      }
    }
  }
  qs_close(fast);
  qs_close(ref);
}

// Every skip decision must bound even the largest possible presence
// boost, including negative logits, signed zero and rounded endpoints.
static void check_bonus(void) {
  const float temps[] = {.01f, .6f, 1, 1.25f, 1e30f};
  const float bonuses[] = {0, .1f, .5f, 3.5f, 1e35f};
  const uint16_t hints[] = {0, 0x1, 0x3b80, 0x3f00, 0x41a1, 0x7f7f, 0x8000, 0xc200};
  for (size_t t = 0; t < sizeof temps / sizeof *temps; ++t)
    for (size_t k = 0; k < sizeof bonuses / sizeof *bonuses; ++k)
      for (size_t i = 0; i < sizeof hints / sizeof *hints; ++i) {
        float temp = temps[t], bonus = bonuses[k];
        float root = (bf16(hints[i]) + bonus) / temp;
        int limit = skip_limit(root, temp, hints[i], bonus);
        int expected = INT32_MIN;
        for (int code = 0; code <= 0x7f7f; ++code)
          if ((bf16((uint16_t)code) + bonus) / temp <= root)
            expected = code;
        assert(limit == expected);
      }
}

// Put all the mass immediately before, on and after a block boundary,
// with a partial last block and nonfinite entries between candidates.
static void check_prefixes(void) {
  enum { N = 4097 };
  uint16_t row[N];
  uint32_t ids[] = {0, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 4095, 4096};
  uint32_t all[(N + 31) / 32];
  memset(all, 0xff, sizeof all);
  qs_sampler *fast = NULL, *ref = NULL;
  qd_engine_sampling o = {.temperature = 1, .min_p = 1, .seed = 42};
  assert(!qs_begin(&fast, N, &o, NULL, 0) && !qs_begin(&ref, N, &o, NULL, 0));
  for (size_t i = 0; i < N; ++i)
    row[i] = 0x7fc0;
  assert(qs_draw(fast, row, NULL) < 0 && qs_rng(fast) == 42);
  for (size_t i = 0; i < sizeof ids / sizeof *ids; ++i) {
    row[ids[i]] = 0xc000;  // One valid negative value.
    assert(qs_draw(fast, row, NULL) == ids[i]);
    assert(full_draw(ref, row, all) == ids[i] && qs_rng(fast) == qs_rng(ref));
    row[ids[i]] = 0xff80;
  }
  for (size_t i = 0; i < N; ++i)
    row[i] = (uint16_t)(i & 1 ? 0x8000 : 0); // Equal masses.
  uint64_t seed = qs_rng(fast);
  fast->epoch = UINT32_MAX; // invalidate the masses from the single-ID draws
  for (unsigned step = 0; step < 256; ++step) {
    assert(qs_draw(fast, row, NULL) == (int64_t)(qs_uniform(&seed) * N));
    assert(qs_rng(fast) == seed);
  }
  qs_close(fast);
  qs_close(ref);
}

// Windowed sampling counts occurrences. A stream penalizes each ID only
// once. A draw from one must not read or clear the other one's history.
static void independent_history(void) {
  const uint16_t row[] = {0x4080, 0x3fc0}; // 4, 1.5
  uint32_t history[257] = {0};
  qs_sampler *s = NULL;
  qd_engine_sampling p = {.temperature = 1, .top_k = 1, .presence = 1, .repetition = 2};
  qs_params window = {.temperature = 1, .top_k = 1, .top_p = 1, .penalty = 2, .window = 257};
  uint64_t rng = 1;
  assert(!qs_begin(&s, 2, &p, history, 1));
  qs_record(s, 0);
  assert(qs_draw(s, row, NULL) == 1); // 4 / 2 - 1
  assert(qs_sample(s, row, NULL, &window, history, 1, &rng) == 0); // 4 / 2
  assert(qs_sample(s, row, NULL, &window, history, 257, &rng) == 1);
  assert(qs_draw(s, row, NULL) == 1);
  qs_close(s);
}

// Every BF16 pattern occurs in each scoring class. The same sampler is
// reused across changes in the number of classes and across both filters.
static void penalty_groups(void) {
  enum { N = 3 * 65536, PROMPT = 65536 };
  static uint16_t row[N];
  static uint32_t mask[N / 32], ids[2 * PROMPT];
  memset(mask, 0xff, sizeof mask);
  for (uint32_t i = 0; i < PROMPT; ++i) {
    row[3 * i] = row[3 * i + 1] = row[3 * i + 2] = (uint16_t)i;
    ids[i] = 3 * i + 1;
    ids[PROMPT + i] = 3 * i + 2;
  }
  const qd_engine_sampling cases[] = {
      {.temperature = 1e38f, .top_p = .95f, .seed = 108},
      {.temperature = 1e38f, .top_p = .875f, .presence = 1e37f, .repetition = 1.1f, .seed = 9},
      {.temperature = 1e38f, .top_p = 1, .presence = -1e37f, .repetition = 1.25f, .seed = 81},
      {.temperature = 1e38f, .top_p = 1, .repetition = 1.25f, .seed = 92},
      {.temperature = 1e38f, .top_p = .75f, .presence = -1e35f, .seed = 91},
      {.temperature = 1e38f, .top_p = .99f, .min_p = .01f, .presence = -1e35f,
       .repetition = 1.01f, .seed = 1},
      // The biggest adjusted score overflows before temperature scaling.
      // min_p then rejects every ID. Preserve the error and the seed.
      {.temperature = 1e38f, .top_p = .99f, .min_p = .01f, .presence = -1e37f,
       .repetition = 1.01f, .seed = 5},
  };
  qs_sampler *fast = NULL, *slow = NULL;
  size_t count = sizeof cases / sizeof *cases;
  for (size_t i = 0; i < count; ++i) {
    const qd_engine_sampling *p = &cases[i];
    assert(!qs_restore(&fast, N, p, p->seed, ids, PROMPT, PROMPT));
    assert(!qs_restore(&slow, N, p, p->seed, ids, PROMPT, PROMPT));
    for (int step = 0; step < 3; ++step) {
      int64_t actual = qs_draw(fast, row, NULL);
      assert(actual == full_draw(slow, row, mask) && qs_rng(fast) == qs_rng(slow));
      if (i + 1 == count) {
        assert(actual == -1 && qs_rng(fast) == p->seed);
        continue;
      }
      assert(actual >= 0);
      qs_record(fast, (uint32_t)actual);
      qs_record(slow, (uint32_t)actual);
    }
  }
  qs_close(fast);
  qs_close(slow);
}

// A three-way tie across banks. All adjusted logits are exactly 1, so
// top-p must keep the first half of the IDs in their original order.
static void tied_penalties(void) {
  enum { N = 9216 };
  uint16_t row[N];
  uint32_t ids[N];
  for (uint32_t j = 0; j < N / 3; ++j) {
    row[j * 3] = 0x4080;     // 4 / 2 - 1, in both prompt and reply
    row[j * 3 + 1] = 0x4000; // 2 / 2, only in prompt
    row[j * 3 + 2] = 0x3f80; // unseen
    ids[2 * j] = ids[2 * N / 3 + j] = 3 * j;
    ids[2 * j + 1] = 3 * j + 1;
  }
  qd_engine_sampling p = {.temperature = 1, .top_p = .5f, .min_p = 1, .presence = 1,
                          .repetition = 2, .seed = 912};
  uint64_t rng = p.seed;
  qs_sampler *s = NULL;
  assert(!qs_restore(&s, N, &p, rng, ids, 2 * N / 3, N / 3));
  for (int i = 0; i < 256; ++i) {
    assert(qs_draw(s, row, NULL) == (int64_t)(qs_uniform(&rng) * (N / 2)));
    assert(qs_rng(s) == rng);
  }
  qs_close(s);
}

// Exercise every BF16 bit pattern with and without a prior occurrence.
static void all_keys(void) {
  enum { N = 2 * 65536 };
  static uint16_t row[N];
  static uint32_t mask[N / 32];
  memset(mask, 0xff, sizeof mask);
  qs_sampler *fast = NULL, *ref = NULL;
  qd_engine_sampling p = {.temperature = 1e38f, .presence = 1e37f,
                          .top_p = .875f, .seed = 2049};
  assert(!qs_begin(&fast, N, &p, NULL, 0) && !qs_begin(&ref, N, &p, NULL, 0));
  for (uint32_t id = 0; id < N; ++id) {
    row[id] = (uint16_t)(id / 2);
    if (id & 1u) {
      qs_record(fast, id);
      qs_record(ref, id);
    }
  }
  for (int step = 0; step < 4; ++step) {
    int64_t result = qs_draw(fast, row, NULL);
    assert(result >= 0 && result == full_draw(ref, row, mask));
  }
  qs_close(fast);
  qs_close(ref);
}

// Exercise a heap that fills late, never fills, or has exactly k finite
// entries. With top_p=1, preserving the reference heap order is observable.
static void sparse_stream(void) {
  enum { N = 4127 };
  uint16_t row[N];
  uint32_t allowed[(N + 31) / 32];
  memset(allowed, 0xff, sizeof allowed);
  qs_sampler *fast = NULL, *ref = NULL;
  for (unsigned variant = 0; variant < 3; ++variant)
  for (uint32_t k = 1; k <= 256; k *= 2) {
    for (unsigned cutoff = 0; cutoff < 2; ++cutoff) {
      const float temperature[] = {1, .6f, 1.7f}, presence[] = {0, 0, .75f};
      qd_engine_sampling opts = {.temperature = temperature[variant], .top_k = k,
                                 .top_p = cutoff ? .95f : 1.0f,
                                 .presence = presence[variant], .seed = 13};
      assert(!qs_begin(&fast, N, &opts, NULL, 0) && !qs_begin(&ref, N, &opts, NULL, 0));
      for (uint32_t id = N - 1; id > N / 2; id -= 22) {
        qs_record(fast, id);
        qs_record(ref, id);
      }
      for (unsigned step = 0; step < 64; ++step) {
        uint32_t finite = k - 1 + step % 4;
        for (uint32_t i = 0; i < N; ++i)
          row[i] = (i & 1) ? 0x7fc0 : 0xff80;
        for (uint32_t i = 0; i < finite; ++i)
          row[N - 1 - i * 11] = (uint16_t)((step & 4 ? 0xbc00 : 0x3c00) + i % 7);
        if (step & 8)
          for (uint32_t i = 0; i < N / 4; ++i)
            row[i] = (i & 1) ? 0x8000 : 0x0000;
        if (step & 16)
          row[N - 1] = 0x4000;
        assert(qs_draw(fast, row, NULL) == full_draw(ref, row, allowed));
      }
    }
  }
  qs_close(fast);
  qs_close(ref);
}

// Logits 4, 3.75, -1 and -1.25 for IDs 0 to 3, with ID 0 in the prompt.
static void repetition(void) {
  const uint16_t row[] = {0x4080, 0x4070, 0xbf80, 0xbfa0};
  const uint32_t ids[] = {0, 9, 1, 2}; // the prompt (9 is out of range), then a reply
  qs_sampler *s = NULL;
  qd_engine_sampling p = {.temperature = 1, .top_k = 1};
  assert(!qs_begin(&s, 4, &p, ids, 2) && qs_draw(s, row, NULL) == 0);
  p.presence = 1; // counts the reply only
  assert(!qs_begin(&s, 4, &p, ids, 2) && qs_draw(s, row, NULL) == 0);
  p.presence = 0;
  p.repetition = 1.1f; // 4 / 1.1 = 3.64
  assert(!qs_begin(&s, 4, &p, ids, 2) && qs_draw(s, row, NULL) == 1);
  qs_record(s, 1); // 3.75 / 1.1 = 3.41
  assert(qs_draw(s, row, NULL) == 0);
  qs_record(s, 0); // applies once, however often an ID occurs
  assert(qs_draw(s, row, NULL) == 0);
  uint32_t low = 12; // a negative logit is multiplied: -1 becomes -1.3
  p.repetition = 1.3f;
  assert(!qs_begin(&s, 4, &p, ids, 2) && qs_draw(s, row, &low) == 2);
  qs_record(s, 2);
  assert(qs_draw(s, row, &low) == 3);
  assert(!qs_restore(&s, 4, &p, 0, ids, 2, 2)); // 0, 1 and 2 have occurred
  assert(qs_draw(s, row, NULL) == 0 && qs_draw(s, row, &low) == 3);
  p.presence = 1; // 4 / 1.3 = 3.08 for the prompt, 3.75 / 1.3 - 1 = 1.88 for the reply
  uint32_t top = 3;
  assert(!qs_restore(&s, 4, &p, 0, ids, 2, 2) && qs_draw(s, row, &top) == 0);
  p.repetition = .9f;
  assert(qs_begin(&s, 4, &p, ids, 2) < 0);
  p.repetition = INFINITY;
  assert(qs_begin(&s, 4, &p, ids, 2) < 0);
  p.repetition = 1;
  assert(qs_begin(&s, 4, &p, NULL, 2) < 0);
  qs_close(s);
}

// Lets the ID after n others be one with the same remainder by 5 as n.
typedef struct {
  uint32_t taken, masks, bits;
} fives;
static int fives_accept(void *context, uint32_t id) {
  fives *f = context;
  if (id % 5 != f->taken % 5)
    return 0;
  ++f->taken;
  return 1;
}
static const uint32_t *fives_mask(void *context, uint32_t vocab) {
  fives *f = context;
  f->bits = 0;
  for (uint32_t id = f->taken % 5; id < vocab; id += 5)
    f->bits |= 1u << id;
  ++f->masks;
  return &f->bits;
}

// Logits 0 to 2.75 for IDs 0 to 11 in a mixed order, then two unusable ones.
static void constrained(void) {
  enum { V = 14 };
  uint16_t row[V];
  float value[V];
  for (uint32_t id = 0; id < V; ++id) {
    value[id] = id < 12 ? (float)(id * 7 % 12) * .25f : -INFINITY;
    uint32_t bits;
    memcpy(&bits, &value[id], sizeof bits);
    row[id] = (uint16_t)(bits >> 16);
  }
  row[13] = 0x7fc0;
  fives f = {0};
  const qd_constraint c = {&f, fives_accept, fives_mask};
  assert(qs_hold(NULL, 3, row, V, NULL) == 3);
  // Greedy: ID 5 has the largest logit. It may stand where it fits.
  assert(qs_hold(&c, 5, row, V, NULL) == 5 && f.taken == 1 && !f.masks);
  assert(qs_hold(&c, 5, row, V, NULL) == 1 && f.taken == 2 && f.masks == 1); // of 1, 6 and 11
  uint32_t none = 0, dead = 3u << 12;
  assert(qs_best(row, V, &none) == V && qs_best(row, V, &dead) == V);
  // Without logits, or for an ID that is no pick, there is nothing to hold.
  assert(qs_hold(&c, 5, NULL, V, NULL) == V && qs_hold(&c, V, row, V, NULL) == V);
  // Sampled: the draws have the probabilities of the allowed IDs alone.
  qs_sampler *s = NULL;
  qd_engine_sampling p = {.temperature = .8f, .seed = 5};
  assert(!qs_begin(&s, V, &p, NULL, 0));
  enum { DRAWS = 200000 };
  uint32_t count[V] = {0};
  for (uint32_t i = 0; i < DRAWS; ++i) {
    f.taken = 2;
    int64_t id = qs_draw(s, row, NULL);
    assert(id >= 0);
    ++count[qs_hold(&c, (uint32_t)id, row, V, s)];
    assert(f.taken == 3);
  }
  double sum = 0;
  for (uint32_t id = 2; id < 12; id += 5)
    sum += exp(value[id] / .8);
  for (uint32_t id = 0; id < V; ++id) {
    double want = id < 12 && id % 5 == 2 ? exp(value[id] / .8) / sum : 0;
    assert(fabs((double)count[id] / DRAWS - want) <= 5 * sqrt(want * (1 - want) / DRAWS));
  }
  qs_close(s);
}

int main(void) {
  repetition();
  constrained();
  exact_repeat();
  sparse_stream();
  masked_stream();
  all_keys();
  check_bonus();
  check_prefixes();
  independent_history();
  tied_penalties();
  penalty_groups();
  large_stream();
  const uint16_t logits[] = {0x3f80, 0x4000, 0x4000, 0xff80, 0x7fc0}; // 1,2,2,-inf,nan
  uint32_t allowed = 5;
  qs_sampler *s = NULL;
  qd_engine_sampling p = {.temperature = 1, .top_k = 1, .presence = 2};
  assert(!qs_begin(&s, 5, &p, NULL, 0));
  assert(qs_draw(s, logits, NULL) == 1);
  qs_record(s, 1);
  assert(qs_draw(s, logits, NULL) == 2);
  qs_record(s, 2);
  qs_record(s, 2);
  assert(qs_draw(s, logits, NULL) == 0);
  assert(!qs_begin(&s, 5, &p, NULL, 0));
  assert(qs_draw(s, logits, &allowed) == 2);
  p.top_k = 0;
  p.min_p = .5f;
  int64_t sequence[1000];
  for (int run = 0; run < 2; ++run) {
    assert(!qs_begin(&s, 5, &p, NULL, 0));
    int ones = 0;
    for (int i = 0; i < 1000; ++i) {
      int64_t x = qs_draw(s, logits, NULL);
      assert(x == 1 || x == 2);
      ones += x == 1;
      if (!run)
        sequence[i] = x;
      else
        assert(x == sequence[i]);
    }
    assert(ones > 440 && ones < 560);
  }
  p.min_p = 0;
  p.top_p = .25f;
  assert(!qs_begin(&s, 5, &p, NULL, 0));
  for (int i = 0; i < 100; ++i)
    assert(qs_draw(s, logits, NULL) == 1);
  allowed = 24;
  assert(qs_draw(s, logits, &allowed) < 0);
  p.temperature = NAN;
  assert(qs_begin(&s, 5, &p, NULL, 0) < 0);
  qs_close(s);
  puts("Stream sampling: masks, constraints, penalties, seed replay, top-k/p, min-p and invalid rows passed");
}
