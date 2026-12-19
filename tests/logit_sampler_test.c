#include "../src/logit_sampler.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

// The all-ones mask runs the per-ID sorter with the same distribution as
// the unrestricted draw. Compare complete sequences, including ties across
// raw BF16 values, penalties and the top-p boundary.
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
  };
  qs_sampler *fast = NULL, *ref = NULL;
  for (size_t j = 0; j < sizeof cases / sizeof *cases; ++j) {
    assert(!qs_begin(&fast, N, &cases[j]) && !qs_begin(&ref, N, &cases[j]));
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
      int64_t b = qs_draw(ref, row, mask);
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

// Exercise every BF16 bit pattern with and without a prior occurrence.
static void all_keys(void) {
  enum { N = 2 * 65536 };
  static uint16_t row[N];
  static uint32_t mask[N / 32];
  memset(mask, 0xff, sizeof mask);
  qs_sampler *fast = NULL, *ref = NULL;
  qd_engine_sampling p = {.temperature = 1e38f, .presence = 1e37f,
                          .top_p = .875f, .seed = 2049};
  assert(!qs_begin(&fast, N, &p) && !qs_begin(&ref, N, &p));
  for (uint32_t id = 0; id < N; ++id) {
    row[id] = (uint16_t)(id / 2);
    if (id & 1u) {
      qs_record(fast, id);
      qs_record(ref, id);
    }
  }
  for (int step = 0; step < 4; ++step) {
    int64_t result = qs_draw(fast, row, NULL);
    assert(result >= 0 && result == qs_draw(ref, row, mask));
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
  for (uint32_t k = 1; k <= 256; k *= 2) {
    for (unsigned cutoff = 0; cutoff < 2; ++cutoff) {
      qd_engine_sampling opts = {.temperature = 1, .top_k = k,
                                 .top_p = cutoff ? .95f : 1.0f, .seed = 13};
      assert(!qs_begin(&fast, N, &opts) && !qs_begin(&ref, N, &opts));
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
        assert(qs_draw(fast, row, NULL) == qs_draw(ref, row, allowed));
      }
    }
  }
  qs_close(fast);
  qs_close(ref);
}

int main(void) {
  sparse_stream();
  all_keys();
  large_stream();
  const uint16_t logits[] = {0x3f80, 0x4000, 0x4000, 0xff80, 0x7fc0}; // 1,2,2,-inf,nan
  uint32_t allowed = 5;
  qs_sampler *s = NULL;
  qd_engine_sampling p = {.temperature = 1, .top_k = 1, .presence = 2};
  assert(!qs_begin(&s, 5, &p));
  assert(qs_draw(s, logits, NULL) == 1);
  qs_record(s, 1);
  assert(qs_draw(s, logits, NULL) == 2);
  qs_record(s, 2);
  qs_record(s, 2);
  assert(qs_draw(s, logits, NULL) == 0);
  assert(!qs_begin(&s, 5, &p));
  assert(qs_draw(s, logits, &allowed) == 2);
  p.top_k = 0;
  p.min_p = .5f;
  int64_t sequence[1000];
  for (int run = 0; run < 2; ++run) {
    assert(!qs_begin(&s, 5, &p));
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
  assert(!qs_begin(&s, 5, &p));
  for (int i = 0; i < 100; ++i)
    assert(qs_draw(s, logits, NULL) == 1);
  allowed = 24;
  assert(qs_draw(s, logits, &allowed) < 0);
  p.temperature = NAN;
  assert(qs_begin(&s, 5, &p) < 0);
  qs_close(s);
  puts("Stream sampling: masks, penalties, seed replay, top-k/p, min-p and invalid rows passed");
}
