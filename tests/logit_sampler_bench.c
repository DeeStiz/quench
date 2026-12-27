// Single-threaded CPU microbenchmark for the stream sampler (qs_draw) at
// real vocabulary sizes. Prints the fastest 40-draw set's ns per draw, the
// mean, and an FNV-1a hash of every drawn ID so that two builds can be
// compared for identical output.
//
//   build/logit_sampler_bench [draws] [--penalties|--full]
// Both switches start from 4,096 prompt IDs. --penalties combines the
// two penalties. --full covers ID-order draws and top-k controls.
#include "../src/logit_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ROWS = 8 };

static uint64_t lcg = 0x243f6a8885a308d3ull;
static double next_uniform(void) {
  lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
  return (double)(lcg >> 11) * 0x1.0p-53;
}

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// Roughly LM-shaped: a broad Gaussian body and a handful of peaks.
static void fill(uint16_t *row, uint32_t vocab) {
  for (uint32_t i = 0; i < vocab; i += 2) {
    double a = next_uniform(), b = next_uniform();
    double r = sqrt(-2 * log(a > 0 ? a : 1e-300));
    row[i] = to_bf16((float)(2.5 * r * cos(6.283185307179586 * b) - 2));
    if (i + 1 < vocab)
      row[i + 1] = to_bf16((float)(2.5 * r * sin(6.283185307179586 * b) - 2));
  }
  for (int j = 0; j < 24; ++j)
    row[(uint32_t)(next_uniform() * vocab)] = to_bf16((float)(12 + 10 * next_uniform()));
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv) {
  int both = argc > 1 && !strcmp(argv[argc - 1], "--penalties");
  int full = argc > 1 && !strcmp(argv[argc - 1], "--full");
  int draws = argc - both - full == 2 ? atoi(argv[1]) : 200;
  if (argc - both - full > 2 || draws < 1)
    return 2;
  const uint32_t vocabs[] = {151936, 262144};
  typedef struct {
    const char *name;
    qd_engine_sampling p;
  } workload;
  const workload standard[] = {
      {"t0.6/k20/p0.95", {.temperature = .6f, .top_k = 20, .top_p = .95f, .seed = 1}},
      {"t0.6/k20/p0.95/pres1.5", {.temperature = .6f, .top_k = 20, .top_p = .95f, .presence = 1.5f, .seed = 2}},
      {"t0.1/k50/rep1.1", {.temperature = .1f, .top_k = 50, .repetition = 1.1f, .seed = 6}},
      {"t0.7/p0.95/rep1.1", {.temperature = .7f, .top_p = .95f, .repetition = 1.1f, .seed = 7}},
      {"t0.7/p0.95/rep1.1/pres1", {.temperature = .7f, .top_p = .95f, .repetition = 1.1f, .presence = 1, .seed = 8}},
      {"t1/k64/p0.95", {.temperature = 1, .top_k = 64, .top_p = .95f, .seed = 3}},
      {"t1/k64/p0.95/minp.05", {.temperature = 1, .top_k = 64, .top_p = .95f, .min_p = .05f, .seed = 3}},
      {"t0.7/p0.95", {.temperature = .7f, .top_p = .95f, .seed = 4}},
      {"t1/p1", {.temperature = 1, .top_p = 1, .seed = 5}},
  };
  const workload penalties[] = {
      {"top-p", {.temperature = .7f, .top_p = .95f, .repetition = 1.1f, .presence = 1, .seed = 8}},
      {"negative", {.temperature = .6f, .top_p = .9f, .repetition = 1.2f, .presence = -.5f, .seed = 9}},
      {"min-p", {.temperature = .8f, .top_p = .98f, .min_p = .02f, .repetition = 1.1f, .presence = .5f, .seed = 10}},
      {"all", {.temperature = 1, .top_p = 1, .repetition = 1.1f, .presence = 1, .seed = 11}},
      {"top-k", {.temperature = .7f, .top_k = 20, .top_p = .95f, .repetition = 1.1f, .presence = 1, .seed = 12}},
  };
  const workload ordered[] = {
      {"all", {.temperature = 1, .top_p = 1, .seed = 5}},
      {"cool", {.temperature = .7f, .top_p = 1, .seed = 8}},
      {"repeat", {.temperature = .7f, .top_p = 1, .repetition = 1.1f, .seed = 7}},
      {"both", {.temperature = 1, .top_p = 1, .repetition = 1.1f, .presence = 1, .seed = 11}},
      {"min-p", {.temperature = .8f, .top_p = 1, .min_p = .02f, .presence = 1, .seed = 10}},
      {"negative", {.temperature = .6f, .top_p = 1, .presence = -.5f, .repetition = 1.2f, .seed = 9}},
      {"top-k", {.temperature = 1, .top_k = 64, .top_p = .95f, .seed = 3}},
      {"k-min-p", {.temperature = 1, .top_k = 64, .top_p = .95f, .min_p = .05f, .seed = 3}},
      {"k-bonus", {.temperature = .6f, .top_k = 64, .top_p = .95f, .presence = -.5f, .seed = 4}},
  };
  const workload *cases = full ? ordered : both ? penalties : standard;
  size_t count = (full ? sizeof ordered : both ? sizeof penalties : sizeof standard) / sizeof *cases;
  uint32_t prompt[4096], n = full || both ? 4096 : 0;
  for (size_t v = 0; v < sizeof vocabs / sizeof *vocabs; ++v) {
    uint32_t vocab = vocabs[v];
    uint16_t *rows = malloc((size_t)ROWS * vocab * sizeof *rows);
    if (!rows)
      return 1;
    lcg = 0x243f6a8885a308d3ull + vocab;
    for (int r = 0; r < ROWS; ++r)
      fill(rows + (size_t)r * vocab, vocab);
    for (uint32_t j = 0; j < n; ++j)
      prompt[j] = (j * 104729u) % vocab;
    for (size_t c = 0; c < count; ++c) {
      qs_sampler *s = NULL;
      if (qs_begin(&s, vocab, &cases[c].p, prompt, n))
        return 1;
      for (int w = 0; w < 4; ++w) // warm-up, not timed or hashed
        (void)qs_draw(s, rows + (size_t)(w % ROWS) * vocab, NULL);
      if (qs_begin(&s, vocab, &cases[c].p, prompt, n))
        return 1;
      // Report the fastest of several 40-draw sets: the minimum is the
      // least sensitive to other load on a shared machine.
      uint64_t hash = 0xcbf29ce484222325ull;
      double fastest = INFINITY, total = 0;
      for (int done = 0; done < draws;) {
        int set = draws - done < 40 ? draws - done : 40;
        double t0 = now();
        for (int i = done; i < done + set; ++i) {
          int64_t id = qs_draw(s, rows + (size_t)(i % ROWS) * vocab, NULL);
          hash = (hash ^ (uint64_t)id) * 0x100000001b3ull;
          if (id >= 0)
            qs_record(s, (uint32_t)id);
        }
        double dt = now() - t0;
        total += dt;
        if (dt / set < fastest)
          fastest = dt / set;
        done += set;
      }
      printf("vocab=%u case=%-24s ns_per_draw=%10.0f mean=%10.0f hash=%016llx\n",
             vocab, cases[c].name, fastest * 1e9, total * 1e9 / draws,
             (unsigned long long)hash);
      qs_close(s);
    }
    free(rows);
  }
  return 0;
}
