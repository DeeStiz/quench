// Replay 128 Qwen4 logit rows without a GPU shortlist. One pass per setting.
// See docs/benchmarks.md for the capture format.
#include "../src/target_sampling.h"
#include <stdio.h>
#include <time.h>

enum { VOC = 248320, ROWS = 128 };
static uint16_t logits[ROWS][VOC];
static uint8_t seen[VOC / 8];
static qd_candidate c[2 * VOC];
static double probs[VOC];

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
  FILE *f = argc == 2 ? fopen(argv[1], "rb") : NULL;
  if (!f) {
    fputs("usage: target_sampler_bench ROWS.bf16\n", stderr);
    return 1;
  }
  int ok = fread(logits, sizeof logits, 1, f) == 1 && fgetc(f) == EOF && !ferror(f);
  if (fclose(f) || !ok) {
    fputs("expected 128 BF16 rows of 248320 logits\n", stderr);
    return 1;
  }
  struct {
    const char *name;
    uint32_t intra;
    qd_engine_sampling s;
  } trials[] = {
    {"top-p", 0, {.temperature = .7f, .top_p = .95f}},
    {"penalty", 0, {.temperature = .7f, .top_p = .95f, .presence = 1.5f}},
    {"accepted", 4, {.temperature = .7f, .top_p = .95f, .presence = 1.5f}},
    {"negative", 2, {.temperature = .8f, .top_p = .9f, .presence = -.6f}},
    {"min-p", 1, {.temperature = .9f, .top_p = .97f, .min_p = .02f, .presence = .75f}},
    {"all", 3, {.temperature = 1, .top_p = 1, .presence = .75f}},
    {"top-k-512", 3, {.temperature = .8f, .top_p = .97f, .top_k = 512, .presence = 1}},
    {"full", 0, {.temperature = .9f, .top_p = 1}},
    {"top-k-20", 3, {.temperature = .7f, .top_p = .8f, .top_k = 20, .presence = 1.5f}},
  };
  uint32_t intra[] = {87, 291, 16, 4000};
  for (uint32_t i = 0; i < 192; ++i) {
    uint32_t id = (i * 6931 + 257) % VOC;
    seen[id >> 3] |= (uint8_t)(1u << (id & 7));
  }
  for (uint32_t j = 0; j < sizeof trials / sizeof *trials; ++j) {
    uint64_t state = 14695981039346656037ull;
    qd_target_row row = {.sample = &trials[j].s, .vocab = VOC, .seen = seen,
                         .c = c, .probs = probs, .intra = intra, .intra_n = trials[j].intra};
    double start = now();
    for (uint32_t i = 0; i < ROWS; ++i) {
      row.logits = logits[i];
      uint32_t id = qd_target_pick(row, NULL, ((i * 77) % ROWS + .5) / ROWS, .5);
      if (id >= VOC)
        return 2;
      state = (state ^ id) * 1099511628211ull;
    }
    double end = now();
    printf("%s %u %.4f %016llx\n", trials[j].name, ROWS, 1e6 * (end - start) / ROWS,
           (unsigned long long)state);
    fflush(stdout);
  }
  return 0;
}
