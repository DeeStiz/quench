// Time the host work after a constrained ID was refused. A single run writes
// raw masks and IDs to stdout for cmp, and per-call timings to stderr.
// Usage: build/mask_bench MODEL > answers.bin 2> timings.csv
#include "../src/chat_grammar.h"
#include "../src/logit_sampler.h"
#include "../src/target_sampling.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

enum { KEY, DIGITS, TEXT, FREE };

static qg_grammar *make_case(int which) {
  qg_grammar *g = qg_new();
  assert(g);
  uint32_t rule = qg_rule(g), start;
  if (which == KEY) {
    static const char key[] = "\"location\":";
    start = qg_text(g, key, sizeof key - 1, QG_END);
  } else if (which == FREE) {
    start = qg_free_tokens(g, (uint32_t[]){0, 2}, 2, QG_END);
  } else {
    uint8_t range[][2] = {{'0', '9'}, {'A', 'Z'}, {'a', 'z'}, {' ', ' '}};
    start = qg_loop(g);
    uint32_t body = qg_bytes(g, range, which == DIGITS ? 1 : 4, start);
    qg_loop_close(g, start, body, QG_END);
  }
  qg_define(g, rule, start);
  char error[256] = "";
  assert(!qg_finish(g, rule, error, sizeof error));
  return g;
}

static void measure(const qg_vocab *v, int which, const char *name) {
  uint32_t count = qg_vocab_ids(v), words = (count + 31) / 32;
  uint32_t *mask = calloc(words, sizeof *mask);
  qg_grammar *g = make_case(which);
  qg_run *run = qg_run_new(g);
  qg_state state = {0}, next = {0};
  assert(mask && run);
  qg_start(run, &state);
  uint32_t allowed = qg_mask(run, v, &state, mask), seen = 0;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t bit = mask[i / 32] >> (i % 32) & 1u;
    assert(bit == (uint32_t)qg_accept(run, v, &state, i, &next));
    seen += bit;
  }
  assert(!qg_failed(run) && seen == allowed && seen);
  assert(fwrite(mask, sizeof *mask, words, stdout) == words);

  qs_sampler *sampler = NULL;
  qd_engine_sampling options = {.temperature = .7f, .top_p = .9f, .top_k = 20, .seed = 42};
  assert(!qs_begin(&sampler, count, &options, NULL, 0));
  uint16_t *logits = malloc(count * sizeof *logits);
  assert(logits);
  for (uint32_t id = 0; id < count; ++id)
    logits[id] = (uint16_t)(0x3e00 + ((id * 2654435761u) >> 23));
  qd_target_row row = {.sample = &options, .vocab = count, .logits = logits, .allowed = mask,
                       .c = calloc(2 * (size_t)count, sizeof *row.c),
                       .probs = calloc(count, sizeof *row.probs)};
  assert(row.c && row.probs);
  enum { LIMIT = 192 };
  uint32_t ids[3][LIMIT];
  unsigned n = which < TEXT ? LIMIT : 12;
  double t = now();
  for (unsigned i = 0; i < n; ++i)
    assert(qg_mask(run, v, &state, mask) == allowed);
  double m = now();
  for (unsigned i = 0; i < n; ++i)
    ids[0][i] = qs_best(logits, count, mask);
  double b = now();
  for (unsigned i = 0; i < n; ++i)
    ids[1][i] = (uint32_t)qs_draw(sampler, logits, mask);
  double s = now();
  for (unsigned i = 0; i < n; ++i)
    ids[2][i] = qd_target_pick(row, NULL, (i + .5) / n, 0);
  double end = now();
  for (unsigned op = 0; op < 3; ++op) {
    for (unsigned i = 0; i < n; ++i) {
      uint32_t id = ids[op][i];
      assert(id < count && (mask[id / 32] >> (id % 32) & 1u));
    }
    assert(fwrite(ids[op], sizeof **ids, n, stdout) == n);
  }
  fprintf(stderr, "%s,%u,%u,%u,%.6f,%.6f,%.6f,%.6f\n", name, count, allowed, n,
          (m - t) * 1e6 / n, (b - m) * 1e6 / n, (s - b) * 1e6 / n, (end - s) * 1e6 / n);
  free(row.c);
  free(row.probs);
  free(logits);
  qs_close(sampler);
  qg_state_free(&state);
  qg_state_free(&next);
  qg_run_free(run);
  qg_free(g);
  free(mask);
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  char error[512];
  qt_tokenizer *t = qt_open(argv[1], error, sizeof error);
  if (!t)
    return fprintf(stderr, "%s\n", error), 1;
  double begin = now();
  qg_vocab *v = qc_reply_vocab(t);
  assert(v);
  fprintf(stderr, "vocab_ms,%.6f\n", (now() - begin) * 1e3);
  measure(v, KEY, "key");
  measure(v, DIGITS, "digits");
  measure(v, TEXT, "text");
  measure(v, FREE, "free");
  qg_vocab_free(v);
  qt_free(t);
  return fflush(stdout) != 0;
}
