// A scripted engine for build/quench-server-stub (tests/server_stub_engine.h):
// it opens nothing, submits nothing to the GPU and "generates" the alphabet,
// one ID every QUENCH_STUB_TOKEN_MS milliseconds (default 20), up to the
// request's max_tokens. With tests/server_queue_http_test.py's byte-level
// tokenizer the ID of a letter is its ASCII code.
#include "server_stub_engine.h"

#include "../src/engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

struct qd_engine {
  uint32_t capacity;
  long token_ms;
};

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

qd_engine *qd_engine_open(const char *directory, const char *metallib,
                          const qd_engine_options *options, char *error,
                          size_t error_size) {
  (void)directory;
  (void)metallib;
  qd_engine *e = calloc(1, sizeof *e);
  if (!e) {
    snprintf(error, error_size, "out of memory");
    return NULL;
  }
  const char *ms = getenv("QUENCH_STUB_TOKEN_MS");
  e->capacity = options->capacity;
  e->token_ms = ms ? strtol(ms, NULL, 10) : 20;
  return e;
}

int qd_engine_stream(qd_engine *e, const qd_engine_request *q, qd_engine_result *r) {
  double start = now();
  uint32_t n = 0;
  fprintf(stderr, "stub: a %u-ID prompt starts\n", q->count);
  while (n < q->max_tokens) {
    struct timespec pause = {.tv_sec = e->token_ms / 1000,
                             .tv_nsec = e->token_ms % 1000 * 1000000L};
    nanosleep(&pause, NULL);
    uint32_t id = 'a' + n % 26;
    if (!n++)
      r->first_id_s = now() - start;
    if (q->emit(q->context, &id, 1))
      break;
  }
  r->generated = n;
  r->decode_wall_s = now() - start;
  fprintf(stderr, "stub: a %u-ID prompt ends after %u IDs\n", q->count, n);
  return 0;
}

uint32_t qd_engine_capacity(const qd_engine *e) { return e->capacity; }
double qd_engine_warm(qd_engine *e) { return e ? 0 : -1; }
const char *qd_engine_error(const qd_engine *e) { return e ? "stub engine" : "no engine"; }
const char *qd_engine_arch(const qd_engine *e) { return e ? "stub" : "unknown"; }
const char *qd_engine_draft_mode(const qd_engine *e) { return e ? "none" : "none"; }
void qd_engine_close(qd_engine *e) { free(e); }
