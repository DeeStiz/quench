// Exercise the fixed and streaming APIs directly. A rejected request must
// leave the engine able to fill its last legal cache position.
#include "../src/adapter.h"

#include <stdio.h>
#include <string.h>

static int emit(void *context, uint32_t *ids, uint32_t count) {
  uint32_t *n = context;
  (void)ids;
  *n += count;
  return *n >= 2;
}

static int check(qd_engine *e) {
  enum { capacity = 64 };
  uint32_t ids[capacity], out[2], emitted = 0;
  for (unsigned i = 0; i < capacity; ++i)
    ids[i] = 1 + i;
  qd_engine_request q = {.ids = ids, .count = capacity - 1, .max_tokens = 2,
                         .emit = emit, .context = &emitted};
  qd_engine_result r;
  if (qd_engine_capacity(e) != capacity ||
      qd_engine_generate(e, ids, q.count, q.max_tokens, out, &r))
    return -1;

  // Invalid IDs guarantee that a missed capacity check fails before prefill.
  // The capacity error must come first, even if the 32-bit sum wraps to 0.
  const uint32_t bad[capacity] = {UINT32_MAX, UINT32_MAX};
  const uint32_t cases[][2] = {
      {0, 1}, {1, 0}, {capacity, 2}, {2, UINT32_MAX}, {3, UINT32_MAX}};
  int failures = 0;
  for (unsigned i = 0; i < sizeof cases / sizeof *cases; ++i) {
    uint32_t count = cases[i][0], tokens = cases[i][1];
    qd_engine_request invalid = q;
    invalid.ids = bad;
    invalid.count = count;
    invalid.max_tokens = tokens;
    for (int stream = 0; stream < 2; ++stream) {
      int rc = stream ? qd_engine_stream(e, &invalid, &r)
                      : qd_engine_generate(e, bad, count, tokens, out, &r);
      if (!rc || !strstr(qd_engine_error(e), "capacity") || emitted) {
        fprintf(stderr, "%s %s(%u,%u): expected capacity error, got %s\n",
                qd_engine_arch(e), stream ? "stream" : "generate", count,
                tokens, qd_engine_error(e));
        ++failures;
      }
    }
  }
  if (qd_engine_stream(e, &q, &r) || emitted != q.max_tokens)
    return -1;
  return failures;
}

int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s MODEL METALLIB\n", argv[0]);
    return 2;
  }
  char error[512] = {0};
  qd_arch arch = qd_detect_arch(argv[1], error, sizeof error);
  qd_engine_options o = {.capacity = 64, .chunk = 32, .prewarm = 1,
                         .depth = arch == QD_ARCH_QWEN4 ? 1 : 0};
  qd_engine *e = qd_engine_open(argv[1], argv[2], &o, error, sizeof error);
  if (!e) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  int rc = check(e);
  if (rc < 0)
    fprintf(stderr, "%s exact fit failed: %s\n", qd_engine_arch(e), qd_engine_error(e));
  if (!rc)
    printf("%s fixed and streaming capacity checks passed\n", qd_engine_arch(e));
  qd_engine_close(e);
  return rc != 0;
}
