// Parking copy timing: serial memcpy versus chunked parallel park_copy at
// state sizes the parkers move (a few MiB of rolling state up to hundreds of
// MiB of KV). Multi-threaded on Apple platforms; run it outside the live
// server's busy periods.
//
//   build/park_copy_bench [repeats]
#include "../src/park_copy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv) {
  int repeats = argc > 1 ? atoi(argv[1]) : 5;
  if (repeats < 1)
    repeats = 1;
  const struct {
    const char *name;
    size_t spans, bytes; // spans of bytes / spans each
  } cases[] = {
      {"state-2MiB/24", 24, (size_t)2 << 20},
      {"state-12MiB/48", 48, (size_t)12 << 20},
      {"kv-64MiB/96", 96, (size_t)64 << 20},
      {"kv-256MiB/96", 96, (size_t)256 << 20},
      {"kv-256MiB/768", 768, (size_t)256 << 20},
  };
  for (size_t c = 0; c < sizeof cases / sizeof *cases; ++c) {
    size_t each = cases[c].bytes / cases[c].spans, total = each * cases[c].spans;
    uint8_t *src = malloc(total), *dst = malloc(total);
    pc_span *spans = malloc(cases[c].spans * sizeof *spans);
    if (!src || !dst || !spans)
      return 1;
    memset(src, 0x5a, total);
    memset(dst, 0, total); // fault the pages in before timing
    for (size_t i = 0; i < cases[c].spans; ++i)
      spans[i] = (pc_span){dst + i * each, src + i * each, each};
    double best[2] = {1e30, 1e30};
    for (int r = 0; r < repeats; ++r)
      for (int mode = 0; mode < 2; ++mode) { // alternate serial, parallel
        double t0 = now();
        if (mode)
          pc_copy(spans, cases[c].spans);
        else
          pc_copy_tuned(spans, cases[c].spans, PC_CHUNK_BYTES, SIZE_MAX);
        double dt = now() - t0;
        if (dt < best[mode])
          best[mode] = dt;
      }
    if (memcmp(src, dst, total))
      return 2;
    printf("case=%-16s serial_ms=%8.3f park_copy_ms=%8.3f serial_GBps=%6.1f park_copy_GBps=%6.1f\n",
           cases[c].name, best[0] * 1e3, best[1] * 1e3, (double)total / best[0] / 1e9,
           (double)total / best[1] / 1e9);
    free(src);
    free(dst);
    free(spans);
  }
  return 0;
}
