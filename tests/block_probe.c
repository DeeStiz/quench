// Only the test generator includes this instrumentation. A probe records
// the natural target-verified block, then commits one reference token so
// the next proposal is made at the very next offset. Schedule replays never
// force a token. They choose a proposal source and run normal verification.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROBE_MAX = 4096 };
static struct {
  char mode;
  uint32_t ids[PROBE_MAX];
  char plan[PROBE_MAX];
  uint32_t widths[PROBE_MAX];
} probe;

static int probe_init(uint32_t tokens) {
  const char *path = getenv("QUENCH_TEST_BLOCKS");
  if (!path || !tokens || tokens > PROBE_MAX)
    return -1;
  FILE *f = fopen(path, "r");
  if (!f)
    return -1;
  int ok = fscanf(f, " %c", &probe.mode) == 1 && strchr("tdmcprs", probe.mode);
  for (uint32_t i = 0; ok && i < tokens; ++i)
    ok = fscanf(f, "%u %c %u", &probe.ids[i], &probe.plan[i], &probe.widths[i]) == 3 &&
         probe.widths[i] <= tokens - i &&
         probe.ids[i] < 248320 && strchr("adcsb", probe.plan[i]);
  fclose(f);
  return ok ? 0 : -1;
}

static void probe_record(uint32_t start, char route, uint32_t width,
                         uint32_t span, const uint32_t *ids, double seconds) {
  int match = !memcmp(ids, probe.ids + start, span * sizeof *ids);
  fprintf(stderr, "block %u %c %u %u %d %.9f\n", start, route, width, span, match, seconds);
}

#define QD_BLOCK_PROBE
#include "../src/decode_loop_speculate.c"
