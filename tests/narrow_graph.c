// The fixed-token probe has one policy for the life of the process.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned narrow_groups, narrow_parallel;
static unsigned projections[2], shared[2], parallel[2];

static void counts(void) {
  for (unsigned i = 0; i < 2; ++i)
    fprintf(stderr, "narrow %u %u %u %u\n", i + 3, projections[i], shared[i], parallel[i]);
}

static int narrow(unsigned rows) {
  if (rows != 3 && rows != 4)
    return 0;
  if (!narrow_groups) {
    const char *mode = getenv("QUENCH_NARROW");
    if (mode && !strcmp(mode, "one"))
      narrow_groups = 1;
    else if (mode && !strcmp(mode, "four"))
      narrow_groups = 4;
    else if (mode && (!strcmp(mode, "parallel") || !strcmp(mode, "both"))) {
      narrow_groups = !strcmp(mode, "both") ? 4 : 2;
      narrow_parallel = 1;
    } else {
      fprintf(stderr, "expected QUENCH_NARROW=one, four, parallel or both\n");
      exit(2);
    }
    if (atexit(counts))
      exit(2);
  }
  return 1;
}

#define QD_NARROW_TRIAL
#include "../src/decode_build_layers.c"
