// Model-free HTTP fixture for the optional C lane.
#include "../src/embed.h"
#include "../src/lane_abi.h"

// EMBED_STUB_KIND builds a mismatched copy for the ABI rejection check.
#ifndef EMBED_STUB_KIND
#define EMBED_STUB_KIND QD_LANE_PLUGIN_EMBED
#endif
QUENCH_EXPORT_LANE_ABI(EMBED_STUB_KIND, "embed", int)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

struct qe_engine {
  char *marker;
};

qe_engine *qe_open(const char *model, const char *dispatch, const char *cache,
                   const char *unit, char *error, size_t capacity) {
  (void)dispatch;
  (void)cache;
  if (strcmp(unit, "neural_engine") || strstr(model, "missing.litertlm")) {
    snprintf(error, capacity, "unavailable fixture");
    return NULL;
  }
  qe_engine *engine = calloc(1, sizeof *engine);
  if (engine && !(engine->marker = strdup(model))) {
    free(engine);
    engine = NULL;
  }
  return engine;
}

void qe_close(qe_engine *engine) {
  free(engine->marker);
  free(engine);
}

int qe_embed(qe_engine *engine, const char *input, int n, float *values,
             char *error, size_t capacity) {
  if (!strcmp(input, "overflow") || !strcmp(input, "failure")) {
    snprintf(error, capacity, "private runtime detail");
    return !strcmp(input, "overflow") ? 1 : -1;
  }
  if (!strcmp(input, "hold")) {
    FILE *marker = fopen(engine->marker, "wx");
    if (!marker)
      return -1;
    fclose(marker);
    for (int i = 0; i < 1000 && !access(engine->marker, F_OK); ++i)
      nanosleep(&(struct timespec){.tv_nsec = 10000000}, NULL);
  }
  memset(values, 0, (size_t)n * sizeof *values);
  values[(unsigned char)*input % n] = 1.f;
  return 0;
}
