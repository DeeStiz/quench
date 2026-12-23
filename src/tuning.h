#ifndef QUENCH_TUNING_H
#define QUENCH_TUNING_H
#include "engine.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Legacy Qwen4 CLI default. Resolve once before selecting a tuning profile
// or opening a graph, and only when the caller omitted --kv-cache.
static inline int tune_default_nvfp4(void) {
  const char *value = getenv("QUENCH_KV_CACHE");
  return value && !strcmp(value, "nvfp4");
}

typedef enum { AUTO, LATENCY, THROUGHPUT, MEMORY } tune_policy;
typedef struct {
  tune_policy policy;
  int disabled, explain, chunk_set, park_set, depth_set, server, copy_set;
} tune_options;

// The native stage has a single owner. Reset these before each model switch.
typedef struct {
  // 0 = existing dispatch. Projection choices are indexed by shape and row.
  int projection[3][5], expert[9], selector[3];
  int active;
  unsigned cap;
  double slope;
} tune_plan;
extern tune_plan qd_plan;

static inline int tune_shape(unsigned k, unsigned n) {
  if (k == 2048 && n == 8192)
    return 0;
  if (k == 2048 && n == 4096)
    return 1;
  if (k == 4096 && n == 2048)
    return 2;
  return -1;
}
static inline unsigned tune_bucket(unsigned tokens) {
  return tokens <= 8192 ? 0 : tokens <= 32768 ? 1 : 2;
}
static inline int tune_mode(tune_options *o, const char *s) {
  const char *names[] = {"auto", "latency", "throughput", "memory"};
  for (int i = 0; i < 4; i++)
    if (!strcmp(s, names[i])) {
      o->policy = (tune_policy)i;
      return 0;
    }
  return -1;
}
// Widths are validated even for a local profile. No arbitrary kernel strings.
static inline int tune_valid(int v, unsigned row) {
  return v == 1 || v == 2 || v == 4 || (row == 1 && v == 8);
}
static inline uint64_t tune_park(uint64_t requested, uint64_t ram,
                                 tune_options o) {
  if (o.disabled || o.park_set || !ram)
    return requested;
  uint64_t cap = ram / (o.policy == MEMORY ? 32 : 6);
  return requested < cap ? requested : cap;
}
// Keep the qualified 64K fallback for unknown devices and large checkpoints.
// This budget includes mapped weights. The working set is advisory.
// qd_plan_default_capacity (model_plan.c) applies it for the server.
static inline uint32_t tune_context(uint64_t ram, uint64_t working,
                                    uint64_t weights, tune_options o) {
  const uint64_t gib = 1ull << 30;
  return !o.disabled && o.policy != MEMORY && ram >= 48 * gib &&
                 working >= 36 * gib && weights && weights <= ram - 12 * gib &&
                 weights <= working - 3 * gib
             ? 131072u : 65536u;
}
void tune_apply(tune_options options, const char *model, const char *library,
                qd_engine_options *engine);
int tune_command(int argc, char **argv);
int tune_measure(tune_plan *plan, const char *path, int deep);

#endif
