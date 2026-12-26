// Causal selection for the fixed-length Qwen4 router experiment.
// Only completed verification passes contribute to the decision.
#ifndef QUENCH_DRAFT_ROUTER_H
#define QUENCH_DRAFT_ROUTER_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { ROUTER_FEATURES = 8 };
typedef enum {
  ROUTE_ADAPTIVE, ROUTE_CONSERVATIVE, ROUTE_STRESS, ROUTE_COLLECT, ROUTE_LEARNED
} router_policy;

typedef struct {
  router_policy policy;
  uint32_t d, m, c, s, switches, proposed, accepted;
  uint32_t recent, passes, burst;
  char last;
  int retired, ready;
  double features[ROUTER_FEATURES], weights[ROUTER_FEATURES + 1];
} draft_router;

static inline int router_init(draft_router *r, const char *policy) {
  *r = (draft_router){0};
  if (!policy || !strcmp(policy, "adaptive"))
    return 0;
  if (!strcmp(policy, "conservative"))
    r->policy = ROUTE_CONSERVATIVE;
  else if (!strcmp(policy, "stress"))
    r->policy = ROUTE_STRESS;
  else if (!strcmp(policy, "collect"))
    r->policy = ROUTE_COLLECT;
  else if (!strcmp(policy, "learned"))
    r->policy = ROUTE_LEARNED;
  else
    return -1;
  return 0;
}

// Text format: bias, then one coefficient per feature. Calibration is
// folded into the bias so the online decision needs only a dot product.
static inline int router_read(draft_router *r, FILE *file) {
  int ok = 1;
  for (unsigned i = 0; i <= ROUTER_FEATURES; ++i)
    if (fscanf(file, "%lf", &r->weights[i]) != 1 || !isfinite(r->weights[i]))
      ok = 0;
  char extra;
  ok = ok && fscanf(file, " %c", &extra) == EOF && !ferror(file);
  return ok ? 0 : -1;
}

static inline int router_load(draft_router *r, const char *path) {
  FILE *file = path && *path ? fopen(path, "r") : NULL;
  if (!file)
    return -1;
  int status = router_read(r, file);
  fclose(file);
  return status;
}

static inline uint32_t router_total(uint32_t spans) {
  uint32_t total = 0;
  for (; spans; spans >>= 4)
    total += spans & 15;
  return total;
}

// Call after observing a verified DFlash2 pass. A separate low-yield
// check protects productive runs, even if the learned score is high.
static inline void router_features(draft_router *r, const float *confidence,
                                    unsigned proposed, unsigned kept,
                                    const uint16_t *hidden, unsigned width) {
  r->ready = 0;
  if (!proposed || kept >= 3 || !r->passes || !width)
    return;
  double recent = (double)router_total(r->recent) / (r->passes < 8 ? r->passes : 8);
  if (recent > 3.5)
    return;
  double sum = 0, entropy = 0, surprise = 0;
  for (unsigned i = 0; i < proposed; ++i) {
    double p = confidence[i];
    if (!(p >= 0 && p <= 1))
      return;
    sum += p;
    p = fmax(1e-6, fmin(1 - 1e-6, p));
    entropy -= p * log(p) + (1 - p) * log(1 - p);
    // Only accepted slots and the first miss have known outcomes.
    if (i <= kept)
      surprise -= log(i < kept ? p : 1 - p);
  }
  double energy = 0;
  unsigned samples = 0;
  for (unsigned i = 0; i < width; i += 128) {
    uint32_t bits = (uint32_t)hidden[i] << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    energy += (double)value * value;
    ++samples;
  }
  if (!isfinite(energy))
    return;
  double x[ROUTER_FEATURES] = {kept + 1, recent, proposed, confidence[0],
                               sum / proposed, entropy / proposed,
                               surprise / (kept < proposed ? kept + 1 : kept),
                               log1p(energy / samples)};
  memcpy(r->features, x, sizeof x);
  r->ready = 1;
}

static inline int router_candidate(const draft_router *r, uint32_t room, int copying) {
  return r->last == 'd' && r->ready && room >= 3 && !copying && !r->retired;
}

static inline int router_selected(const draft_router *r, uint32_t room, int copying) {
  if (r->policy != ROUTE_LEARNED || !router_candidate(r, room, copying))
    return 0;
  double score = r->weights[0];
  for (unsigned i = 0; i < ROUTER_FEATURES; ++i)
    score += r->weights[i + 1] * r->features[i];
  return isfinite(score) && score > 0;
}

// Track the last eight DFlash2 spans, four bits per span. A failed MTP
// burst must see fresh DFlash2 evidence before another trial.
static inline int router_mtp(const draft_router *r, uint32_t room, int copying) {
  if (copying || room < 3 || r->retired)
    return 0;
  if (r->policy == ROUTE_COLLECT)
    return 0;
  if (r->policy == ROUTE_LEARNED)
    return router_selected(r, room, copying);
  if (r->policy == ROUTE_STRESS)
    return (r->d + r->m) % 2;
  if (r->burst)
    return 1;
  if (r->passes < 8)
    return 0;
  return router_total(r->recent) <= (r->policy == ROUTE_CONSERVATIVE ? 15u : 18u);
}

static inline void router_observe(draft_router *r, char kind, uint32_t proposed,
                                  uint32_t accepted) {
  if (r->last && r->last != kind)
    ++r->switches;
  r->last = kind;
  r->ready = 0;
  if (kind == 'd') {
    ++r->d;
    r->recent = (r->recent << 4) | (accepted + 1);
    ++r->passes;
  } else if (kind == 'm') {
    ++r->m;
    r->proposed += proposed;
    r->accepted += accepted;
    r->passes = r->recent = 0;
    // Stay on MTP for at most four passes, returning on a miss.
    r->burst = accepted && r->burst < 3 ? r->burst + 1 : 0;
  } else {
    if (kind == 's')
      ++r->s;
    else
      ++r->c;
    r->burst = r->passes = r->recent = 0;
    // Wide copies bypass the eight-row MTP fold buffer. Never read a
    // stale head after that point in this fixed-length generation.
    if (kind == 'b')
      r->retired = 1;
  }
}

#endif
