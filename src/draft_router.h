// Causal selection for the fixed-length Qwen4 router experiment.
// Only completed verification passes contribute to the decision.
#ifndef QUENCH_DRAFT_ROUTER_H
#define QUENCH_DRAFT_ROUTER_H

#include <stdint.h>
#include <string.h>

typedef enum { ROUTE_ADAPTIVE, ROUTE_CONSERVATIVE, ROUTE_STRESS } router_policy;

typedef struct {
  router_policy policy;
  uint32_t d, m, c, switches, proposed, accepted;
  uint32_t recent, passes, burst;
  char last;
  int retired;
} draft_router;

static inline int router_init(draft_router *r, const char *policy) {
  *r = (draft_router){0};
  if (!policy || !strcmp(policy, "adaptive"))
    return 0;
  if (!strcmp(policy, "conservative"))
    r->policy = ROUTE_CONSERVATIVE;
  else if (!strcmp(policy, "stress"))
    r->policy = ROUTE_STRESS;
  else
    return -1;
  return 0;
}

// Track the last eight DFlash2 spans, four bits per span. A failed MTP
// burst must see fresh DFlash2 evidence before another trial.
static inline int router_mtp(const draft_router *r, uint32_t room, int copying) {
  if (copying || room < 3 || r->retired)
    return 0;
  if (r->policy == ROUTE_STRESS)
    return (r->d + r->m) % 2;
  if (r->burst)
    return 1;
  if (r->passes < 8)
    return 0;
  uint32_t total = 0;
  for (uint32_t spans = r->recent; spans; spans >>= 4)
    total += spans & 15;
  return total <= (r->policy == ROUTE_CONSERVATIVE ? 15u : 18u);
}

static inline void router_observe(draft_router *r, char kind, uint32_t proposed,
                                  uint32_t accepted) {
  if (r->last && r->last != kind)
    ++r->switches;
  r->last = kind;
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
    ++r->c;
    r->burst = r->passes = r->recent = 0;
    // Wide copies bypass the eight-row MTP fold buffer. Never read a
    // stale head after that point in this fixed-length generation.
    if (kind == 'b')
      r->retired = 1;
  }
}

#endif
