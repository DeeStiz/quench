// One selection path for the model planner and runtime. Check the bounded
// metadata only for a candidate that passes the inexpensive guards.
#ifndef QUENCH_OPTIMIZATION_RUNTIME_H
#define QUENCH_OPTIMIZATION_RUNTIME_H

#include "optimization_identity.h"
#include "optimization_policy.h"

static inline qd_optimization qd_resolve_optimization(
    qd_arch arch, const qd_engine_options *e, const qd_hardware *h,
    int balanced, const char *directory, const char *library) {
  const char *route = getenv("QUENCH_QWEN4_VERIFY");
  qd_optimization d = qd_select_optimization(arch, e, h, balanced, 1, route);
  if (d.selected == QD_VERIFY_ROWS_MTP && (!route || !*route) &&
      !qd_optimization_qualified(directory, library))
    d = qd_select_optimization(arch, e, h, balanced, 0, route);
  return d;
}
#endif
