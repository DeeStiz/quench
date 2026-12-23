// Shared, side-effect free selection after resolving adapter and tuning options.
#ifndef QUENCH_OPTIMIZATION_POLICY_H
#define QUENCH_OPTIMIZATION_POLICY_H

#include "optimization_registry.h"

typedef struct {
  qd_verify_route selected;
  const char *reason;
} qd_optimization;

static inline const char *qd_verify_name(qd_verify_route route) {
  switch (route) {
  case QD_VERIFY_ROWS_ONLY: return "rows";
  case QD_VERIFY_MATRIX: return "matrix";
  case QD_VERIFY_ROWS_MTP: return "rows-mtp";
  default: return "adapter";
  }
}

// The caller resolves a missing optional head before this decision. Use a
// single verifier for the lifetime of the engine, including saved prefixes.
static inline qd_optimization qd_select_optimization(
    qd_arch arch, const qd_engine_options *e, const qd_hardware *h,
    int balanced, int qualified, const char *override) {
  if (!(qd_optimization_operations(arch) & QD_OPT_VERIFIER))
    return (qd_optimization){QD_VERIFY_FAMILY, "adapter defaults"};
  if (e->masked_attention)
    return (qd_optimization){QD_VERIFY_ROWS_ONLY, "masked attention"};
  if (override && !strcmp(override, "rows"))
    return (qd_optimization){QD_VERIFY_ROWS_ONLY, "explicit override"};
  if (override && !strcmp(override, "matrix"))
    return (qd_optimization){QD_VERIFY_MATRIX, "explicit override"};
  if (override && !strcmp(override, "rows-mtp") && qd_rows_mtp_compatible(e))
    return (qd_optimization){QD_VERIFY_ROWS_MTP, "explicit override"};

  qd_gpu_support support = {0};
  if (h)
    qd_hardware_support(h, &support);
  qd_verify_route fallback = support.tuned ? QD_VERIFY_MATRIX : QD_VERIFY_ROWS_ONLY;
  if (override && *override)
    return (qd_optimization){fallback, "unknown or incompatible override"};
  if (!balanced)
    return (qd_optimization){fallback, "objective uses hardware default"};
  if (!qd_rows_mtp_settings(e))
    return (qd_optimization){fallback, "adapter settings outside qualification"};
  if (!qd_optimization_device(h))
    return (qd_optimization){fallback, "required GPU capabilities unavailable"};
  if (!support.tuned)
    return (qd_optimization){fallback, "GPU outside built-in qualification"};
  if (!qualified)
    return (qd_optimization){fallback, "checkpoint layout or library outside qualification"};
  return (qd_optimization){QD_VERIFY_ROWS_MTP, "qualified balanced default"};
}
#endif
