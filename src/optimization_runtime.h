// One selection path for the model planner and runtime. Check the bounded
// checkpoint metadata only for a candidate that passes the inexpensive guards.
#ifndef QUENCH_OPTIMIZATION_RUNTIME_H
#define QUENCH_OPTIMIZATION_RUNTIME_H

#include "optimization_identity.h"
#include "optimization_policy.h"

static inline int qd_check_optimization_layout(qd_optimization choice, const char *override) {
  return choice.selected == QD_VERIFY_ROWS_MTP && (!override || !*override);
}

static inline qd_optimization qd_resolve_optimization(
    qd_arch arch, const qd_engine_options *e, const qd_hardware *h,
    int balanced, const char *directory, const char *library) {
  const char *override = getenv("QUENCH_QWEN4_VERIFY");
  qd_optimization choice = qd_select_optimization(arch, e, h, balanced, 1, override);
  if (qd_check_optimization_layout(choice, override) &&
      !qd_optimization_qualified(directory, library))
    return qd_select_optimization(arch, e, h, balanced, 0, override);
  return choice;
}

// The planner already has the validated safetensors headers in memory.
static inline qd_optimization qd_resolve_optimization_checkpoint(
    qd_arch arch, const qd_engine_options *e, const qd_hardware *h, int balanced,
    const json_t *config, const qd_checkpoint *checkpoint, const char *library) {
  const char *override = getenv("QUENCH_QWEN4_VERIFY");
  qd_optimization choice = qd_select_optimization(arch, e, h, balanced, 1, override);
  // Budget the corrected draft's additional scratch even on older
  // supported GPUs where a local comparison can enable it at open.
  if (arch == QD_ARCH_QWEN4 && balanced && !override &&
      qd_optimization_device(h) && qd_rows_mtp_settings(e))
    choice = (qd_optimization){QD_VERIFY_ROWS_MTP, "reserve calibrated draft scratch"};
  qwen4_config parsed;
  if (qd_check_optimization_layout(choice, override) &&
      (!qd_optimization_stock_library(library) ||
       qwen4_config_parse(config, &parsed, NULL, 0) ||
       !qd_optimization_layout(&parsed, checkpoint)))
    return qd_select_optimization(arch, e, h, balanced, 0, override);
  return choice;
}

#endif
