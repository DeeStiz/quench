// Shared, side-effect free selection after resolving adapter and tuning options.
#ifndef QUENCH_OPTIMIZATION_POLICY_H
#define QUENCH_OPTIMIZATION_POLICY_H

#include "hardware.h"
#include "int8_prefill.h"
#include "model_family.h"
#include "tuning.h"
#include <string.h>

typedef enum {
  QD_VERIFY_FAMILY, QD_VERIFY_ROWS_ONLY, QD_VERIFY_MATRIX, QD_VERIFY_ROWS_MTP
} qd_verify_route;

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
  if (arch != QD_ARCH_QWEN4)
    return (qd_optimization){QD_VERIFY_FAMILY, "adapter defaults"};
  if (e->masked_attention)
    return (qd_optimization){QD_VERIFY_ROWS_ONLY, "masked attention"};
  int compatible = e->depth == 2 && e->batch_verify && !e->kv_cache_q4 &&
                   !(e->dflash_dir && *e->dflash_dir);
  if (override && !strcmp(override, "rows"))
    return (qd_optimization){QD_VERIFY_ROWS_ONLY, "explicit override"};
  if (override && !strcmp(override, "matrix"))
    return (qd_optimization){QD_VERIFY_MATRIX, "explicit override"};
  if (override && !strcmp(override, "rows-mtp") && compatible)
    return (qd_optimization){QD_VERIFY_ROWS_MTP, "explicit override"};

  qd_gpu_support support = {0};
  if (h)
    qd_hardware_support(h, &support);
  qd_verify_route fallback = support.tuned ? QD_VERIFY_MATRIX : QD_VERIFY_ROWS_ONLY;
  if (override && *override)
    return (qd_optimization){fallback, "unknown or incompatible override"};
  if (!balanced)
    return (qd_optimization){fallback, "objective uses hardware default"};
  if (!compatible || e->vocab_limit != 32768 || e->copy_gram != 8 ||
      (e->copy_limit && e->copy_limit != QD_ENGINE_COPY_LIMIT) ||
      (e->prefill != QD_PREFILL_DEFAULT && e->prefill != QD_PREFILL_BF16))
    return (qd_optimization){fallback, "adapter settings outside qualification"};
  if (!support.tuned || !h || !h->measured || h->simulated || strcmp(h->gpu, "Apple M5 Max") ||
      h->apple_family != 10 || h->memory != (48ull << 30) ||
      h->os_major != 27 || h->os_minor != 3 || h->metal4 != QD_HW_YES)
    return (qd_optimization){fallback, "hardware outside qualification"};
  if (!qualified)
    return (qd_optimization){fallback, "checkpoint or library outside qualification"};
  return (qd_optimization){QD_VERIFY_ROWS_MTP, "qualified balanced default"};
}
#endif
