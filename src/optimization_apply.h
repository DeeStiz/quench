// Generator and server use the same policy after their entry-point defaults.
// Family-specific kernel and precision selection remains in each adapter.
#ifndef QUENCH_OPTIMIZATION_APPLY_H
#define QUENCH_OPTIMIZATION_APPLY_H

#include "optimization_policy.h"
#include "provider_policy.h"
#include <stdio.h>

void tune_optimize(qd_arch arch, tune_options options, const char *dir, const char *library,
                   qd_engine_options *engine, qd_qwen4_options *q4);
// Measures below which length Qwen4 prompts read faster four rows at a time.
void tune_narrow(tune_options options, const char *dir, const char *library,
                 qd_engine_options *engine);
// Limits Glimmer's draft blocks where the wide kernels are on the scalar path.
void tune_draft_rows(tune_options options, const char *library, qd_engine_options *engine);

static inline void qd_apply_optimization(qd_arch arch, tune_options tune,
                                          const char *dir, const char *library,
                                          qd_engine_options *e, qd_qwen4_options *q4) {
  const qd_provider_policy *family = qd_provider_policy_for_arch(arch);
  qd_plan = (tune_plan){0};
  if (family->supports_tuning)
    tune_apply(tune, dir, library, e);
  if (arch == QD_ARCH_QWEN4) {
    // The engine resolves the optional head before selecting a verifier.
    if (e->ext_arch == QD_ARCH_QWEN4 && e->arch_ext)
      *q4 = *(const qd_qwen4_options *)e->arch_ext;
    q4->nonauto = tune.policy != AUTO;
    q4->explain = tune.explain;
    e->ext_arch = QD_ARCH_QWEN4;
    e->arch_ext = q4;
  }
  if (!tune.disabled && tune.policy == AUTO)
    tune_optimize(arch, tune, dir, library, e, q4);
  if (!tune.disabled && tune.policy == AUTO && arch == QD_ARCH_QWEN4)
    tune_narrow(tune, dir, library, e);
  if (!tune.disabled && arch == QD_ARCH_MUSE_GLIMMER)
    tune_draft_rows(tune, library, e);
  if (arch != QD_ARCH_QWEN4 && tune.explain) {
    qd_optimization d = qd_select_optimization(arch, e, NULL, tune.policy == AUTO, 0, NULL);
    fprintf(stderr, "quench: %s, %s, chunk %u, KV %s, copy gram %u, draft %s\n",
            family->display_name, d.reason, e->chunk, e->kv_cache_q4 ? "nvfp4" : "bf16",
            e->copy_gram, e->dflash_dir ? "DFlash2" : "family policy");
  }
}
#endif
