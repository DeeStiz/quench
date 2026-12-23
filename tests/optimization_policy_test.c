#include "../src/optimization_runtime.h"
#include "../src/optimization_apply.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

// Stand in for device calibration. Every open must clear the previous plan.
tune_plan qd_plan;
void tune_apply(tune_options options, const char *model, const char *library,
                qd_engine_options *engine) {
  assert(!qd_plan.active && options.disabled && !model && !library && engine);
}

typedef struct {
  qd_arch arch;
  qd_engine_options engine;
  qd_hardware hw;
  tune_options tune;
  const char *override;
  int qualified;
} input;

static qd_optimization resolve(const input *in) {
  return qd_select_optimization(in->arch, &in->engine, &in->hw,
                                in->tune.policy == AUTO, in->qualified, in->override);
}

int main(int argc, char **argv) {
  input x = {.arch = QD_ARCH_QWEN4,
             .engine = {.depth = 2, .batch_verify = 1, .copy_gram = 8,
                        .vocab_limit = 32768, .prefill = QD_PREFILL_BF16},
             .hw = {.gpu = "Apple M5 Max", .apple_family = 10, .measured = 1, .unified = 1,
                    .memory = 48ull << 30, .os_major = 27, .os_minor = 3,
                    .metal4 = QD_HW_YES},
             .qualified = 1};
  // Optional local smoke check reads only the two metadata files.
  if (argc == 3) {
    assert(qd_resolve_optimization(x.arch, &x.engine, &x.hw, 1, argv[1], argv[2]).selected ==
           QD_VERIFY_ROWS_MTP);
    assert(qd_resolve_optimization(x.arch, &x.engine, &x.hw, 1, argv[1], argv[0]).selected ==
           QD_VERIFY_MATRIX);
    puts("checkpoint metadata and library checks passed");
  }
  for (int i = QD_ARCH_UNKNOWN; i < QD_ARCH_COUNT; ++i) {
    input candidate = x;
    candidate.arch = (qd_arch)i;
    assert(qd_provider_policy_for_arch(candidate.arch)->arch == candidate.arch);
    qd_plan.active = 1;
    qd_qwen4_options old = {.bulk_copy = 1}, applied = {0};
    qd_engine_options opened = {.chunk = 127, .capacity = 4096, .kv_cache_q4 = 1,
                                .ext_arch = QD_ARCH_QWEN4, .arch_ext = &old};
    qd_apply_optimization(candidate.arch, (tune_options){.disabled = 1, .policy = MEMORY},
                          NULL, NULL, &opened, &applied);
    assert(!qd_plan.active && opened.chunk == 127 && opened.capacity == 4096 && opened.kv_cache_q4);
    if (i == QD_ARCH_QWEN4)
      assert(opened.arch_ext == &applied && applied.bulk_copy && applied.nonauto);
    else
      assert(opened.arch_ext == &old);
    qd_optimization d = resolve(&candidate);
    assert(d.selected == (i == QD_ARCH_QWEN4 ? QD_VERIFY_ROWS_MTP : QD_VERIFY_FAMILY));
    assert(d.reason && d.reason[0]);
    if (i != QD_ARCH_QWEN4) {
      candidate.override = "rows-mtp";
      assert(resolve(&candidate).selected == QD_VERIFY_FAMILY);
    }
  }
#define EXPECT(field, value, expected) do { \
    input test = x;                         \
    test.field = (value);                   \
    assert(resolve(&test).selected == (expected)); \
  } while (0)
  assert(!qd_optimization_qualified(NULL, NULL));
  assert(!qd_optimization_qualified(".", "missing-library"));
  EXPECT(engine.depth, 0, QD_VERIFY_MATRIX);
  EXPECT(engine.copy_limit, 1, QD_VERIFY_MATRIX);
  EXPECT(engine.prefill, QD_PREFILL_DEFAULT, QD_VERIFY_ROWS_MTP);
  EXPECT(hw.unified, 0, QD_VERIFY_ROWS_ONLY);
  EXPECT(hw.apple_family, 9, QD_VERIFY_ROWS_ONLY);
  EXPECT(qualified, 0, QD_VERIFY_MATRIX);
  EXPECT(engine.dflash_dir, "draft", QD_VERIFY_MATRIX);
  EXPECT(engine.depth, 3, QD_VERIFY_MATRIX);
  EXPECT(engine.batch_verify, 0, QD_VERIFY_MATRIX);
  EXPECT(engine.copy_gram, 0, QD_VERIFY_MATRIX);
  EXPECT(engine.vocab_limit, 16384, QD_VERIFY_MATRIX);
  EXPECT(engine.kv_cache_q4, 1, QD_VERIFY_MATRIX);
  EXPECT(engine.masked_attention, 1, QD_VERIFY_ROWS_ONLY);
  EXPECT(engine.prefill, QD_PREFILL_INT8, QD_VERIFY_MATRIX);
  EXPECT(hw.simulated, 1, QD_VERIFY_MATRIX);
  EXPECT(hw.measured, 0, QD_VERIFY_MATRIX);
  EXPECT(hw.apple_family, 11, QD_VERIFY_MATRIX);
  EXPECT(hw.os_minor, 2, QD_VERIFY_MATRIX);
  EXPECT(hw.memory, 32ull << 30, QD_VERIFY_MATRIX);
  EXPECT(hw.metal4, QD_HW_UNKNOWN, QD_VERIFY_MATRIX);
  EXPECT(tune.policy, MEMORY, QD_VERIFY_MATRIX);
  EXPECT(tune.policy, LATENCY, QD_VERIFY_MATRIX);
  EXPECT(tune.policy, THROUGHPUT, QD_VERIFY_MATRIX);
  // Disabling calibration still permits built-in defaults.
  EXPECT(tune.disabled, 1, QD_VERIFY_ROWS_MTP);
  EXPECT(override, "matrix", QD_VERIFY_MATRIX);
  EXPECT(override, "rows", QD_VERIFY_ROWS_ONLY);
  EXPECT(override, "typo", QD_VERIFY_MATRIX);
  x.qualified = 0;
  EXPECT(override, "rows-mtp", QD_VERIFY_ROWS_MTP);
  x.override = "rows-mtp";
  EXPECT(engine.depth, 1, QD_VERIFY_MATRIX);
#undef EXPECT
  printf("runtime policy: %d families, unknown fallback and override checks passed\n",
         QD_ARCH_COUNT - 1);
  return 0;
}
