// Executable design example for docs/optimization-policy.md. No engine opens,
// device probes, environment changes or profile reads. Inputs represent the
// final options after resolving any optional head and applying tuning.
#include "../src/hardware.h"
#include "../src/int8_prefill.h"
#include "../src/provider_policy.h"
#include "../src/tuning.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  qd_arch arch;
  qd_engine_options engine;
  qd_hardware hw;
  tune_options tune;
  const char *override;
  // The caller checks full model, library, build and request compatibility.
  // A checkpoint name or a timing improvement alone is insufficient.
  int qualified, sampled, constrained, has_head;
} input;

typedef enum { FAMILY, ROWS, MATRIX, ROWS_MTP, INVALID } route;
typedef struct {
  route selected;
  const char *reason;
} decision;

static decision preview(const input *in) {
  const qd_provider_policy *family = qd_provider_policy_for_arch(in->arch);
  const qd_engine_options *e = &in->engine;
  const qd_hardware *h = &in->hw;
  if (family->arch != QD_ARCH_QWEN4)
    return (decision){FAMILY, "adapter defaults"};
  int compatible = in->has_head && !e->dflash_dir && !e->masked_attention &&
                   !e->kv_cache_q4 && e->batch_verify && e->depth == 2;
  if (in->override) {
    if (!strcmp(in->override, "rows"))
      return (decision){ROWS, "explicit row verification"};
    if (!strcmp(in->override, "matrix"))
      return (decision){MATRIX, "explicit matrix verification"};
    if (!strcmp(in->override, "rows-mtp"))
      return compatible ? (decision){ROWS_MTP, "explicit corrected draft"}
                        : (decision){FAMILY, "incompatible override"};
    return (decision){INVALID, "unknown verifier"};
  }
  if (!compatible || in->sampled || in->constrained ||
      e->vocab_limit != 32768 || e->copy_gram != 8 ||
      e->prefill != QD_PREFILL_BF16)
    return (decision){FAMILY, "unqualified request"};
  if (!h->measured || h->simulated || strcmp(h->gpu, "Apple M5 Max") ||
      h->apple_family != 10 || h->memory != (48ull << 30) ||
      h->os_major != 27 || h->os_minor != 3 || h->metal4 != QD_HW_YES)
    return (decision){FAMILY, "unqualified device"};
  if (!in->qualified || in->tune.policy != AUTO)
    return (decision){FAMILY, "no matching qualification"};
  return (decision){ROWS_MTP, "qualified balanced default"};
}

int main(void) {
  input x = {.arch = QD_ARCH_QWEN4,
             .engine = {.depth = 2, .batch_verify = 1, .copy_gram = 8,
                        .vocab_limit = 32768, .prefill = QD_PREFILL_BF16},
             .hw = {.gpu = "Apple M5 Max", .apple_family = 10, .measured = 1,
                    .memory = 48ull << 30, .os_major = 27, .os_minor = 3,
                    .metal4 = QD_HW_YES},
             .qualified = 1, .has_head = 1};
  for (int i = QD_ARCH_UNKNOWN; i < QD_ARCH_COUNT; ++i) {
    input candidate = x;
    candidate.arch = (qd_arch)i;
    assert(qd_provider_policy_for_arch(candidate.arch)->arch == candidate.arch);
    decision d = preview(&candidate);
    assert(d.selected == (i == QD_ARCH_QWEN4 ? ROWS_MTP : FAMILY));
    assert(d.reason && d.reason[0]);
    if (i != QD_ARCH_QWEN4) {
      candidate.override = "rows-mtp";
      assert(preview(&candidate).selected == FAMILY);
    }
  }
#define EXPECT(field, value, expected) do { \
    input test = x;                         \
    test.field = (value);                   \
    assert(preview(&test).selected == (expected)); \
  } while (0)
  EXPECT(qualified, 0, FAMILY);
  EXPECT(sampled, 1, FAMILY);
  EXPECT(constrained, 1, FAMILY);
  EXPECT(has_head, 0, FAMILY);
  EXPECT(engine.dflash_dir, "draft", FAMILY);
  EXPECT(engine.depth, 3, FAMILY);
  EXPECT(engine.batch_verify, 0, FAMILY);
  EXPECT(engine.copy_gram, 0, FAMILY);
  EXPECT(engine.vocab_limit, 16384, FAMILY);
  EXPECT(engine.kv_cache_q4, 1, FAMILY);
  EXPECT(engine.masked_attention, 1, FAMILY);
  EXPECT(engine.prefill, QD_PREFILL_INT8, FAMILY);
  EXPECT(hw.simulated, 1, FAMILY);
  EXPECT(hw.measured, 0, FAMILY);
  EXPECT(hw.apple_family, 11, FAMILY);
  EXPECT(hw.os_minor, 2, FAMILY);
  EXPECT(hw.memory, 32ull << 30, FAMILY);
  EXPECT(hw.metal4, QD_HW_UNKNOWN, FAMILY);
  EXPECT(tune.policy, MEMORY, FAMILY);
  EXPECT(tune.policy, LATENCY, FAMILY);
  EXPECT(tune.policy, THROUGHPUT, FAMILY);
  // Disabling calibration still permits built-in defaults.
  EXPECT(tune.disabled, 1, ROWS_MTP);
  EXPECT(override, "matrix", MATRIX);
  EXPECT(override, "rows", ROWS);
  EXPECT(override, "typo", INVALID);
  x.qualified = 0;
  EXPECT(override, "rows-mtp", ROWS_MTP);
  x.override = "rows-mtp";
  EXPECT(engine.depth, 1, FAMILY);
#undef EXPECT
  printf("policy preview: %d families, unknown fallback and override checks passed\n",
         QD_ARCH_COUNT - 1);
  return 0;
}
