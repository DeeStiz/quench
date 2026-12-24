#include "../src/optimization_runtime.h"
#include "../src/optimization_apply.h"
#include "../src/optimization_registry.h"
#include "../src/optimization_score.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

// Stand in for device calibration. Every open must clear the previous plan.
tune_plan qd_plan;
static unsigned optimize_calls, narrow_calls, draft_row_calls;
void tune_apply(tune_options options, const char *model, const char *library,
                qd_engine_options *engine) {
  assert(!qd_plan.active && !model && !library && engine);
  (void)options;
}

void tune_optimize(qd_arch arch, tune_options options, const char *model,
                   const char *library, qd_engine_options *engine, qd_qwen4_options *q4) {
  assert(arch < QD_ARCH_COUNT);
  assert(!options.disabled && options.policy == AUTO && !model && !library && engine);
  if (arch == QD_ARCH_QWEN4)
    assert(engine->ext_arch == QD_ARCH_QWEN4 && engine->arch_ext == q4);
  ++optimize_calls;
}

void tune_narrow(tune_options options, const char *model, const char *library,
                 qd_engine_options *engine) {
  assert(!options.disabled && options.policy == AUTO && !model && !library && engine);
  ++narrow_calls;
}

void tune_draft_rows(tune_options options, const char *library, qd_engine_options *engine) {
  assert(!options.disabled && !library && engine);
  ++draft_row_calls;
}

static void check_candidate_scores(void) {
  const qd_probe_result exact = {.exact = 1, .exercised = 1, .total_s = {100, 100}};
  qd_probe_result metrics = {.first_s={1,1}, .decode_s={1,1}, .peak_bytes={100,100}};
  qd_probe_result slower = metrics;
  slower.first_s[0] = 1.2;
  assert(qd_plan_regressed(&metrics, &slower));
  slower = metrics;
  slower.peak_bytes[1] = 106;
  assert(qd_plan_regressed(&metrics, &slower));
  slower = metrics;
  slower.decode_s[1] = 1.2;
  assert(qd_plan_regressed(&metrics, &slower));
  qd_probe_result trials[] = {exact, exact, exact, exact};
  assert(qd_best_candidate(trials, 0) == -1);
  assert(qd_best_candidate(NULL, 4) == -1);
  assert(qd_best_candidate(trials, 4) == 0);

  trials[1] = (qd_probe_result){.exercised = 1, .total_s = {10, 10}};
  trials[2] = (qd_probe_result){.exact = 1, .total_s = {10, 10}};
  trials[3].total_s[0] = 50;
  trials[3].total_s[1] = 98;
  assert(qd_best_candidate(trials, 4) == 0);

  trials[1] = (qd_probe_result){.exact = 1, .exercised = 1, .total_s = {95, 95}};
  trials[2] = (qd_probe_result){.exact = 1, .exercised = 1, .total_s = {96, 80}};
  assert(qd_best_candidate(trials, 4) == 2);
  trials[2].total_s[1] = INFINITY;
  assert(qd_best_candidate(trials, 4) == 1);
  trials[1].total_s[0] = 0;
  assert(qd_best_candidate(trials, 4) == 0);

  // A joint change can qualify even if neither constituent wins.
  trials[1] = (qd_probe_result){.exact = 1, .exercised = 1, .total_s = {99, 99}};
  trials[2] = (qd_probe_result){.exact = 1, .exercised = 1, .total_s = {101, 101}};
  trials[3] = (qd_probe_result){.exact = 1, .exercised = 1, .total_s = {90, 90}};
  assert(qd_best_candidate(trials, 4) == 3);

  // Exact output can qualify against an inexact baseline without a speed win.
  trials[0].exact = 0;
  trials[1] = (qd_probe_result){.exact = 1, .exercised = 1, .total_s = {105, 105}};
  trials[2] = (qd_probe_result){.exact = 1, .exercised = 1, .total_s = {101, 103}};
  trials[3].exercised = 0;
  assert(qd_best_candidate(trials, 4) == 2);
  trials[1].exact = trials[2].exact = 0;
  assert(qd_best_candidate(trials, 4) == -1);
  trials[0] = (qd_probe_result){0};
  trials[2].exact = 1;
  assert(qd_best_candidate(trials, 4) == 2);
  trials[2].total_s[1] = 0;
  assert(qd_best_candidate(trials, 4) == -1);
  trials[0].total_s[1] = NAN;
  assert(qd_best_candidate(trials, 4) == -1);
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

static int has_candidate(const qd_candidate *candidates, unsigned count,
                         uint32_t chunk, uint32_t copy_gram, qd_verify_route verifier) {
  for (unsigned i = 0; i < count; ++i)
    if (candidates[i].chunk == chunk && candidates[i].copy_gram == copy_gram &&
        candidates[i].verifier == verifier)
      return 1;
  return 0;
}

static unsigned candidates_for(const input *in, qd_candidate out[QD_MAX_CANDIDATES]) {
  unsigned count = qd_candidates(in->arch, &in->engine, &in->hw, in->tune, out);
  assert(count > 0 && count <= QD_MAX_CANDIDATES);
  assert(has_candidate(out, 1, in->engine.chunk, in->engine.copy_gram, QD_VERIFY_FAMILY));
  for (unsigned i = 0; i < count; ++i) {
    assert(out[i].chunk <= in->engine.chunk);
    assert(!out[i].copy_gram || out[i].copy_gram == in->engine.copy_gram);
    assert(in->arch == QD_ARCH_QWEN4 || out[i].verifier == QD_VERIFY_FAMILY);
    assert(!has_candidate(out, i, out[i].chunk, out[i].copy_gram, out[i].verifier));
  }
  return count;
}

static void check_normalized_plans(const qd_candidate *candidates, unsigned count) {
  qd_candidate normalized[QD_MAX_CANDIDATES];
  assert(count == 6);
  memcpy(normalized, candidates, count * sizeof *normalized);
  unsigned used = qd_normalize_plans(normalized, count, QD_VERIFY_ROWS_MTP, 1);
  assert(used == 4);
  assert(has_candidate(normalized, 1, 2048, 8, QD_VERIFY_ROWS_MTP));
  assert(has_candidate(normalized, used, 1024, 8, QD_VERIFY_ROWS_MTP));
  assert(has_candidate(normalized, used, 2048, 8, QD_VERIFY_ROWS_ONLY));
  assert(has_candidate(normalized, used, 1024, 8, QD_VERIFY_ROWS_ONLY));

  memcpy(normalized, candidates, count * sizeof *normalized);
  used = qd_normalize_plans(normalized, count, QD_VERIFY_MATRIX, 0);
  assert(used == 4);
  assert(has_candidate(normalized, 1, 2048, 8, QD_VERIFY_MATRIX));
  assert(has_candidate(normalized, used, 1024, 8, QD_VERIFY_MATRIX));
  assert(has_candidate(normalized, used, 2048, 8, QD_VERIFY_ROWS_ONLY));
  assert(has_candidate(normalized, used, 1024, 8, QD_VERIFY_ROWS_ONLY));
}

static void check_candidate_matrix(const input *qwen4) {
  qd_candidate out[QD_MAX_CANDIDATES];
  input x = *qwen4;
  unsigned count = candidates_for(&x, out);
  assert(has_candidate(out, count, 1024, 8, QD_VERIFY_FAMILY));
  assert(has_candidate(out, count, 2048, 8, QD_VERIFY_ROWS_ONLY));
  assert(has_candidate(out, count, 1024, 8, QD_VERIFY_ROWS_ONLY));
  assert(has_candidate(out, count, 2048, 8, QD_VERIFY_ROWS_MTP));
  assert(has_candidate(out, count, 1024, 8, QD_VERIFY_ROWS_MTP));
  check_normalized_plans(out, count);
  count = qd_tile_candidates(x.arch, &x.engine, &x.hw, x.tune, out, 1);
  assert(has_candidate(out, count, 4, 8, QD_VERIFY_ROWS_ONLY));
  assert(has_candidate(out, count, 4, 8, QD_VERIFY_ROWS_MTP));
  for (unsigned i = 0; i < count; ++i)
    assert(out[i].copy_gram == 8);

  x.tune.chunk_set = 1;
  count = candidates_for(&x, out);
  assert(has_candidate(out, count, 2048, 8, QD_VERIFY_ROWS_ONLY));
  for (unsigned i = 0; i < count; ++i)
    assert(out[i].chunk == 2048);

  x = *qwen4;
  setenv("QUENCH_QWEN4_VERIFY", "matrix", 1);
  count = candidates_for(&x, out);
  assert(has_candidate(out, count, 1024, 8, QD_VERIFY_FAMILY));
  for (unsigned i = 0; i < count; ++i)
    assert(out[i].verifier == QD_VERIFY_FAMILY);
  unsetenv("QUENCH_QWEN4_VERIFY");

  x.hw.apple_family = 9;
  strcpy(x.hw.gpu, "Apple M3 Max");
  count = candidates_for(&x, out);
  assert(has_candidate(out, count, 1024, 8, QD_VERIFY_ROWS_MTP));
  assert(resolve(&x).selected == QD_VERIFY_ROWS_ONLY);
  x.hw.simulated = 1;
  assert(candidates_for(&x, out) == 1);

  x = *qwen4;
  x.hw.metal4 = QD_HW_UNKNOWN;
  assert(candidates_for(&x, out) == 1);
  x = *qwen4;
  x.tune.disabled = 1;
  assert(candidates_for(&x, out) == 1);
  x.tune = (tune_options){.policy = MEMORY};
  assert(candidates_for(&x, out) == 1);

  x = *qwen4;
  x.engine.dflash_dir = "draft";
  x.engine.depth = 0;
  count = candidates_for(&x, out);
  for (unsigned i = 0; i < count; ++i)
    assert(out[i].verifier != QD_VERIFY_ROWS_MTP);

  const qd_arch copy_arches[] = {QD_ARCH_NEMOTRON_H, QD_ARCH_QWEN35, QD_ARCH_MISTRAL5};
  for (unsigned i = 0; i < sizeof copy_arches / sizeof *copy_arches; ++i) {
    x = *qwen4;
    x.arch = copy_arches[i];
    x.engine.depth = 0;
    x.engine.vocab_limit = 0;
    count = candidates_for(&x, out);
    assert(has_candidate(out, count, 2048, 0, QD_VERIFY_FAMILY));
    assert(has_candidate(out, count, 1024, 0, QD_VERIFY_FAMILY));
    qd_engine_options applied = x.engine;
    qd_apply_candidate(x.arch, &applied, (qd_candidate){1024, 0, QD_VERIFY_FAMILY});
    assert(applied.chunk == 1024 && !applied.copy_gram && !applied.batch_verify);
    assert(applied.capacity == x.engine.capacity && applied.prefill == x.engine.prefill);

    x.tune.copy_set = 1;
    count = candidates_for(&x, out);
    assert(has_candidate(out, count, 1024, 8, QD_VERIFY_FAMILY));
    for (unsigned j = 0; j < count; ++j)
      assert(out[j].copy_gram == 8);

    x.tune.copy_set = 0;
    x.engine.kv_cache_q4 = 1;
    count = candidates_for(&x, out);
    for (unsigned j = 0; j < count; ++j)
      assert(out[j].copy_gram == 8);

    x.engine.kv_cache_q4 = 0;
    x.engine.batch_verify = 0;
    count = candidates_for(&x, out);
    for (unsigned j = 0; j < count; ++j)
      assert(out[j].copy_gram == 8);
  }
}

int main(int argc, char **argv) {
  unsetenv("QUENCH_QWEN4_VERIFY");
  check_candidate_scores();
  input x = {.arch = QD_ARCH_QWEN4,
             .engine = {.depth = 2, .batch_verify = 1, .copy_gram = 8,
                        .chunk = 2048, .capacity = 65536,
                        .vocab_limit = 32768, .prefill = QD_PREFILL_BF16},
             .hw = {.gpu = "Apple M5 Max", .apple_family = 10, .measured = 1, .unified = 1,
                    .memory = 48ull << 30, .os_major = 27, .os_minor = 3,
                    .metal4 = QD_HW_YES, .max_threads = QD_KERNEL_MAX_THREADS},
             .qualified = 1};
  check_candidate_matrix(&x);
  // Optional local smoke check validates checkpoint metadata and the stock library.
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
    const qd_provider_policy *family = qd_provider_policy_for_arch(candidate.arch);
    assert(family->arch == candidate.arch);
    input defaults = candidate;
    defaults.engine.chunk = family->default_chunk;
    defaults.engine.capacity = family->default_capacity;
    defaults.engine.copy_gram = family->default_copy_gram;
    defaults.engine.depth = family->default_mtp_depth;
    defaults.engine.vocab_limit = family->default_mtp_vocab_limit;
    defaults.engine.batch_verify = family->batch_verify;
    qd_candidate choices[QD_MAX_CANDIDATES];
    const unsigned count = candidates_for(&defaults, choices);
    if (i == QD_ARCH_UNKNOWN)
      assert(count == 1);
    else
      assert(has_candidate(choices, count, defaults.engine.chunk / 2,
                           defaults.engine.copy_gram, QD_VERIFY_FAMILY));
    unsigned calls_before = optimize_calls;
    narrow_calls = draft_row_calls = 0;
    qd_plan.active = 1;
    qd_qwen4_options old = {.bulk_copy = 1}, applied = {0};
    qd_engine_options opened = {.chunk = 127, .capacity = 4096, .kv_cache_q4 = 1,
                                .ext_arch = QD_ARCH_QWEN4, .arch_ext = &old};
    qd_apply_optimization(candidate.arch, (tune_options){.disabled = 1, .policy = MEMORY},
                          NULL, NULL, &opened, &applied);
    assert(!qd_plan.active && opened.chunk == 127 && opened.capacity == 4096 && opened.kv_cache_q4);
    assert(optimize_calls == calls_before);
    if (i == QD_ARCH_QWEN4)
      assert(opened.arch_ext == &applied && applied.bulk_copy && applied.nonauto);
    else
      assert(opened.arch_ext == &old);
    opened.arch_ext = &old;
    qd_apply_optimization(candidate.arch, (tune_options){.policy = LATENCY},
                          NULL, NULL, &opened, &applied);
    assert(optimize_calls == calls_before);
    opened.arch_ext = &old;
    qd_apply_optimization(candidate.arch, (tune_options){.policy = AUTO},
                          NULL, NULL, &opened, &applied);
    assert(optimize_calls == calls_before + 1);
    // Four-row steps are measured for Qwen4 only. Glimmer's narrower draft
    // blocks do not depend on the objective.
    assert(narrow_calls == (i == QD_ARCH_QWEN4));
    assert(draft_row_calls == (i == QD_ARCH_MUSE_GLIMMER ? 2 : 0));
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
  assert(qd_resolve_optimization(x.arch, &x.engine, &x.hw, 1, NULL, NULL).selected ==
         QD_VERIFY_MATRIX);
  assert(qd_select_optimization(x.arch, &x.engine, NULL, 1, 1, NULL).selected ==
         QD_VERIFY_ROWS_ONLY);
  setenv("QUENCH_QWEN4_VERIFY", "rows-mtp", 1);
  assert(qd_resolve_optimization(x.arch, &x.engine, &x.hw, 1, NULL, NULL).selected ==
         QD_VERIFY_ROWS_MTP);
  unsetenv("QUENCH_QWEN4_VERIFY");
  EXPECT(engine.depth, 0, QD_VERIFY_MATRIX);
  EXPECT(engine.copy_limit, 1, QD_VERIFY_MATRIX);
  EXPECT(engine.copy_limit, QD_ENGINE_COPY_LIMIT, QD_VERIFY_ROWS_MTP);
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
  EXPECT(hw.apple_family, 11, QD_VERIFY_ROWS_MTP);
  EXPECT(hw.os_minor, 2, QD_VERIFY_ROWS_MTP);
  EXPECT(hw.memory, 32ull << 30, QD_VERIFY_ROWS_MTP);
  EXPECT(hw.os_major, QD_MIN_MACOS_MAJOR - 1, QD_VERIFY_ROWS_ONLY);
  EXPECT(hw.max_threads, QD_KERNEL_MAX_THREADS - 1, QD_VERIFY_ROWS_ONLY);
  EXPECT(hw.max_threads, 0, QD_VERIFY_MATRIX);
  EXPECT(hw.metal4, QD_HW_NO, QD_VERIFY_ROWS_ONLY);
  input different_name = x;
  strcpy(different_name.hw.gpu, "Apple M5");
  assert(resolve(&different_name).selected == QD_VERIFY_ROWS_MTP);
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
  EXPECT(engine.masked_attention, 1, QD_VERIFY_ROWS_ONLY);
#undef EXPECT
  printf("runtime policy: %d families, unknown fallback and override checks passed\n",
         QD_ARCH_COUNT - 1);
  return 0;
}
