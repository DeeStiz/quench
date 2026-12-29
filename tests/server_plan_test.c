// quench-server's memory decision (src/server_plan.c) on its own: what loads,
// what is refused and what the default capacity is. No model and no Metal.
#include "../src/provider_policy.h"
#include "../src/server_plan.h"
#include "../src/tuning.h"

#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define GIB (1ull << 30)

static qs_model_plan planned(uint64_t total, uint32_t capacity, int explicit_capacity) {
  qs_model_plan p = {.planned = 1,
                     .explicit_capacity = explicit_capacity,
                     .capacity = capacity,
                     .max_fits = 16384,
                     .max_tight = 32768};
  snprintf(p.name, sizeof p.name, "model-a");
  p.plan.total = total;
  p.plan.weights = total / 2;
  p.plan.kv = total / 4;
  p.plan.scratch = total / 4 < 5 * GIB ? total / 4 : 5 * GIB; // under the 6 GiB limit
  p.plan.largest_buffer = GIB;
  p.plan.capacity = capacity;
  return p;
}

static void decisions(void) {
  qd_hardware hw;
  qd_hardware_assume(&hw, 48 * GIB); // working set 36 GiB, one buffer 24 GiB
  hw.apple_family = 10;
  qs_decision d;

  // Fits with room: loads, says nothing, never changes the capacity.
  qs_model_plan p = planned(20 * GIB, 65536, 0);
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_LOAD && d.fit == QD_FIT_YES && !d.message[0]);
  assert(d.capacity == 65536 && d.available == 36 * GIB && !d.shortfall);

  // The last eighth of the working set (31.5 to 36 GiB) is tight, and loads.
  p = planned(32 * GIB, 65536, 1);
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_LOAD && d.fit == QD_FIT_TIGHT && !d.message[0]);
  p = planned(36 * GIB, 65536, 1);
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_LOAD && d.fit == QD_FIT_TIGHT);

  // An explicit capacity past the working set stops the start, naming the
  // shortfall and the capacity that fits.
  p = planned(38 * GIB, 131072, 1);
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_REFUSE && d.fit == QD_FIT_NO && d.shortfall == 2 * GIB);
  assert(d.capacity == 131072);
  assert(strstr(d.message, "model-a does not fit"));
  assert(strstr(d.message, "38.00 GiB") && strstr(d.message, "2.00 GiB more"));
  assert(strstr(d.message, "36.00 GiB GPU working set"));
  assert(strstr(d.message, "up to 32768 positions fit (--capacity model-a=32768)"));
  assert(strstr(d.message, "--allow-overcommit loads it anyway"));
  assert(!strstr(d.message, "other lanes"));

  // The same plan at the default capacity keeps today's value with a warning.
  p = planned(38 * GIB, 65536, 0);
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_WARN && d.fit == QD_FIT_NO && d.capacity == 65536);
  assert(strstr(d.message, "keeping the default 65536 positions"));
  assert(strstr(d.message, "up to 32768 positions fit"));

  // --allow-overcommit turns every refusal into a warning.
  p = planned(38 * GIB, 131072, 1);
  qs_decide(&p, &hw, 0, 1, 1, &d);
  assert(d.action == QS_WARN && d.shortfall == 2 * GIB);
  assert(strstr(d.message, "--allow-overcommit lets it load"));
  qs_decide(&p, &hw, 0, 0, 1, &d);
  assert(d.action == QS_WARN);

  // A switch refuses a plan that does not fit, default capacity or not.
  p = planned(38 * GIB, 65536, 0);
  qs_decide(&p, &hw, 0, 0, 0, &d);
  assert(d.action == QS_REFUSE && d.capacity == 65536);

  // A switch counts what the other lanes hold: 20 GiB fits alone, not beside
  // 17 GiB. The capacity search does not apply, so no capacity is suggested.
  p = planned(20 * GIB, 65536, 0);
  qs_decide(&p, &hw, 17 * GIB, 0, 0, &d);
  assert(d.action == QS_REFUSE && d.available == 19 * GIB && d.shortfall == GIB);
  assert(strstr(d.message, "1.00 GiB more than the 19.00 GiB free"));
  assert(strstr(d.message, "(other lanes hold 17.00 GiB)"));
  assert(!strstr(d.message, "positions fit"));
  qs_decide(&p, &hw, 16 * GIB, 0, 0, &d);
  assert(d.action == QS_LOAD && d.fit == QD_FIT_TIGHT && !d.shortfall);
  qs_decide(&p, &hw, 11 * GIB, 0, 0, &d);
  assert(d.action == QS_LOAD && d.fit == QD_FIT_YES);
  // Other lanes holding the whole working set leave nothing.
  qs_decide(&p, &hw, 40 * GIB, 0, 0, &d);
  assert(d.action == QS_REFUSE && d.available == 0 && d.shortfall == 20 * GIB);

  // Nothing fits at any capacity.
  p = planned(38 * GIB, 65536, 1);
  p.max_fits = p.max_tight = 0;
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_REFUSE && strstr(d.message, "no context length fits"));

  // Graph scratch past the engines' limit, and one buffer past Metal's.
  p = planned(20 * GIB, 65536, 1);
  p.plan.scratch = qd_plan_scratch_limit() + 1;
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_REFUSE && !d.shortfall && strstr(d.message, "smaller --chunk"));
  p = planned(20 * GIB, 65536, 1);
  p.plan.largest_buffer = 25 * GIB;
  qs_decide(&p, &hw, 0, 1, 0, &d);
  assert(d.action == QS_REFUSE && strstr(d.message, "largest buffer"));

  // No plan: the server acts as it always has.
  qs_model_plan none = {.capacity = 65536};
  qs_decide(&none, &hw, 30 * GIB, 0, 0, &d);
  assert(d.action == QS_LOAD && d.capacity == 65536 && !d.message[0]);
  assert(!qs_memory_json(&none, &hw));
  assert(qs_lane_bytes(&none, 41 * GIB) == 41 * GIB);
  assert(qs_lane_bytes(NULL, 41 * GIB) == 41 * GIB);
  qs_model_plan q4 = planned(25 * GIB, 131072, 1);
  assert(qs_lane_bytes(&q4, 41 * GIB) == 25 * GIB);
  q4.plan.total = 0;
  assert(qs_lane_bytes(&q4, 41 * GIB) == 41 * GIB);

  // The log line carries the parts and the verdict.
  char line[1024];
  p = planned(20 * GIB, 65536, 0);
  snprintf(p.plan.drafts, sizeof p.plan.drafts, "mtp");
  p.plan.chunk = 2048;
  qs_plan_line(&p, &hw, line, sizeof line);
  assert(strstr(line, "memory plan for model-a: 20.00 GiB of a 36.00 GiB GPU working set"));
  assert(strstr(line, "weights 10.00") && strstr(line, "KV 5.00") && strstr(line, "scratch 5.00"));
  assert(strstr(line, "at 65536 positions") && strstr(line, ": fits; up to 32768 positions fit"));
  qs_plan_line(&none, &hw, line, sizeof line);
  assert(strstr(line, "none (not planned), 65536 positions"));
  json_t *memory = qs_memory_json(&p, &hw);
  assert(json_integer_value(json_object_get(memory, "planned_bytes")) == (json_int_t)(20 * GIB));
  assert(!strcmp(json_string_value(json_object_get(memory, "verdict")), "fits"));
  assert(json_integer_value(json_object_get(memory, "max_capacity_tight")) == 32768);
  json_decref(memory);
}

static void sparse(const char *dir, const char *name, uint64_t bytes) {
  char path[1200];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
  assert(fd >= 0 && !ftruncate(fd, (off_t)bytes));
  close(fd);
}

// The rule quench-server applied before the planner supplied the default
// (tune_qwen4_capacity in src/tune_device.m): tune_context for a tuned family
// with NVFP4 KV on a unified GPU of Apple family 10 or newer, where that
// default was measured, else the family's policy default.
static uint32_t before(qd_arch arch, int nvfp4, int no_tune, const qd_hardware *hw,
                       uint64_t weights, uint64_t draft, int has_draft) {
  const qd_provider_policy *pol = qd_provider_policy_for_arch(arch);
  if (!pol->supports_tuning || !nvfp4)
    return pol->default_capacity;
  if (no_tune || !hw || hw->apple_family < 10 || !hw->unified)
    return 65536;
  if (!weights || (has_draft && !draft))
    return 65536;
  return tune_context(hw->memory, hw->working_set, weights + (has_draft ? draft : 0),
                      (tune_options){0});
}

// The planner-derived default equals that rule for every family, KV format,
// tuning switch, Mac and checkpoint size.
static void default_capacity(void) {
  const char *tmp = getenv("TMPDIR");
  char root[1024], model[1100], draft[1100], empty[1100];
  snprintf(root, sizeof root, "%s/quench-server-plan-XXXXXX", tmp && *tmp ? tmp : "/tmp");
  assert(mkdtemp(root));
  snprintf(model, sizeof model, "%s/model", root);
  snprintf(draft, sizeof draft, "%s/draft", root);
  snprintf(empty, sizeof empty, "%s/empty", root);
  assert(!mkdir(model, 0700) && !mkdir(draft, 0700) && !mkdir(empty, 0700));
  sparse(draft, "model.safetensors", GIB / 2);
  static const uint64_t weights[] = {4, 20, 33, 34, 40, 100};
  static const uint64_t memory[] = {8, 16, 24, 32, 36, 48, 64, 96, 128, 512};
  static const uint32_t families[] = {0, 9, 10, 11};
  static const qd_arch archs[] = {QD_ARCH_QWEN4, QD_ARCH_INKLING2, QD_ARCH_NEMOTRON_H,
                                  QD_ARCH_QWEN35, QD_ARCH_GEMMA4, QD_ARCH_MISTRAL5,
                                  QD_ARCH_MUSE_GLIMMER, QD_ARCH_LFM3, QD_ARCH_QWEN3, QD_ARCH_LLAMA,
                                  QD_ARCH_GLM, QD_ARCH_GPT_OSS, QD_ARCH_MISTRAL4,
                                  QD_ARCH_QWEN4_EXP, QD_ARCH_UNKNOWN};
  unsigned checked = 0, long_context = 0;
  for (size_t w = 0; w < sizeof weights / sizeof *weights; ++w) {
    // Two shards, as tune_device.m summed every *.safetensors in the folder.
    sparse(model, "model-00001-of-00002.safetensors", weights[w] * GIB - GIB);
    sparse(model, "model-00002-of-00002.safetensors", GIB);
    sparse(model, "notes.txt", 3 * GIB);
    for (size_t g = 0; g < sizeof memory / sizeof *memory; ++g)
      for (size_t f = 0; f < sizeof families / sizeof *families; ++f)
        for (size_t a = 0; a < sizeof archs / sizeof *archs; ++a)
          for (int bits = 0; bits < 16; ++bits) {
            int nvfp4 = bits & 1, no_tune = bits >> 1 & 1, drafted = bits >> 2 & 1;
            int real = bits >> 3 & 1; // the measured M5 Max limits, not the assumed ones
            qd_hardware hw;
            qd_hardware_assume(&hw, memory[g] * GIB);
            hw.apple_family = families[f];
            if (real)
              hw.working_set = memory[g] * GIB / 100 * 78;
            qs_model m = {.name = "m",
                          .directory = model,
                          .dflash_dir = drafted ? draft : NULL,
                          .arch = archs[a],
                          .capacity_default = 1,
                          .kv_nvfp4 = nvfp4,
                          .no_tune = no_tune};
            uint32_t want = before(archs[a], nvfp4, no_tune, &hw, weights[w] * GIB, GIB / 2,
                                   drafted);
            uint32_t got = qs_default_capacity(&m, &hw);
            if (got != want) {
              fprintf(stderr, "default capacity %u, was %u: weights %llu GiB, memory %llu GiB, "
                              "family %u, arch %d, nvfp4 %d, no_tune %d, draft %d\n",
                      got, want, (unsigned long long)weights[w], (unsigned long long)memory[g],
                      families[f], (int)archs[a], nvfp4, no_tune, drafted);
              abort();
            }
            ++checked;
            long_context += got == 131072;
          }
  }
  // An empty or missing shard, or draft, keeps 65,536; so does unknown hardware.
  qd_hardware hw;
  qd_hardware_assume(&hw, 64 * GIB);
  hw.apple_family = 10;
  qs_model m = {.name = "m", .directory = model, .arch = QD_ARCH_QWEN4, .capacity_default = 1,
                .kv_nvfp4 = 1};
  sparse(model, "model-00001-of-00002.safetensors", 19 * GIB);
  assert(qs_default_capacity(&m, &hw) == 131072);
  assert(qs_default_capacity(&m, NULL) == 65536);
  // The 131,072 default follows qd_hardware_support's "tuned", not the family
  // number alone: a measured family 10 GPU the engine refuses keeps 65,536,
  // an unverified newer family gets it, and an M1 to M4 the engine runs on
  // (family 7 to 9) keeps 65,536.
  qd_hardware odd = hw;
  odd.measured = 1;
  assert(qs_default_capacity(&m, &odd) == 131072);
  odd.metal4 = QD_HW_NO;
  assert(qs_default_capacity(&m, &odd) == 65536);
  odd = hw;
  odd.measured = 1, odd.os_major = 15;
  assert(qs_default_capacity(&m, &odd) == 65536);
  odd = hw;
  odd.apple_family = 12;
  assert(qs_default_capacity(&m, &odd) == 131072);
  for (uint32_t family = 7; family < 10; ++family) {
    odd = hw;
    odd.apple_family = family;
    qd_gpu_support support;
    qd_hardware_support(&odd, &support);
    assert(support.status == QD_GPU_UNVERIFIED && !support.tuned);
    assert(qs_default_capacity(&m, &odd) == 65536);
  }
  m.dflash_dir = empty;
  assert(qs_default_capacity(&m, &hw) == 65536);
  m.dflash_dir = "";
  assert(qs_default_capacity(&m, &hw) == 131072);
  sparse(model, "model-00002-of-00002.safetensors", 0);
  assert(qs_default_capacity(&m, &hw) == 65536);
  m.directory = empty;
  assert(qs_default_capacity(&m, &hw) == 65536);
  hw.unified = 0;
  m.directory = model;
  sparse(model, "model-00002-of-00002.safetensors", GIB);
  assert(qs_default_capacity(&m, &hw) == 65536);
  assert(long_context > 0 && long_context < checked);

  // A model the planner cannot open still gets the default and loads.
  qs_model_plan plan;
  hw.unified = 1;
  qs_plan_model(&m, &hw, &plan);
  assert(!plan.planned && plan.capacity == 131072 && !plan.explicit_capacity && plan.note[0]);
  m.capacity = 4096, m.capacity_default = 0;
  qs_plan_model(&m, NULL, &plan);
  assert(!plan.planned && plan.capacity == 4096 && plan.explicit_capacity);
  assert(strstr(plan.note, "could not be read"));

  char path[1200];
  static const char *const files[] = {"model/model-00001-of-00002.safetensors",
                                      "model/model-00002-of-00002.safetensors",
                                      "model/notes.txt", "draft/model.safetensors"};
  for (size_t i = 0; i < sizeof files / sizeof *files; ++i) {
    snprintf(path, sizeof path, "%s/%s", root, files[i]);
    unlink(path);
  }
  rmdir(model), rmdir(draft), rmdir(empty), rmdir(root);
  printf("server default capacity: %u cases match the earlier rule (%u at 131,072)\n", checked,
         long_context);
}

static void suggested(void) {
  qd_hardware m5 = {.memory = 48 * GIB, .working_set = 37 * GIB, .apple_family = 10, .unified = 1};
  qd_hardware m3 = m5;
  m3.apple_family = 9;
  // What reads in reasonable time, unless less fits.
  assert(qd_plan_recommended(QD_ARCH_QWEN4, 1048576, 1048576, &m5) == 262144);
  assert(qd_plan_recommended(QD_ARCH_QWEN4, 100352, 300032, &m5) == 100352);
  assert(qd_plan_recommended(QD_ARCH_QWEN4, 0, 30720, &m5) == 30720);
  assert(!qd_plan_recommended(QD_ARCH_QWEN4, 0, 0, &m5));
  assert(qd_plan_recommended(QD_ARCH_QWEN4, 1048576, 1048576, &m3) == 65536);
  assert(qd_plan_recommended(QD_ARCH_NEMOTRON_H, 1048576, 1048576, &m5) == 131072);
  assert(qd_plan_recommended(QD_ARCH_MUSE_GLIMMER, 1048576, 1048576, &m5) == 65536);
  assert(qd_plan_recommended(QD_ARCH_QWEN3, 40960, 40960, &m5) == 32768);
}

int main(void) {
  suggested();
  assert(!qd_plan_has_arch(QD_ARCH_UNKNOWN) && !qd_plan_has_arch((qd_arch)999));
  for (uint32_t i = 1; i < QD_ARCH_COUNT; ++i)
    assert(qd_plan_has_arch((qd_arch)i));
  decisions();
  default_capacity();
  puts("server memory decisions: ok");
  return 0;
}
