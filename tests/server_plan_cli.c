// The memory plan and decision quench-server would make for one model
// (src/server_plan.c), as JSON, on this machine or a simulated Mac. For
// tests/server_plan_test.py; the server itself needs Metal to build.
//
// server_plan_cli MODEL [--name NAME] [--capacity N|max] [--chunk N]
//   [--kv-cache bf16|nvfp4] [--prefill auto|bf16|int8] [--dflash DIR]
//   [--no-dspark] [--no-tune]
//   [--memory-gib G] [--gpu-family N] [--resident-gib G] [--switch]
//   [--allow-overcommit]
#include "../src/int8_prefill.h"
#include "../src/model_family.h"
#include "../src/server_plan.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const qs_model *model;
  const qd_hardware *hw;
  qs_model_plan *plan;
} job;

static void *plan_on_thread(void *ctx) {
  job *j = ctx;
  qs_plan_model(j->model, j->hw, j->plan);
  return NULL;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fputs("usage: server_plan_cli MODEL [options]\n", stderr);
    return 2;
  }
  qs_model m = {.name = argv[1], .directory = argv[1], .capacity_default = 1};
  double memory_gib = 0, resident_gib = 0;
  uint32_t family = 0;
  int startup = 1, overcommit = 0;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--no-dspark"))
      m.no_dspark = 1;
    else if (!strcmp(a, "--no-tune"))
      m.no_tune = 1;
    else if (!strcmp(a, "--switch"))
      startup = 0;
    else if (!strcmp(a, "--allow-overcommit"))
      overcommit = 1;
    else if (!v)
      return 2;
    else if (!strcmp(a, "--name"))
      m.name = v, ++i;
    else if (!strcmp(a, "--capacity"))
      m.capacity = strcmp(v, "max") ? (uint32_t)strtoul(v, NULL, 10) : QS_CAPACITY_MAX,
      m.capacity_default = 0, ++i;
    else if (!strcmp(a, "--chunk"))
      m.chunk = (uint32_t)strtoul(v, NULL, 10), ++i;
    else if (!strcmp(a, "--kv-cache")) {
      if (qd_kv_parse(v, &m.kv_nvfp4))
        return 2;
      ++i;
    }
    else if (!strcmp(a, "--prefill")) {
      qd_prefill prefill;
      if (qd_prefill_parse(v, &prefill))
        return 2;
      m.prefill = prefill, ++i;
    } else if (!strcmp(a, "--expert-memory")) {
      if (qd_expert_memory_parse(v, &m.expert_bytes))
        return 2;
      ++i;
    } else if (!strcmp(a, "--dflash"))
      m.dflash_dir = v, ++i;
    else if (!strcmp(a, "--memory-gib"))
      memory_gib = strtod(v, NULL), ++i;
    else if (!strcmp(a, "--gpu-family"))
      family = (uint32_t)strtoul(v, NULL, 10), ++i;
    else if (!strcmp(a, "--resident-gib"))
      resident_gib = strtod(v, NULL), ++i;
    else
      return 2;
  }
  char error[512];
  m.arch = qd_detect_arch(m.directory, error, sizeof error);
  qd_hardware hw;
  int known = 1;
  if (memory_gib > 0)
    qd_hardware_assume(&hw, (uint64_t)(memory_gib * 1073741824.0));
  else
    known = !qd_hardware_probe(&hw);
  if (family && family != hw.apple_family) {
    // As quench check --gpu-family and quench-server --plan-gpu-family.
    hw.apple_family = family;
    hw.simulated = hw.measured;
    hw.unified = 1;
    hw.metal4 = QD_HW_UNKNOWN;
    hw.os_major = hw.os_minor = 0;
  }
  if (m.capacity) {
    // As quench-server resolves --capacity before it plans.
    char why[1280];
    uint32_t capacity;
    if (qs_resolve_capacity(&m, known ? &hw : NULL, &capacity, why, sizeof why)) {
      json_t *refused = json_pack("{s:s,s:I}", "capacity_error", why, "capacity",
                                  (json_int_t)capacity);
      json_dumpf(refused, stdout, JSON_COMPACT);
      puts("");
      json_decref(refused);
      return 2;
    }
    m.capacity = capacity;
  }
  qs_model_plan plan;
  qs_decision fit;
  char line[1024];
  // On a thread with the default stack, as the server's workers plan.
  job work = {&m, known ? &hw : NULL, &plan};
  pthread_t thread;
  if (pthread_create(&thread, NULL, plan_on_thread, &work) || pthread_join(thread, NULL))
    return 3;
  qs_decide(&plan, &hw, (uint64_t)(resident_gib * 1073741824.0), startup, overcommit, &fit);
  qs_plan_line(&plan, &hw, line, sizeof line);
  json_t *out = qs_plan_json(&plan, &hw, &fit);
  if (!out)
    return 3;
  json_object_set_new(out, "line", json_string(line));
  json_object_set_new(out, "architecture", json_string(qd_arch_name(m.arch)));
  json_t *memory = qs_memory_json(&plan, &hw);
  if (memory)
    json_object_set_new(out, "memory", memory);
  json_dumpf(out, stdout, JSON_COMPACT);
  puts("");
  json_decref(out);
  return fit.action == QS_REFUSE;
}
