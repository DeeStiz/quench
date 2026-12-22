// CLI option parsers and --plan JSON reporting for quench-server.
#include "server_internal.h"
#include "model_family.h"
#include "model_plan.h"
#include "server_catalog.h"
#include "server_plan.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

char *read_key(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f)
    return NULL;
  char line[512] = {0};
  if (!fgets(line, sizeof line, f))
    line[0] = 0;
  fclose(f);
  line[strcspn(line, "\r\n")] = 0;
  return line[0] ? strdup(line) : NULL;
}

int usage_exit(const char *message) {
  fprintf(stderr,
          "%s\nusage: quench-server MODEL [--host 127.0.0.1] [--port 8090] "
          "[--model-name NAME] [--models-dir DIR] [--alt-model [NAME=]MODEL] [--decision-model [NAME=]DIR] [--decision-device metal|cpu] [--embedding-model [NAME=]FILE] [--embedding-lane-lib PATH] [--image-model [NAME=]DIR] [--tts-model [NAME=]DIR] [--tts-voice WAV] [--asr-model [NAME=]DIR] [--video-model [NAME=]DIR] [--image-staged] [--gpu-budget-gib GIB] [--allow-overcommit] [--plan [--plan-memory-gib GIB] [--plan-gpu-family N]] [--image-lane-lib PATH] [--voice-lane-lib PATH] [--media-bin PATH] [--strict-model] [--cache-tokenizers] [--no-dspark] "
          "[--api-key KEY | --api-key-file PATH] "
          "[--adaptive-reasoning] [--step-reasoning] [--compact-opencode-tools] [--defer-opencode-background] [--bulk-copy] [--early-prefix-mark] [--preempt] [--no-preempt] [--preempt-slice-s S] [--preempt-max-gib GIB] [--no-autotune] [--optimize auto|latency|throughput|memory] [--explain] [--chunk N] [--parallel N] [--queue-depth N] [--queue-wait S] [--queue-keepalive S] [--capacity [NAME=]N] [--no-reuse] [--park N] [--park-gib [NAME=]GIB] [--park-dir DIR --park-disk-gib GIB] [--glimmer-prefix-dir DIR --glimmer-prefix-gib GIB] [--keep-warm S] "
          "[--kv-cache [NAME=]bf16|nvfp4] [--dflash DIR] [--alt-dflash NAME=DIR] "
          "[--dflash-max-rows [NAME=]N] [--omlx-tool-descriptions] "
          "[--temperature T] [--top-p P] [--top-k K] [--presence-penalty X] "
          "[--metallib PATH]\n"
          "       quench-server --version\n",
          message);
  return 2;
}

int parse_real(const char *s, double min, double max, double *result) {
  char *end;
  errno = 0;
  double v = strtod(s, &end);
  if (errno || s == end || *end || !isfinite(v) || v < min || v > max ||
      (v != 0 && (float)v == 0))
    return -1;
  *result = v;
  return 0;
}

int parse_int(const char *s, long min, long max, long *result) {
  char *end;
  errno = 0;
  long v = strtol(s, &end, 10);
  if (errno || s == end || *end || v < min || v > max)
    return -1;
  *result = v;
  return 0;
}

void default_model_name(const char *dir, char *out, size_t size) {
  const char *base = strrchr(dir, '/');
  snprintf(out, size, "%s", base && base[1] ? base + 1 : dir);
  if (!out[0])
    snprintf(out, size, "quench");
}

// Match a registration exactly, without the request-time provider prefix.
model_slot *named_slot(config *cfg, const char *name, size_t len) {
  for (uint32_t i = 0; i < cfg->model_count; ++i) {
    model_slot *m = &cfg->models[i];
    if (len && strlen(m->name) == len && !memcmp(m->name, name, len))
      return m;
  }
  return NULL;
}

// Resolve per-model cache choices after all models are registered, just
// like named DFlash limits. Unqualified values remain server-wide defaults.
enum cache_key cache_key_for(const char *option) {
  if (!strcmp(option, "--kv-cache"))
    return CACHE_KV;
  if (!strcmp(option, "--capacity"))
    return CACHE_CAPACITY;
  if (!strcmp(option, "--park-gib"))
    return CACHE_PARK;
  return CACHE_KEYS;
}

int cache_value(cache_settings *cache, enum cache_key key, const char *value) {
  if (key == CACHE_KV) {
    if (strcmp(value, "bf16") && strcmp(value, "nvfp4"))
      return usage_exit("invalid --kv-cache (use bf16 or nvfp4)");
    cache->kv_cache_q4 = !strcmp(value, "nvfp4");
  } else if (key == CACHE_CAPACITY) {
    long capacity;
    if (parse_int(value, 64, QD_ENGINE_MAX_CAPACITY, &capacity))
      return usage_exit("capacity outside 64-131,200");
    cache->capacity = (uint32_t)capacity;
  } else {
    if (parse_real(value, 0, 0x1p34, &cache->park_gib) || cache->park_gib >= 0x1p34)
      return usage_exit("invalid --park-gib");
    cache->park_set = 1;
  }
  return 0;
}

// --plan: every LLM's memory plan and the decision the server would take at
// startup, as JSON on stdout with the log lines on stderr. Opens no model,
// lane or stage device. Status 1 when the server would refuse to start.
int print_plan(server *s) {
  const config *cfg = s->cfg;
  const qd_hardware *hw = &s->hardware;
  json_t *models = json_array();
  int starts = 1;
  for (uint32_t i = 0; i < cfg->model_count; ++i) {
    qs_model_plan plan;
    qs_decision fit;
    char line[1024];
    slot_plan(s, i, &plan);
    qs_decide(&plan, hw, 0, i == 0, cfg->allow_overcommit, &fit);
    qs_plan_line(&plan, hw, line, sizeof line);
    fprintf(stderr, "%s\n", line);
    if (fit.action != QS_LOAD)
      fprintf(stderr, "%s%s\n", fit.action == QS_WARN || i ? "warning: " : "", fit.message);
    if (!i && fit.action == QS_REFUSE)
      starts = 0;
    if (!i && cfg->models[0].arch == QD_ARCH_UNKNOWN) {
      // A real start stops here too: the primary must be a supported family.
      char why[1024];
      qd_detect_arch(cfg->models[0].dir, why, sizeof why);
      fprintf(stderr, "%s\n", why);
      starts = 0;
    }
    json_t *entry = qs_plan_json(&plan, hw, &fit);
    if (entry) {
      json_object_set_new(entry, "role", json_string(i ? "alternate" : "primary"));
      json_object_set_new(entry, "architecture", json_string(qd_arch_name(cfg->models[i].arch)));
    }
    json_array_append_new(models, entry ? entry : json_null());
  }
  qs_entry *entries;
  int count = qs_catalog_list(s->catalog, &entries);
  if (count < 0) {
    json_decref(models);
    return usage_exit("model directory unavailable");
  }
  for (int i = 0; i < count; ++i) {
    qs_decision fit;
    qs_decide(&entries[i].plan, hw, 0, 0, 0, &fit);
    json_t *row = qs_plan_json(&entries[i].plan, hw, &fit);
    json_object_set_new(row, "role", json_string("discovered"));
    json_object_set_new(row, "architecture", json_string(qd_arch_name(entries[i].arch)));
    json_array_append_new(models, row);
  }
  free(entries);
  // The stage device's own verdict on the GPU (qd_hardware_support): a real
  // start stops in stage_open on a GPU it refuses.
  qd_gpu_support gpu = {.status = QD_GPU_UNCHECKED};
  if (s->hardware_known && cfg->model_count) {
    qd_hardware_support(hw, &gpu);
    fprintf(stderr, "%s\n", gpu.summary);
    if (gpu.status == QD_GPU_UNSUPPORTED)
      starts = 0;
  }
  json_t *out = json_pack(
      "{s:b,s:b,s:b,s:{s:I,s:I,s:I,s:I,s:b,s:b,s:s,s:s,s:s},s:o}", "starts", starts,
      "allow_overcommit", cfg->allow_overcommit, "hardware_known", s->hardware_known, "hardware",
      "memory", (json_int_t)hw->memory, "working_set",
      (json_int_t)(s->hardware_known ? qd_hardware_gpu_limit(hw) : 0), "max_buffer",
      (json_int_t)hw->max_buffer, "apple_family", (json_int_t)hw->apple_family, "measured",
      hw->measured, "simulated", hw->simulated, "gpu", hw->gpu, "gpu_support",
      qd_gpu_status_name(gpu.status), "gpu_summary", gpu.summary, "models", models);
  if (out) {
    if (cfg->embedding_model.dir[0])
      json_object_set_new(out, "embedding", json_pack("{s:s,s:b,s:b}", "model",
                          cfg->embedding_model.name, "planned", 0, "validated", 0));
    json_dumpf(out, stdout, JSON_INDENT(1));
    puts("");
  }
  json_decref(out);
  return starts ? 0 : 1;
}

