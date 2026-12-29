// CLI option parsers and --plan JSON reporting for quench-server.
#include "server_internal.h"
#include "model_dirs.h"
#include "model_family.h"
#include "model_plan.h"
#include "park_store.h"
#include "program_path.h"
#include "server_catalog.h"
#include "server_plan.h"
#include "version.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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
  fprintf(stderr, "%s\nusage: quench-server MODEL [options]\n"
                  "Run quench-server --help for the options.\n", message);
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
  qd_model_name(dir, out, size);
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
  if (!strcmp(option, "--prefill"))
    return CACHE_PREFILL;
  if (!strcmp(option, "--expert-memory"))
    return CACHE_EXPERTS;
  if (!strcmp(option, "--nemo-mtp"))
    return CACHE_NEMO_MTP;
  return CACHE_KEYS;
}

int cache_value(cache_settings *cache, enum cache_key key, const char *value) {
  if (key == CACHE_KV) {
    if (qd_kv_parse(value, &cache->kv_cache_q4))
      return usage_exit("invalid --kv-cache (use bf16, nvfp4, q8 or k8v4)");
  } else if (key == CACHE_CAPACITY) {
    long capacity;
    // The model's own limits are checked once every option is known
    // (qs_resolve_capacity).
    if (!strcmp(value, "max"))
      capacity = QS_CAPACITY_MAX;
    else if (parse_int(value, QS_CAPACITY_MIN, INT32_MAX, &capacity))
      return usage_exit("--capacity takes a number of positions, 64 or more, or max");
    cache->capacity = (uint32_t)capacity;
  } else if (key == CACHE_PREFILL) {
    if (qd_prefill_parse(value, &cache->prefill))
      return usage_exit("invalid --prefill (use auto, bf16 or int8)");
  } else if (key == CACHE_NEMO_MTP) {
    long depth;
    if (parse_int(value, 1, 3, &depth))
      return usage_exit("--nemo-mtp requires a draft depth of 1, 2 or 3");
    cache->nemo_mtp = (uint32_t)depth;
  } else if (key == CACHE_EXPERTS) {
    if (qd_expert_memory_parse(value, &cache->expert_bytes))
      return usage_exit("--expert-memory takes auto, all or a number of GiB");
  } else {
    if (parse_real(value, 0, 0x1p34, &cache->park_gib) || cache->park_gib >= 0x1p34)
      return usage_exit("invalid --park-gib");
    cache->park_set = 1;
  }
  return 0;
}

// The trial uses the stock Qwen3.5 path, no neural draft, at one capacity.
int kv_key(const config *cfg, const qd_hardware *hw, char key[65]) {
  const model_slot *m = &cfg->models[0];
  if (m->arch != QD_ARCH_QWEN35 || m->dflash[0] || !cfg->tune.disabled || cfg->tune.policy != AUTO ||
      (cfg->chunk && cfg->chunk != 2048) || !m->capacity_set || m->cache.capacity < 8192 ||
      (m->cache.prefill != QD_PREFILL_DEFAULT && m->cache.prefill != QD_PREFILL_BF16) ||
      m->cache.expert_bytes || hw->simulated || getenv("QUENCH_LOOP_DEPTH") ||
      getenv("QUENCH_QWEN35_PREFILL") || getenv("QUENCH_QWEN35_DECODE"))
    return -1;
  char program[PATH_MAX], scope[384];
  struct stat st;
  if (qd_program_path(program, sizeof program) || stat(program, &st))
    return -1;
  snprintf(scope, sizeof scope, "q35-retrieval-v1/%s/%s/%s/%u/%u/%llu/%lld/%lld", QUENCH_VERSION,
           QUENCH_GIT_SHA, hw->gpu, hw->apple_family, hw->measured,
           (unsigned long long)st.st_ino, (long long)st.st_size, (long long)st.st_mtime);
  uint8_t ns[32];
  if (qp_model_namespace_hash(scope, "bf16-q8", 1, m->dir, NULL, cfg->metallib,
                              m->cache.capacity, 2048, ns))
    return -1;
  for (size_t i = 0; i < sizeof ns; ++i)
    snprintf(key + 2 * i, 3, "%02x", ns[i]);
  return 0;
}

static uint32_t retrieval_tokens(const json_t *rows, uint32_t capacity) {
  const uint32_t lengths[] = {2048, capacity / 2, capacity - 64};
  uint32_t longest = 0;
  if (json_array_size(rows) != 3)
    return 0;
  for (size_t i = 0; i < 3; ++i) {
    const json_t *row = json_array_get(rows, i);
    json_int_t n = json_integer_value(json_object_get(row, "prompt_tokens"));
    const json_t *ids = json_object_get(row, "bf16");
    const char *hash = json_string_value(json_object_get(row, "prompt_hash"));
    if (n < lengths[i] - 512 || n > lengths[i] || !json_is_true(json_object_get(row, "retrieved")) ||
        !hash || strlen(hash) != 16 || strspn(hash, "0123456789abcdef") != 16 ||
        !json_array_size(ids) || json_array_size(ids) > 64 ||
        !json_equal(ids, json_object_get(row, "q8")))
      return 0;
    size_t j;
    const json_t *id;
    json_array_foreach(ids, j, id)
      if (!json_is_integer(id) || json_integer_value(id) < 0 || json_integer_value(id) > UINT32_MAX)
        return 0;
    longest = (uint32_t)n;
  }
  return longest;
}

int select_profile_kv(config *cfg, const qd_hardware *hw, const char *path) {
  model_slot *m = &cfg->models[0];
  if (kv_key(cfg, hw, m->kv_profile_key))
    return usage_exit("--kv-profile needs Qwen3.5, --no-autotune, capacity >= 8192, "
                      "BF16 prefill, 2048-row chunks, local weights and no draft");
  json_error_t err;
  json_t *profile = json_load_file(path, JSON_REJECT_DUPLICATES, &err);
  if (!profile) {
    fprintf(stderr, "cannot read --kv-profile: %s\n", err.text);
    return 2;
  }
  const char *got = json_string_value(json_object_get(profile, "key"));
  int matches = got && !strcmp(got, m->kv_profile_key);
  m->kv_retrieval_tokens = retrieval_tokens(json_object_get(profile, "trials"), m->cache.capacity);
  json_decref(profile);
  if (!matches || !m->kv_retrieval_tokens)
    return usage_exit(matches ? "--kv-profile failed retrieval or output parity"
                              : "--kv-profile is for a different model, build, Mac or capacity");

  qd_hardware available = *hw;
  if (hw->measured)
    qd_hardware_beside(&available, qd_memory_elsewhere());
  char error[512];
  qd_plan_context *plan = qd_plan_open(m->dir, error, sizeof error);
  if (!plan)
    return usage_exit(error);
  qd_plan_options opts = {.capacity = m->cache.capacity, .chunk = 2048, .mtp_depth = -1,
                          .expert_bytes = QD_EXPERTS_ALL, .hardware = hw, .metallib = cfg->metallib};
  qd_memory_plan p;
  int failed = qd_plan_eval(plan, &opts, &p, error, sizeof error);
  if (!failed && qd_plan_fit(&p, &available) != QD_FIT_YES) {
    opts.kv_nvfp4 = QD_KV_Q8;
    failed = qd_plan_eval(plan, &opts, &p, error, sizeof error);
  }
  qd_plan_close(plan);
  if (failed)
    return usage_exit(error);
  if (qd_plan_fit(&p, &available) != QD_FIT_YES)
    return usage_exit("--kv-profile: neither BF16 nor Q8 fits with headroom; reduce memory use");
  m->cache.kv_cache_q4 = opts.kv_nvfp4;
  fprintf(stderr, "KV profile: %s at %u positions; 3/3 retrieval trials matched BF16\n",
          qd_kv_name(opts.kv_nvfp4), m->cache.capacity);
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
      char key[65];
      if (!i && plan.planned && !kv_key(cfg, hw, key))
        json_object_set_new(entry, "kv_profile_key", json_string(key));
      if (cfg->models[i].kv_retrieval_tokens)
        json_object_set_new(entry, "kv_retrieval_tokens", json_integer(cfg->models[i].kv_retrieval_tokens));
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

