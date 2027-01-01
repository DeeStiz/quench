// The command line of quench-server: every option into the configuration, and
// what start-up needs besides it (start_options).
#include "server_internal.h"
#include "decision.h"
#include "model_dirs.h"
#include "provider_policy.h"
#include "server_queue.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// argv[1] names the first model. Returns 0, or the exit status after printing
// what is wrong.
int parse_options(int argc, char **argv, const char *metallib, config *cfg, start_options *o) {
  *o = (start_options){.host = "127.0.0.1", .port = 8090};
  int budget_set = 0;
  const char *alt_drafts[MAX_MODELS - 1];
  const char *row_limits[MAX_MODELS];
  uint32_t draft_count = 0, limit_count = 0;
  *cfg = (config){.model_count = 1,
                  .image_resident = 1, .gpu_budget_gib = 32.0,
                  .queue_depth = 64,
                  .preempt_slice_s = 0.5, .preempt_max_gib = 2.0,
                  .reuse = 1, .park = 8, .warm = 300, .temperature = -1, .top_p = -1,
                  .presence = NAN, .repetition = NAN, .top_k = -1, .stable_tool_context = 1};
  cfg->tune.server = 1;
  cache_settings defaults = {.park_gib = 8};
  const char *overrides[CACHE_KEYS][MAX_MODELS];
  uint32_t counts[CACHE_KEYS] = {0};
  qd_model_dir(argv[1], cfg->models[0].dir, sizeof cfg->models[0].dir);
  default_model_name(cfg->models[0].dir, cfg->models[0].name,
                     sizeof cfg->models[0].name);
  cfg->metallib = metallib;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i];
    const char *value = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--early-prefix-mark")) { cfg->early_mark = 1; continue; }
    if (!strcmp(a, "--save-conversations")) { cfg->save_chats = 1; continue; }
    if (!strcmp(a, "--bulk-copy")) { cfg->bulk_copy = 1; continue; }
    if (!strcmp(a, "--preempt")) { cfg->preempt = 1; continue; }
    if (!strcmp(a, "--no-preempt")) { cfg->preempt = 0; continue; }
    if (!strcmp(a, "--preempt-slice-s")) {
      if (!value || parse_real(value, 0.05, 60.0, &cfg->preempt_slice_s))
        return usage_exit("--preempt-slice-s requires 0.05-60 seconds");
      ++i;
      continue;
    }
    if (!strcmp(a, "--preempt-max-gib")) {
      if (!value || parse_real(value, 0.0, 64.0, &cfg->preempt_max_gib))
        return usage_exit("--preempt-max-gib requires 0 (no cap) or <= 64 GiB");
      ++i;
      continue;
    }
    if (!strcmp(a, "--defer-opencode-background")) { cfg->defer_opencode = 1; continue; }
    if (!strcmp(a, "--compact-opencode-tools")) { cfg->compact_tools = 1; continue; }
    if (!strcmp(a, "--stable-tool-context")) { cfg->stable_tool_context = 1; continue; }
    if (!strcmp(a, "--no-stable-tool-context")) { cfg->stable_tool_context = 0; continue; }
    if (!strcmp(a, "--reasoning-budget")) {
      if (budget_set || qd_parse_reasoning_budget(value, &cfg->reasoning_budget))
        return usage_exit("--reasoning-budget requires auto, coding, unlimited or 1-1048576, once");
      budget_set = 1;
      ++i;
      continue;
    }
    if (!strcmp(a, "--step-reasoning")) { cfg->step_reasoning = 1; continue; }
    if (!strcmp(a, "--adaptive-reasoning")) { cfg->adaptive_reasoning = 1; continue; }
    if (!strcmp(a, "--no-autotune")) { cfg->tune.disabled = 1; continue; }
    if (!strcmp(a, "--explain")) { cfg->tune.explain = 1; continue; }
    if (!strcmp(a, "--optimize")) {
      if (!value || tune_mode(&cfg->tune, value)) return usage_exit("invalid --optimize");
      ++i;
      continue;
    }
    if (!strcmp(a, "--parallel")) {
      if (!value || value[0] < '1' || value[0] > '8' || value[1])
        return usage_exit("--parallel requires 1-8");
      cfg->parallel = value[0] - '0';
      ++i;
      continue;
    }
    if (!strcmp(a, "--queue-depth")) {
      long depth;
      if (!value || parse_int(value, 0, SQ_MAX_WAITING, &depth))
        return usage_exit("--queue-depth requires 0-256");
      cfg->queue_depth = (uint32_t)depth;
      ++i;
      continue;
    }
    if (!strcmp(a, "--queue-wait") || !strcmp(a, "--queue-keepalive")) {
      double *seconds = !strcmp(a, "--queue-wait") ? &cfg->queue_wait : &cfg->queue_beat;
      if (!value || parse_real(value, 0, 86400, seconds) || (*seconds > 0 && *seconds < 0.1))
        return usage_exit("--queue-wait and --queue-keepalive take 0 (off) or 0.1-86400 seconds");
      ++i;
      continue;
    }
    if (!strcmp(a, "--chunk")) {
      char *end;
      unsigned long n = value ? strtoul(value, &end, 10) : 0;
      if (!n || n > 2048 || *end) return usage_exit("invalid --chunk");
      cfg->chunk = (uint32_t)n;
      cfg->tune.chunk_set = 1;
      ++i;
      continue;
    }
    if (!strcmp(a, "--omlx-tool-descriptions")) {
      cfg->omlx_tool_descriptions = 1;
      continue;
    }
    if (!strcmp(a, "--no-dspark")) {
      cfg->no_dspark = 1;
      continue;
    }
    if (!strcmp(a, "--strict-model")) {
      cfg->strict_model = 1;
      continue;
    }
    if (!strcmp(a, "--cache-tokenizers")) {
      cfg->cache_tokenizers = 1;
      continue;
    }
    if (!strcmp(a, "--no-reuse")) {
      cfg->reuse = 0;
      continue;
    }
    if (!strcmp(a, "--allow-overcommit")) {
      cfg->allow_overcommit = 1;
      continue;
    }
    if (!strcmp(a, "--plan")) {
      cfg->plan_only = 1;
      continue;
    }
    if (!strcmp(a, "--image-staged")) {
      cfg->image_resident = 0;
      continue;
    }
    if (!value) {
      char message[256];
      snprintf(message, sizeof message, "unknown option or missing value: %s", a);
      return usage_exit(message);
    }
    ++i;
    if (!strcmp(a, "--models-dir")) {
      if (o->models_dir || !*value)
        return usage_exit("expected one nonempty --models-dir");
      o->models_dir = value;
      continue;
    }
    enum cache_key key = cache_key_for(a);
    if (key != CACHE_KEYS) {
      if (strchr(value, '=')) {
        if (counts[key] == MAX_MODELS)
          return usage_exit("too many named cache options");
        overrides[key][counts[key]++] = value;
      } else {
        if (cache_value(&defaults, key, value))
          return 2;
        if (key == CACHE_KV)
          o->global_kv = 1;
      }
    } else if (!strcmp(a, "--host"))
      o->host = value;
    else if (!strcmp(a, "--allow-origin")) {
      if (sa_allow(&cfg->access, value))
        return usage_exit("--allow-origin takes SCHEME://HOST[:PORT], such as "
                          "http://localhost:3000, up to 16 times");
    } else if (!strcmp(a, "--port")) {
      long n;
      if (parse_int(value, 0, UINT16_MAX, &n))
        return usage_exit("invalid --port");
      o->port = (int)n;
    } else if (!strcmp(a, "--model-name"))
      snprintf(cfg->models[0].name, sizeof cfg->models[0].name, "%s", value);
    else if (!strcmp(a, "--alt-model")) {
      if (cfg->model_count >= MAX_MODELS)
        return usage_exit("too many --alt-model entries");
      model_slot *slot = &cfg->models[cfg->model_count++];
      const char *eq = strchr(value, '=');
      if (eq && eq > value) {
        size_t nlen = (size_t)(eq - value);
        if (nlen >= sizeof slot->name)
          nlen = sizeof slot->name - 1;
        memcpy(slot->name, value, nlen);
        slot->name[nlen] = 0;
        qd_model_dir(eq + 1, slot->dir, sizeof slot->dir);
      } else {
        qd_model_dir(value, slot->dir, sizeof slot->dir);
        default_model_name(slot->dir, slot->name, sizeof slot->name);
      }
    } else if (!strcmp(a, "--embedding-model")) {
      media_slot *slot = &cfg->embedding_model;
      if (slot->dir[0])
        return usage_exit("only one --embedding-model is supported");
      // An explicit checkpoint filename, including relative paths. Other
      // media lanes accept names of directories under QUENCH_MODELS.
      const char *sep = strchr(value, '=');
      const char *file = sep ? sep + 1 : value;
      const char *slash = strrchr(file, '/');
      const char *name = sep ? value : slash ? slash + 1 : file;
      size_t len = sep ? (size_t)(sep - value) : strlen(name);
      if (!len || len >= sizeof slot->name || !*file || strlen(file) >= sizeof slot->dir)
        return usage_exit("expected --embedding-model [NAME=]FILE");
      memcpy(slot->name, name, len);
      slot->name[len] = 0;
      memcpy(slot->dir, file, strlen(file) + 1);
    } else if (!strcmp(a, "--image-model") || !strcmp(a, "--tts-model") ||
               !strcmp(a, "--asr-model") || !strcmp(a, "--video-model") ||
               !strcmp(a, "--decision-model")) {
      media_slot *slot = NULL;
      if (!strcmp(a, "--decision-model")) {
        if (cfg->decision_model.dir[0])
          return usage_exit("only one --decision-model is supported");
        slot = &cfg->decision_model;
      } else if (!strcmp(a, "--image-model")) {
        if (cfg->image_model_count >= MAX_IMAGE_MODELS)
          return usage_exit("too many --image-model entries");
        slot = &cfg->image_models[cfg->image_model_count++];
      } else if (!strcmp(a, "--tts-model")) {
        if (cfg->tts_model_count >= MAX_VOICE_MODELS)
          return usage_exit("too many --tts-model entries");
        slot = &cfg->tts_models[cfg->tts_model_count++];
      } else if (!strcmp(a, "--asr-model")) {
        if (cfg->asr_model_count >= MAX_VOICE_MODELS)
          return usage_exit("too many --asr-model entries");
        slot = &cfg->asr_models[cfg->asr_model_count++];
      } else {
        if (cfg->video_model_count >= MAX_VIDEO_MODELS)
          return usage_exit("too many --video-model entries");
        slot = &cfg->video_models[cfg->video_model_count++];
      }
      const char *eq = strchr(value, '=');
      if (eq && eq > value) {
        size_t nlen = (size_t)(eq - value);
        if (nlen >= sizeof slot->name)
          nlen = sizeof slot->name - 1;
        memcpy(slot->name, value, nlen);
        slot->name[nlen] = 0;
        qd_model_dir(eq + 1, slot->dir, sizeof slot->dir);
      } else {
        qd_model_dir(value, slot->dir, sizeof slot->dir);
        default_model_name(slot->dir, slot->name, sizeof slot->name);
      }
    } else if (!strcmp(a, "--kv-profile")) {
      if (o->kv_profile || !*value)
        return usage_exit("--kv-profile needs one local report");
      o->kv_profile = value;
    } else if (!strcmp(a, "--plan-memory-gib")) {
      if (parse_real(value, 0.0625, 16384, &cfg->plan_memory_gib))
        return usage_exit("invalid --plan-memory-gib");
    } else if (!strcmp(a, "--plan-gpu-family")) {
      if (parse_int(value, 1, 64, &cfg->plan_gpu_family))
        return usage_exit("invalid --plan-gpu-family");
    } else if (!strcmp(a, "--gpu-budget-gib")) {
      if (parse_real(value, 0, 1024, &cfg->gpu_budget_gib))
        return usage_exit("invalid --gpu-budget-gib");
      cfg->gpu_budget_set = 1;
    } else if (!strcmp(a, "--embedding-lane-lib")) {
      cfg->embedding_lane_lib = value;
    } else if (!strcmp(a, "--image-lane-lib")) {
      cfg->image_lane_lib = value;
    } else if (!strcmp(a, "--voice-lane-lib")) {
      cfg->voice_lane_lib = value;
    } else if (!strcmp(a, "--tts-voice")) {
      cfg->tts_voice = value;
    } else if (!strcmp(a, "--media-bin")) {
      cfg->media_bin = value;
    } else if (!strcmp(a, "--api-key"))
      cfg->key = value;
    else if (!strcmp(a, "--api-key-file")) {
      if (!(cfg->key = read_key(value)))
        return usage_exit("cannot read the API key file");
    } else if (!strcmp(a, "--record")) {
      if (value[0] != '/' || !value[1])
        return usage_exit("--record takes an absolute directory");
      cfg->record_dir = value;
    } else if (!strcmp(a, "--park-dir")) {
      if (o->park_dir || value[0] != '/' || !value[1])
        return usage_exit("--park-dir takes one absolute directory");
      o->park_dir = value;
    } else if (!strcmp(a, "--park-disk-gib")) {
      double gib;
      if (o->park_disk_bytes || parse_real(value, 0, 0x1p34, &gib) ||
          gib < 0x1p-30 || gib >= 0x1p34)
        return usage_exit("invalid --park-disk-gib");
      o->park_disk_bytes = (uint64_t)(gib * (1ull << 30));
    } else if (!strcmp(a, "--qwen4-park-tokens")) {
      long n;
      if (o->qwen4_park_tokens || parse_int(value, QD_QWEN4_MARK, QD_ENGINE_MAX_CAPACITY, &n) ||
          n % QD_QWEN4_MARK)
        return usage_exit("--qwen4-park-tokens requires a multiple of 8192 up to 1048576");
      o->qwen4_park_tokens = (uint32_t)n;
    } else if (!strcmp(a, "--glimmer-prefix-dir")) {
      if (o->prefix_dir || value[0] != '/' || !value[1])
        return usage_exit("--glimmer-prefix-dir takes one absolute directory");
      o->prefix_dir = value;
    } else if (!strcmp(a, "--glimmer-prefix-gib")) {
      double gib;
      if (o->prefix_bytes || parse_real(value, 0, 0x1p34, &gib) ||
          gib < 0x1p-30 || gib >= 0x1p34)
        return usage_exit("invalid --glimmer-prefix-gib");
      o->prefix_bytes = (uint64_t)(gib * (1ull << 30));
    } else if (!strcmp(a, "--park")) {
      long n;
      if (parse_int(value, 0, UINT32_MAX, &n))
        return usage_exit("invalid --park");
      cfg->park = (uint32_t)n;
    } else if (!strcmp(a, "--keep-warm")) {
      if (parse_real(value, 0, FLT_MAX, &cfg->warm))
        return usage_exit("invalid --keep-warm");
    } else if (!strcmp(a, "--temperature")) {
      if (parse_real(value, 0, FLT_MAX, &cfg->temperature))
        return usage_exit("invalid --temperature");
    } else if (!strcmp(a, "--top-p")) {
      if (parse_real(value, 0, 1, &cfg->top_p))
        return usage_exit("invalid --top-p");
    } else if (!strcmp(a, "--top-k")) {
      if (parse_int(value, -1, UINT32_MAX, &cfg->top_k))
        return usage_exit("invalid --top-k");
      if (cfg->top_k == -1)
        cfg->top_k = 0;
    } else if (!strcmp(a, "--presence-penalty")) {
      if (parse_real(value, -FLT_MAX, FLT_MAX, &cfg->presence))
        return usage_exit("invalid --presence-penalty");
    } else if (!strcmp(a, "--repetition-penalty")) {
      if (parse_real(value, 1, FLT_MAX, &cfg->repetition))
        return usage_exit("invalid --repetition-penalty");
    } else if (!strcmp(a, "--decision-device")) {
      if (strcmp(value, "metal") && strcmp(value, "cpu"))
        return usage_exit("expected --decision-device metal|cpu");
      cfg->decision_cpu = !strcmp(value, "cpu");
    } else if (!strcmp(a, "--metallib"))
      cfg->metallib = value;
    else if (!strcmp(a, "--dflash"))
      qd_model_dir(value, cfg->models[0].dflash, sizeof cfg->models[0].dflash);
    else if (!strcmp(a, "--dflash-max-rows")) {
      if (limit_count >= MAX_MODELS)
        return usage_exit("too many --dflash-max-rows entries");
      row_limits[limit_count++] = value;
    } else if (!strcmp(a, "--alt-dflash")) {
      if (draft_count >= MAX_MODELS - 1)
        return usage_exit("too many --alt-dflash entries");
      alt_drafts[draft_count++] = value;
    } else
{
      char message[256];
      snprintf(message, sizeof message, "unknown option %s", a);
      return usage_exit(message);
    }
  }
  // A positional Decision checkpoint can also serve alone without opening Metal.
  if (budget_set && (cfg->adaptive_reasoning || cfg->step_reasoning))
    return usage_exit("--reasoning-budget conflicts with --adaptive-reasoning and --step-reasoning");
  if (decision_is_checkpoint(cfg->models[0].dir)) {
    if (budget_set)
      return usage_exit("--reasoning-budget requires a chat model");
    if (cfg->model_count != 1 || cfg->decision_model.dir[0] || cfg->models[0].dflash[0])
      return usage_exit("for mixed serving use a chat primary and --decision-model");
    snprintf(cfg->decision_model.dir, sizeof cfg->decision_model.dir, "%s", cfg->models[0].dir);
    snprintf(cfg->decision_model.name, sizeof cfg->decision_model.name, "%s", cfg->models[0].name);
    cfg->model_count = 0;
    cfg->warm = 0;
  }
  for (uint32_t i = 0; i < cfg->model_count; ++i)
    cfg->models[i].cache = defaults;
  // Drop-ins use BF16 and the planned capacity, but inherit the global
  // parking budget (including whether tuning may choose it).
  cfg->discovery_cache.park_gib = defaults.park_gib;
  cfg->discovery_cache.park_set = defaults.park_set;
  for (enum cache_key key = 0; key < CACHE_KEYS; ++key) {
    for (uint32_t i = 0; i < counts[key]; ++i) {
      const char *arg = overrides[key][i], *eq = strchr(arg, '=');
      model_slot *m = named_slot(cfg, arg, (size_t)(eq - arg));
      if (!m || o->specified[key][m - cfg->models])
        return usage_exit("each named cache option requires a unique registered model");
      o->specified[key][m - cfg->models] = 1;
      if (cache_value(&m->cache, key, eq + 1))
        return 2;
    }
  }
  // Resolve after parsing so option order cannot change the target model.
  for (uint32_t i = 0; i < draft_count; ++i) {
    const char *arg = alt_drafts[i], *eq = strchr(arg, '=');
    if (!eq || eq == arg || !eq[1])
      return usage_exit("--alt-dflash requires NAME=DIR");
    model_slot *m = named_slot(cfg, arg, (size_t)(eq - arg));
    if (!m || m == cfg->models || m->dflash[0])
      return usage_exit("--alt-dflash requires a unique alternate model");
    qd_model_dir(eq + 1, m->dflash, sizeof m->dflash);
  }
  for (uint32_t i = 0; i < limit_count; ++i) {
    const char *arg = row_limits[i], *eq = strchr(arg, '=');
    const char *n = eq ? eq + 1 : arg;
    char *end;
    unsigned long rows = strtoul(n, &end, 10);
    if (*n < '0' || *n > '9' || *end || !rows || rows > UINT8_MAX)
      return usage_exit("invalid --dflash-max-rows");
    model_slot *m = eq ? named_slot(cfg, arg, (size_t)(eq - arg)) : cfg->models;
    if (!m || !m->dflash[0] || m->dflash_max_rows)
      return usage_exit("invalid --dflash-max-rows (requires a unique DFlash2 model)");
    m->dflash_max_rows = (uint32_t)rows;
  }
  if (!cfg->plan_only && (cfg->plan_memory_gib > 0 || cfg->plan_gpu_family))
    return usage_exit("--plan-memory-gib and --plan-gpu-family require --plan");
  return 0;
}
