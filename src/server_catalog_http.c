// Model catalog JSON serialization and queue status HTTP handlers.
#include "server_internal.h"
#include "chat_grammar.h"
#include "model_family.h"
#include "provider_policy.h"
#include "server_catalog.h"
#include "server_embed.h"
#include "server_lanes.h"
#include "server_queue.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The same defaults drive all catalogs and the actual prompt. Do not
// round an unsupported effort or mutate the underlying checkpoint options.
uint32_t qs_reasoning_default(const config *cfg, const model_slot *m, qc_thinking *thinking) {
  *thinking = m->thinking;
  qd_reasoning_profile profile = qd_reasoning_for(m->arch, cfg->reasoning_budget);
  if (!qc_set_default_effort(thinking, profile.effort))
    return profile.limit;
  qc_set_default_effort(thinking, profile.otherwise);
  return 0;
}

static json_t *describe_model(server *s, const model_slot *m, const qs_model_plan *plan,
                              qs_list_format format) {
  uint32_t flags = qd_capabilities(m->arch);
  if (m->arch == QD_ARCH_MISTRAL5 && !m->nemo_head)
    flags &= ~QD_CAP_MTP;
  if (m->arch == QD_ARCH_INKLING2 && plan && plan->planned && !plan->plan.draft_weights)
    flags &= ~QD_CAP_DSPARK;
  uint32_t media_caps = m->arch != QD_ARCH_UNKNOWN && m->vision.ops
                            ? m->vision.ops->capabilities : 0;
  flags = (flags & ~(QD_CAP_IMAGE | QD_CAP_AUDIO | QD_CAP_VIDEO)) |
          (flags & media_caps);
  // Only where this Mac's GPU can run the 8-bit prompt kernels.
  if (!s->hardware_known || !qd_int8_prefill(QD_PREFILL_INT8, &s->hardware, NULL, 0))
    flags &= ~QD_CAP_INT8_PREFILL;
  // Match the tokenizer even for a renamed, text-only Dust checkpoint.
  // Its fixed single-turn protocol cannot handle a coding agent's conversations.
  if (m->arch == QD_ARCH_QWEN35) {
    int consolidated;
    json_t *config = qd_load_model_config(m->dir, &consolidated, NULL, 0);
    int dust = qd_is_dust(config, m->dir);
    json_decref(config);
    if (dust) {
      if (format != QS_LIST_OPENAI)
        return NULL;
      flags &= ~QD_CAP_TOOLS;
    }
  }
  uint32_t capacity = m->chosen ? m->chosen : m->cache.capacity;
  qc_thinking thinking;
  uint32_t budget = qs_reasoning_default(s->cfg, m, &thinking);
  if (format == QS_LIST_OPENCODE)
    return qs_opencode_model(m->name, capacity, flags, &thinking);
  if (format == QS_LIST_CODEX)
    return qs_codex_model(m->name, capacity, flags, &thinking);
  static const struct { uint32_t flag; const char *key;
  } features[] = {{QD_CAP_CHAT, "chat"},
                  {QD_CAP_SAMPLING, "sampling"},
                  {QD_CAP_REPETITION, "repetition_penalty"},
                  {QD_CAP_INT8_PREFILL, "int8_prefill"},
                  {QD_CAP_SSD_EXPERTS, "ssd_experts"},
                  {QD_CAP_REUSE, "prefix_reuse"},
                  {QD_CAP_PARK, "parking"},
                  {QD_CAP_NVFP4, "nvfp4"},
                  {QD_CAP_KV_Q8, "kv_q8"},
                  {QD_CAP_COPIES, "copies"},
                  {QD_CAP_MTP, "mtp"},
                  {QD_CAP_DFLASH, "dflash2"},
                  {QD_CAP_DSPARK, "dspark"},
                  {QD_CAP_IMAGE, "image_input"},
                  {QD_CAP_AUDIO, "audio_input"},
                  {QD_CAP_VIDEO, "video_input"},
                  {QD_CAP_TOOLS, "tools"}};
  json_t *caps = json_array();
  for (size_t j = 0; j < sizeof features / sizeof *features; ++j)
    if (flags & features[j].flag)
      json_array_append_new(caps, json_string(features[j].flag == QD_CAP_DFLASH
                                                  ? qd_family_draft(m->arch) : features[j].key));
  if (qc_has_reply_grammar((int)m->arch)) // response_format, required calls and strict tools
    json_array_append_new(caps, json_string("structured_outputs"));
  ql_snapshot snap;
  ql_get_snapshot(&s->lanes, &snap);
  char draft[64] = "", prefill[8] = "";
  const qd_model_family *family = qd_family(m->arch);
  int active = 0, dflash_cap = family ? family->dflash_max_rows : 0;
  pthread_mutex_lock(&s->meta_lock);
  if (snap.lanes[QL_LANE_LLM].loaded && s->published_stamp == m->stamp &&
      !strcmp(s->published_name, m->name)) {
    active = 1;
    snprintf(draft, sizeof draft, "%s", s->active_draft);
    snprintf(prefill, sizeof prefill, "%s", s->active_prefill);
    if (s->active_dflash_cap)
      dflash_cap = s->active_dflash_cap;
  }
  pthread_mutex_unlock(&s->meta_lock);
  json_t *meta = json_pack("{s:s,s:s,s:o,s:b,s:s}", "architecture", qd_arch_name(m->arch),
                           "lane", "llm", "capabilities", caps, "active", active,
                           "kv_cache", qd_kv_name(m->cache.kv_cache_q4));
  if (m->kv_retrieval_tokens)
    json_object_set_new(meta, "kv_retrieval_tokens", json_integer(m->kv_retrieval_tokens));
  if (m->stamp)
    json_object_set_new(meta, "discovered", json_true());
  if (m->dflash[0])
    json_object_set_new(meta, "dflash_max_rows",
                        json_integer(m->dflash_max_rows ? m->dflash_max_rows : dflash_cap));
  if (active && draft[0])
    json_object_set_new(meta, "draft_mode", json_string(draft));
  if (active && prefill[0])
    json_object_set_new(meta, "prefill", json_string(prefill));
  json_t *memory = plan ? qs_memory_json(plan, &s->hardware) : NULL;
  if (memory)
    json_object_set_new(meta, "memory", memory);
  if (plan && plan->planned && plan->plan.model_positions)
    json_object_set_new(meta, "model_max_context", json_integer(plan->plan.model_positions));
  if (plan && plan->planned && plan->max_tight)
    json_object_set_new(meta, "recommended_context",
                        json_integer(qd_plan_recommended(m->arch, plan->max_fits, plan->max_tight,
                                                         &s->hardware)));
  if (budget)
    json_object_set_new(meta, "reasoning_budget", json_integer(budget));
  if (flags & QD_CAP_CHAT)
    json_object_set_new(meta, "thinking", qc_thinking_quench(&thinking));
  return json_pack("{s:s,s:s,s:i,s:s,s:i,s:i,s:o*,s:o}", "id", m->name,
                   "object", "model", "created", 0, "owned_by", "quench",
                   "context_length", (int)capacity, "max_model_len", (int)capacity,
                   "reasoning",
                   qc_thinking_json(&thinking), "quench", meta);
}

json_t *model_json(server *s, uint32_t i, qs_list_format format) {
  qs_model_plan plan;
  pthread_mutex_lock(&s->plan_lock);
  int planned = s->plan_ready[i];
  if (planned)
    plan = s->plans[i];
  model_slot m = s->cfg->models[i]; // a client can choose its context meanwhile
  pthread_mutex_unlock(&s->plan_lock);
  return describe_model(s, &m, planned ? &plan : NULL, format);
}

json_t *discovered_json(server *s, const qs_entry *e, qs_list_format format) {
  model_slot m;
  discovered_slot(s->cfg, &m, e);
  qs_model_plan plan = e->plan;
  if (chosen_plan(s, &m, &plan))
    m.chosen = plan.capacity;
  return describe_model(s, &m, &plan, format);
}

static json_t *image_model_json(server *s, uint32_t i) {
  const media_slot *im = &s->cfg->image_models[i];
  ql_snapshot snap;
  ql_get_snapshot(&s->lanes, &snap);
  int loaded = snap.lanes[QL_LANE_IMAGE].loaded;
  json_t *caps = json_pack("[s,s]", "image_generation", "image_edit");
  json_t *meta = json_pack("{s:s,s:s,s:o,s:b,s:b,s:i}", "architecture",
                           "flux2_klein", "lane", "image", "capabilities", caps,
                           "active", loaded, "resident", s->cfg->image_resident,
                           "max_size", 2048);
  return json_pack("{s:s,s:s,s:i,s:s,s:o}", "id", im->name, "object", "model",
                   "created", 0, "owned_by", "quench", "quench", meta);
}

static json_t *tts_model_json(server *s, uint32_t i) {
  const media_slot *m = &s->cfg->tts_models[i];
  json_t *caps = json_pack("[s]", "audio_speech");
  const qv_tts *t = s->tts_engines[i];
  const char *arch = s->voice_api.tts_architecture && t ? s->voice_api.tts_architecture(t)
                                                        : "supertonic2";
  int streaming = s->voice_api.tts_synthesize_stream != NULL;
  json_t *meta = json_pack("{s:s,s:s,s:s,s:o,s:b,s:b}", "architecture", arch, "lane", "tts",
                           "device", tts_device(s, t), "capabilities", caps, "active", t != NULL,
                           "streaming", streaming);
  if (s->voice_api.tts_sample_rate && t) {
    uint32_t rate = s->voice_api.tts_sample_rate(t);
    if (rate)
      json_object_set_new(meta, "sample_rate", json_integer((json_int_t)rate));
  }
  if (!strcmp(arch, "qwen3_tts") && t) {
    if (s->voice_api.tts_variant) {
      const char *variant = s->voice_api.tts_variant(t);
      if (variant && *variant)
        json_object_set_new(meta, "variant", json_string(variant));
    }
    if (s->voice_api.tts_size) {
      const char *sz = s->voice_api.tts_size(t);
      if (sz && *sz)
        json_object_set_new(meta, "size", json_string(sz));
    }
    if (s->voice_api.tts_speaker_count && s->voice_api.tts_speaker_name) {
      uint32_t n = s->voice_api.tts_speaker_count(t);
      if (n > 0) {
        const char *names[64];
        uint32_t count = 0;
        for (uint32_t j = 0; j < n && count < 64; ++j) {
          const char *name = s->voice_api.tts_speaker_name(t, j);
          if (name && *name)
            names[count++] = name;
        }
        for (uint32_t a = 1; a < count; ++a) {
          const char *key = names[a];
          uint32_t b = a;
          while (b > 0 && strcmp(names[b - 1], key) > 0) {
            names[b] = names[b - 1];
            --b;
          }
          names[b] = key;
        }
        json_t *arr = json_array();
        for (uint32_t j = 0; j < count; ++j)
          json_array_append_new(arr, json_string(names[j]));
        json_object_set_new(meta, "speakers", arr);
      }
    }
  }
  if (s->voice_api.tts_resident_bytes && t && !strcmp(tts_device(s, t), "metal")) {
    json_object_set_new(meta, "resident_gib",
                        json_real((double)s->voice_api.tts_resident_bytes(s->tts_engines[i]) /
                                  (double)(1ull << 30)));
    json_object_set_new(meta, "planned_gib",
                        json_real((double)s->voice_api.tts_planned_bytes(t) / (double)(1ull << 30)));
  }
  return json_pack("{s:s,s:s,s:i,s:s,s:o}", "id", m->name, "object", "model",
                   "created", 0, "owned_by", "quench", "quench", meta);
}

static json_t *asr_model_json(server *s, uint32_t i) {
  const media_slot *m = &s->cfg->asr_models[i];
  json_t *caps = json_pack("[s]", "audio_transcription");
  json_t *meta = json_pack("{s:s,s:s,s:s,s:o,s:b}", "architecture", "qwen3_asr",
                           "lane", "asr", "device", "cpu", "capabilities", caps,
                           "active", s->asr_engines[i] != NULL);
  return json_pack("{s:s,s:s,s:i,s:s,s:o}", "id", m->name, "object", "model",
                   "created", 0, "owned_by", "quench", "quench", meta);
}

static json_t *video_model_json(server *s, uint32_t i) {
  const media_slot *m = &s->cfg->video_models[i];
  ql_snapshot snap;
  ql_get_snapshot(&s->lanes, &snap);
  json_t *caps =
      json_pack("[s,s,s]", "video_generation", "audio_video", "image_to_video");
  const char *def_sampler =
      s->video_has_mlx_q6[i]
          ? "mlx-q6"
          : (s->video_has_mlx_q4[i] ? "mlx-q4" : "auto");
  json_t *meta = json_pack(
      "{s:s,s:s,s:o,s:b,s:b,s:s,s:s}", "architecture", "ltx_2_5", "lane",
      "video", "capabilities", caps, "active", snap.lanes[QL_LANE_VIDEO].active,
      "two_stage", s->video_has_upscaler[i], "default_sampler", def_sampler,
      "default_size", "768x512");
  return json_pack("{s:s,s:s,s:i,s:s,s:o}", "id", m->name, "object", "model",
                   "created", 0, "owned_by", "quench", "quench", meta);
}


static json_t *decision_model_json(server *s) {
  ql_snapshot snap;
  ql_get_snapshot(&s->lanes, &snap);
  int cpu = s->cfg->decision_cpu;
  json_t *meta = json_pack("{s:s,s:s,s:s,s:[s],s:b,s:i}", "architecture", "NemotronForDecision",
                           "lane", "decision", "device", cpu ? "cpu" : "metal",
                           "capabilities", "systemone",
                           "active", cpu || snap.lanes[QL_LANE_DECISION].loaded,
                           "context_length", DECISION_CONTEXT);
  return json_pack("{s:s,s:s,s:i,s:s,s:o}", "id", s->cfg->decision_model.name, "object", "model",
                   "created", 0, "owned_by", "quench", "quench", meta);
}

void list_models(server *s, connection *c, qs_list_format format) {
  qs_entry *entries;
  int count = qs_catalog_list(s->catalog, &entries);
  if (count < 0) {
    respond_error(c, 503, "server_error", NULL, "model directory unavailable");
    return;
  }
  json_t *list = json_array();
  for (uint32_t i = 0; i < s->cfg->model_count; ++i) {
    json_t *row = model_json(s, i, format);
    if (row)
      json_array_append_new(list, row);
  }
  for (int i = 0; i < count; ++i) {
    json_t *row = discovered_json(s, &entries[i], format);
    if (row)
      json_array_append_new(list, row);
  }
  free(entries);
  if (format == QS_LIST_OPENAI) {
    for (uint32_t i = 0; i < s->cfg->image_model_count; ++i)
      json_array_append_new(list, image_model_json(s, i));
    for (uint32_t i = 0; i < s->cfg->tts_model_count; ++i)
      json_array_append_new(list, tts_model_json(s, i));
    for (uint32_t i = 0; i < s->cfg->asr_model_count; ++i)
      json_array_append_new(list, asr_model_json(s, i));
    for (uint32_t i = 0; i < s->cfg->video_model_count; ++i)
      json_array_append_new(list, video_model_json(s, i));
    if (s->embeddings.engine)
      json_array_append_new(list, qe_model_info(s->cfg->embedding_model.name));
    if (s->classifier)
      json_array_append_new(list, decision_model_json(s));
  }
  respond_json(c, 200, format == QS_LIST_CODEX
                           ? json_pack("{s:o}", "models", list)
                           : json_pack("{s:s,s:o}", "object", "list", "data", list));
}

json_t *lookup_non_llm(server *s, const char *id) {
  if (s->embeddings.engine && !strcmp(id, s->cfg->embedding_model.name))
    return qe_model_info(id);
  if (s->classifier && !strcmp(id, s->cfg->decision_model.name))
    return decision_model_json(s);
  int idx = find_media_slot(s->cfg->image_models, s->cfg->image_model_count, id);
  if (idx >= 0)
    return image_model_json(s, (uint32_t)idx);
  idx = find_media_slot(s->cfg->tts_models, s->cfg->tts_model_count, id);
  if (idx >= 0)
    return tts_model_json(s, (uint32_t)idx);
  idx = find_media_slot(s->cfg->asr_models, s->cfg->asr_model_count, id);
  if (idx >= 0)
    return asr_model_json(s, (uint32_t)idx);
  idx = find_media_slot(s->cfg->video_models, s->cfg->video_model_count, id);
  if (idx >= 0)
    return video_model_json(s, (uint32_t)idx);
  return NULL;
}


// GET /v1/quench/queue: the generation queue now and since startup. It takes
// only the queue's own lock, so it answers while a request generates.
void queue_status(server *s, connection *c) {
  sq_stats q;
  sq_gate_stats(&s->queue, &q);
  respond_json(c, 200,
               json_pack("{s:s,s:b,s:f,s:s,s:i,s:i,s:i,s:i,s:f,s:I,s:I,s:I,s:I,s:I,s:f,s:f,s:f}",
                         "object", "quench.queue", "running", q.running, "running_s",
                         q.running_s, "running_client", q.running_client, "waiting",
                         (int)q.waiting, "paused", (int)q.paused, "waiting_clients",
                         (int)q.clients, "max_waiting", (int)q.max_waiting, "max_wait_s",
                         s->cfg->queue_wait, "served", (json_int_t)q.served, "rejected",
                         (json_int_t)q.rejected, "timed_out", (json_int_t)q.timed_out,
                         "cancelled", (json_int_t)q.cancelled, "preemptions",
                         (json_int_t)q.preemptions, "last_wait_s", q.last_wait_s,
                         "longest_wait_s", q.longest_wait_s, "recent_request_s",
                         q.service_s));
}

