// Shared internal state and helpers for quench-server HTTP handler units
// (server_main.c, server_progress.c, server_media_http.c).
#ifndef QUENCH_SERVER_INTERNAL_H
#define QUENCH_SERVER_INTERNAL_H

#include "adapter.h"
#include "chat.h"
#include "decision.h"
#include "engine.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "lane_abi.h"
#include "server_catalog.h"
#include "server_embed.h"
#include "server_http.h"
#include "server_lanes.h"
#include "server_media.h"
#include "server_memory.h"
#include "server_plan.h"
#include "server_queue.h"
#include "tuning.h"
#include "vision_input.h"

#include <jansson.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

enum {
  MAX_MODELS = 16,
  // Two extra engine slots: a discovered checkpoint and its replacement.
  ENGINE_SLOTS = MAX_MODELS + 2,
  MAX_IMAGE_MODELS = 4,
  MAX_VOICE_MODELS = 2,
  MAX_VIDEO_MODELS = 2,
  // Connection threads beyond the queue depth: the running request, the
  // media lanes and the requests that never wait (health, catalog, status).
  SPARE_CONNECTIONS = 64,
  MIN_CONTEXT = 1024, // the least a client may choose
  MAX_CHOICES = 32, // models with a context that a client chose
};

typedef struct {
  uint32_t capacity;
  int kv_cache_q4;
  double park_gib;
  int park_set;
  qd_prefill prefill; // --prefill
  uint64_t expert_bytes; // --expert-memory (qd_plan_options)
  uint32_t nemo_mtp;     // requested MTP draft depth, zero keeps copy drafts
} cache_settings;

typedef struct {
  _Atomic(qd_arch) arch; // set at startup, or on first use for a late alternate
  cache_settings cache;
  int capacity_set; // --capacity named it; otherwise cache.capacity is the default
  char kv_profile_key[65];
  uint32_t kv_retrieval_tokens;
  uint32_t chosen;  // the context a client asked for, 0 for cache.capacity
  qv_connector vision;
  int nemo_head; // has a usable MTP head
  uint64_t est_bytes, stamp;
  char dir[PATH_MAX];
  char name[256];
  char dflash[PATH_MAX];
  uint32_t dflash_max_rows;
  const char *glimmer_prefix_dir;
  uint64_t glimmer_prefix_bytes;
  const char *park_dir;
  uint64_t park_disk_bytes;
  uint32_t qwen4_park_tokens;
  qc_thinking thinking; // set before arch when that is only known later
} model_slot;

static inline uint32_t qs_nemo_depth(const model_slot *m) {
  return m->arch == QD_ARCH_MISTRAL5 && m->nemo_head ? m->cache.nemo_mtp : 0;
}

typedef struct {
  char dir[PATH_MAX];
  char name[256];
} media_slot;

typedef struct {
  const char *metallib, *key, *image_lane_lib, *voice_lane_lib, *media_bin;
  sa_rules access; // the listening address and the web pages allowed
  const char *tts_voice; // default reference clip for Qwen3-TTS (--tts-voice)
  const char *record_dir;
  model_slot models[ENGINE_SLOTS];
  cache_settings discovery_cache;
  media_slot image_models[MAX_IMAGE_MODELS];
  media_slot tts_models[MAX_VOICE_MODELS];
  media_slot asr_models[MAX_VOICE_MODELS];
  media_slot video_models[MAX_VIDEO_MODELS];
  media_slot decision_model;
  media_slot embedding_model;
  const char *embedding_lane_lib;
  int decision_cpu;
  unsigned parallel;
  // The generation queue (server_queue.h): requests that may wait, the
  // longest wait in seconds (0: no limit) and the seconds between keep-alive
  // comments to a queued streaming client (0: none).
  uint32_t queue_depth;
  double queue_wait, queue_beat;
  uint32_t reasoning_budget;
  int adaptive_reasoning, step_reasoning, compact_tools, early_mark, bulk_copy, defer_opencode;
  int preempt;
  double preempt_slice_s, preempt_max_gib;
  int save_chats; // --save-conversations
  tune_options tune;
  uint32_t chunk;
  uint32_t model_count;
  uint32_t image_model_count;
  uint32_t tts_model_count;
  uint32_t asr_model_count;
  uint32_t video_model_count;
  int image_resident;
  double gpu_budget_gib; // 0 = strict exclusive, >0 = co-resident budget
  int gpu_budget_set;
  int reuse, omlx_tool_descriptions, stable_tool_context, strict_model, cache_tokenizers, no_dspark;
  // Memory planning (server_plan.h): load a model the plan says cannot fit,
  // and --plan with the Mac it may simulate.
  int allow_overcommit, plan_only;
  double plan_memory_gib;
  long plan_gpu_family;
  uint32_t park;   // conversations kept in host memory
  double warm;     // seconds after a request to keep the GPU busy; 0 for off
  // A negative temperature, top_p or top_k means unset. Presence may
  // be signed, so its unset sentinel is NaN, as is repetition's.
  double temperature, top_p, presence, repetition;
  long top_k;
} config;

typedef struct {
  config *cfg;
  qs_catalog *catalog;
  char published_name[256];
  uint64_t published_stamp;
  ql_coordinator lanes;
  sq_gate queue; // chat and model-load requests wait here, then take the LLM lane
  pthread_mutex_t meta_lock, decision_lock;
  decision *classifier;
  qe_lane embeddings;
  // The tokenizer of /v1/messages/count_tokens (count_lock).
  pthread_mutex_t count_lock;
  qt_tokenizer *counter;
  qc_segment_cache count_segments; // count_lock
  qc_segment_cache chat_segments;  // LLM lane
  uint64_t counter_stamp;
  uint32_t active;
  char active_draft[64];
  char active_prefill[8]; // "int8" or "bf16"; empty without an engine
  int active_dflash_cap;
  qd_engine *engine;
  uint64_t engine_gen;
  uint64_t pressure_drops; // parked conversations shed since startup
  qt_tokenizer *tokenizer, *cached[ENGINE_SLOTS];
  struct qg_vocab *vocab; // the tokenizer's, once a reply had to be constrained
  int report_setup;
  struct sr_recorder *recorder; // --record, or NULL
  qv_cache *images;
  qi_lane_api image_api;
  qi_engine *image_engines[MAX_IMAGE_MODELS];
  qv_voice_lane_api voice_api;
  // GPU speech (Qwen3-TTS) yields to image and video work: a heavy request
  // waits for running speech and holds new speech back until it releases.
  pthread_mutex_t speech_mu;
  pthread_cond_t speech_cv;
  uint32_t speech_active, heavy_active;
  // A chat engine load and a cold speech engine load never overlap, so each
  // admission sees the other's memory.
  uint32_t chat_loading, speech_loading;
  int decision_drained; // acquire_decision unloaded speech (heavy_end on release)
  qv_tts *tts_engines[MAX_VOICE_MODELS];
  qv_asr *asr_engines[MAX_VOICE_MODELS];
  char media_bin[PATH_MAX];
  int video_has_mlx_q4[MAX_VIDEO_MODELS];
  int video_has_mlx_q6[MAX_VIDEO_MODELS];
  int video_has_upscaler[MAX_VIDEO_MODELS];
  // Memory plans per LLM (server_plan.h), made off the request path or on a
  // switch. plan_lock guards plans and plan_ready; hardware is set once.
  pthread_mutex_t plan_lock;
  qd_hardware hardware;
  int hardware_known;
  qs_model_plan plans[ENGINE_SLOTS];
  uint8_t plan_ready[ENGINE_SLOTS];
  // Contexts that clients chose with POST /v1/models/load, by model, until the
  // server restarts. The plan has the name and the capacity. Also plan_lock.
  struct {
    uint64_t stamp; // the slot's, so a replaced checkpoint starts over
    qs_model_plan plan;
  } choices[MAX_CHOICES];
  uint32_t choice_count;
  qsm_monitor memory; // memory-pressure shedding (server_memory.h)
} server;

// Core logging, planning, and lane coordination helpers (server_main.c).
void say(const char *format, ...);
void slot_plan(server *s, uint32_t i, qs_model_plan *out);
int chosen_plan(server *s, const model_slot *m, qs_model_plan *out);
void discovered_slot(const config *cfg, model_slot *m, const qs_entry *e);
const char *tts_device(server *s, const qv_tts *t);
void heavy_begin(server *s);
void heavy_end(server *s);
int speech_begin(server *s, qv_tts *engine);
void speech_end(server *s, int cold);
int find_media_slot(const media_slot *slots, uint32_t count,
                    const char *requested);

// Model catalog and queue status HTTP handlers (server_catalog_http.c).
typedef enum { QS_LIST_OPENAI, QS_LIST_OPENCODE, QS_LIST_CODEX } qs_list_format;
// Effective default prompt and soft limit for an otherwise unconfigured request.
uint32_t qs_reasoning_default(const config *cfg, const model_slot *model, qc_thinking *thinking);
json_t *model_json(server *s, uint32_t i, qs_list_format format);
json_t *discovered_json(server *s, const qs_entry *e, qs_list_format format);
void list_models(server *s, connection *c, qs_list_format format);
json_t *lookup_non_llm(server *s, const char *id);
void queue_status(server *s, connection *c);

// CLI parsing and --plan output helpers (server_cli.c).
enum cache_key {
  CACHE_KV, CACHE_CAPACITY, CACHE_PARK, CACHE_PREFILL, CACHE_EXPERTS, CACHE_NEMO_MTP, CACHE_KEYS
};
char *read_key(const char *path);
int usage_exit(const char *message);
int server_help(void); // src/server_help.c
int parse_real(const char *s, double min, double max, double *result);
int parse_int(const char *s, long min, long max, long *result);
void default_model_name(const char *dir, char *out, size_t size);
model_slot *named_slot(config *cfg, const char *name, size_t len);
enum cache_key cache_key_for(const char *option);
int cache_value(cache_settings *cache, enum cache_key key, const char *value);
int print_plan(server *s);
int kv_key(const config *cfg, const qd_hardware *hw, char key[65]);
int select_profile_kv(config *cfg, const qd_hardware *hw, const char *path);

// What the command line says besides the configuration (server_options.c).
typedef struct {
  int specified[CACHE_KEYS][MAX_MODELS]; // a cache option named this model
  int global_kv;                         // --kv-cache without a name
  const char *host;
  int port;
  const char *models_dir, *prefix_dir, *park_dir, *kv_profile;
  uint64_t prefix_bytes, park_disk_bytes;
  uint32_t qwen4_park_tokens;
} start_options;
int parse_options(int argc, char **argv, const char *metallib, config *cfg, start_options *o);

// Prompt-only tool context (server_tool_context.c). The catalog is owned by
// the caller. Reads replace the owned projection in *shown only when needed.
json_t *qs_stable_tools(json_t *tools, int writable);
int qs_stable_reads(json_t *messages, json_t **shown);

// Live media progress registry (server_progress.c).
int valid_progress_id(const char *id);
void progress_start(const char *id, const char *stage);
void progress_cb(const char *stage, int step, int total_steps, float fraction,
                 void *ctx);
void progress_finish(const char *id);
void quench_progress_get(connection *c, const char *id);

// Media HTTP handlers (server_media_http.c).
void images_generations(server *s, connection *c, const request *r);
void images_edits(server *s, connection *c, const request *r);
void audio_speech(server *s, connection *c, const request *r);
void audio_transcriptions(server *s, connection *c, const request *r);
void videos_generations(server *s, connection *c, const request *r);

#endif
