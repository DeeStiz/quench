// build/quench-server: an OpenAI-compatible chat server over the C engine.
//
// quench-server MODEL [--host 127.0.0.1] [--port 8090] [--model-name NAME] [--models-dir DIR]
//   [--api-key KEY | --api-key-file PATH] [--capacity [NAME=]N]
//   [--no-reuse] [--park N (8)] [--park-gib [NAME=]GIB] [--keep-warm S (300)]
//   [--queue-depth N (64)] [--queue-wait S (0: no limit)] [--queue-keepalive S (0: off)]
//   [--metallib PATH] [--allow-overcommit] [--plan]
//   [--temperature T] [--top-p P] [--top-k K] [--presence-penalty X]
//
// POST /v1/chat/completions (streaming or not), GET /v1/models,
// GET /v1/models/:id, GET /v1/opencode/models, GET /v1/codex/models, GET /health, GET /v1/quench/queue.
// Every connection has its own thread; requests for the one engine wait in a
// fair queue (server_queue.h): first come, first served for each client,
// round-robin across clients.
// IDs are sampled with the request's temperature, top_p, top_k, min_p,
// presence_penalty and seed (temperature 0 is greedy); a reasoning that
// loops is closed with </think>. Messages are rendered with the checkpoint's chat protocol
// (src/chat.c); reasoning comes back as reasoning_content and Qwen4's XML
// tool calls as OpenAI tool_calls. The engine keeps the state of recent
// prompts and continues from the longest one the next prompt extends.
#include "server_internal.h"
#include "adapter.h"
#include "api_anthropic.h"
#include "api_responses.h"
#include "chat.h"
#include "chat_form.h"
#include "chat_request.h"
#include "http_body.h"
#include "lane_abi.h"
#include "program_path.h"
#include "provider_policy.h"
#include "server_lanes.h"
#include "decision.h"
#include "server_embed.h"
#include "server_favicon.h"
#include "server_media.h"
#include "vision_input.h"
#include "engine.h"
#include "hardware.h"
#include "model_dirs.h"
#include "model_plan.h"
#include "server_plan.h"
#include "server_catalog.h"
#include "server_queue.h"
#include "server_memory.h"
#include "server_record.h"
#include "model_mark.h"
#include "park_store.h"
#include "park_shed.h"
#include "turn_state.h"
#include "tuning.h"
#include "optimization_apply.h"
#include "version.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <libproc.h>
#include <mach/mach.h>
#include <netinet/in.h>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

void say(const char *format, ...) {
  char stamp[32];
  time_t t = time(NULL);
  struct tm local;
  localtime_r(&t, &local);
  strftime(stamp, sizeof stamp, "%H:%M:%S", &local);
  fprintf(stderr, "[%s] ", stamp);
  va_list args;
  va_start(args, format);
  vfprintf(stderr, format, args);
  va_end(args);
  fputc('\n', stderr);
}

#include "stage_device.h"

// Opt-in diagnostics only. Swap counters cover the host. Footprint,
// compression and page-ins cover the server process.
static void profile_memory(const char *event, double writes) {
  struct rusage_info_v4 usage = {0};
  task_vm_info_data_t vm = {0};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  vm_statistics64_data_t stats = {0};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  mach_port_t host = mach_host_self();
  kern_return_t status = host_statistics64(host, HOST_VM_INFO64,
                                            (host_info64_t)&stats, &count);
  mach_port_deallocate(mach_task_self(), host);
  if (status != KERN_SUCCESS ||
      task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &n) != KERN_SUCCESS ||
      proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage)) {
    say("profile %s memory unavailable", event);
    return;
  }
  say("profile %s thermal=%d footprint_mib=%.1f compressed_mib=%.1f "
      "pageins=%llu host_swapins=%llu host_swapouts=%llu send_ms=%.3f",
      event, stage_thermal(), (double)usage.ri_phys_footprint / (1 << 20),
      (double)vm.compressed / (1 << 20), (unsigned long long)usage.ri_pageins,
      (unsigned long long)stats.swapins, (unsigned long long)stats.swapouts,
      writes * 1e3);
}

// ---- Connection I/O -------------------------------------------------------

// ---- Chat completions -----------------------------------------------------

typedef struct {
  connection *c;
  int stream;
  int anthropic;
  qa_stream qa;
  qr_reply qr; // for /v1/responses, which c->responses says
  const char *id, *model;
  long created;
  qc_parser *parser;
  // Accumulated output (not streaming) and streaming state.
  qc_buf reasoning, content;
  qc_buf sse_reasoning, sse_content; // coalesced within one verified block
  json_t *calls;
  uint32_t call_count;
  // Stop strings over the content.
  qc_stops stops;
  int ended, parse_failed;
  uint32_t generated;
  // The reasoning loop guard: once the reasoning loops, the next block's
  // last ID becomes </think> so the model moves on to its answer.
  qc_loop *loop;
  uint32_t think_close;
  int closed_loop, closed_budget, report_budget;
  const char *step;
  uint32_t budget;
  struct preempt_ctx *preempt;
  qc_guard *guard; // holds the reply to the form the request asked for
  int cut;         // stopped in the middle of the answer
  json_t *output;  // with --record, the reply's IDs
} reply;

static void sse(reply *x, json_t *chunk) { send_event(x->c, chunk); }

static json_t *chunk(reply *x, json_t *delta, const char *finish) {
  return json_pack("{s:s,s:s,s:I,s:s,s:[{s:i,s:o,s:s?}]}", "id", x->id, "object",
                   "chat.completion.chunk", "created", (json_int_t)x->created,
                   "model", x->model, "choices", "index", 0, "delta", delta,
                   "finish_reason", finish);
}

static int qa_emit_conn(void *ctx, const char *data, size_t len) {
  return send_all((connection *)ctx, data, len);
}

static void flush_sse(reply *x) {
  if (x->c->responses) {
    // Only one of the two holds text (deliver_content, out_reasoning).
    qr_push(&x->qr, 1, x->sse_reasoning.data, x->sse_reasoning.len);
    qr_push(&x->qr, 0, x->sse_content.data, x->sse_content.len);
    x->sse_reasoning.len = x->sse_content.len = 0;
    return;
  }
  if (x->anthropic) {
    if (x->sse_reasoning.len) {
      qa_stream_push_thinking(&x->qa, x->sse_reasoning.data,
                              x->sse_reasoning.len);
      x->sse_reasoning.len = 0;
    }
    if (x->sse_content.len) {
      qa_stream_push_text(&x->qa, x->sse_content.data, x->sse_content.len);
      x->sse_content.len = 0;
    }
    return;
  }
  if (x->sse_reasoning.len) {
    sse(x, chunk(x, json_pack("{s:s%}", "reasoning_content",
                              x->sse_reasoning.data, x->sse_reasoning.len),
                 NULL));
    x->sse_reasoning.len = 0;
  }
  if (x->sse_content.len) {
    sse(x, chunk(x, json_pack("{s:s%}", "content", x->sse_content.data,
                              x->sse_content.len),
                 NULL));
    x->sse_content.len = 0;
  }
}

static void deliver_content(void *context, const char *text, size_t len) {
  reply *x = context;
  if (!len)
    return;
  if (x->stream) {
    if (x->sse_reasoning.len)
      flush_sse(x);
    qc_buf_put(&x->sse_content, text, len);
  } else {
    qc_buf_put(&x->content, text, len);
  }
}

static void out_reasoning(void *context, const char *text, size_t len) {
  reply *x = context;
  if (x->stops.sequence)
    return;
  qc_stops_flush(&x->stops, deliver_content, x);
  if (x->loop)
    qc_loop_feed(x->loop, text, len);
  if (x->stream) {
    if (x->sse_content.len)
      flush_sse(x);
    qc_buf_put(&x->sse_reasoning, text, len);
  } else {
    qc_buf_put(&x->reasoning, text, len);
  }
}

static void out_content(void *context, const char *text, size_t len) {
  reply *x = context;
  qc_stops_push(&x->stops, text, len, deliver_content, x);
}

static void out_call(void *context, const char *name, const char *arguments) {
  reply *x = context;
  if (x->stops.sequence)
    return;
  qc_stops_flush(&x->stops, deliver_content, x);
  char id[40];
  snprintf(id, sizeof id, "call_%08x%08x%08x", arc4random(), arc4random(),
           arc4random());
  json_t *call = json_pack("{s:i,s:s,s:s,s:{s:s,s:s}}", "index",
                           (int)x->call_count, "id", id, "type", "function",
                           "function", "name", name, "arguments", arguments);
  ++x->call_count;
  if (x->stream) {
    flush_sse(x);
    if (x->anthropic) {
      qa_stream_push_tool_use(&x->qa, id, name, arguments);
      json_decref(call);
    } else if (x->c->responses) {
      qr_push_call(&x->qr, id, name, arguments);
      json_decref(call);
    } else {
      sse(x, chunk(x, json_pack("{s:[o]}", "tool_calls", call), NULL));
    }
  } else {
    json_object_del(call, "index");
    json_array_append_new(x->calls, call);
  }
}

// SSE comments keep long prompts alive and surface a closed
// reader without treating a TCP write-half close as cancellation.
static int on_prefill(void *context, uint32_t done, uint32_t total) {
  reply *x = context;
  char buf[64];
  int n = snprintf(buf, sizeof buf, ": prefill %u/%u\n\n", done, total);
  if ((x->stream ? gone(x->c) : client_left(x->c, 0)) || (x->stream && send_all(x->c, buf, (size_t)n))) {
    say("prefill cancelled at %u/%u", done, total);
    return 1;
  }
  if (done == 2048 || done % 8192 == 0)
    say("prefill %u/%u", done, total);
  return 0;
}

static int on_ids(void *context, uint32_t *ids, uint32_t count) {
  reply *x = context;
  uint32_t before = x->generated;
  for (uint32_t i = 0; i < count && !x->ended && !x->stops.sequence; ++i) {
    ++x->generated;
    int in_reason = qc_parser_in_reasoning(x->parser);
    int tok_hit =
        x->loop ? qc_loop_feed_id(x->loop, ids[i], in_reason) : 0;
    // Only the last ID in a verification block is replaceable. Leave
    // natural closes, final answers and tool JSON alone.
    if (i + 1 == count && in_reason &&
        ids[i] != x->think_close && !x->closed_loop && !x->closed_budget) {
      if (x->loop && (x->loop->looping || x->loop->cycle || tok_hit)) {
        ids[i] = x->think_close;
        x->closed_loop = 1;
        x->loop->tok_count = 0;
        x->loop->tok_loop = 0;
      } else if (x->budget && qc_parser_reasoning_tokens(x->parser) >= x->budget) {
        ids[i] = x->think_close;
        x->closed_budget = 1;
      }
    } else if (!in_reason && tok_hit) {
      x->ended = x->cut = 1;
      x->closed_loop = 1;
      break;
    }
    int r = qc_parser_push(x->parser, ids[i]);
    if (r) {
      x->ended = 1;
      x->parse_failed = r < 0;
    }
  }
  qc_guard_commit(x->guard, ids, count);
  for (uint32_t i = 0; x->output && i < x->generated - before; ++i)
    json_array_append_new(x->output, json_integer(ids[i]));
  if (x->stream)
    flush_sse(x);
  return x->ended || x->stops.sequence || (x->stream ? gone(x->c) : client_left(x->c, 0));
}

static json_t *usage(uint32_t prompt, uint32_t completion, uint32_t cached,
                     const reply *x) {
  json_t *result = json_pack("{s:i,s:i,s:i,s:{s:i},s:{s:i}}", "prompt_tokens", (int)prompt,
                   "completion_tokens", (int)completion, "total_tokens",
                   (int)(prompt + completion), "prompt_tokens_details",
                   "cached_tokens", (int)cached, "completion_tokens_details",
                   "reasoning_tokens", (int)qc_parser_reasoning_tokens(x->parser));
  if (x->report_budget)
    json_object_set_new(result, "quench_reasoning",
                        json_pack("{s:i,s:b}", "budget", (int)x->budget,
                                  "closed", x->closed_budget));
  if (x->step) {
    json_t *info = json_object_get(result, "quench_reasoning");
    json_object_set_new(info, "step", json_string(x->step));
    json_object_set_new(info, "loop_closed", json_boolean(x->closed_loop));
  }
  return result;
}

static int timer_stop;

// Slot i as reopen() opens it, for the memory planner.
static qs_model plan_request(const config *cfg, uint32_t i) {
  const model_slot *m = &cfg->models[i];
  return (qs_model){.name = m->name,
                    .directory = m->dir,
                    .dflash_dir = m->dflash,
                    .arch = m->arch,
                    .capacity = m->cache.capacity,
                    .capacity_default = !m->capacity_set,
                    .chunk = cfg->chunk,
                    .kv_nvfp4 = m->cache.kv_cache_q4,
                    .prefill = m->cache.prefill,
                    .expert_bytes = m->cache.expert_bytes,
                    .no_dspark = cfg->no_dspark,
                    .nonauto = cfg->tune.policy != AUTO, .metallib = cfg->metallib,
                    .no_tune = cfg->tune.disabled || cfg->tune.policy == MEMORY};
}

// Slot i's plan: the cached one, or made now from config.json and the
// safetensors headers, outside the lock. An alternate whose family is not
// known yet is planned again once it is.
void slot_plan(server *s, uint32_t i, qs_model_plan *out) {
  pthread_mutex_lock(&s->plan_lock);
  int ready = s->plan_ready[i];
  if (ready)
    *out = s->plans[i];
  pthread_mutex_unlock(&s->plan_lock);
  if (ready)
    return;
  qs_model m = plan_request(s->cfg, i);
  qs_plan_model(&m, s->hardware_known ? &s->hardware : NULL, out);
  if (m.arch == QD_ARCH_UNKNOWN)
    return;
  pthread_mutex_lock(&s->plan_lock);
  s->plans[i] = *out;
  s->plan_ready[i] = 1;
  pthread_mutex_unlock(&s->plan_lock);
}

// Bytes the lane coordinator should reserve/report for LLM slot idx: the
// planner's total once cached (avoiding counting disk-backed tables such as
// Qwen4's PLE as GPU RAM), falling back to the safetensors estimate until
// planned.
static uint64_t llm_resident_bytes(server *s, uint32_t idx) {
  pthread_mutex_lock(&s->plan_lock);
  uint64_t bytes =
      s->plan_ready[idx]
          ? qs_lane_bytes(&s->plans[idx], s->cfg->models[idx].est_bytes)
          : s->cfg->models[idx].est_bytes;
  pthread_mutex_unlock(&s->plan_lock);
  return bytes;
}

// Plans the alternates off the request path, so /v1/models can report their
// memory without reading a checkpoint, and warns about any a switch would
// refuse.
static void *plan_alternates(void *ctx) {
  server *s = ctx;
  for (uint32_t i = 1; i < s->cfg->model_count; ++i) {
    if (s->cfg->models[i].arch == QD_ARCH_UNKNOWN)
      continue;
    qs_model_plan plan;
    qs_decision fit;
    slot_plan(s, i, &plan);
    qs_decide(&plan, &s->hardware, 0, 0, s->cfg->allow_overcommit, &fit);
    if (fit.action != QS_LOAD)
      say("warning: %s", fit.message);
  }
  return NULL;
}

static void update_llm_meta(server *s) {
  pthread_mutex_lock(&s->meta_lock);
  const model_slot *m = &s->cfg->models[s->active];
  snprintf(s->published_name, sizeof s->published_name, "%s", s->engine ? m->name : "");
  s->published_stamp = m->stamp;
  if (s->engine) {
    snprintf(s->active_draft, sizeof s->active_draft, "%s",
             qd_engine_draft_mode(s->engine));
    snprintf(s->active_prefill, sizeof s->active_prefill, "%s", qd_engine_prefill(s->engine));
    const qd_model_family *family = qd_family(m->arch);
    s->active_dflash_cap = qd_plan.cap ? (int)qd_plan.cap : family ? family->dflash_max_rows : 0;
  } else {
    s->active_draft[0] = s->active_prefill[0] = 0;
    s->active_dflash_cap = 0;
  }
  pthread_mutex_unlock(&s->meta_lock);
}

static void evict_llm_lane(void *ctx) {
  server *s = ctx;
  if (!s->engine)
    return;
  const char *name = s->cfg->models[s->active].name;
  qv_cache_close(s->images);
  s->images = NULL;
  qd_engine_close(s->engine);
  s->engine = NULL;
  update_llm_meta(s);
  say("evicted LLM lane (%s) for GPU handoff", name);
}


static uint64_t speech_resident(server *s);
static void chat_load_begin(server *s);
static void chat_load_end(server *s);

// Decision on Metal allocates like a chat engine: no cold speech load may
// overlap it, and resident GPU speech is unloaded when both would not fit
// the working set beside the other lanes. Decision requests are serialized
// by their lane, so one flag records the drain.
static void acquire_decision(void *ctx, size_t bytes) {
  server *s = ctx;
  chat_load_begin(s);
  ql_acquire(&s->lanes, QL_LANE_DECISION, bytes);
  uint64_t speech = speech_resident(s), ws = s->hardware.working_set;
  if (speech && ws) {
    ql_snapshot snap;
    ql_get_snapshot(&s->lanes, &snap);
    uint64_t other = 0;
    for (int lane = 0; lane < QL_LANE_COUNT; ++lane)
      if (lane != QL_LANE_DECISION)
        other += snap.lanes[lane].resident_bytes;
    if (bytes + speech + other > ws) {
      heavy_begin(s);
      s->decision_drained = 1;
    }
  }
}

static void release_decision(void *ctx, size_t bytes) {
  server *s = ctx;
  ql_release(&s->lanes, QL_LANE_DECISION, bytes, bytes > 0);
  if (s->decision_drained) {
    s->decision_drained = 0;
    heavy_end(s);
  }
  chat_load_end(s);
}

static void evict_decision(void *ctx) {
  server *s = ctx;
  decision_metal_unload(s->classifier);
  say("evicted Decision lane for GPU handoff");
}

static void evict_image_lane(void *ctx) {
  server *s = ctx;
  if (!s->image_api.unload)
    return;
  int unloaded = 0;
  for (uint32_t i = 0; i < s->cfg->image_model_count; ++i) {
    if (s->image_engines[i] && s->image_api.is_loaded(s->image_engines[i])) {
      s->image_api.unload(s->image_engines[i]);
      unloaded = 1;
    }
  }
  if (unloaded)
    say("evicted image lane for GPU budget");
}

// ---- Memory pressure (server_memory.h) ------------------------------------

// The shed takes the LLM lane only when it is loaded, idle and nobody waits;
// otherwise the request holding it drains the pending level when it ends.
static int memory_try_lock(void *context) {
  return ql_try_acquire_idle(&((server *)context)->lanes, QL_LANE_LLM);
}

static void memory_unlock(void *context) {
  ql_release_idle(&((server *)context)->lanes, QL_LANE_LLM);
}

static void memory_shed(void *context, int level) {
  server *s = context;
  uint64_t freed = 0;
  uint32_t dropped = s->engine ? qd_engine_shed_parked(s->engine, level, &freed) : 0;
  say("memory pressure %s: shed %u parked conversation%s (%.1f MiB)", qd_shed_name(level),
      dropped, dropped == 1 ? "" : "s", (double)freed / (double)(1u << 20));
}

static void memory_start(server *s) {
  qsm_init(&s->memory, &(qsm_hooks){memory_try_lock, memory_unlock, memory_shed, s});
  if (qsm_start(&s->memory) < 0)
    say("warning: cannot watch memory pressure; parked conversations stay until evicted");
}

// Around every release of the LLM lane after engine work.
static void llm_release(server *s) {
  qsm_drain(&s->memory);
  ql_release(&s->lanes, QL_LANE_LLM, s->engine ? llm_resident_bytes(s, s->active) : 0,
             s->engine != NULL);
  qsm_retry(&s->memory);
}

static void *keep_warm(void *ctx) {
  server *s = ctx;
  const int profile = getenv("QUENCH_PROFILE_WARM") != NULL;
  // A 1 s timeout can already pay the full device wake-up on M5 Max.
  while (!timer_stop) {
    int timed_out =
        ql_wait_warm(&s->lanes, QL_LANE_LLM, s->cfg->warm, 750000000L, &timer_stop);
    if (timed_out && !timer_stop && ql_try_acquire_idle(&s->lanes, QL_LANE_LLM)) {
      if (s->engine) {
        if (profile)
          say("keep-warm start");
        double elapsed = qd_engine_warm(s->engine);
        if (profile || elapsed < 0)
          say("keep-warm %s %.3f ms", elapsed < 0 ? "failed" : "dispatch",
              elapsed * 1000);
      }
      qsm_drain(&s->memory);
      ql_release_idle(&s->lanes, QL_LANE_LLM);
    }
  }
  return NULL;
}

typedef struct preempt_ctx {
  server *s;
  connection *c;
  uint64_t ticket;
  double slice_s;
} preempt_ctx;

static int server_preempt_check(void *context, uint32_t generated) {
  (void)generated;
  reply *x = context;
  preempt_ctx *p = x->preempt;
  if (!p || x->c->broken || x->ended || x->stops.sequence || x->closed_loop ||
      x->closed_budget)
    return 0;
  return sq_gate_should_yield(&p->s->queue, p->ticket, p->slice_s);
}

static uint64_t model_name_key(const char *name) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (const unsigned char *p = (const unsigned char *)(name ? name : ""); *p; ++p)
    h = (h ^ *p) * 0x100000001b3ull;
  // Set high bit so discovered hashes never collide with 1..MAX_MODELS or UINT64_MAX.
  h |= 1ull << 63;
  return h == UINT64_MAX ? h - 1 : h;
}

static uint64_t slot_model_key(const server *s, uint32_t target) {
  return target >= MAX_MODELS ? model_name_key(s->cfg->models[target].name)
                              : (uint64_t)target + 1u;
}

// Say why prompts run in BF16 after --prefill asked for more.
static void explain_prefill(const server *s, const model_slot *m) {
  qd_prefill asked = m->cache.prefill;
  if ((asked != QD_PREFILL_AUTO && asked != QD_PREFILL_INT8) ||
      !strcmp(qd_engine_prefill(s->engine), "int8"))
    return;
  static const qd_hardware unknown;
  char why[160];
  if (qd_int8_prefill(asked, s->hardware_known ? &s->hardware : &unknown, why, sizeof why))
    snprintf(why, sizeof why, "the 8-bit kernels do not read this checkpoint's weights");
  say("%s: prompts run in BF16: %s", m->name, why);
}

// What the engine runs with, after tuning, for --record.
static void record_model(const server *s, const model_slot *m, const qd_engine_options *o) {
  if (!s->recorder)
    return;
  char mark[13];
  qd_model_mark(m->dir, mark);
  sr_model(s->recorder,
           json_pack("{s:s,s:s,s:i,s:i,s:i,s:i,s:s,s:s,s:s,s:i,s:i,s:i,s:i}", "name", m->name,
                     "fingerprint", mark, "capacity", (int)o->capacity, "chunk", (int)o->chunk,
                     "short_chunk", (int)o->short_chunk, "narrow_below", (int)o->narrow_below,
                     "kv_cache", o->kv_cache_q4 ? "nvfp4" : "bf16", "prefill",
                     qd_engine_prefill(s->engine), "draft", qd_engine_draft_mode(s->engine),
                     "draft_depth", (int)o->depth, "draft_vocab", (int)o->vocab_limit,
                     "draft_rows", (int)o->dflash_max_rows, "copy_gram", (int)o->copy_gram));
}

static int reopen(server *s) {
  char error[512];
  const model_slot *m = &s->cfg->models[s->active];
  int switching = s->engine != NULL;
  double start = now();
  qv_cache_close(s->images);
  s->images = qv_cache_open(&m->vision);
  qd_engine_close(s->engine);
  double closed = now();
  s->engine = NULL;
  ++s->engine_gen;
  // A reload or rollback must not reuse a tokenizer with replaced weights.
  if (m->stamp && !qs_checkpoint_current(m->dir, m->stamp)) {
    update_llm_meta(s);
    return -1;
  }
  const qd_provider_policy *pol = qd_provider_policy_for_arch(m->arch);
  int mtp = pol->default_mtp_depth && !m->dflash[0];
  qd_engine_options o = {.capacity = m->cache.capacity,
                         .chunk = pol->default_chunk,
                         .depth = mtp ? pol->default_mtp_depth : 0,
                         .batch_verify = pol->batch_verify,
                         .vocab_limit = mtp ? pol->default_mtp_vocab_limit : 0,
                         .copy_gram = pol->default_copy_gram,
                         .prewarm = 1,
                         .overlap = pol->overlap,
                         .park_count = s->cfg->park,
                         .prefix_dir = m->park_dir ? m->park_dir : m->glimmer_prefix_dir,
                         .prefix_bytes = m->park_dir ? m->park_disk_bytes : m->glimmer_prefix_bytes,
                         .park_bytes = (uint64_t)(m->cache.park_gib * (1ull << 30)),
                         .kv_cache_q4 = m->cache.kv_cache_q4,
                         .prefill = m->cache.prefill,
                         .no_dspark = s->cfg->no_dspark,
                         .dflash_max_rows = m->dflash_max_rows,
                         .dflash_dir = m->dflash[0] ? m->dflash : NULL,
                         .mtp_optional = 1};
  static const qd_qwen4_options bulk = {.bulk_copy = 1};
  if (s->cfg->bulk_copy && m->arch == QD_ARCH_QWEN4 && m->dflash[0]) {
    o.ext_arch = QD_ARCH_QWEN4;
    o.arch_ext = &bulk;
  }
  if (s->cfg->chunk)
    o.chunk = s->cfg->chunk;
  if (qd_policy_has(pol, QD_CAP_SSD_EXPERTS)) {
    qs_model_plan plan;
    slot_plan(s, s->active, &plan);
    // Without a plan, a number still limits the experts.
    o.expert_bytes = plan.planned                              ? plan.plan.experts
                     : m->cache.expert_bytes == QD_EXPERTS_ALL ? 0
                                                               : m->cache.expert_bytes;
  }
  tune_options tune = s->cfg->tune;
  tune.park_set = m->cache.park_set;
  qd_qwen4_options policy = {0};
  qd_apply_optimization(m->arch, tune, m->dir, s->cfg->metallib, &o, &policy);
  s->engine = qd_engine_open(m->dir, s->cfg->metallib, &o, error, sizeof error);
  s->report_setup = s->engine != NULL;
  update_llm_meta(s);
  if (switching)
    say("engine close %.3f s, open %.3f s", closed - start, now() - closed);
  if (!s->engine)
    say("cannot open the engine: %s", error);
  else {
    explain_prefill(s, m);
    record_model(s, m, &o);
  }
  return s->engine ? 0 : -1;
}

// A model's tokenizer must speak its own family's chat protocol: a
// tokenizer.json whose config names no supported family (or another one) is
// refused rather than rendered with a borrowed template. So is a checkpoint
// whose own template can't be used.
static int tokenizer_mismatch(const model_slot *m, const qt_tokenizer *t,
                              char *error, size_t size) {
  if (qt_format(t) == (int)m->arch && qc_has_chat(t))
    return qc_prepare(t, error, size);
  const qd_model_family *want = qd_family(m->arch);
  const qd_model_family *have = qd_family((qd_arch)qt_format(t));
  snprintf(error, size, "%s: the tokenizer speaks %s, but the model is %s",
           m->name, have ? have->display_name : "no known chat format",
           want ? want->display_name : "an unsupported family");
  return -1;
}

const char *tts_device(server *s, const qv_tts *t) {
  return s->voice_api.tts_device && t ? s->voice_api.tts_device(t) : "cpu";
}

// Before an image or video lane loads: hold new GPU speech back, wait for
// running speech, then unload Qwen3-TTS engines (they reload on the next
// speech request once every heavy request has called heavy_end).
void heavy_begin(server *s) {
  pthread_mutex_lock(&s->speech_mu);
  ++s->heavy_active;
  while (s->speech_active)
    pthread_cond_wait(&s->speech_cv, &s->speech_mu);
  pthread_mutex_unlock(&s->speech_mu);
  if (!s->voice_api.tts_unload)
    return;
  for (uint32_t i = 0; i < s->cfg->tts_model_count; ++i)
    if (s->tts_engines[i] && s->voice_api.tts_unload(s->tts_engines[i]))
      say("unloaded %s for a GPU lane", s->cfg->tts_models[i].name);
}

void heavy_end(server *s) {
  pthread_mutex_lock(&s->speech_mu);
  --s->heavy_active;
  pthread_cond_broadcast(&s->speech_cv);
  pthread_mutex_unlock(&s->speech_mu);
}

// Returns cold: the engine is not loaded, so this request will allocate it.
// Only heavy_begin unloads engines, and it waits for active speech, so an
// engine seen loaded here stays loaded for the request.
int speech_begin(server *s, qv_tts *engine) {
  pthread_mutex_lock(&s->speech_mu);
  int cold;
  for (;;) {
    cold = s->voice_api.tts_resident_bytes && !s->voice_api.tts_resident_bytes(engine);
    if (!s->heavy_active && !(cold && s->chat_loading))
      break;
    pthread_cond_wait(&s->speech_cv, &s->speech_mu);
  }
  ++s->speech_active;
  s->speech_loading += cold != 0;
  pthread_mutex_unlock(&s->speech_mu);
  return cold;
}

void speech_end(server *s, int cold) {
  pthread_mutex_lock(&s->speech_mu);
  --s->speech_active;
  s->speech_loading -= cold != 0;
  pthread_cond_broadcast(&s->speech_cv);
  pthread_mutex_unlock(&s->speech_mu);
}

static void chat_load_begin(server *s) {
  pthread_mutex_lock(&s->speech_mu);
  ++s->chat_loading;
  while (s->speech_loading)
    pthread_cond_wait(&s->speech_cv, &s->speech_mu);
  pthread_mutex_unlock(&s->speech_mu);
}

static void chat_load_end(server *s) {
  pthread_mutex_lock(&s->speech_mu);
  --s->chat_loading;
  pthread_cond_broadcast(&s->speech_cv);
  pthread_mutex_unlock(&s->speech_mu);
}

// Metal bytes the Qwen3-TTS engines hold now (outside the lane coordinator).
static uint64_t speech_resident(server *s) {
  uint64_t bytes = 0;
  for (uint32_t i = 0; s->voice_api.tts_resident_bytes && i < s->cfg->tts_model_count; ++i)
    if (s->tts_engines[i])
      bytes += s->voice_api.tts_resident_bytes(s->tts_engines[i]);
  return bytes;
}

// The plan decision for chat slot idx beside the other lanes. When it would
// not load cleanly beside resident GPU speech, drain and unload speech first
// (*drained: the caller must heavy_end once the new engine is open).
static void chat_fit(server *s, uint32_t idx, qs_model_plan *plan, qs_decision *fit,
                     int *drained) {
  ql_snapshot snap;
  slot_plan(s, idx, plan);
  ql_get_snapshot(&s->lanes, &snap);
  uint64_t resident = 0;
  for (int lane = 0; lane < QL_LANE_COUNT; ++lane)
    if (lane != QL_LANE_LLM)
      resident += snap.lanes[lane].resident_bytes;
  uint64_t speech = speech_resident(s);
  qs_decide(plan, &s->hardware, resident + speech, 0, s->cfg->allow_overcommit, fit);
  if (speech && fit->action != QS_LOAD && !*drained) {
    heavy_begin(s);
    *drained = 1;
    qs_decide(plan, &s->hardware, resident + speech_resident(s), 0, s->cfg->allow_overcommit,
              fit);
  }
}

static int switch_model_held(server *s, uint32_t idx, int *drained, char *error,
                             size_t err_size);

// Makes slot idx the active model. 0, -1 when it cannot be loaded, or -2
// when its memory plan does not fit and nothing was closed.
static int switch_model(server *s, uint32_t idx, char *error, size_t err_size) {
  if (idx == s->active && s->engine && s->tokenizer)
    return 0;
  int drained = 0;
  chat_load_begin(s);
  int rc = switch_model_held(s, idx, &drained, error, err_size);
  chat_load_end(s);
  if (drained)
    heavy_end(s);
  return rc;
}

static int switch_model_held(server *s, uint32_t idx, int *drained, char *error,
                             size_t err_size) {
  if (idx == s->active && s->engine && s->tokenizer)
    return 0;
  // Fast reload of the same model after GPU-budget eviction (tokenizer still held).
  if (idx == s->active && !s->engine && s->tokenizer) {
    double t0 = now();
    // It fit when it first loaded; GPU speech loaded since may not leave room.
    if (speech_resident(s)) {
      qs_model_plan plan;
      qs_decision fit;
      chat_fit(s, idx, &plan, &fit, drained);
    }
    if (reopen(s)) {
      snprintf(error, err_size, "cannot reload model %s", s->cfg->models[idx].name);
      return -1;
    }
    say("reloaded %s (%s) in %.2f s", s->cfg->models[idx].name,
        qd_engine_arch(s->engine), now() - t0);
    return 0;
  }
  double t0 = now();
  const model_slot *m = &s->cfg->models[idx];
  if (m->arch == QD_ARCH_UNKNOWN) {
    // An alternate whose config.json was unreadable at startup: detect it now
    // (the slot's arch is atomic; /v1/models may read it concurrently).
    qd_arch arch = qd_detect_arch(m->dir, error, err_size);
    if (arch == QD_ARCH_UNKNOWN) {
      say("cannot open %s: %s", m->name, error);
      return -1;
    }
    if (qc_thinking_in(m->dir, arch, &((model_slot *)m)->thinking, error, err_size)) {
      say("cannot open %s: %s", m->name, error);
      return -1;
    }
    ((model_slot *)m)->arch = arch;
  }
  if (idx != s->active) {
    // Plan before anything is closed: a model that cannot fit beside what the
    // other lanes hold is refused while the current one keeps serving. The
    // caller holds the LLM lane, so the coordinator has already evicted what
    // its budget does not allow beside this model.
    // GPU speech counts too; chat_fit unloads it when it is in the way.
    qs_model_plan plan;
    qs_decision fit;
    chat_fit(s, idx, &plan, &fit, drained);
    if (fit.action == QS_REFUSE) {
      snprintf(error, err_size, "%s", fit.message);
      say("refused: %s", fit.message);
      return -2;
    }
    if (fit.action == QS_WARN)
      say("warning: %s", fit.message);
    char line[1024];
    qs_plan_line(&plan, &s->hardware, line, sizeof line);
    say("%s", line);
  }
  int hit = s->cached[idx] != NULL;
  qt_tokenizer *candidate = hit ? s->cached[idx] : qt_open(m->dir, error, err_size);
  double tokenizer_s = now() - t0;
  if (!candidate) {
    say("cannot open tokenizer for %s: %s", m->name, error);
    return -1;
  }
  if (tokenizer_mismatch(m, candidate, error, err_size)) {
    if (!hit)
      qt_free(candidate);
    return -1;
  }
  // Only one engine may hold the GPU. Keep the old tokenizer and model index
  // until the new engine opens so a failed switch can restore the old model.
  qt_tokenizer *previous = s->tokenizer;
  uint32_t previous_idx = s->active;
  s->tokenizer = candidate;
  s->active = idx;
  if (reopen(s)) {
    if (!hit)
      qt_free(candidate);
    s->tokenizer = previous;
    s->active = previous_idx;
    if (previous && previous_idx != idx && reopen(s))
      say("could not restore model %s", s->cfg->models[previous_idx].name);
    snprintf(error, err_size, "cannot load model %s", m->name);
    return -1;
  }
  qg_vocab_free(s->vocab);
  s->vocab = NULL;
  if (s->cfg->cache_tokenizers)
    s->cached[idx] = candidate;
  else
    qt_free(previous);
  say("tokenizer %s %.3f s, engine replacement %.3f s", hit ? "cached" : "loaded",
      tokenizer_s, now() - t0 - tokenizer_s);
  say("switched to %s (%s, kv-cache %s, prefill %s, draft %s) in %.2f s", m->name,
      qd_engine_arch(s->engine), m->cache.kv_cache_q4 ? "nvfp4" : "bf16",
      qd_engine_prefill(s->engine), qd_engine_draft_mode(s->engine), now() - t0);
  return 0;
}

// Only the generation queue owner writes these slots. The catalog and HTTP
// threads use independent snapshots. A switch can still reopen its predecessor.
void discovered_slot(const config *cfg, model_slot *m, const qs_entry *e) {
  *m = (model_slot){.arch = e->arch, .thinking = e->thinking, .vision = e->vision,
                    .stamp = e->stamp,
                    .cache = cfg->discovery_cache,
                    .est_bytes = e->plan.plan.total};
  m->cache.capacity = e->plan.capacity;
  strcpy(m->dir, e->dir);
  strcpy(m->name, e->plan.name);
}

static int prepare_discovered(server *s, connection *c, const qs_entry *entry,
                              uint32_t *target) {
  qs_entry latest;
  if (!qs_catalog_find(s->catalog, entry->plan.name, &latest) ||
      latest.stamp != entry->stamp || strcmp(latest.dir, entry->dir) ||
      !qs_checkpoint_current(entry->dir, entry->stamp)) {
    respond_error(c, 404, "invalid_request_error", "model_not_found",
                  "checkpoint changed or disappeared while queued");
    return -1;
  }
  const model_slot *active = &s->cfg->models[s->active];
  if (s->active >= MAX_MODELS && active->stamp == entry->stamp &&
      !strcmp(active->dir, entry->dir)) {
    *target = s->active;
    return 0;
  }
  uint32_t i = s->active == MAX_MODELS ? MAX_MODELS + 1 : MAX_MODELS;
  if (s->cached[i]) {
    qt_free(s->cached[i]);
    s->cached[i] = NULL;
  }
  discovered_slot(s->cfg, &s->cfg->models[i], entry);
  pthread_mutex_lock(&s->plan_lock);
  s->plans[i] = entry->plan;
  s->plan_ready[i] = 1;
  pthread_mutex_unlock(&s->plan_lock);
  *target = i;
  return 0;
}

static int find_model(const config *cfg, const char *requested) {
  if (!requested || !*requested)
    return -1;
  if (!strncmp(requested, "quench/", 7))
    requested += 7;
  for (uint32_t i = 0; i < cfg->model_count; ++i)
    if (!strcmp(cfg->models[i].name, requested))
      return (int)i;
  return -1;
}

int find_media_slot(const media_slot *slots, uint32_t count,
                           const char *requested) {
  if (!requested || !*requested)
    return -1;
  if (!strncmp(requested, "quench/", 7))
    requested += 7;
  for (uint32_t i = 0; i < count; ++i)
    if (!strcmp(slots[i].name, requested))
      return (int)i;
  return -1;
}

// A chat request as the prompt of one model, and what it asks of the reply.
typedef struct {
  qc_options options;
  json_t *tools; // those the model is shown, borrowed from the request
  const char *step;
  uint32_t limit; // reasoning tokens, or 0
  int report_budget;
  qt_ids ids;
} rendered;

// Renders body for model m with its tokenizer. 0, or -1 once answered.
static int render_request(const server *s, connection *c, const model_slot *m,
                          const qt_tokenizer *t, json_t *body, rendered *p) {
  json_t *messages = json_object_get(body, "messages");
  char error[512];
  if ((c->anthropic || c->responses) && qc_place_system(t, messages)) {
    respond_error(c, 500, "server_error", NULL, "out of memory");
    return -1;
  }
  json_t *tools = json_object_get(body, "tools");
  const char *choice = json_string_value(json_object_get(body, "tool_choice"));
  if (choice && !strcmp(choice, "none"))
    tools = NULL;
  json_t *kwargs = json_object_get(body, "chat_template_kwargs");
  json_t *thinking = json_object_get(kwargs, "enable_thinking");
  if (!thinking)
    thinking = json_object_get(body, "enable_thinking");
  json_t *effort_v = json_object_get(kwargs, "reasoning_effort");
  if (!effort_v)
    effort_v = json_object_get(body, "reasoning_effort");
  json_t *preserve = json_object_get(kwargs, "preserve_thinking");
  const qd_provider_policy *pol =
      qd_provider_policy_for_arch(m->arch);
  json_t *truncate = pol->accepts_truncate_thinking
                         ? json_object_get(kwargs, "truncate_history_thinking")
                         : NULL;
  int default_preserve = pol->preserves_thinking_by_default ||
                         (qt_quirks(t) &
                          (QD_TOK_QWEN38_TEMPLATE | QD_TOK_CASCADE3_TEMPLATE)) != 0;
  qc_options o = {.generation_prompt = 1,
                  .preserve_thinking = json_is_boolean(truncate)
                      ? json_is_false(truncate)
                      : (json_is_boolean(preserve) ? json_is_true(preserve)
                                                   : default_preserve)};
  if (qc_effort_for(t,
                    json_is_boolean(thinking) ? json_is_true(thinking) : -1,
                    json_string_value(effort_v), &o.effort, error, sizeof error)) {
    respond_error(c, 400, "invalid_request_error", NULL, error);
    return -1;
  }
  // Anthropic clients send a thinking budget without knowing the model.
  json_t *budget = c->anthropic && !pol->supports_reasoning_budget
                       ? NULL
                       : json_object_get(body, "reasoning_budget");
  int adaptive = s->cfg->adaptive_reasoning && pol->supports_reasoning_budget;
  int steps = s->cfg->step_reasoning && pol->supports_reasoning_budget;
  const char *step = NULL;
  uint32_t limit_reasoning = 0;
  if (budget) {
    const char *mode = json_string_value(budget);
    steps = mode && json_string_length(budget) == 5 && !strcmp(mode, "steps");
    adaptive = mode && json_string_length(budget) == 4 && !strcmp(mode, "auto");
    int full = mode && json_string_length(budget) == 9 && !strcmp(mode, "unlimited");
    if (!pol->supports_reasoning_budget ||
        (!steps && !adaptive && !full && (!json_is_integer(budget) ||
          json_integer_value(budget) < 1 || json_integer_value(budget) > QD_BASE_POSITIONS))) {
      respond_error(c, 400, "invalid_request_error", NULL,
                    "reasoning_budget requires a model family that supports it (Qwen4) and steps, auto, unlimited or 1-131200");
      return -1;
    }
    if (json_is_integer(budget) && o.effort != QC_EFFORT_OFF)
      limit_reasoning = (uint32_t)json_integer_value(budget);
  }
  if ((adaptive || steps) && !effort_v && !thinking) {
    limit_reasoning = qc_auto_budget(messages, tools);
    if (steps) {
      if (limit_reasoning) step = "routine";
      else limit_reasoning = qc_step_budget(messages, tools, &step);
    }
  }
  json_t *compact = json_object_get(body, "quench_compact_tools");
  if (compact && !json_is_boolean(compact)) {
    respond_error(c, 400, "invalid_request_error", NULL, "quench_compact_tools must be boolean");
    return -1;
  }
  if (pol->supports_compact_tools && (compact ? json_is_true(compact) : s->cfg->compact_tools)
      && qc_compact_tools(tools, qt_format(t))) {
    respond_error(c, 500, "server_error", NULL, "cannot shorten tool descriptions");
    return -1;
  }
  // The pinned oMLX API fills absent top-level parameter descriptions
  // before invoking the Qwen4 template. Preserve the checkpoint default
  // unless the operator explicitly requests matching that serialization.
  if (s->cfg->omlx_tool_descriptions && pol->supports_omlx_tool_desc) {
    size_t i;
    json_t *tool;
    json_array_foreach(tools, i, tool) {
      json_t *fn = json_object_get(tool, "function");
      json_t *params = json_object_get(fn, "parameters");
      json_t *props = json_object_get(params, "properties");
      const char *name;
      json_t *prop;
      json_object_foreach(props, name, prop) {
        if (json_is_object(prop) && !json_object_get(prop, "description") &&
            json_object_set_new(prop, "description", json_string(""))) {
          respond_error(c, 500, "server_error", NULL, "cannot normalize tool parameters");
          return -1;
        }
      }
    }
  }
  *p = (rendered){.options = o, .tools = tools, .step = step, .limit = limit_reasoning,
                  .report_budget = adaptive || steps || budget};
  if (qc_render(t, messages, tools, &o, &p->ids, NULL, error, sizeof error)) {
    respond_error(c, 400, "invalid_request_error", NULL, error);
    qt_ids_free(&p->ids);
    return -1;
  }
  return 0;
}

// Writes the request as it was rendered, which /v1/chat/completions accepts
// whichever API it came from, with the seed that was used.
static void record_turn(server *s, const model_slot *m, json_t *body, const reply *x,
                        const qt_ids *prompt, const qd_engine_result *result, uint64_t seed,
                        const char *finish, uint32_t preempted) {
  json_t *request = json_copy(body);
  json_object_set_new(request, "model", json_string(m->name));
  json_object_set_new(request, "seed", json_integer((json_int_t)seed));
  json_object_del(request, "stream");
  json_object_del(request, "stream_options");
  // /v1/messages ignores a budget that this model has no use for.
  if (!qd_provider_policy_for_arch(m->arch)->supports_reasoning_budget)
    json_object_del(request, "reasoning_budget");
  uint8_t digest[32];
  char hash[17];
  qp_sha256(prompt->ids, prompt->count * sizeof *prompt->ids, digest);
  for (int i = 0; i < 8; ++i)
    snprintf(hash + 2 * i, 3, "%02x", digest[i]);
  sr_turn(s->recorder,
          json_pack("{s:o,s:i,s:s,s:i,s:i,s:s,s:O}", "request", request, "prompt_tokens",
                    (int)prompt->count, "prompt_hash", hash, "reused", (int)result->reused,
                    "preempted", (int)preempted, "finish", finish, "output", x->output));
}

static void chat_locked(server *s, connection *c, json_t *body,
                        const char *requested, uint32_t target, int overlapped,
                        double queued_s, const sq_wait *wait_ctx,
                        uint64_t ticket, int *still_holds_lane) {
  json_t *messages = json_object_get(body, "messages");
  char error[512];
  int switched = switch_model(s, target, error, sizeof error);
  if (switched) {
    respond_error(c, switched == -2 ? 503 : 500, "server_error",
                  switched == -2 ? "insufficient_memory" : NULL, error);
    return;
  }
  rendered prompt;
  if (render_request(s, c, &s->cfg->models[s->active], s->tokenizer, body, &prompt))
    return;
  const qd_provider_policy *pol =
      qd_provider_policy_for_arch(s->cfg->models[s->active].arch);
  const qc_options o = prompt.options;
  json_t *tools = prompt.tools;
  qt_ids ids = prompt.ids;
  qc_guard *guard = NULL;
  if (qc_form_guard(body, tools, s->tokenizer, o.effort != QC_EFFORT_OFF, &s->vocab, &guard,
                    error, sizeof error)) {
    respond_error(c, 400, "invalid_request_error", NULL, error);
    qt_ids_free(&ids);
    return;
  }
  uint32_t capacity = qd_engine_capacity(s->engine);
  qv_prompt vision = {0};
  const model_slot *active = &s->cfg->models[s->active];
  int media_error =
      pol->media_kind == QD_MEDIA_GEMMA_BLOCKS
          ? qv_gemma_prepare(&active->vision, active->dir, s->tokenizer,
                             messages, &ids, capacity, &vision, error,
                             sizeof error)
          : qv_prepare(&active->vision, s->images, active->dir, messages, &ids,
                       capacity, &vision, error, sizeof error);
  if (media_error) {
    qc_guard_free(guard);
    respond_error(c, 400, "invalid_request_error", NULL, error);
    qt_ids_free(&ids);
    return;
  }
  if (vision.count)
    say("%s %u (cached features %u)", pol->media_label,
        vision.count, vision.cache_hits);
  uint32_t count = (uint32_t)ids.count;
  uint32_t max_tokens = qc_completion_limit(body, capacity, count);
  if (!max_tokens) {
    qc_guard_free(guard);
    qv_free(&vision);
    snprintf(error, sizeof error,
             "the prompt has %u tokens; this server holds %u tokens of context",
             count, capacity);
    respond_error(c, 400, "invalid_request_error", "context_length_exceeded", error);
    qt_ids_free(&ids);
    return;
  }
  // Sampling: the request's settings, else the server's (--temperature
  // and so on), else the provider policy defaults. temperature 0 is greedy.
  const config *cfg = s->cfg;
  int thinks = o.effort != QC_EFFORT_OFF;
  qd_engine_sampling sampling = {
      .temperature = cfg->temperature >= 0
                         ? (float)cfg->temperature
                         : (thinks ? pol->think_temp : pol->plain_temp),
      .top_p = cfg->top_p >= 0
                   ? (float)cfg->top_p
                   : (thinks ? pol->think_top_p : pol->plain_top_p),
      .top_k = cfg->top_k >= 0
                   ? (uint32_t)cfg->top_k
                   : (thinks ? pol->think_top_k : pol->plain_top_k),
      .presence = isfinite(cfg->presence)
                      ? (float)cfg->presence
                      : (thinks ? pol->think_presence : pol->plain_presence),
      .repetition = isfinite(cfg->repetition) ? (float)cfg->repetition : pol->repetition,
      // 63 bits, which a request's seed can repeat (--record).
      .seed = ((uint64_t)(arc4random() >> 1) << 32) | arc4random()};
  json_t *setting;
  if (json_is_number(setting = json_object_get(body, "temperature")))
    sampling.temperature = (float)json_number_value(setting);
  if (json_is_number(setting = json_object_get(body, "top_p")))
    sampling.top_p = (float)json_number_value(setting);
  if (json_is_integer(setting = json_object_get(body, "top_k")))
    sampling.top_k = json_integer_value(setting) > 0 ? (uint32_t)json_integer_value(setting) : 0;
  if (json_is_number(setting = json_object_get(body, "min_p")))
    sampling.min_p = (float)json_number_value(setting);
  if (json_is_number(setting = json_object_get(body, "presence_penalty")))
    sampling.presence = (float)json_number_value(setting);
  if (json_is_number(setting = json_object_get(body, "repetition_penalty")))
    sampling.repetition = (float)json_number_value(setting);
  if (json_is_integer(setting = json_object_get(body, "seed")))
    sampling.seed = (uint64_t)json_integer_value(setting);
  if (!qd_policy_has(pol, QD_CAP_REPETITION))
    sampling.repetition = 0;
  // Asking for none of the probability mass means the likeliest ID. The engines
  // take 0 for no limit.
  if (json_is_number(setting = json_object_get(body, "top_p")) && !json_number_value(setting))
    sampling.temperature = 0;
  // Greedy requests take the engine's argmax, which no penalty reaches. Draw
  // from the single best penalized ID instead.
  if (sampling.repetition > 1 && !(sampling.temperature > 0)) {
    sampling.temperature = 1;
    sampling.top_k = 1;
    sampling.top_p = 1;
    sampling.min_p = 0;
  }
  int need_loop = thinks || pol->loop_guard_always;
  qc_loop *loop = need_loop ? calloc(1, sizeof *loop) : NULL;
  if (loop && (prompt.step || pol->loop_detect_cycles))
    loop->detect_cycles = 1;
  reply x = {.c = c, .budget = prompt.limit, .step = prompt.step,
             .report_budget = prompt.report_budget,
             .stream = json_is_true(json_object_get(body, "stream")),
             .anthropic = c->anthropic,
             .created = (long)time(NULL), .calls = json_array(), .loop = loop, .guard = guard,
             .think_close = qc_reasoning_close_id(s->tokenizer)};
  char id[48];
  snprintf(id, sizeof id, x.anthropic    ? "msg_%08x%08x"
                          : c->responses ? "resp_%08x%08x"
                                         : "chatcmpl-%08x%08x",
           arc4random(), arc4random());
  x.id = id;
  x.model = requested ? requested : s->cfg->models[s->active].name;
  x.parser = qc_parser_new(s->tokenizer, tools, o.effort != QC_EFFORT_OFF,
                           (qc_sink){out_reasoning, out_content, out_call, &x});
  if (!x.parser || !x.calls || (need_loop && !loop) ||
      qc_stops_init(&x.stops, json_object_get(body, "stop"))) {
    respond_error(c, 500, "server_error", NULL, "out of memory preparing reply");
    qc_guard_free(guard);
    qc_parser_free(x.parser);
    free(loop);
    json_decref(x.calls);
    qv_free(&vision);
    qt_ids_free(&ids);
    return;
  }
  if (x.stream) {
    open_stream(c);
    if (x.anthropic) {
      qa_stream_init(&x.qa, qa_emit_conn, c);
      qa_stream_start(&x.qa, x.id, x.model, count);
    } else if (c->responses) {
      qr_start(&x.qr, c->responses, x.id, x.model, x.created, qa_emit_conn, c);
    } else {
      sse(&x, chunk(&x, json_pack("{s:s,s:s}", "role", "assistant", "content", ""), NULL));
    }
  }
  if (s->recorder)
    x.output = json_array();
  const char *outcome = "client left";
  uint32_t stops[3];
  uint32_t stop_count = qc_stop_ids(s->tokenizer, stops);
  uint64_t start_gen = s->engine_gen;
  preempt_ctx pc = {.s = s,
                    .c = c,
                    .ticket = ticket,
                    .slice_s = s->cfg->preempt_slice_s};
  int allow_preempt = s->cfg->preempt && !vision.count && ticket != 0;
  x.preempt = allow_preempt ? &pc : NULL;
  qd_engine_request q = {.ids = ids.ids, .count = count, .max_tokens = max_tokens,
                         .stops = stops, .stop_count = stop_count, .emit = on_ids,
                         .context = &x,
                         .reuse = !vision.count && s->cfg->reuse && qd_policy_has(pol, QD_CAP_REUSE),
                         .early_mark = s->cfg->early_mark && pol->supports_early_mark,
                         .turn_mark = qc_reply_start(s->tokenizer, ids.ids, count),
                         .prefill_progress = pol->prefill_progress_sse ? on_prefill : NULL,
                         .vision = vision.count ? &vision : NULL,
                         .sampling = &sampling,
                         .constraint = qc_guard_constraint(guard),
                         .preempt_check = allow_preempt ? server_preempt_check : NULL,
                         .turn_max_bytes = (uint64_t)(s->cfg->preempt_max_gib * (double)(1ull << 30))};
  qd_engine_result result = {0};
  qd_turn_state *ts = NULL, *next_ts = NULL;
  const char *pause_err = NULL;
  double decode_wall_total = 0.0;
  uint32_t preempt_count = 0;
  int have_initial = 0;
  uint32_t init_reused = 0, init_shared = 0, init_reuse_source = 0, init_fork = 0;
  double init_first_id_s = 0.0;
  if (c->profile)
    profile_memory("start", c->send_s);
  double start = now();
  int status = 0;
  for (;;) {
    next_ts = NULL;
    q.resume_turn = ts;
    q.turn_out = allow_preempt ? &next_ts : NULL;
    status = qd_engine_stream(s->engine, &q, &result);
    if (!have_initial) {
      init_reused = result.reused;
      init_shared = result.shared;
      init_reuse_source = result.reuse_source;
      init_fork = result.fork;
      init_first_id_s = result.first_id_s;
      have_initial = 1;
    }
    decode_wall_total += result.decode_wall_s;
    if (status || !next_ts || x.parse_failed || x.ended || x.stops.sequence ||
        x.closed_loop || x.closed_budget || c->broken) {
      qd_turn_state_free(next_ts);
      next_ts = NULL;
      break;
    }
    qd_turn_state_free(ts);
    ts = next_ts;
    next_ts = NULL;
    ++preempt_count;
    // Pin the LLM lane across yield so Decision/Image cannot evict the engine
    // while a paused turn snapshot references it.
    ql_pin(&s->lanes, QL_LANE_LLM);
    llm_release(s);
    sq_pass yp;
    sq_result yr = sq_gate_yield(&s->queue, wait_ctx, ticket, &yp);
    if (yr != SQ_RUN) {
      ql_unpin(&s->lanes, QL_LANE_LLM);
      *still_holds_lane = 0;
      qd_turn_state_free(ts);
      ts = NULL;
      say("dropped paused %s after %.1f s: the client left",
          wait_ctx && wait_ctx->label ? wait_ctx->label : "client", yp.wait_s);
      qv_free(&vision);
      goto cleanup;
    }
    overlapped = ql_acquire(&s->lanes, QL_LANE_LLM, llm_resident_bytes(s, target));
    ql_unpin(&s->lanes, QL_LANE_LLM);
    if (!s->engine || s->engine_gen != start_gen) {
      qd_turn_state_free(ts);
      ts = NULL;
      status = -1;
      pause_err = "engine changed while request was paused";
      break;
    }
  }
  if (have_initial) {
    result.reused = init_reused;
    result.shared = init_shared;
    result.reuse_source = init_reuse_source;
    result.fork = init_fork;
    result.first_id_s = init_first_id_s;
  }
  qd_turn_state_free(ts);
  qv_free(&vision);
  double wall = now() - start;
  if (c->profile)
    profile_memory("end", c->send_s);
  if (!status && !result.generated && c->broken)
    goto cleanup; // Disconnected between prompt chunks, before any output.
  if (!status && !x.parse_failed) {
    if (!x.stops.sequence)
      qc_parser_finish(x.parser);
    qc_stops_flush(&x.stops, deliver_content, &x);
    if (x.stream)
      flush_sse(&x);
  }
  int broken = guard && qc_guard_broken(guard);
  const char *finish = guard && x.cut ? "length"
                       : x.call_count ? "tool_calls"
                       : (x.ended || x.stops.sequence) ? "stop"
                                                       : "length";
  outcome = status || x.parse_failed || broken ? "failed" : c->broken ? "client left" : finish;
  // A tool call takes precedence over any string match in later text.
  const char *sequence = x.call_count ? NULL : x.stops.sequence;
  // The engine may have verified a suffix beyond a string stop.
  uint32_t completion = x.stops.sequence ? x.generated : result.generated;
  if (status || x.parse_failed || broken) {
    const char *why = pause_err ? pause_err
                    : status ? qd_engine_error(s->engine)
                    : broken ? "the reply left the form the request asked for"
                             : "cannot decode generated ID";
    say("request failed: %s", why);
    if (x.stream && x.anthropic)
      qa_stream_error(&x.qa, "api_error", why);
    else if (x.stream && c->responses)
      qr_fail(&x.qr, NULL, why);
    else if (x.stream)
      sse(&x, json_pack("{s:{s:s,s:s}}", "error", "message", why, "type", "server_error"));
    else
      respond_error(c, 500, "server_error", NULL, why);
    if (status && !pause_err)
      reopen(s);
  } else if (x.stream && x.anthropic) {
    const char *sr = qa_map_stop_reason(finish, x.call_count > 0, sequence != NULL);
    qa_stream_finish(&x.qa, sr, sequence, count, completion, result.reused);
  } else if (c->responses) {
    if (!x.stream) {
      qr_start(&x.qr, c->responses, x.id, x.model, x.created, NULL, NULL);
      qr_push(&x.qr, 1, x.reasoning.data, x.reasoning.len);
      qr_push(&x.qr, 0, x.content.data, x.content.len);
      size_t i;
      json_t *call;
      json_array_foreach(x.calls, i, call) {
        const json_t *fn = json_object_get(call, "function");
        qr_push_call(&x.qr, json_string_value(json_object_get(call, "id")),
                     json_string_value(json_object_get(fn, "name")),
                     json_string_value(json_object_get(fn, "arguments")));
      }
    }
    json_t *spent = usage(count, completion, result.reused, &x);
    json_t *whole = qr_finish(&x.qr, finish, spent);
    json_decref(spent);
    if (!whole || x.qr.failed) {
      json_decref(whole);
      // A stream that lost its reader needs no last event.
      if (!c->broken)
        respond_error(c, 500, "server_error", NULL, "the reply could not be written as JSON");
    } else if (x.stream) {
      json_decref(whole);
    } else {
      respond_json(c, 200, whole);
    }
  } else if (x.stream) {
    sse(&x, chunk(&x, json_object(), finish));
    json_t *options = json_object_get(body, "stream_options");
    if (json_is_true(json_object_get(options, "include_usage")))
      sse(&x, json_pack("{s:s,s:s,s:I,s:s,s:[],s:o}", "id", x.id, "object",
                        "chat.completion.chunk", "created", (json_int_t)x.created,
                        "model", x.model, "choices", "usage",
                        usage(count, completion, result.reused, &x)));
    send_all(c, "data: [DONE]\n\n", 14);
  } else if (x.anthropic) {
    const char *sr = qa_map_stop_reason(finish, x.call_count > 0, sequence != NULL);
    respond_json(c, 200,
                 qa_build_response(x.id, x.model, x.reasoning.data,
                                   x.reasoning.len, x.content.data,
                                   x.content.len, x.calls, sr, sequence, count,
                                   completion, result.reused));
  } else {
    json_t *message = json_pack("{s:s}", "role", "assistant");
    json_object_set_new(message, "content",
                        x.content.len ? json_stringn(x.content.data, x.content.len)
                                      : json_null());
    if (x.reasoning.len)
      json_object_set_new(message, "reasoning_content",
                          json_stringn(x.reasoning.data, x.reasoning.len));
    if (x.call_count)
      json_object_set(message, "tool_calls", x.calls);
    respond_json(c, 200,
                 json_pack("{s:s,s:s,s:I,s:s,s:[{s:i,s:o,s:s}],s:o}", "id", x.id,
                           "object", "chat.completion", "created",
                           (json_int_t)x.created, "model", x.model, "choices",
                           "index", 0, "message", message, "finish_reason", finish,
                           "usage", usage(count, completion, result.reused, &x)));
  }
  if (!status && !x.parse_failed && !broken) {
    if (s->report_setup) {
      say("engine bind %.3f s, prewarm %.3f s", result.bind_s, result.prewarm_s);
      s->report_setup = 0;
    }
    static const char *const sources[] = {"none", "snapshot", "live", "exact",
                                          "parked", "disk prefix"};
    double tps = decode_wall_total > 0 ? completion / decode_wall_total : 0;
    char fork[32] = "", queued[40] = "", preempted[32] = "";
    if (result.fork)
      snprintf(fork, sizeof fork, ", save point %u", result.fork);
    if (queued_s > 0)
      snprintf(queued, sizeof queued, ", queued %.2f s", queued_s);
    if (preempt_count)
      snprintf(preempted, sizeof preempted, ", preempted %u", preempt_count);
    // drafts: accepted of proposed (head and copied), then the copied drafts
    // alone and their blocks; gpu: decode GPU time per output token.
    say("prompt %u (reused %u, %s) first token %.2f s, %u tokens at %.1f/s, "
        "%s%s%s, %.2f s; t %.2g p %.2g k %u pp %.2g rp %.3g; drafts %u/%u (copied %u/%u "
        "in %u blocks), gpu %.2f "
        "ms/token; %u parked (%.1f GiB, %.2f s), shares %u%s%s%s%s",
        count, result.reused, sources[result.reuse_source % (sizeof sources / sizeof *sources)],
        result.first_id_s, completion, tps, finish,
        x.closed_loop ? " (reasoning loop closed)" : x.closed_budget ? " (reasoning budget reached)" : "",
        c->stalled ? " (client stopped reading)" : c->broken ? " (client left)" : "", wall, sampling.temperature,
        sampling.top_p, sampling.top_k, sampling.presence,
        sampling.repetition > 1 ? sampling.repetition : 1, result.mtp[1],
        result.mtp[0], result.copy[2], result.copy[1], result.copy[0], completion ? result.decode_gpu_s * 1e3 / completion : 0,
        result.parked, (double)result.parked_bytes / (1ull << 30), result.park_s,
        result.shared, fork, overlapped ? " (concurrent with image lane)" : "", queued, preempted);
    if (result.prompt_experts.read || result.reply_experts.read)
      say("experts read from the SSD: %llu of %llu for the prompt (waited %.2f s), %llu of %llu "
          "for the reply (%.2f s)",
          (unsigned long long)result.prompt_experts.read,
          (unsigned long long)result.prompt_experts.used, result.prompt_experts.wait_s,
          (unsigned long long)result.reply_experts.read,
          (unsigned long long)result.reply_experts.used, result.reply_experts.wait_s);
  }
cleanup:
  if (x.output)
    record_turn(s, active, body, &x, &ids, &result, sampling.seed, outcome, preempt_count);
  json_decref(x.output);
  qc_guard_free(guard);
  qc_parser_free(x.parser);
  free(loop);
  qc_buf_free(&x.reasoning);
  qc_buf_free(&x.content);
  qc_buf_free(&x.sse_reasoning);
  qc_buf_free(&x.sse_content);
  qc_stops_free(&x.stops);
  qr_reply_free(&x.qr);
  json_decref(x.calls);
  qt_ids_free(&ids);
}

// ---- Generation queue (server_queue.h) ------------------------------------

typedef struct {
  server *s;
  connection *c;
  const char *client;
  int stream, announced;
  double beat; // the queue time at which the next keep-alive is due
} queue_wait;

// Runs on the request's own thread while it waits for the generation lane,
// and once more when its turn comes. Nonzero drops the request unrun.
static int queue_tick(void *context, const sq_pass *p) {
  queue_wait *w = context;
  connection *c = w->c;
  if (!w->announced) {
    w->announced = 1;
    if (p->running[0])
      say("queued %s: %u ahead, the running request (%s) is %.1f s old", w->client,
          p->ahead, p->running, p->running_s);
    else
      say("queued %s: %u ahead, waiting for foreground work", w->client, p->ahead);
  }
  if (client_left(c, 1))
    return 1;
  double every = w->s->cfg->queue_beat;
  if (w->stream && every > 0 && !p->turn && p->wait_s >= w->beat) {
    char line[48];
    int n = snprintf(line, sizeof line, ": queued %u\n\n", p->ahead);
    open_stream(c);
    if (send_all(c, line, (size_t)n))
      return 1;
    w->beat = p->wait_s + every;
  }
  return 0;
}

// Waits for the request's turn on the generation lane. 0: it holds the lane
// (sq_gate_leave when done) after pass->wait_s seconds. -1: it was refused
// (and answered) or its client left.
static int queue_enter(server *s, connection *c, const request *r, const char *user,
                       int stream, int background, uint64_t model_key,
                       char label[SQ_LABEL], sq_pass *pass) {
  char peer[INET_ADDRSTRLEN] = "";
  struct sockaddr_in from;
  socklen_t size = sizeof from;
  if (!getpeername(c->fd, (struct sockaddr *)&from, &size) && from.sin_family == AF_INET)
    inet_ntop(AF_INET, &from.sin_addr, peer, sizeof peer);
  queue_wait wait = {.s = s, .c = c, .client = label, .stream = stream,
                     .beat = s->cfg->queue_beat};
  sq_wait w = {.client = sq_client_id(user, r->authorization, r->user_agent, peer,
                                      label, SQ_LABEL),
               .model_key = model_key,
               .label = label, .max_wait_s = s->cfg->queue_wait, .poll_s = 0.1,
               .tick = queue_tick, .context = &wait, .background = background};
  sq_result result = sq_gate_enter(&s->queue, &w, pass);
  if (result == SQ_RUN)
    return 0;
  c->retry_after = pass->retry_after_s;
  if (result == SQ_FULL) {
    say("refused %s: %u requests already wait (--queue-depth)", label, pass->waiting);
    respond_error(c, 429, "rate_limit_error", "queue_full",
                  "the generation queue is full; retry after the Retry-After interval");
  } else if (result == SQ_TIMEOUT) {
    say("dropped %s after %.1f s in the queue (--queue-wait)", label, pass->wait_s);
    respond_error(c, 503, "server_error", "queue_timeout",
                  "the request waited too long for the generation lane; retry later");
  } else {
    say("dropped %s from the queue after %.1f s: the client left", label, pass->wait_s);
  }
  return -1;
}

// Finds the registered (*index) or discovered (*entry) model that body names.
// Both stay unset when it names none and the active one answers. 0, or -1 once
// answered.
static int pick_model(server *s, connection *c, const json_t *body, int *index,
                      int *discovered, qs_entry *entry) {
  const char *requested = json_string_value(json_object_get(body, "model"));
  if (s->embeddings.engine && requested && !strcmp(requested, s->cfg->embedding_model.name)) {
    respond_error(c, 400, "invalid_request_error", "not_chat", "use /v1/embeddings for embeddings");
    return -1;
  }
  if (!s->cfg->model_count || (s->classifier && requested &&
      !strcmp(requested, s->cfg->decision_model.name))) {
    respond_error(c, 400, "invalid_request_error", "not_chat", "use /v1/systemone for Decision");
    return -1;
  }
  *index = find_model(s->cfg, requested);
  *discovered = *index < 0 && qs_catalog_find(s->catalog, requested, entry);
  // A stale picker entry must never silently send a prompt to the active model.
  if ((s->catalog || s->cfg->strict_model) && *index < 0 && !*discovered &&
      json_object_get(body, "model")) {
    respond_error(c, 404, "invalid_request_error", "model_not_found", "model not found");
    return -1;
  }
  return 0;
}

static void chat_with_body(server *s, connection *c, request *r, json_t *body) {
  const char *requested = json_string_value(json_object_get(body, "model"));
  int want_idx, discovered;
  qs_entry entry;
  if (pick_model(s, c, body, &want_idx, &discovered, &entry)) {
    json_decref(body);
    return;
  }
  const char *invalid = qc_request_error(body);
  if (invalid) {
    respond_error(c, 400, "invalid_request_error", NULL, invalid);
    json_decref(body);
    return;
  }
  const char *param;
  char error[512];
  if (qc_form_error(body, &param, error, sizeof error)) {
    respond_refusal(c, param, error);
    json_decref(body);
    return;
  }
  sq_pass pass;
  char label[SQ_LABEL] = "";
  int background = s->cfg->defer_opencode && requested && want_idx >= 0 &&
                   s->cfg->models[want_idx].arch == QD_ARCH_MUSE_GLIMMER &&
                   qc_opencode_background(body);
  int stream = json_is_true(json_object_get(body, "stream"));
  uint64_t mkey = discovered ? model_name_key(entry.plan.name)
                  : want_idx >= 0 ? (uint64_t)want_idx + 1u
                                  : 0;
  if (queue_enter(s, c, r, json_string_value(json_object_get(body, "user")),
                  stream, background, mkey, label, &pass)) {
    json_decref(body);
    return;
  }
  hold_engine(c);
  // Read after the wait: an omitted or unknown model means the one active
  // when the request runs, not when it arrived.
  pthread_mutex_lock(&s->meta_lock);
  uint32_t cur_active = s->active;
  pthread_mutex_unlock(&s->meta_lock);
  uint32_t target = want_idx >= 0 ? (uint32_t)want_idx : cur_active;
  if (discovered && prepare_discovered(s, c, &entry, &target)) {
    sq_gate_leave(&s->queue);
    json_decref(body);
    return;
  }
  sq_gate_set_model(&s->queue, pass.ticket, slot_model_key(s, target));
  int overlapped = ql_acquire(&s->lanes, QL_LANE_LLM, llm_resident_bytes(s, target));
  queue_wait ywait = {.s = s, .c = c, .client = label, .stream = stream,
                      .announced = 1,
                      .beat = s->cfg->queue_beat};
  sq_wait yw = {.label = label, .poll_s = 0.1, .tick = queue_tick, .context = &ywait};
  int still_holds_lane = 1;
  chat_locked(s, c, body, requested, target, overlapped, pass.wait_s, &yw,
              pass.ticket, &still_holds_lane);
  if (still_holds_lane) {
    llm_release(s);
    sq_gate_leave(&s->queue);
  }
  json_decref(body);
}

static void chat(server *s, connection *c, request *r) {
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  chat_with_body(s, c, r, body);
}

// Names what a request asks for and does not get, when that changes.
static void log_ignored(const json_t *in) {
  static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  static char last[256];
  char names[256];
  if (!qa_ignored_fields(in, names, sizeof names))
    return;
  pthread_mutex_lock(&lock);
  int changed = strcmp(last, names);
  snprintf(last, sizeof last, "%s", names);
  pthread_mutex_unlock(&lock);
  if (changed)
    say("/v1/messages ignores: %s", names);
}

// Reads a Messages request as a chat request. NULL once answered.
static json_t *read_messages(connection *c, const request *r, int counting) {
  json_error_t je;
  json_t *in = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(in)) {
    json_decref(in);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return NULL;
  }
  if (counting) // it has no reply to limit
    json_object_set_new(in, "max_tokens", json_integer(1));
  json_t *body = NULL;
  char err[512];
  if (qa_to_openai_request(in, &body, err, sizeof err)) {
    json_decref(in);
    respond_error(c, 400, "invalid_request_error", NULL, err);
    return NULL;
  }
  log_ignored(in);
  json_decref(in);
  return body;
}

static void anthropic_messages(server *s, connection *c, request *r) {
  json_t *body = read_messages(c, r, 0);
  if (body)
    chat_with_body(s, c, r, body);
}

// Stands in for an image encoder: the size of an image settles its tokens.
static int encode_nothing(const qv_connector *v, const qd_checkpoint *ck, qv_image *im,
                          const uint8_t *pixels, int metal, char *error, size_t size) {
  (void)v, (void)ck, (void)im, (void)pixels, (void)metal, (void)error, (void)size;
  return 0;
}

// Counts the prompt that /v1/messages would run. It never waits for the engine
// or changes the model: the engine's tokenizer belongs to the request that
// holds the lane, so this keeps one of its own, for the model counted last.
static void count_tokens(server *s, connection *c, const request *r) {
  json_t *body = read_messages(c, r, 1);
  if (!body)
    return;
  int index, discovered;
  qs_entry entry;
  if (pick_model(s, c, body, &index, &discovered, &entry))
    goto done;
  const char *invalid = qc_request_error(body);
  if (invalid) {
    respond_error(c, 400, "invalid_request_error", NULL, invalid);
    goto done;
  }
  if (index < 0 && !discovered) {
    char active[sizeof s->published_name];
    pthread_mutex_lock(&s->meta_lock);
    memcpy(active, s->published_name, sizeof active);
    pthread_mutex_unlock(&s->meta_lock);
    index = find_model(s->cfg, active);
    discovered = index < 0 && qs_catalog_find(s->catalog, active, &entry);
    if (index < 0 && !discovered)
      index = 0; // evicted: the primary
  }
  model_slot found;
  if (discovered)
    discovered_slot(s->cfg, &found, &entry);
  const model_slot *m = discovered ? &found : &s->cfg->models[index];
  char error[512] = "the model cannot be read";
  pthread_mutex_lock(&s->count_lock);
  if (!s->counter || s->counter_stamp != m->stamp || strcmp(qt_directory(s->counter), m->dir)) {
    qt_free(s->counter);
    s->counter = m->arch == QD_ARCH_UNKNOWN ? NULL : qt_open(m->dir, error, sizeof error);
    s->counter_stamp = m->stamp;
    if (s->counter && tokenizer_mismatch(m, s->counter, error, sizeof error)) {
      qt_free(s->counter);
      s->counter = NULL;
    }
  }
  rendered prompt = {0};
  if (!s->counter) {
    respond_error(c, 500, "server_error", NULL, error);
  } else if (!render_request(s, c, m, s->counter, body, &prompt)) {
    json_t *messages = json_object_get(body, "messages");
    int gemma = qd_provider_policy_for_arch(m->arch)->media_kind == QD_MEDIA_GEMMA_BLOCKS;
    qv_connector vision = m->vision;
    qd_vision_adapter_ops ops;
    if (vision.ops && (gemma || vision.ops->encode)) {
      ops = *vision.ops;
      ops.encode = encode_nothing;
      vision.ops = &ops;
    }
    qv_prompt media = {0};
    if (gemma ? qv_gemma_prepare(&vision, m->dir, s->counter, messages, &prompt.ids, UINT32_MAX,
                                 &media, error, sizeof error)
              : qv_prepare(&vision, NULL, m->dir, messages, &prompt.ids, UINT32_MAX, &media,
                           error, sizeof error))
      respond_error(c, 400, "invalid_request_error", NULL, error);
    else
      respond_json(c, 200, json_pack("{s:I}", "input_tokens", (json_int_t)prompt.ids.count));
    qv_free(&media);
    qt_ids_free(&prompt.ids);
  }
  pthread_mutex_unlock(&s->count_lock);
done:
  json_decref(body);
}

static void openai_responses(server *s, connection *c, request *r) {
  json_error_t je;
  json_t *in = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  json_t *body = NULL;
  qr_request asked = {0};
  char err[512] = "the body is not a JSON object";
  int bad = !json_is_object(in) || qr_to_chat_request(in, &body, &asked, err, sizeof err);
  json_decref(in);
  if (bad) {
    respond_error(c, 400, "invalid_request_error", NULL, err);
    return;
  }
  c->responses = &asked;
  chat_with_body(s, c, r, body);
  c->responses = NULL;
  qr_request_free(&asked);
}

static void systemone(server *s, connection *c, const request *r) {
  if (!s->classifier) {
    respond_error(c, 404, "invalid_request_error", "no_decision_model",
                  "start quench-server with --decision-model");
    return;
  }
  // The global HTTP limit allows video uploads. Bound text before building
  // a JSON tree and rendering potentially many copies of the shared state.
  if (r->body_len > 1024 * 1024) {
    respond_error(c, 413, "invalid_request_error", NULL, "Decision request exceeds 1 MiB");
    return;
  }
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_REJECT_DUPLICATES, NULL);
  const char *model = json_string_value(json_object_get(body, "model"));
  if (!model || !*model) {
    respond_error(c, 400, "invalid_request_error", NULL, "expected a JSON body with a model ID");
  } else if (strcmp(model, s->cfg->decision_model.name)) {
    respond_error(c, 404, "invalid_request_error", "model_not_found", "decision model not found");
  } else {
    int status;
    char error[512] = "Decision read failed";
    decision_backend backend = {.metallib = s->cfg->decision_cpu ? NULL : s->cfg->metallib,
                                .ctx = s, .acquire = acquire_decision, .release = release_decision};
    pthread_mutex_lock(&s->decision_lock);
    json_t *result = decision_read(s->classifier, body, &backend, &status, error, sizeof error);
    pthread_mutex_unlock(&s->decision_lock);
    if (result)
      respond_json(c, 200, result);
    else
      respond_error(c, status, status == 400 ? "invalid_request_error" : "server_error", NULL, error);
  }
  json_decref(body);
}

// A model picker can start loading while the user composes a message.
// Never accept a filesystem path or use the chat endpoint's fallback.
static void load_model(server *s, connection *c, const request *r) {
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len,
                            JSON_REJECT_DUPLICATES, &je);
  const char *name = json_string_value(json_object_get(body, "model"));
  if (!name || !*name || json_object_size(body) != 1) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "expected a single nonempty model ID");
    return;
  }
  int idx = find_model(s->cfg, name);
  qs_entry entry;
  int discovered = idx < 0 && qs_catalog_find(s->catalog, name, &entry);
  json_t *non_llm = idx < 0 && !discovered ? lookup_non_llm(s, name) : NULL;
  json_decref(body);
  if (idx < 0 && !discovered && !non_llm) {
    respond_error(c, 404, "invalid_request_error", "model_not_found", "model not found");
    return;
  }
  if (non_llm) {
    respond_json(c, 200,
                 json_pack("{s:o,s:b,s:f}", "model", non_llm, "changed", 0,
                           "load_s", 0.0));
    return;
  }
  uint32_t target = (uint32_t)idx;
  // A switch takes its turn with the chat requests instead of passing them.
  char label[SQ_LABEL] = "";
  if (queue_enter(s, c, r, NULL, 0, 0, UINT64_MAX, label, &(sq_pass){0}))
    return;
  if (discovered && prepare_discovered(s, c, &entry, &target)) {
    sq_gate_leave(&s->queue);
    return;
  }
  ql_acquire(&s->lanes, QL_LANE_LLM, llm_resident_bytes(s, target));
  int changed = !s->engine || target != s->active;
  double begin = now();
  char error[512];
  int rc = switch_model(s, target, error, sizeof error);
  double elapsed = now() - begin;
  llm_release(s);
  json_t *loaded = rc ? NULL : model_json(s, target, QS_LIST_OPENAI);
  sq_gate_leave(&s->queue);
  if (rc) {
    respond_error(c, rc == -2 ? 503 : 500, "server_error",
                  rc == -2 ? "insufficient_memory" : NULL, error);
    return;
  }
  respond_json(c, 200, json_pack("{s:o,s:b,s:f}", "model", loaded,
                                 "changed", changed, "load_s", elapsed));
}

// Refuses a request that a web page may have sent without the user's leave
// (server_access.h). A log line now and then names the option that allows it.
static int refuse_access(server *s, connection *c, const request *r) {
  char local[INET_ADDRSTRLEN] = "";
  struct sockaddr_in address = {0};
  socklen_t size = sizeof address;
  if (!getsockname(c->fd, (struct sockaddr *)&address, &size) && address.sin_family == AF_INET)
    inet_ntop(AF_INET, &address.sin_addr, local, sizeof local);
  sa_answer answer = sa_check(&s->cfg->access, r->host, r->origin, local);
  if (answer == SA_OK) {
    if (r->origin)
      allow_page(c, r->origin);
    return 0;
  }
  int host_ok = answer != SA_HOST_REFUSED;
  respond_error(c, 403, "invalid_request_error",
                host_ok ? "origin_not_allowed" : "host_not_allowed",
                host_ok ? "web pages from this origin may not use the server; "
                          "start it with --allow-origin ORIGIN to allow them"
                        : "the server does not answer to this host name; "
                          "start it with --allow-origin http://NAME:PORT to allow it");
  static atomic_llong next;
  long long t = (long long)now(), due = atomic_load(&next);
  if (t >= due && atomic_compare_exchange_strong(&next, &due, t + 10)) {
    // The value is the sender's: print it as plain text, cut short.
    char shown[101];
    snprintf(shown, sizeof shown, "%s", host_ok ? r->origin : r->host);
    for (char *p = shown; *p; ++p)
      if (*p < 0x21 || *p > 0x7e)
        *p = '?';
    say("refused a request %s %s (see --allow-origin)",
        host_ok ? "from the web page" : "addressed to", shown);
  }
  return 1;
}

static int refuse_key(server *s, connection *c, const request *r) {
  const char *key = s->cfg->key;
  if (!key ||
      (r->authorization && !strncmp(r->authorization, "Bearer ", 7) &&
       !strcmp(r->authorization + 7, key)) ||
      (r->x_api_key && !strcmp(r->x_api_key, key)))
    return 0;
  respond_error(c, 401, "invalid_request_error", "invalid_api_key",
                "missing or wrong API key");
  return 1;
}

// Endpoints that answer without a key. The server never reads a body for them.
static int keyless(const request *r, const char *path) {
  return !strcmp(r->method, "OPTIONS") || !strcmp(path, "/health") ||
         (!strcmp(r->method, "GET") &&
          (!strcmp(path, "/favicon.svg") || !strcmp(path, "/favicon.ico")));
}

static void route(server *s, connection *c, request *r, const char *path) {
  if (!strcmp(r->method, "OPTIONS")) {
    respond_preflight(c);
  } else if (!strcmp(path, "/health")) {
    respond_json(c, 200,
                 json_pack("{s:s,s:s}", "status", "ok", "version", QUENCH_VERSION));
  } else if (!strcmp(r->method, "GET") && !strcmp(path, "/favicon.svg")) {
    respond(c, 200, "image/svg+xml", (const char *)quench_favicon_svg,
            sizeof quench_favicon_svg);
  } else if (!strcmp(r->method, "GET") && !strcmp(path, "/favicon.ico")) {
    respond(c, 200, "image/x-icon", (const char *)quench_favicon_ico,
            sizeof quench_favicon_ico);
  } else if (!strcmp(r->method, "GET") && !strcmp(path, "/models")) {
    list_models(s, c, QS_LIST_OPENAI);
  } else if (!strcmp(r->method, "GET") && !strcmp(path, "/opencode/models")) {
    list_models(s, c, QS_LIST_OPENCODE);
  } else if (!strcmp(r->method, "GET") && !strcmp(path, "/codex/models")) {
    list_models(s, c, QS_LIST_CODEX);
  } else if (!strcmp(r->method, "GET") && !strncmp(path, "/models/", 8) &&
             path[8]) {
    char id[256];
    url_decode(path + 8, id, sizeof id);
    int idx = find_model(s->cfg, id);
    qs_entry entry;
    json_t *found;
    if (idx >= 0)
      found = model_json(s, (uint32_t)idx, QS_LIST_OPENAI);
    else if (qs_catalog_find(s->catalog, id, &entry))
      found = discovered_json(s, &entry, QS_LIST_OPENAI);
    else
      found = lookup_non_llm(s, id);
    if (found)
      respond_json(c, 200, found);
    else
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "model not found");
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/models/load")) {
    load_model(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/chat/completions")) {
    chat(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/messages")) {
    anthropic_messages(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/messages/count_tokens")) {
    count_tokens(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/responses")) {
    openai_responses(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/embeddings")) {
    int status;
    const char *message;
    json_t *result = qe_request(&s->embeddings, s->cfg->embedding_model.name,
                                r->body, r->body_len, &status, &message);
    if (result)
      respond_json(c, status, result);
    else
      respond_error(c, status, status == 429 ? "rate_limit_error" :
                    status == 500 ? "server_error" : "invalid_request_error",
                    status == 404 ? "model_not_found" : NULL, message);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/systemone")) {
    systemone(s, c, r);
  } else if (!strcmp(r->method, "GET") && !strncmp(path, "/quench/progress/", 17) &&
             path[17]) {
    quench_progress_get(c, path + 17);
  } else if (!strcmp(r->method, "GET") && !strcmp(path, "/quench/queue")) {
    queue_status(s, c);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/images/generations")) {
    images_generations(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/images/edits")) {
    images_edits(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/audio/speech")) {
    audio_speech(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/audio/transcriptions")) {
    audio_transcriptions(s, c, r);
  } else if (!strcmp(r->method, "POST") && !strcmp(path, "/videos/generations")) {
    videos_generations(s, c, r);
  } else {
    respond_error(c, 404, "invalid_request_error", NULL, "unknown endpoint");
  }
}

// Serves one connection. The headers alone settle who is answered, before the
// server accepts a body.
static void handle(void *context, int fd, sc_place *place) {
  server *s = context;
  connection c = {.fd = fd, .place = place, .read_s = place ? READ_S : READ_BUSY_S,
                  .profile = getenv("QUENCH_PROFILE_DRAFT") != NULL};
  request r;
  int status = read_head(&c, &r);
  char *query = strchr(r.path, '?');
  if (query)
    *query = 0;
  const char *path = r.path;
  if (!strncmp(path, "/v1/", 4))
    path += 3;
  if (!strcmp(r.method, "POST") &&
      (!strcmp(path, "/messages") || !strcmp(path, "/messages/count_tokens")))
    c.anthropic = 1;
  int open_to_all = keyless(&r, path);
  if (!status && !refuse_access(s, &c, &r) && (open_to_all || !refuse_key(s, &c, &r))) {
    if (!open_to_all)
      status = read_body(&c, &r);
    // A request that needs no key never holds a thread another client needs.
    if (!status && (open_to_all || !place || !sc_arrived(place)))
      route(s, &c, &r, path);
  }
  if (status > 0)
    respond_error(&c, status, "invalid_request_error", NULL, status_text(status));
  if (status >= 0)
    drain(&c, &r);
  request_free(&r);
}

// A socket on the port, not listening yet, or -1 once the reason is printed.
static int bind_port(const char *host, int port) {
  struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
  if (inet_pton(AF_INET, host, &address.sin_addr) != 1) {
    fprintf(stderr, "--host takes an IPv4 address, not %s\n", host);
    return -1;
  }
  int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  if (fd >= 0) {
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (!bind(fd, (struct sockaddr *)&address, sizeof address))
      return fd;
  }
  int why = errno;
  if (fd >= 0)
    close(fd);
  if (why == EADDRINUSE)
    fprintf(stderr, "port %d on %s is already in use, perhaps by another quench-server. "
                    "Stop that program or choose another port with --port.\n", port, host);
  else
    fprintf(stderr, "cannot use port %d on %s (--port, --host): %s\n", port, host, strerror(why));
  return -1;
}

typedef struct { sc_pool *pool; int listener; } worker_args;
static void *serve_worker(void *ctx) {
  worker_args *args = ctx;
#ifdef __APPLE__
  // A plain pthread starts at QOS_CLASS_DEFAULT whatever its creator's class.
  // An accept thread serves a connection itself when no thread can start.
  // Raise only: the main thread also runs here and may already be higher.
  if (qos_class_self() < QOS_CLASS_USER_INITIATED)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
  sc_accept(args->pool, args->listener);
  return NULL;
}

int main(int argc, char **argv) {
  if (argc == 2 && quench_is_version_flag(argv[1])) {
    quench_print_version("quench-server");
    return 0;
  }
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h"))
      return server_help();
  if (argc < 2 || argv[1][0] == '-')
    return usage_exit("name the model first (a folder, or a name in ~/.quench/models)");
  const char *alt_drafts[MAX_MODELS - 1];
  const char *row_limits[MAX_MODELS];
  uint32_t draft_count = 0, limit_count = 0;
  config cfg = {.model_count = 1,
                .image_resident = 1, .gpu_budget_gib = 32.0,
                .queue_depth = 64,
                .preempt_slice_s = 0.5, .preempt_max_gib = 2.0,
                .reuse = 1, .park = 8, .warm = 300, .temperature = -1, .top_p = -1,
                .presence = NAN, .repetition = NAN, .top_k = -1};
  cfg.tune.server = 1;
  cache_settings defaults = {.park_gib = 8};
  const char *overrides[CACHE_KEYS][MAX_MODELS];
  uint32_t counts[CACHE_KEYS] = {0};
  int specified[CACHE_KEYS][MAX_MODELS] = {{0}};
  int global_kv = 0;
  qd_model_dir(argv[1], cfg.models[0].dir, sizeof cfg.models[0].dir);
  default_model_name(cfg.models[0].dir, cfg.models[0].name,
                     sizeof cfg.models[0].name);
  const char *host = "127.0.0.1";
  int port = 8090;
  const char *models_dir = NULL;
  // The files that come with the server lie beside it (program_path.h).
  char program[PATH_MAX], metallib[PATH_MAX];
  if (qd_program_path(program, sizeof program) ||
      qd_beside(program, "stages.metallib", metallib, sizeof metallib)) {
    fprintf(stderr, "cannot find the folder quench-server is in\n");
    return 1;
  }
  cfg.metallib = metallib;
  const char *prefix_dir = NULL, *park_dir = NULL;
  uint64_t prefix_bytes = 0, park_disk_bytes = 0;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i];
    const char *value = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--early-prefix-mark")) { cfg.early_mark = 1; continue; }
    if (!strcmp(a, "--bulk-copy")) { cfg.bulk_copy = 1; continue; }
    if (!strcmp(a, "--preempt")) { cfg.preempt = 1; continue; }
    if (!strcmp(a, "--no-preempt")) { cfg.preempt = 0; continue; }
    if (!strcmp(a, "--preempt-slice-s")) {
      if (!value || parse_real(value, 0.05, 60.0, &cfg.preempt_slice_s))
        return usage_exit("--preempt-slice-s requires 0.05-60 seconds");
      ++i;
      continue;
    }
    if (!strcmp(a, "--preempt-max-gib")) {
      if (!value || parse_real(value, 0.0, 64.0, &cfg.preempt_max_gib))
        return usage_exit("--preempt-max-gib requires 0 (no cap) or <= 64 GiB");
      ++i;
      continue;
    }
    if (!strcmp(a, "--defer-opencode-background")) { cfg.defer_opencode = 1; continue; }
    if (!strcmp(a, "--compact-opencode-tools")) { cfg.compact_tools = 1; continue; }
    if (!strcmp(a, "--step-reasoning")) { cfg.step_reasoning = 1; continue; }
    if (!strcmp(a, "--adaptive-reasoning")) { cfg.adaptive_reasoning = 1; continue; }
    if (!strcmp(a, "--no-autotune")) { cfg.tune.disabled = 1; continue; }
    if (!strcmp(a, "--explain")) { cfg.tune.explain = 1; continue; }
    if (!strcmp(a, "--optimize")) {
      if (!value || tune_mode(&cfg.tune, value)) return usage_exit("invalid --optimize");
      ++i;
      continue;
    }
    if (!strcmp(a, "--parallel")) {
      if (!value || value[0] < '1' || value[0] > '8' || value[1])
        return usage_exit("--parallel requires 1-8");
      cfg.parallel = value[0] - '0';
      ++i;
      continue;
    }
    if (!strcmp(a, "--queue-depth")) {
      long depth;
      if (!value || parse_int(value, 0, SQ_MAX_WAITING, &depth))
        return usage_exit("--queue-depth requires 0-256");
      cfg.queue_depth = (uint32_t)depth;
      ++i;
      continue;
    }
    if (!strcmp(a, "--queue-wait") || !strcmp(a, "--queue-keepalive")) {
      double *seconds = !strcmp(a, "--queue-wait") ? &cfg.queue_wait : &cfg.queue_beat;
      if (!value || parse_real(value, 0, 86400, seconds) || (*seconds > 0 && *seconds < 0.1))
        return usage_exit("--queue-wait and --queue-keepalive take 0 (off) or 0.1-86400 seconds");
      ++i;
      continue;
    }
    if (!strcmp(a, "--chunk")) {
      char *end;
      unsigned long n = value ? strtoul(value, &end, 10) : 0;
      if (!n || n > 2048 || *end) return usage_exit("invalid --chunk");
      cfg.chunk = (uint32_t)n;
      cfg.tune.chunk_set = 1;
      ++i;
      continue;
    }
    if (!strcmp(a, "--omlx-tool-descriptions")) {
      cfg.omlx_tool_descriptions = 1;
      continue;
    }
    if (!strcmp(a, "--no-dspark")) {
      cfg.no_dspark = 1;
      continue;
    }
    if (!strcmp(a, "--strict-model")) {
      cfg.strict_model = 1;
      continue;
    }
    if (!strcmp(a, "--cache-tokenizers")) {
      cfg.cache_tokenizers = 1;
      continue;
    }
    if (!strcmp(a, "--no-reuse")) {
      cfg.reuse = 0;
      continue;
    }
    if (!strcmp(a, "--allow-overcommit")) {
      cfg.allow_overcommit = 1;
      continue;
    }
    if (!strcmp(a, "--plan")) {
      cfg.plan_only = 1;
      continue;
    }
    if (!strcmp(a, "--image-staged")) {
      cfg.image_resident = 0;
      continue;
    }
    if (!value) {
      char message[256];
      snprintf(message, sizeof message, "unknown option or missing value: %s", a);
      return usage_exit(message);
    }
    ++i;
    if (!strcmp(a, "--models-dir")) {
      if (models_dir || !*value)
        return usage_exit("expected one nonempty --models-dir");
      models_dir = value;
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
          global_kv = 1;
      }
    } else if (!strcmp(a, "--host"))
      host = value;
    else if (!strcmp(a, "--allow-origin")) {
      if (sa_allow(&cfg.access, value))
        return usage_exit("--allow-origin takes SCHEME://HOST[:PORT], such as "
                          "http://localhost:3000, up to 16 times");
    } else if (!strcmp(a, "--port")) {
      long n;
      if (parse_int(value, 0, UINT16_MAX, &n))
        return usage_exit("invalid --port");
      port = (int)n;
    } else if (!strcmp(a, "--model-name"))
      snprintf(cfg.models[0].name, sizeof cfg.models[0].name, "%s", value);
    else if (!strcmp(a, "--alt-model")) {
      if (cfg.model_count >= MAX_MODELS)
        return usage_exit("too many --alt-model entries");
      model_slot *slot = &cfg.models[cfg.model_count++];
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
      media_slot *slot = &cfg.embedding_model;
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
        if (cfg.decision_model.dir[0])
          return usage_exit("only one --decision-model is supported");
        slot = &cfg.decision_model;
      } else if (!strcmp(a, "--image-model")) {
        if (cfg.image_model_count >= MAX_IMAGE_MODELS)
          return usage_exit("too many --image-model entries");
        slot = &cfg.image_models[cfg.image_model_count++];
      } else if (!strcmp(a, "--tts-model")) {
        if (cfg.tts_model_count >= MAX_VOICE_MODELS)
          return usage_exit("too many --tts-model entries");
        slot = &cfg.tts_models[cfg.tts_model_count++];
      } else if (!strcmp(a, "--asr-model")) {
        if (cfg.asr_model_count >= MAX_VOICE_MODELS)
          return usage_exit("too many --asr-model entries");
        slot = &cfg.asr_models[cfg.asr_model_count++];
      } else {
        if (cfg.video_model_count >= MAX_VIDEO_MODELS)
          return usage_exit("too many --video-model entries");
        slot = &cfg.video_models[cfg.video_model_count++];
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
    } else if (!strcmp(a, "--plan-memory-gib")) {
      if (parse_real(value, 0.0625, 16384, &cfg.plan_memory_gib))
        return usage_exit("invalid --plan-memory-gib");
    } else if (!strcmp(a, "--plan-gpu-family")) {
      if (parse_int(value, 1, 64, &cfg.plan_gpu_family))
        return usage_exit("invalid --plan-gpu-family");
    } else if (!strcmp(a, "--gpu-budget-gib")) {
      if (parse_real(value, 0, 1024, &cfg.gpu_budget_gib))
        return usage_exit("invalid --gpu-budget-gib");
      cfg.gpu_budget_set = 1;
    } else if (!strcmp(a, "--embedding-lane-lib")) {
      cfg.embedding_lane_lib = value;
    } else if (!strcmp(a, "--image-lane-lib")) {
      cfg.image_lane_lib = value;
    } else if (!strcmp(a, "--voice-lane-lib")) {
      cfg.voice_lane_lib = value;
    } else if (!strcmp(a, "--tts-voice")) {
      cfg.tts_voice = value;
    } else if (!strcmp(a, "--media-bin")) {
      cfg.media_bin = value;
    } else if (!strcmp(a, "--api-key"))
      cfg.key = value;
    else if (!strcmp(a, "--api-key-file")) {
      if (!(cfg.key = read_key(value)))
        return usage_exit("cannot read the API key file");
    } else if (!strcmp(a, "--record")) {
      if (value[0] != '/' || !value[1])
        return usage_exit("--record takes an absolute directory");
      cfg.record_dir = value;
    } else if (!strcmp(a, "--park-dir")) {
      if (park_dir || value[0] != '/' || !value[1])
        return usage_exit("--park-dir takes one absolute directory");
      park_dir = value;
    } else if (!strcmp(a, "--park-disk-gib")) {
      double gib;
      if (park_disk_bytes || parse_real(value, 0, 0x1p34, &gib) ||
          gib < 0x1p-30 || gib >= 0x1p34)
        return usage_exit("invalid --park-disk-gib");
      park_disk_bytes = (uint64_t)(gib * (1ull << 30));
    } else if (!strcmp(a, "--glimmer-prefix-dir")) {
      if (prefix_dir || value[0] != '/' || !value[1])
        return usage_exit("--glimmer-prefix-dir takes one absolute directory");
      prefix_dir = value;
    } else if (!strcmp(a, "--glimmer-prefix-gib")) {
      double gib;
      if (prefix_bytes || parse_real(value, 0, 0x1p34, &gib) ||
          gib < 0x1p-30 || gib >= 0x1p34)
        return usage_exit("invalid --glimmer-prefix-gib");
      prefix_bytes = (uint64_t)(gib * (1ull << 30));
    } else if (!strcmp(a, "--park")) {
      long n;
      if (parse_int(value, 0, UINT32_MAX, &n))
        return usage_exit("invalid --park");
      cfg.park = (uint32_t)n;
    } else if (!strcmp(a, "--keep-warm")) {
      if (parse_real(value, 0, FLT_MAX, &cfg.warm))
        return usage_exit("invalid --keep-warm");
    } else if (!strcmp(a, "--temperature")) {
      if (parse_real(value, 0, FLT_MAX, &cfg.temperature))
        return usage_exit("invalid --temperature");
    } else if (!strcmp(a, "--top-p")) {
      if (parse_real(value, 0, 1, &cfg.top_p))
        return usage_exit("invalid --top-p");
    } else if (!strcmp(a, "--top-k")) {
      if (parse_int(value, -1, UINT32_MAX, &cfg.top_k))
        return usage_exit("invalid --top-k");
      if (cfg.top_k == -1)
        cfg.top_k = 0;
    } else if (!strcmp(a, "--presence-penalty")) {
      if (parse_real(value, -FLT_MAX, FLT_MAX, &cfg.presence))
        return usage_exit("invalid --presence-penalty");
    } else if (!strcmp(a, "--repetition-penalty")) {
      if (parse_real(value, 1, FLT_MAX, &cfg.repetition))
        return usage_exit("invalid --repetition-penalty");
    } else if (!strcmp(a, "--decision-device")) {
      if (strcmp(value, "metal") && strcmp(value, "cpu"))
        return usage_exit("expected --decision-device metal|cpu");
      cfg.decision_cpu = !strcmp(value, "cpu");
    } else if (!strcmp(a, "--metallib"))
      cfg.metallib = value;
    else if (!strcmp(a, "--dflash"))
      qd_model_dir(value, cfg.models[0].dflash, sizeof cfg.models[0].dflash);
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
  if (decision_is_checkpoint(cfg.models[0].dir)) {
    if (cfg.model_count != 1 || cfg.decision_model.dir[0] || cfg.models[0].dflash[0])
      return usage_exit("for mixed serving use a chat primary and --decision-model");
    snprintf(cfg.decision_model.dir, sizeof cfg.decision_model.dir, "%s", cfg.models[0].dir);
    snprintf(cfg.decision_model.name, sizeof cfg.decision_model.name, "%s", cfg.models[0].name);
    cfg.model_count = 0;
    cfg.warm = 0;
  }
  for (uint32_t i = 0; i < cfg.model_count; ++i)
    cfg.models[i].cache = defaults;
  // Drop-ins use BF16 and the planned capacity, but inherit the global
  // parking budget (including whether tuning may choose it).
  cfg.discovery_cache.park_gib = defaults.park_gib;
  cfg.discovery_cache.park_set = defaults.park_set;
  for (enum cache_key key = 0; key < CACHE_KEYS; ++key) {
    for (uint32_t i = 0; i < counts[key]; ++i) {
      const char *arg = overrides[key][i], *eq = strchr(arg, '=');
      model_slot *m = named_slot(&cfg, arg, (size_t)(eq - arg));
      if (!m || specified[key][m - cfg.models])
        return usage_exit("each named cache option requires a unique registered model");
      specified[key][m - cfg.models] = 1;
      if (cache_value(&m->cache, key, eq + 1))
        return 2;
    }
  }
  // Resolve after parsing so option order cannot change the target model.
  for (uint32_t i = 0; i < draft_count; ++i) {
    const char *arg = alt_drafts[i], *eq = strchr(arg, '=');
    if (!eq || eq == arg || !eq[1])
      return usage_exit("--alt-dflash requires NAME=DIR");
    model_slot *m = named_slot(&cfg, arg, (size_t)(eq - arg));
    if (!m || m == cfg.models || m->dflash[0])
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
    model_slot *m = eq ? named_slot(&cfg, arg, (size_t)(eq - arg)) : cfg.models;
    if (!m || !m->dflash[0] || m->dflash_max_rows)
      return usage_exit("invalid --dflash-max-rows (requires a unique DFlash2 model)");
    m->dflash_max_rows = (uint32_t)rows;
  }
  if (!cfg.plan_only && (cfg.plan_memory_gib > 0 || cfg.plan_gpu_family))
    return usage_exit("--plan-memory-gib and --plan-gpu-family require --plan");
  // This Mac's memory and Metal limits (no stage device, nothing allocated),
  // or the Mac --plan was asked to assume. A Decision-only server has no LLM
  // to plan and still starts without touching Metal.
  qd_hardware hardware = {0};
  int hardware_known = 0;
  if (cfg.plan_memory_gib > 0) {
    qd_hardware_assume(&hardware, (uint64_t)(cfg.plan_memory_gib * (double)(1ull << 30)));
    hardware_known = 1;
  } else if (cfg.model_count) {
    hardware_known = !qd_hardware_probe(&hardware);
  }
  if (cfg.plan_gpu_family && (uint32_t)cfg.plan_gpu_family != hardware.apple_family) {
    // Another Mac's GPU, as quench check --gpu-family: on this machine's
    // measurements it is a simulation, and this machine's own Metal and
    // macOS capabilities go back to unknown.
    hardware.apple_family = (uint32_t)cfg.plan_gpu_family;
    hardware.simulated = hardware.measured;
    hardware.unified = 1;
    hardware.metal4 = QD_HW_UNKNOWN;
    hardware.os_major = hardware.os_minor = 0;
  }
  signal(SIGPIPE, SIG_IGN);
  // Each connection holds a descriptor while it waits or runs, beside the
  // checkpoint's own files; launchd's soft limit is 256.
  struct rlimit files;
  if (!getrlimit(RLIMIT_NOFILE, &files) && files.rlim_cur < 4096) {
    files.rlim_cur = files.rlim_max < 4096 ? files.rlim_max : 4096;
    setrlimit(RLIMIT_NOFILE, &files);
  }
  char error[512];
  // Config detection reads no weight payloads. A missing alternate is
  // still allowed to fail lazily, without taking down the primary.
  for (uint32_t i = 0; i < cfg.model_count; ++i) {
    model_slot *slot = &cfg.models[i];
    slot->arch = qd_detect_arch(slot->dir, error, sizeof error);
    const qd_model_family *family = qd_family(slot->arch);
    if (slot->dflash_max_rows && family &&
        (slot->dflash_max_rows < family->dflash_min_rows ||
         slot->dflash_max_rows > family->dflash_max_rows)) {
      char message[96];
      snprintf(message, sizeof message, "invalid --dflash-max-rows (%u to %u for %s)",
               family->dflash_min_rows, family->dflash_max_rows, family->display_name);
      return usage_exit(message);
    }
    if (i && slot->arch == QD_ARCH_UNKNOWN && decision_is_checkpoint(slot->dir))
      return usage_exit("register Nemotron Decision with --decision-model");
    if (i && slot->arch == QD_ARCH_UNKNOWN)
      fprintf(stderr, "warning: alternate %s is unavailable until it can be "
                      "detected: %s\n", slot->name, error);
    const qd_provider_policy *pol = qd_provider_policy_for_arch(slot->arch);
    if (i && slot->dflash[0] && !qd_policy_has(pol, QD_CAP_DFLASH))
      return usage_exit("--alt-dflash requires an alternate whose family supports DFlash2 (Qwen4, Qwen3.5, Muse Glimmer or LFM3)");
    if (slot->arch != QD_ARCH_UNKNOWN) {
      if (pol->reject_loop_sidecar) {
        char loop[4096];
        snprintf(loop, sizeof loop, "%s/loop/config.json", slot->dir);
        if (access(loop, F_OK) == 0)
          return usage_exit("ACE loop models require quench-music or quench-generate");
      }
      if (!qd_policy_has(pol, QD_CAP_NVFP4)) {
        if ((!i || specified[CACHE_KV][i]) && slot->cache.kv_cache_q4) {
          char msg[128];
          snprintf(msg, sizeof msg, "%s requires --kv-cache bf16", pol->display_name);
          return usage_exit(msg);
        }
        slot->cache.kv_cache_q4 = 0;
      } else if (pol->nvfp4_named_only && i && !specified[CACHE_KV][i]) {
        slot->cache.kv_cache_q4 = 0;
      }
      if (!qd_policy_has(pol, QD_CAP_INT8_PREFILL)) {
        if ((!i || specified[CACHE_PREFILL][i]) && slot->cache.prefill == QD_PREFILL_INT8) {
          char msg[128];
          snprintf(msg, sizeof msg, "%s has no 8-bit prompt processing (use --prefill bf16)",
                   pol->display_name);
          return usage_exit(msg);
        }
        // An alternate without the kernels ignores the server-wide choice.
        slot->cache.prefill = QD_PREFILL_BF16;
      }
      if (!qd_policy_has(pol, QD_CAP_SSD_EXPERTS)) {
        if (specified[CACHE_EXPERTS][i]) {
          char msg[128];
          snprintf(msg, sizeof msg, "%s keeps all its weights in memory (no --expert-memory)",
                   pol->display_name);
          return usage_exit(msg);
        }
        slot->cache.expert_bytes = 0;
      }
    }
    if (pol->supports_tuning && !global_kv && !specified[CACHE_KV][i])
      slot->cache.kv_cache_q4 = tune_default_nvfp4();
    // The default is the planner's one copy of the rule (65,536, or 131,072
    // for an eligible Qwen4 with NVFP4 KV). A plan never lowers it.
    slot->capacity_set = slot->cache.capacity != 0;
    if (!slot->capacity_set) {
      qs_model request = plan_request(&cfg, i);
      slot->cache.capacity = qs_default_capacity(&request, hardware_known ? &hardware : NULL);
    } else {
      qs_model request = plan_request(&cfg, i);
      int most = slot->cache.capacity == QS_CAPACITY_MAX;
      char why[1280];
      if (qs_resolve_capacity(&request, hardware_known ? &hardware : NULL, &slot->cache.capacity,
                              why, sizeof why)) {
        // A value for every model must not stop the start over an alternate:
        // that one opens with the most it allows, or its default.
        if (!i || specified[CACHE_CAPACITY][i]) {
          fprintf(stderr, "%s\n", why);
          return 2;
        }
        if (!slot->cache.capacity) {
          slot->capacity_set = 0;
          request.capacity = 0;
          slot->cache.capacity = qs_default_capacity(&request, hardware_known ? &hardware : NULL);
        }
        fprintf(stderr, "warning: %s; %s opens with %u\n", why, slot->name, slot->cache.capacity);
      } else if (most)
        fprintf(stderr, "%s: --capacity max is %u positions\n", slot->name, slot->cache.capacity);
    }
    slot->vision = qv_probe(slot->arch, slot->dir);
    char unread[256];
    if (slot->arch != QD_ARCH_UNKNOWN &&
        qc_thinking_in(slot->dir, slot->arch, &slot->thinking, unread, sizeof unread))
      say("warning: cannot read the thinking options of %s: %s", slot->name, unread);
    const char *backend = getenv("QUENCH_VISION_BACKEND");
    slot->vision.metal = !backend || strcmp(backend, "cpu");
    uint64_t wbytes = ql_estimate_safetensors_bytes(slot->dir);
    slot->est_bytes = wbytes + wbytes / 4 + (512ull << 20);
    for (uint32_t j = 0; j < i; ++j)
      if (!strcmp(slot->name, cfg.models[j].name))
        return usage_exit("duplicate model name");
  }
  // An operator must explicitly opt in. Never apply the disk setting
  // to a model that appears later via directory discovery.
  if ((prefix_dir || prefix_bytes) && (park_dir || park_disk_bytes))
    return usage_exit("use either --park-dir/--park-disk-gib or "
                      "--glimmer-prefix-dir/--glimmer-prefix-gib, not both");
  if (park_dir || park_disk_bytes) {
    if (!park_dir || !park_disk_bytes || !cfg.park || !cfg.early_mark || !cfg.reuse)
      return usage_exit("disk prefix cache requires --park-dir, --park-disk-gib, "
                        "--early-prefix-mark, reuse and parking");
    int found = 0;
    for (uint32_t i = 0; i < cfg.model_count; ++i) {
      model_slot *m = &cfg.models[i];
      if (m->arch != QD_ARCH_NEMOTRON_H && m->arch != QD_ARCH_QWEN35 &&
          m->arch != QD_ARCH_MISTRAL5 && m->arch != QD_ARCH_MUSE_GLIMMER &&
          m->arch != QD_ARCH_GEMMA4 && m->arch != QD_ARCH_INKLING2 &&
          m->arch != QD_ARCH_QWEN4)
        continue;
      if (m->cache.park_gib < 0x1p-30)
        return usage_exit("disk prefix cache requires nonzero --park-gib");
      m->park_dir = park_dir;
      m->park_disk_bytes = park_disk_bytes;
      found = 1;
    }
    if (!found)
      return usage_exit("disk prefix cache requires a supported registered model");
    if (!cfg.plan_only)
      say("disk prefix cache enabled for supported registered models. "
          "Prompt IDs and K/V are stored unencrypted.");
  }
  if (prefix_dir || prefix_bytes) {
    if (!prefix_dir || !prefix_bytes || !cfg.park || !cfg.early_mark || !cfg.reuse)
      return usage_exit("Glimmer disk cache requires --glimmer-prefix-dir, "
                        "--glimmer-prefix-gib, --early-prefix-mark, reuse and parking");
    int found = 0;
    for (uint32_t i = 0; i < cfg.model_count; ++i) {
      model_slot *m = &cfg.models[i];
      if (m->arch != QD_ARCH_MUSE_GLIMMER)
        continue;
      if (m->cache.park_gib < 0x1p-30)
        return usage_exit("Glimmer disk cache requires nonzero --park-gib");
      m->glimmer_prefix_dir = prefix_dir;
      m->glimmer_prefix_bytes = prefix_bytes;
      found = 1;
    }
    if (!found)
      return usage_exit("Glimmer disk cache requires a registered Muse Glimmer model");
    if (!cfg.plan_only)
      say("Glimmer disk prefix cache enabled for registered Glimmer models. "
          "Prompt IDs and K/V are stored unencrypted.");
  }
  const char *all_names[MAX_MODELS + MAX_IMAGE_MODELS + 2 * MAX_VOICE_MODELS + MAX_VIDEO_MODELS + 2];
  size_t name_count = 0;
  if (cfg.embedding_model.dir[0])
    all_names[name_count++] = cfg.embedding_model.name;
  if (cfg.decision_model.dir[0])
    all_names[name_count++] = cfg.decision_model.name;
  for (uint32_t i = 0; i < cfg.model_count; ++i)
    all_names[name_count++] = cfg.models[i].name;
  for (uint32_t i = 0; i < cfg.image_model_count; ++i)
    all_names[name_count++] = cfg.image_models[i].name;
  for (uint32_t i = 0; i < cfg.tts_model_count; ++i)
    all_names[name_count++] = cfg.tts_models[i].name;
  for (uint32_t i = 0; i < cfg.asr_model_count; ++i)
    all_names[name_count++] = cfg.asr_models[i].name;
  for (uint32_t i = 0; i < cfg.video_model_count; ++i)
    all_names[name_count++] = cfg.video_models[i].name;
  for (size_t i = 0; i < name_count; ++i)
    for (size_t j = 0; j < i; ++j)
      if (!strcmp(all_names[i], all_names[j]))
        return usage_exit("duplicate model name across lanes");

  if ((cfg.image_model_count || cfg.tts_model_count || cfg.asr_model_count ||
       cfg.video_model_count || cfg.decision_model.dir[0]) &&
      !cfg.parallel)
    cfg.parallel = 4;
  server s = {.cfg = &cfg, .active = 0, .hardware = hardware, .hardware_known = hardware_known};
  pthread_mutex_init(&s.meta_lock, NULL);
  pthread_mutex_init(&s.decision_lock, NULL);
  pthread_mutex_init(&s.plan_lock, NULL);
  pthread_mutex_init(&s.count_lock, NULL);
  if (cfg.embedding_model.dir[0])
    fprintf(stderr, "embedding model %s: Core AI memory excluded from LLM plans and GPU budget\n",
            cfg.embedding_model.name);
  if (models_dir) {
    if (!cfg.model_count)
      return usage_exit("--models-dir requires a primary chat model");
    const char *dirs[MAX_MODELS];
    for (uint32_t i = 0; i < cfg.model_count; ++i)
      dirs[i] = cfg.models[i].dir;
    qs_model defaults = {.chunk = cfg.chunk, .no_dspark = cfg.no_dspark,
                         .nonauto = cfg.tune.policy != AUTO, .metallib = cfg.metallib,
                         .no_tune = cfg.tune.disabled || cfg.tune.policy == MEMORY};
    s.catalog = qs_catalog_open(models_dir, all_names, name_count, dirs,
                                cfg.model_count, defaults, hardware_known ? &s.hardware : NULL);
    if (!s.catalog)
      return usage_exit("cannot open --models-dir");
  }
  if (cfg.plan_only) {
    int rc = print_plan(&s);
    qs_catalog_close(s.catalog);
    return rc;
  }
  // Before anything is opened: a second server must not load a second engine
  // only to find the port taken. The port is let go again, because macOS leaves
  // the clients of a bound socket that does not listen yet without an answer.
  cfg.access.bind = host;
  int listener = bind_port(host, port);
  if (listener < 0)
    return 1;
  close(listener);
  if (cfg.record_dir) {
    if (!(s.recorder = sr_open(cfg.record_dir, argc - 1, argv + 1, error, sizeof error))) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    say("recording chats to %s: full prompts and replies, unencrypted", cfg.record_dir);
  }
  if (sq_gate_init(&s.queue, cfg.queue_depth)) {
    fprintf(stderr, "cannot initialize the generation queue\n");
    return 1;
  }
  // Plan the primary before anything is opened. Only an explicit --capacity
  // the plan says cannot fit stops the start; a default that does not fit is
  // kept with a warning, and a model without a plan opens as before.
  if (cfg.model_count && cfg.models[0].arch != QD_ARCH_UNKNOWN) {
    qs_model_plan plan;
    qs_decision fit;
    char line[1024];
    slot_plan(&s, 0, &plan);
    qs_decide(&plan, &s.hardware, 0, 1, cfg.allow_overcommit, &fit);
    qs_plan_line(&plan, &s.hardware, line, sizeof line);
    say("%s", line);
    if (fit.action == QS_REFUSE) {
      fprintf(stderr, "%s\n", fit.message);
      return 1;
    }
    if (fit.action == QS_WARN)
      say("warning: %s", fit.message);
  }
  if (cfg.embedding_model.dir[0]) {
    int rc = qe_lane_open(&s.embeddings, cfg.embedding_lane_lib, program,
                          cfg.embedding_model.dir, error, sizeof error);
    if (rc == QD_LANE_ABI_MISMATCH) {
      say("warning: %s; embedding lane disabled", error);
    } else if (rc) {
      fprintf(stderr, "embedding model %s: %s\n", cfg.embedding_model.name, error);
      return 1;
    }
  }
  if (cfg.decision_model.dir[0]) {
    s.classifier = decision_open(cfg.decision_model.dir, error, sizeof error);
    if (!s.classifier) {
      fprintf(stderr, "decision model %s: %s\n", cfg.decision_model.name, error);
      return 1;
    }
  }
  uint64_t budget_bytes =
      cfg.gpu_budget_gib > 0 ? (uint64_t)(cfg.gpu_budget_gib * (double)(1ull << 30)) : 0;
  if (ql_init(&s.lanes, budget_bytes)) {
    fprintf(stderr, "cannot initialize lane coordinator\n");
    return 1;
  }
  pthread_mutex_init(&s.speech_mu, NULL);
  pthread_cond_init(&s.speech_cv, NULL);
  ql_set_evict(&s.lanes, QL_LANE_LLM, evict_llm_lane, &s);
  ql_set_evict(&s.lanes, QL_LANE_DECISION, evict_decision, &s);
  ql_set_evict(&s.lanes, QL_LANE_IMAGE, evict_image_lane, &s);
  double t0 = now();
  if (cfg.image_model_count) {
    int rc = qm_load_image_lane_api(cfg.image_lane_lib, program, &s.image_api,
                                    error, sizeof error);
    if (rc == QD_LANE_ABI_MISMATCH) {
      say("warning: %s; image lane disabled", error);
      cfg.image_model_count = 0;
    } else if (rc) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    for (uint32_t i = 0; i < cfg.image_model_count; ++i) {
      s.image_engines[i] =
          s.image_api.open(cfg.image_models[i].dir, cfg.image_resident, error,
                           sizeof error);
      if (!s.image_engines[i]) {
        fprintf(stderr, "image model %s: %s\n", cfg.image_models[i].name, error);
        return 1;
      }
    }
  }
  if (cfg.tts_model_count || cfg.asr_model_count) {
    int rc = qm_load_voice_lane_api(cfg.voice_lane_lib, program, &s.voice_api,
                                    error, sizeof error);
    if (rc == QD_LANE_ABI_MISMATCH) {
      say("warning: %s; voice lane disabled", error);
      cfg.tts_model_count = cfg.asr_model_count = 0;
    } else if (rc) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    for (uint32_t i = 0; i < cfg.tts_model_count; ++i) {
      s.tts_engines[i] =
          s.voice_api.tts_open_voice
              ? s.voice_api.tts_open_voice(cfg.tts_models[i].dir, cfg.tts_voice, error, sizeof error)
              : s.voice_api.tts_open(cfg.tts_models[i].dir, error, sizeof error);
      if (!s.tts_engines[i]) {
        fprintf(stderr, "tts model %s: %s\n", cfg.tts_models[i].name, error);
        return 1;
      }
    }
    for (uint32_t i = 0; i < cfg.asr_model_count; ++i) {
      s.asr_engines[i] = s.voice_api.asr_open(cfg.asr_models[i].dir, error, sizeof error);
      if (!s.asr_engines[i]) {
        fprintf(stderr, "asr model %s: %s\n", cfg.asr_models[i].name, error);
        return 1;
      }
    }
  }
  if (cfg.video_model_count) {
    if (qm_find_media_bin(cfg.media_bin, program, s.media_bin,
                          sizeof s.media_bin, error, sizeof error)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    for (uint32_t i = 0; i < cfg.video_model_count; ++i) {
      if (qm_validate_ltx_dir(cfg.video_models[i].dir, &s.video_has_mlx_q4[i],
                              &s.video_has_mlx_q6[i], &s.video_has_upscaler[i],
                              error, sizeof error)) {
        fprintf(stderr, "video model %s: %s\n", cfg.video_models[i].name, error);
        return 1;
      }
    }
  }
  if (cfg.model_count) {
    if (cfg.models[0].arch == QD_ARCH_UNKNOWN) {
      char why[1024];
      qd_detect_arch(cfg.models[0].dir, why, sizeof why);
      fprintf(stderr, "%s\n", why);
      return 1;
    }
    if (!(s.tokenizer = qt_open(cfg.models[0].dir, error, sizeof error)) ||
        tokenizer_mismatch(&cfg.models[0], s.tokenizer, error, sizeof error)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    if (cfg.cache_tokenizers)
      s.cached[0] = s.tokenizer;
    if (reopen(&s))
      return 1;
    ql_mark_loaded(&s.lanes, QL_LANE_LLM, llm_resident_bytes(&s, 0));
  }
  listener = bind_port(host, port);
  if (listener < 0)
    return 1;
  if (listen(listener, 64)) {
    fprintf(stderr, "cannot listen on %s:%d: %s\n", host, port, strerror(errno));
    return 1;
  }
  if (cfg.model_count) {
    const qd_provider_policy *primary_pol =
        qd_provider_policy_for_arch(cfg.models[0].arch);
    say("serving %s (%s, ~%.1f GiB) on http://%s:%d/v1 (quench %s, context %u, prefix reuse %s, kv-cache %s, prefill %s, draft %s, %u chat + %u image + %u tts + %u asr + %u video, gpu budget %.1f GiB) after %.1f s",
        cfg.models[0].name, qd_engine_arch(s.engine),
        (double)llm_resident_bytes(&s, 0) / (double)(1ull << 30), host, port,
        QUENCH_VERSION, cfg.models[0].cache.capacity,
        cfg.reuse && qd_policy_has(primary_pol, QD_CAP_REUSE) ? "on" : "off",
        cfg.models[0].cache.kv_cache_q4 ? "nvfp4" : "bf16",
        qd_engine_prefill(s.engine), qd_engine_draft_mode(s.engine), cfg.model_count, cfg.image_model_count,
        cfg.tts_model_count, cfg.asr_model_count, cfg.video_model_count,
        cfg.gpu_budget_gib, now() - t0);
  }
  for (uint32_t i = 0; i < cfg.image_model_count; ++i) {
    say("image lane ready: %s (%s, up to 2048x2048, est %.1f GiB)",
        cfg.image_models[i].name, cfg.image_resident ? "resident" : "staged",
        (double)s.image_api.estimated_bytes(s.image_engines[i]) /
            (double)(1ull << 30));
  }
  for (uint32_t i = 0; i < cfg.tts_model_count; ++i)
    say("tts lane ready: %s (%s)", cfg.tts_models[i].name,
        strcmp(tts_device(&s, s.tts_engines[i]), "metal") ? "cpu/onnx" : "metal, loads on first request");
  for (uint32_t i = 0; i < cfg.asr_model_count; ++i)
    say("asr lane ready: %s (cpu/onnx)", cfg.asr_models[i].name);
  for (uint32_t i = 0; i < cfg.video_model_count; ++i)
    say("video lane ready: %s (default %s, 768x512, two-stage=%s, i2v=on)",
        cfg.video_models[i].name,
        s.video_has_mlx_q6[i]
            ? "mlx-q6"
            : (s.video_has_mlx_q4[i] ? "mlx-q4" : "auto"),
        s.video_has_upscaler[i] ? "on" : "off");
  if (s.classifier)
    say("serving Decision %s (%s, %d tokens) on http://%s:%d/v1/systemone",
        cfg.decision_model.name, cfg.decision_cpu ? "CPU" : "Metal", DECISION_CONTEXT, host, port);
  sc_pool connections = {.serve = handle, .context = &s,
                         .limit = cfg.queue_depth + SPARE_CONNECTIONS};
  if (sc_init(&connections)) {
    say("cannot start the connection threads");
    return 1;
  }
  worker_args work = {&connections, listener};
  pthread_t timer, planner;
  int planning = cfg.model_count > 1 && !pthread_create(&planner, NULL, plan_alternates, &s);
  memory_start(&s);
  if (cfg.warm > 0 && pthread_create(&timer, NULL, keep_warm, &s)) {
    say("cannot start keep-warm timer");
    return 1;
  }
  if (cfg.parallel > 1) {
    for (unsigned i = 1; i < cfg.parallel; ++i) {
      pthread_t thread;
      if (pthread_create(&thread, NULL, serve_worker, &work)) return 1;
      pthread_detach(thread);
    }
  }
  serve_worker(&work);
  // Other threads may still be serving: leave without tearing the engine down.
  if (cfg.parallel > 1 || sc_busy(&connections)) exit(1);
  if (cfg.warm > 0) {
    timer_stop = 1;
    ql_wake_all(&s.lanes);
    pthread_join(timer, NULL);
  }
  if (planning)
    pthread_join(planner, NULL);
  for (uint32_t i = 0; i < cfg.image_model_count; ++i)
    if (s.image_engines[i])
      s.image_api.close(s.image_engines[i]);
  if (s.image_api.dl_handle)
    dlclose(s.image_api.dl_handle);
  for (uint32_t i = 0; i < cfg.tts_model_count; ++i)
    if (s.tts_engines[i])
      s.voice_api.tts_close(s.tts_engines[i]);
  for (uint32_t i = 0; i < cfg.asr_model_count; ++i)
    if (s.asr_engines[i])
      s.voice_api.asr_close(s.asr_engines[i]);
  if (s.voice_api.dl_handle)
    dlclose(s.voice_api.dl_handle);
  qsm_stop(&s.memory);
  qv_cache_close(s.images);
  qd_engine_close(s.engine);
  ql_destroy(&s.lanes);
  sq_gate_destroy(&s.queue);
  pthread_mutex_destroy(&s.meta_lock);
  pthread_mutex_destroy(&s.decision_lock);
  pthread_mutex_destroy(&s.plan_lock);
  decision_close(s.classifier);
  qe_lane_close(&s.embeddings);
  qs_catalog_close(s.catalog);
  qg_vocab_free(s.vocab);
  if (cfg.cache_tokenizers) {
    for (uint32_t i = 0; i < ENGINE_SLOTS; ++i)
      if (s.cached[i])
        qt_free(s.cached[i]);
  } else {
    qt_free(s.tokenizer);
  }
  qt_free(s.counter);
  sr_close(s.recorder);
  return 0;
}
