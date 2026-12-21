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
// GET /v1/models/:id, GET /v1/opencode/models, GET /health, GET /v1/quench/queue.
// Every connection has its own thread; requests for the one engine wait in a
// fair queue (server_queue.h): first come, first served for each client,
// round-robin across clients.
// IDs are sampled with the request's temperature, top_p, top_k, min_p,
// presence_penalty and seed (temperature 0 is greedy); a reasoning that
// loops is closed with </think>. Messages are rendered with the checkpoint's chat protocol
// (src/chat.c); reasoning comes back as reasoning_content and Qwen4's XML
// tool calls as OpenAI tool_calls. The engine keeps the state of recent
// prompts and continues from the longest one the next prompt extends.
#include "adapter.h"
#include "api_anthropic.h"
#include "chat.h"
#include "chat_request.h"
#include "http_body.h"
#include "lane_abi.h"
#include "provider_policy.h"
#include "server_lanes.h"
#include "decision.h"
#include "server_embed.h"
#include "server_media.h"
#include "vision_input.h"
#include "engine.h"
#include "hardware.h"
#include "model_plan.h"
#include "server_plan.h"
#include "server_catalog.h"
#include "server_queue.h"
#include "server_memory.h"
#include "park_shed.h"
#include "tuning.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <libproc.h>
#include <mach/mach.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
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

enum {
  MAX_HEADER = 65536,
  MAX_BODY = 256 << 20,
  MAX_MODELS = 16,
  // Two extra engine slots: a discovered checkpoint and its replacement.
  ENGINE_SLOTS = MAX_MODELS + 2,
  MAX_IMAGE_MODELS = 4,
  MAX_VOICE_MODELS = 2,
  MAX_VIDEO_MODELS = 2,
  // Connection threads beyond the queue depth: the running request, the
  // media lanes and the requests that never wait (health, catalog, status).
  SPARE_CONNECTIONS = 64,
};

typedef struct {
  uint32_t capacity;
  int kv_cache_q4;
  double park_gib;
  int park_set;
} cache_settings;

typedef struct {
  _Atomic(qd_arch) arch; // set at startup, or on first use for a late alternate
  cache_settings cache;
  int capacity_set; // --capacity named it; otherwise cache.capacity is the default
  qv_connector vision;
  uint64_t est_bytes, stamp;
  char dir[PATH_MAX];
  char name[256];
  char dflash[PATH_MAX];
  uint32_t dflash_max_rows;
  const char *glimmer_prefix_dir;
  uint64_t glimmer_prefix_bytes;
} model_slot;

typedef struct {
  char dir[PATH_MAX];
  char name[256];
} media_slot;

typedef struct {
  const char *metallib, *key, *image_lane_lib, *voice_lane_lib, *media_bin;
  const char *tts_voice; // default reference clip for Qwen3-TTS (--tts-voice)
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
  int adaptive_reasoning, step_reasoning, compact_tools, early_mark, defer_opencode;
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
  int reuse, omlx_tool_descriptions, strict_model, cache_tokenizers, no_dspark;
  // Memory planning (server_plan.h): load a model the plan says cannot fit,
  // and --plan with the Mac it may simulate.
  int allow_overcommit, plan_only;
  double plan_memory_gib;
  long plan_gpu_family;
  uint32_t park;   // conversations kept in host memory
  double warm;     // seconds after a request to keep the GPU busy; 0 for off
  // A negative temperature, top_p or top_k means unset. Presence may
  // be signed, so its unset sentinel is NaN.
  double temperature, top_p, presence;
  long top_k;
} config;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

static void say(const char *format, ...) {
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

typedef struct {
  int fd;
  int broken; // socket error or failed write
  int sse;    // the event-stream head is out: an error follows as an event
  int probed; // a queued request already asked whether its client left
  int anthropic; // emit Anthropic error / SSE framing (/v1/messages)
  unsigned retry_after; // seconds, for the Retry-After of a refusal
  int profile;
  double send_s;
} connection;

static int send_all(connection *c, const char *data, size_t len) {
  while (len && !c->broken) {
    double start = c->profile ? now() : 0;
    ssize_t n = write(c->fd, data, len);
    if (c->profile)
      c->send_s += now() - start;
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0) {
      c->broken = 1;
      return -1;
    }
    data += n;
    len -= (size_t)n;
  }
  return c->broken ? -1 : 0;
}

// A client may finish writing and still be reading the response (RFC 9112
// section 9.6). On Darwin even a write-half close reports POLLHUP. Check
// for resets between blocks and let send_all detect failed writes.
static int gone(connection *c) {
  if (c->broken)
    return 1;
  int error = 0;
  socklen_t size = sizeof error;
  if (getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &error, &size) == 0)
    c->broken = error != 0;
  else if (errno != EINTR)
    c->broken = 1;
  return c->broken;
}

static const char *status_text(int status) {
  switch (status) {
  case 200: return "OK";
  case 204: return "No Content";
  case 400: return "Bad Request";
  case 401: return "Unauthorized";
  case 404: return "Not Found";
  case 413: return "Payload Too Large";
  case 429: return "Too Many Requests";
  case 500: return "Internal Server Error";
  case 503: return "Service Unavailable";
  default: return "Error";
  }
}

static void respond(connection *c, int status, const char *type,
                    const char *body, size_t len) {
  // A queued streaming request may already have its event-stream head (the
  // keep-alive). The status line is spent, so the body goes out as an event,
  // as a failure during generation does.
  if (c->sse) {
    if (c->anthropic)
      send_all(c, "event: error\n", 13);
    send_all(c, "data: ", 6);
    send_all(c, body, len);
    send_all(c, "\n\n", 2);
    return;
  }
  char head[512], retry[48] = "";
  if (c->retry_after)
    snprintf(retry, sizeof retry, "Retry-After: %u\r\n", c->retry_after);
  int n = snprintf(head, sizeof head,
                   "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%s"
                   "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                   status, status_text(status), type, len, retry);
  send_all(c, head, (size_t)n);
  send_all(c, body, len);
}

static void respond_json(connection *c, int status, json_t *body) {
  char *text = body ? json_dumps(body, JSON_COMPACT) : NULL;
  if (text)
    respond(c, status, "application/json", text, strlen(text));
  else
    respond(c, 500, "application/json", "{}", 2);
  free(text);
  json_decref(body);
}

static void respond_error(connection *c, int status, const char *type,
                          const char *code, const char *message) {
  if (c->anthropic) {
    respond_json(c, status, qa_error_json(status, type, message));
    return;
  }
  respond_json(c, status,
               json_pack("{s:{s:s,s:s,s:s?}}", "error", "message", message,
                         "type", type, "code", code));
}

typedef struct {
  char method[16], path[256];
  char *authorization;
  char *x_api_key;
  char *content_type;
  char *request_id;
  char *user_agent;
  int http11; // the request line says HTTP/1.1: interim responses are allowed
  char *body;
  size_t body_len;
} request;

static char *extract_header_value(const char *headers, const char *name) {
  size_t nlen = strlen(name);
  const char *p = headers;
  while (*p) {
    const char *eol = strstr(p, "\r\n");
    size_t line_len = eol ? (size_t)(eol - p) : strlen(p);
    if (line_len > nlen + 1 && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
      const char *v = p + nlen + 1;
      const char *end = p + line_len;
      while (v < end && (*v == ' ' || *v == '\t'))
        ++v;
      while (end > v && (end[-1] == ' ' || end[-1] == '\t'))
        --end;
      size_t vlen = (size_t)(end - v);
      char *out = malloc(vlen + 1);
      if (out) {
        memcpy(out, v, vlen);
        out[vlen] = 0;
      }
      return out;
    }
    if (!eol)
      break;
    p = eol + 2;
  }
  return NULL;
}

// Reads one request. Returns 0, an HTTP error status, or -1 for a disconnect.
// request_free owns any allocated fields, including on failure.
static int read_request(connection *c, request *r) {
  memset(r, 0, sizeof *r);
  size_t cap = MAX_HEADER, len = 0;
  char *buf = malloc(cap + 1);
  if (!buf)
    return 500;
  char *end = NULL;
  while (!end) {
    if (len == cap) {
      free(buf);
      return 413;
    }
    ssize_t n = read(c->fd, buf + len, cap - len);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0) {
      free(buf);
      return -1;
    }
    // Only the last three header bytes can start a split delimiter.
    char *scan = buf + (len > 3 ? len - 3 : 0);
    len += (size_t)n;
    buf[len] = 0;
    end = strstr(scan, "\r\n\r\n");
  }
  size_t head = (size_t)(end - buf) + 4;
  if (memchr(buf, 0, head)) {
    free(buf);
    return 400;
  }
  char *line = strstr(buf, "\r\n");
  *line = 0;
  char version[16] = "";
  if (sscanf(buf, "%15s %255s %15s", r->method, r->path, version) < 2) {
    free(buf);
    return 400;
  }
  r->http11 = !strcmp(version, "HTTP/1.1");
  end[2] = 0;
  // Extract Content-Type and X-Request-ID before qh_parse() mutates the header buffer in place.
  r->content_type = extract_header_value(line + 2, "Content-Type");
  r->request_id = extract_header_value(line + 2, "X-Request-ID");
  r->user_agent = extract_header_value(line + 2, "User-Agent");
  r->x_api_key = extract_header_value(line + 2, "x-api-key");
  qh_headers h;
  int status = qh_parse(&h, line + 2, MAX_BODY);
  if (!status && h.authorization && !(r->authorization = strdup(h.authorization)))
    status = 500;
  if (!status && h.expect_continue && send_all(c, "HTTP/1.1 100 Continue\r\n\r\n", 25))
    status = -1;
  if (status) {
    free(buf);
    return status;
  }

  // Keep one allocation. A chunk decoder tracks wire offsets separately
  // from decoded bytes, so a short read never replays completed chunks.
  size_t got = len - head, want = h.length;
  memmove(buf, buf + head, got);
  r->body = buf;
  qh_chunks chunks = {0};
  for (;;) {
    if (h.chunked) {
      status = qh_decode(&chunks, r->body, got, MAX_BODY);
      if (status != QH_MORE) {
        if (status)
          return status;
        want = chunks.decoded;
        break;
      }
    } else if (got >= want) {
      break;
    }
    if ((!h.chunked && want > cap) || got == cap) {
      if (cap >= MAX_BODY)
        return 413;
      cap = h.chunked ? cap * 2 : want;
      char *grown = realloc(r->body, cap + 1);
      if (!grown)
        return 500;
      r->body = grown;
    }
    ssize_t n = read(c->fd, r->body + got, (h.chunked ? cap : want) - got);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    got += (size_t)n;
  }
  r->body[want] = 0;
  r->body_len = want;
  return 0;
}

static void request_free(request *r) {
  free(r->authorization);
  free(r->x_api_key);
  free(r->content_type);
  free(r->request_id);
  free(r->user_agent);
  free(r->body);
}

// ---- Live media progress registry -----------------------------------------

#define PROGRESS_SLOTS 32

typedef struct {
  char id[65];
  char stage[64];
  int active;
  int step;
  int total_steps;
  float fraction;
  double start_s;
  double updated_s;
} progress_entry;

static pthread_mutex_t g_progress_mu = PTHREAD_MUTEX_INITIALIZER;
static progress_entry g_progress[PROGRESS_SLOTS];

static double progress_now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int valid_progress_id(const char *id) {
  if (!id || !*id)
    return 0;
  size_t n = strlen(id);
  if (n > 64)
    return 0;
  for (size_t i = 0; i < n; ++i) {
    unsigned char ch = (unsigned char)id[i];
    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
          (ch >= '0' && ch <= '9') || ch == '-' || ch == '_'))
      return 0;
  }
  return 1;
}

static void progress_start(const char *id, const char *stage) {
  if (!valid_progress_id(id))
    return;
  double now = progress_now_s();
  pthread_mutex_lock(&g_progress_mu);
  int slot = -1;
  double oldest = 1e30;
  for (int i = 0; i < PROGRESS_SLOTS; ++i) {
    if (!strcmp(g_progress[i].id, id)) {
      slot = i;
      break;
    }
    if (!g_progress[i].id[0]) {
      slot = i;
      break;
    }
    if (!g_progress[i].active && g_progress[i].updated_s < oldest) {
      oldest = g_progress[i].updated_s;
      slot = i;
    }
  }
  if (slot < 0)
    slot = 0;
  progress_entry *e = &g_progress[slot];
  snprintf(e->id, sizeof e->id, "%s", id);
  snprintf(e->stage, sizeof e->stage, "%s", stage ? stage : "Starting");
  e->active = 1;
  e->step = 0;
  e->total_steps = 0;
  e->fraction = 0.02f;
  e->start_s = now;
  e->updated_s = now;
  pthread_mutex_unlock(&g_progress_mu);
}

static void progress_cb(const char *stage, int step, int total_steps,
                        float fraction, void *user) {
  const char *id = (const char *)user;
  if (!valid_progress_id(id))
    return;
  double now = progress_now_s();
  pthread_mutex_lock(&g_progress_mu);
  for (int i = 0; i < PROGRESS_SLOTS; ++i) {
    if (!strcmp(g_progress[i].id, id)) {
      if (stage && *stage)
        snprintf(g_progress[i].stage, sizeof g_progress[i].stage, "%s", stage);
      g_progress[i].step = step;
      g_progress[i].total_steps = total_steps;
      if (fraction < 0.0f) fraction = 0.0f;
      if (fraction > 1.0f) fraction = 1.0f;
      g_progress[i].fraction = fraction;
      g_progress[i].updated_s = now;
      break;
    }
  }
  pthread_mutex_unlock(&g_progress_mu);
}

static void progress_finish(const char *id) {
  if (!valid_progress_id(id))
    return;
  double now = progress_now_s();
  pthread_mutex_lock(&g_progress_mu);
  for (int i = 0; i < PROGRESS_SLOTS; ++i) {
    if (!strcmp(g_progress[i].id, id)) {
      g_progress[i].active = 0;
      g_progress[i].fraction = 1.0f;
      snprintf(g_progress[i].stage, sizeof g_progress[i].stage, "Complete");
      g_progress[i].updated_s = now;
      break;
    }
  }
  pthread_mutex_unlock(&g_progress_mu);
}

static void quench_progress_get(connection *c, const char *id) {
  if (!valid_progress_id(id)) {
    respond_error(c, 400, "invalid_request_error", NULL, "invalid request id");
    return;
  }
  progress_entry copy;
  int found = 0;
  double now = progress_now_s();
  pthread_mutex_lock(&g_progress_mu);
  for (int i = 0; i < PROGRESS_SLOTS; ++i) {
    if (!strcmp(g_progress[i].id, id)) {
      copy = g_progress[i];
      found = 1;
      break;
    }
  }
  pthread_mutex_unlock(&g_progress_mu);
  if (!found) {
    respond_error(c, 404, "invalid_request_error", NULL, "progress not found");
    return;
  }
  double elapsed = (copy.active ? now : copy.updated_s) - copy.start_s;
  if (elapsed < 0.0)
    elapsed = 0.0;
  json_t *resp = json_pack(
      "{s:s,s:b,s:s,s:i,s:i,s:f,s:f}", "request_id", copy.id, "active",
      copy.active, "stage", copy.stage, "step", copy.step, "total_steps",
      copy.total_steps, "progress", (double)copy.fraction, "elapsed_s",
      elapsed);
  respond_json(c, 200, resp);
}

// ---- Chat completions -----------------------------------------------------

typedef struct {
  connection *c;
  int stream;
  int anthropic;
  qa_stream qa;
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
} reply;

// The event-stream head, once: a queued request's keep-alive may have sent it
// before the reply starts.
static void open_stream(connection *c) {
  static const char head[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                             "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n"
                             "Connection: close\r\n\r\n";
  if (c->sse)
    return;
  send_all(c, head, sizeof head - 1);
  c->sse = 1;
}

static void sse(reply *x, json_t *chunk) {
  char *text = json_dumps(chunk, JSON_COMPACT);
  qc_buf b = {0};
  qc_buf_puts(&b, "data: ");
  qc_buf_puts(&b, text);
  qc_buf_puts(&b, "\n\n");
  send_all(x->c, b.data, b.len);
  qc_buf_free(&b);
  free(text);
  json_decref(chunk);
}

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
  if (gone(x->c) || (x->stream && send_all(x->c, buf, (size_t)n))) {
    say("prefill cancelled at %u/%u", done, total);
    return 1;
  }
  if (done == 2048 || done % 8192 == 0)
    say("prefill %u/%u", done, total);
  return 0;
}

static int on_ids(void *context, uint32_t *ids, uint32_t count) {
  reply *x = context;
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
      x->ended = 1;
      x->closed_loop = 1;
      break;
    }
    int r = qc_parser_push(x->parser, ids[i]);
    if (r) {
      x->ended = 1;
      x->parse_failed = r < 0;
    }
  }
  if (x->stream)
    flush_sse(x);
  return x->ended || x->stops.sequence || gone(x->c);
}

static const char *effort_name(const qd_provider_policy *pol, uint32_t quirks,
                               const char *requested) {
  if (!requested)
    return NULL;
  if (pol->native_effort_names) {
    static const struct { const char *from, *to; } map[] = {
        {"none", "none"},     {"off", "off"},         {"minimal", "minimal"},
        {"low", "low"},       {"medium", "medium"},   {"high", "high"},
        {"xhigh", "xhigh"},   {"max", "max"}};
    for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
      if (!strcasecmp(requested, map[i].from))
        return map[i].to;
    return requested;
  }
  if ((quirks & QD_TOK_QWEN38_TEMPLATE) && !strcasecmp(requested, "medium"))
    return "medium";
  static const struct { const char *from, *to; } map[] = {
      {"none", "off"}, {"off", "off"},       {"minimal", "low"}, {"low", "low"},
      {"medium", "high"}, {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}};
  for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
    if (!strcasecmp(requested, map[i].from))
      return map[i].to;
  return requested; // qc_effort rejects it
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
  uint32_t active;
  char active_draft[64];
  int active_dflash_cap;
  qd_engine *engine;
  qt_tokenizer *tokenizer, *cached[ENGINE_SLOTS];
  int report_setup;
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
  qsm_monitor memory; // memory-pressure shedding (server_memory.h)
} server;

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
                    .no_dspark = cfg->no_dspark,
                    .no_tune = cfg->tune.disabled || cfg->tune.policy == MEMORY};
}

// Slot i's plan: the cached one, or made now from config.json and the
// safetensors headers, outside the lock. An alternate whose family is not
// known yet is planned again once it is.
static void slot_plan(server *s, uint32_t i, qs_model_plan *out) {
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
    s->active_dflash_cap = qd_plan.cap ? (int)qd_plan.cap : 8;
  } else {
    s->active_draft[0] = 0;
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
static void heavy_begin(server *s);
static void heavy_end(server *s);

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
                         .glimmer_prefix_dir = m->glimmer_prefix_dir,
                         .glimmer_prefix_bytes = m->glimmer_prefix_bytes,
                         .park_bytes = (uint64_t)(m->cache.park_gib * (1ull << 30)),
                         .kv_cache_q4 = m->cache.kv_cache_q4,
                         .no_dspark = s->cfg->no_dspark,
                         .dflash_max_rows = m->dflash_max_rows,
                         .dflash_dir = m->dflash[0] ? m->dflash : NULL,
                         .mtp_optional = 1};
  qd_plan = (tune_plan){0};
  if (pol->supports_tuning) {
    if (s->cfg->chunk) o.chunk = s->cfg->chunk;
    tune_options tune = s->cfg->tune;
    tune.park_set = m->cache.park_set;
    tune_apply(tune, m->dir, s->cfg->metallib, &o);
  }
  s->engine = qd_engine_open(m->dir, s->cfg->metallib, &o, error, sizeof error);
  s->report_setup = s->engine != NULL;
  update_llm_meta(s);
  if (switching)
    say("engine close %.3f s, open %.3f s", closed - start, now() - closed);
  if (!s->engine)
    say("cannot open the engine: %s", error);
  return s->engine ? 0 : -1;
}

// A model's tokenizer must speak its own family's chat protocol: a
// tokenizer.json whose config names no supported family (or another one) is
// refused rather than rendered with a borrowed template.
static int tokenizer_mismatch(const model_slot *m, const qt_tokenizer *t,
                              char *error, size_t size) {
  if (qt_format(t) == (int)m->arch && qc_has_chat(t))
    return 0;
  const qd_model_family *want = qd_family(m->arch);
  const qd_model_family *have = qd_family((qd_arch)qt_format(t));
  snprintf(error, size, "%s: the tokenizer speaks %s, but the model is %s",
           m->name, have ? have->display_name : "no known chat format",
           want ? want->display_name : "an unsupported family");
  return -1;
}

static const char *tts_device(server *s, const qv_tts *t) {
  return s->voice_api.tts_device && t ? s->voice_api.tts_device(t) : "cpu";
}

// Before an image or video lane loads: hold new GPU speech back, wait for
// running speech, then unload Qwen3-TTS engines (they reload on the next
// speech request once every heavy request has called heavy_end).
static void heavy_begin(server *s) {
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

static void heavy_end(server *s) {
  pthread_mutex_lock(&s->speech_mu);
  --s->heavy_active;
  pthread_cond_broadcast(&s->speech_cv);
  pthread_mutex_unlock(&s->speech_mu);
}

// Returns cold: the engine is not loaded, so this request will allocate it.
// Only heavy_begin unloads engines, and it waits for active speech, so an
// engine seen loaded here stays loaded for the request.
static int speech_begin(server *s, qv_tts *engine) {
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

static void speech_end(server *s, int cold) {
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
  if (s->cfg->cache_tokenizers)
    s->cached[idx] = candidate;
  else
    qt_free(previous);
  say("tokenizer %s %.3f s, engine replacement %.3f s", hit ? "cached" : "loaded",
      tokenizer_s, now() - t0 - tokenizer_s);
  say("switched to %s (%s, kv-cache %s, draft %s) in %.2f s", m->name,
      qd_engine_arch(s->engine), m->cache.kv_cache_q4 ? "nvfp4" : "bf16",
      qd_engine_draft_mode(s->engine), now() - t0);
  return 0;
}

// Only the generation queue owner writes these slots. The catalog and HTTP
// threads use independent snapshots. A switch can still reopen its predecessor.
static void discovered_slot(const config *cfg, model_slot *m, const qs_entry *e) {
  *m = (model_slot){.arch = e->arch, .vision = e->vision, .stamp = e->stamp,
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

static int find_media_slot(const media_slot *slots, uint32_t count,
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

static void chat_locked(server *s, connection *c, json_t *body,
                        const char *requested, uint32_t target, int overlapped,
                        double queued_s) {
  json_t *messages = json_object_get(body, "messages");
  char error[512];
  int switched = switch_model(s, target, error, sizeof error);
  if (switched) {
    respond_error(c, switched == -2 ? 503 : 500, "server_error",
                  switched == -2 ? "insufficient_memory" : NULL, error);
    return;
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
      qd_provider_policy_for_arch(s->cfg->models[s->active].arch);
  json_t *truncate = pol->accepts_truncate_thinking
                         ? json_object_get(kwargs, "truncate_history_thinking")
                         : NULL;
  int default_preserve = pol->preserves_thinking_by_default ||
                         (qt_quirks(s->tokenizer) &
                          (QD_TOK_QWEN38_TEMPLATE | QD_TOK_CASCADE3_TEMPLATE)) != 0;
  qc_options o = {.generation_prompt = 1,
                  .preserve_thinking = json_is_boolean(truncate)
                      ? json_is_false(truncate)
                      : (json_is_boolean(preserve) ? json_is_true(preserve)
                                                   : default_preserve)};
  if (qc_effort_for(s->tokenizer,
                    json_is_boolean(thinking) ? json_is_true(thinking) : -1,
                    effort_name(pol, qt_quirks(s->tokenizer),
                                json_string_value(effort_v)),
                    &o.effort, error, sizeof error)) {
    respond_error(c, 400, "invalid_request_error", NULL, error);
    return;
  }
  json_t *budget = json_object_get(body, "reasoning_budget");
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
          json_integer_value(budget) < 1 || json_integer_value(budget) > QD_ENGINE_MAX_CAPACITY))) {
      respond_error(c, 400, "invalid_request_error", NULL,
                    "reasoning_budget requires a model family that supports it (Qwen4) and steps, auto, unlimited or 1-131200");
      return;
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
    return;
  }
  if (pol->supports_compact_tools && (compact ? json_is_true(compact) : s->cfg->compact_tools)
      && qc_compact_tools(tools, qt_format(s->tokenizer))) {
    respond_error(c, 500, "server_error", NULL, "cannot shorten tool descriptions");
    return;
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
          return;
        }
      }
    }
  }
  qt_ids ids = {0};
  if (qc_render(s->tokenizer, messages, tools, &o, &ids, NULL, error, sizeof error)) {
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
      .seed = ((uint64_t)arc4random() << 32) | arc4random()};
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
  if (json_is_integer(setting = json_object_get(body, "seed")))
    sampling.seed = (uint64_t)json_integer_value(setting);
  int need_loop = thinks || pol->loop_guard_always;
  qc_loop *loop = need_loop ? calloc(1, sizeof *loop) : NULL;
  if (loop && (step || pol->loop_detect_cycles))
    loop->detect_cycles = 1;
  reply x = {.c = c, .budget = limit_reasoning, .step = step,
             .report_budget = adaptive || steps || budget,
             .stream = json_is_true(json_object_get(body, "stream")),
             .anthropic = c->anthropic,
             .created = (long)time(NULL), .calls = json_array(), .loop = loop,
             .think_close = qc_reasoning_close_id(s->tokenizer)};
  char id[48];
  snprintf(id, sizeof id, x.anthropic ? "msg_%08x%08x" : "chatcmpl-%08x%08x",
           arc4random(), arc4random());
  x.id = id;
  x.model = requested ? requested : s->cfg->models[s->active].name;
  x.parser = qc_parser_new(s->tokenizer, tools, o.effort != QC_EFFORT_OFF,
                           (qc_sink){out_reasoning, out_content, out_call, &x});
  if (!x.parser || !x.calls || (need_loop && !loop) ||
      qc_stops_init(&x.stops, json_object_get(body, "stop"))) {
    respond_error(c, 500, "server_error", NULL, "out of memory preparing reply");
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
      qa_stream_start(&x.qa, x.id, x.model, count, 0);
    } else {
      sse(&x, chunk(&x, json_pack("{s:s,s:s}", "role", "assistant", "content", ""), NULL));
    }
  }
  uint32_t stops[3];
  uint32_t stop_count = qc_stop_ids(s->tokenizer, stops);
  // The last turn opener (Qwen chat formats): where the assistant turn the
  // engine is about to write starts, for qd_engine_request.turn_mark.
  uint32_t turn_mark = 0;
  int32_t opener = qt_special(s->tokenizer, "<|im_start|>");
  for (uint32_t i = count; opener >= 0 && i-- > 1;)
    if (ids.ids[i] == (uint32_t)opener) {
      turn_mark = i;
      break;
    }
  qd_engine_request q = {.ids = ids.ids, .count = count, .max_tokens = max_tokens,
                         .stops = stops, .stop_count = stop_count, .emit = on_ids,
                         .context = &x,
                         .reuse = !vision.count && s->cfg->reuse && qd_policy_has(pol, QD_CAP_REUSE),
                         .early_mark = s->cfg->early_mark && pol->supports_early_mark,
                         .turn_mark = turn_mark,
                         .prefill_progress = pol->prefill_progress_sse ? on_prefill : NULL,
                         .vision = vision.count ? &vision : NULL,
                         .sampling = &sampling};
  qd_engine_result result = {0};
  if (c->profile)
    profile_memory("start", c->send_s);
  double start = now();
  int status = qd_engine_stream(s->engine, &q, &result);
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
  const char *finish = x.call_count ? "tool_calls"
                       : (x.ended || x.stops.sequence) ? "stop"
                                                       : "length";
  // A tool call takes precedence over any string match in later text.
  const char *sequence = x.call_count ? NULL : x.stops.sequence;
  // The engine may have verified a suffix beyond a string stop.
  uint32_t completion = x.stops.sequence ? x.generated : result.generated;
  if (status || x.parse_failed) {
    const char *why = status ? qd_engine_error(s->engine) : "cannot decode generated ID";
    say("request failed: %s", why);
    if (x.stream && x.anthropic)
      qa_stream_error(&x.qa, "api_error", why);
    else if (x.stream)
      sse(&x, json_pack("{s:{s:s,s:s}}", "error", "message", why, "type", "server_error"));
    else
      respond_error(c, 500, "server_error", NULL, why);
    if (status)
      reopen(s);
  } else if (x.stream && x.anthropic) {
    const char *sr = qa_map_stop_reason(finish, x.call_count > 0, sequence != NULL);
    qa_stream_finish(&x.qa, sr, sequence, completion);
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
  if (!status && !x.parse_failed) {
    if (s->report_setup) {
      say("engine bind %.3f s, prewarm %.3f s", result.bind_s, result.prewarm_s);
      s->report_setup = 0;
    }
    static const char *const sources[] = {"none", "snapshot", "live", "exact",
                                          "parked", "disk prefix"};
    double tps = result.decode_wall_s > 0 ? completion / result.decode_wall_s : 0;
    char fork[32] = "", queued[40] = "";
    if (result.fork)
      snprintf(fork, sizeof fork, ", save point %u", result.fork);
    if (queued_s > 0)
      snprintf(queued, sizeof queued, ", queued %.2f s", queued_s);
    // drafts: accepted of proposed (head and copied), then the copied drafts
    // alone and their blocks; gpu: decode GPU time per output token.
    say("prompt %u (reused %u, %s) first token %.2f s, %u tokens at %.1f/s, "
        "%s%s%s, %.2f s; t %.2g p %.2g k %u pp %.2g; drafts %u/%u (copied %u/%u "
        "in %u blocks), gpu %.2f "
        "ms/token; %u parked (%.1f GiB, %.2f s), shares %u%s%s%s",
        count, result.reused, sources[result.reuse_source % (sizeof sources / sizeof *sources)],
        result.first_id_s, completion, tps, finish,
        x.closed_loop ? " (reasoning loop closed)" : x.closed_budget ? " (reasoning budget reached)" : "",
        c->broken ? " (client left)" : "", wall, sampling.temperature,
        sampling.top_p, sampling.top_k, sampling.presence, result.mtp[1],
        result.mtp[0], result.copy[2], result.copy[1], result.copy[0], completion ? result.decode_gpu_s * 1e3 / completion : 0,
        result.parked, (double)result.parked_bytes / (1ull << 30), result.park_s,
        result.shared, fork, overlapped ? " (concurrent with image lane)" : "", queued);
  }
cleanup:
  qc_parser_free(x.parser);
  free(loop);
  qc_buf_free(&x.reasoning);
  qc_buf_free(&x.content);
  qc_buf_free(&x.sse_reasoning);
  qc_buf_free(&x.sse_content);
  qc_stops_free(&x.stops);
  json_decref(x.calls);
  qt_ids_free(&ids);
}

// ---- Generation queue (server_queue.h) ------------------------------------

typedef struct {
  server *s;
  connection *c;
  const char *client;
  int stream, http11, announced;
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
  if (gone(c))
    return 1;
  // An end of input is either a client that closed only its write side and
  // still reads (RFC 9112 section 9.6) or one that left; they look the same
  // until the server writes. Ask once: the first ignores an interim response
  // (or a comment on an open event stream), the second answers with a reset.
  char byte;
  if (!c->probed && recv(c->fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 0) {
    c->probed = 1;
    if (c->sse)
      send_all(c, ": queued\n\n", 10);
    else if (w->http11)
      send_all(c, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    nanosleep(&(struct timespec){.tv_nsec = 5000000}, NULL); // the reset's round trip
    if (gone(c))
      return 1;
  }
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
                       int stream, int background, sq_pass *pass) {
  char label[SQ_LABEL], peer[INET_ADDRSTRLEN] = "";
  struct sockaddr_in from;
  socklen_t size = sizeof from;
  if (!getpeername(c->fd, (struct sockaddr *)&from, &size) && from.sin_family == AF_INET)
    inet_ntop(AF_INET, &from.sin_addr, peer, sizeof peer);
  queue_wait wait = {.s = s, .c = c, .client = label, .stream = stream,
                     .http11 = r->http11, .beat = s->cfg->queue_beat};
  sq_wait w = {.client = sq_client_id(user, r->authorization, r->user_agent, peer,
                                      label, sizeof label),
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

static void chat_with_body(server *s, connection *c, request *r, json_t *body) {
  const char *requested = json_string_value(json_object_get(body, "model"));
  if (s->embeddings.engine && requested && !strcmp(requested, s->cfg->embedding_model.name)) {
    respond_error(c, 400, "invalid_request_error", "not_chat", "use /v1/embeddings for embeddings");
    json_decref(body);
    return;
  }
  if (!s->cfg->model_count || (s->classifier && requested &&
      !strcmp(requested, s->cfg->decision_model.name))) {
    respond_error(c, 400, "invalid_request_error", "not_chat", "use /v1/systemone for Decision");
    json_decref(body);
    return;
  }
  int want_idx = find_model(s->cfg, requested);
  qs_entry entry;
  int discovered = want_idx < 0 && qs_catalog_find(s->catalog, requested, &entry);
  // A stale picker entry must never silently send a prompt to the active model.
  if ((s->catalog || s->cfg->strict_model) && want_idx < 0 && !discovered &&
      json_object_get(body, "model")) {
    respond_error(c, 404, "invalid_request_error", "model_not_found", "model not found");
    json_decref(body);
    return;
  }
  const char *invalid = qc_request_error(body);
  if (invalid) {
    respond_error(c, 400, "invalid_request_error", NULL, invalid);
    json_decref(body);
    return;
  }
  sq_pass pass;
  int background = s->cfg->defer_opencode && requested && want_idx >= 0 &&
                   s->cfg->models[want_idx].arch == QD_ARCH_MUSE_GLIMMER &&
                   qc_opencode_background(body);
  if (queue_enter(s, c, r, json_string_value(json_object_get(body, "user")),
                  json_is_true(json_object_get(body, "stream")), background, &pass)) {
    json_decref(body);
    return;
  }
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
  int overlapped = ql_acquire(&s->lanes, QL_LANE_LLM, llm_resident_bytes(s, target));
  chat_locked(s, c, body, requested, target, overlapped, pass.wait_s);
  llm_release(s);
  sq_gate_leave(&s->queue);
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

static void anthropic_messages(server *s, connection *c, request *r) {
  json_error_t je;
  json_t *in = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(in)) {
    json_decref(in);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  json_t *body = NULL;
  char err[512];
  if (qa_to_openai_request(in, &body, err, sizeof err)) {
    json_decref(in);
    respond_error(c, 400, "invalid_request_error", NULL, err);
    return;
  }
  json_decref(in);
  chat_with_body(s, c, r, body);
}

static int parse_size_str(const char *s, int min_v, int max_v, int mult, int *w,
                          int *h) {
  if (!s || !*s)
    return -1;
  char *x = strchr(s, 'x');
  if (!x)
    x = strchr(s, 'X');
  if (!x || x == s || !x[1])
    return -1;
  char *end1 = NULL, *end2 = NULL;
  long vw = strtol(s, &end1, 10);
  long vh = strtol(x + 1, &end2, 10);
  if (end1 != x || *end2 || vw < min_v || vw > max_v || (vw % mult) != 0 ||
      vh < min_v || vh > max_v || (vh % mult) != 0)
    return -1;
  *w = (int)vw;
  *h = (int)vh;
  return 0;
}


static void images_generations(server *s, connection *c, const request *r) {
  if (!s->cfg->image_model_count || !s->image_api.generate_png) {
    respond_error(c, 404, "invalid_request_error", "no_image_model",
                  "no image model configured; start quench-server with --image-model");
    return;
  }
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  const char *prompt = json_string_value(json_object_get(body, "prompt"));
  if (!prompt || !*prompt || strlen(prompt) > 8192) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "prompt must be a non-empty string up to 8192 bytes");
    return;
  }
  const char *requested = json_string_value(json_object_get(body, "model"));
  uint32_t slot = 0;
  if (requested && *requested) {
    int idx = find_media_slot(s->cfg->image_models, s->cfg->image_model_count,
                              requested);
    if (idx < 0) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "image model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  json_t *nv = json_object_get(body, "n");
  if (nv && (!json_is_integer(nv) || json_integer_value(nv) != 1)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "only n=1 is supported");
    return;
  }
  json_t *rf = json_object_get(body, "response_format");
  if (rf && (!json_is_string(rf) || strcmp(json_string_value(rf), "b64_json"))) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "only response_format=\"b64_json\" is supported");
    return;
  }
  int w = 512, h = 512;
  json_t *sz = json_object_get(body, "size");
  if (sz) {
    if (!json_is_string(sz) ||
        parse_size_str(json_string_value(sz), 256, 2048, 16, &w, &h)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "size must be WxH with multiples of 16 in 256..2048");
      return;
    }
  }
  json_t *wv = json_object_get(body, "width");
  json_t *hv = json_object_get(body, "height");
  if (wv || hv) {
    if (!json_is_integer(wv) || !json_is_integer(hv)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must both be integers");
      return;
    }
    long wl = json_integer_value(wv), hl = json_integer_value(hv);
    if (wl < 256 || wl > 2048 || (wl % 16) != 0 || hl < 256 || hl > 2048 ||
        (hl % 16) != 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must be multiples of 16 in 256..2048");
      return;
    }
    w = (int)wl;
    h = (int)hl;
  }
  qi_request qreq = {.prompt = prompt,
                     .width = w,
                     .height = h,
                     .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
                     .progress_user = (void *)r->request_id};
  json_t *sv = json_object_get(body, "seed");
  if (sv) {
    if (!json_is_integer(sv) || json_integer_value(sv) < 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "seed must be a non-negative integer");
      return;
    }
    qreq.seed = (uint64_t)json_integer_value(sv);
    qreq.has_seed = 1;
  }

  progress_start(r->request_id, "Preparing image model");
  qi_engine *eng = s->image_engines[slot];
  uint64_t base_est = s->image_api.estimated_bytes(eng);
  // 2K (>1MP) VAE decode needs ~6-8 GiB extra temporary activations.
  uint64_t req_est = base_est + (((uint64_t)w * (uint64_t)h > (1024ull * 1024ull))
                                     ? (8ull << 30)
                                     : 0);
  heavy_begin(s);
  int overlapped = ql_acquire(&s->lanes, QL_LANE_IMAGE, req_est);
  qi_result qres = {0};
  char error[512] = {0};
  int rc = s->image_api.generate_png(eng, &qreq, &qres, error, sizeof error);
  progress_finish(r->request_id);
  int still_loaded = s->image_api.is_loaded(eng);
  ql_release(&s->lanes, QL_LANE_IMAGE, still_loaded ? base_est : 0, still_loaded);
  heavy_end(s);
  json_decref(body);

  if (rc) {
    say("image request failed: %s", error);
    respond_error(c, 500, "server_error", NULL,
                  error[0] ? error : "image generation failed");
    return;
  }
  char *b64 = qm_base64_encode(qres.png_data, qres.png_len);
  if (!b64) {
    s->image_api.result_free(&qres);
    respond_error(c, 500, "server_error", NULL, "out of memory encoding PNG");
    return;
  }
  json_t *meta = json_pack(
      "{s:I,s:i,s:i,s:f,s:f,s:f,s:f,s:f,s:b}", "seed", (json_int_t)qres.seed,
      "width", qres.width, "height", qres.height, "encode_s", qres.encode_s,
      "sample_s", qres.sample_s, "decode_s", qres.decode_s, "total_s",
      qres.total_s, "peak_mlx_gib", qres.peak_gib, "concurrent_with_llm",
      overlapped);
  json_t *resp =
      json_pack("{s:I,s:s,s:[{s:s}],s:o}", "created", (json_int_t)time(NULL),
                "model", s->cfg->image_models[slot].name, "data", "b64_json",
                b64, "quench", meta);
  respond_json(c, 200, resp);
  say("image %s %dx%d seed %llu encode %.2fs sample %.2fs decode %.2fs total %.2fs "
      "peak %.2f GiB (%zu bytes PNG)%s",
      s->cfg->image_models[slot].name, qres.width, qres.height,
      (unsigned long long)qres.seed, qres.encode_s, qres.sample_s,
      qres.decode_s, qres.total_s, qres.peak_gib, qres.png_len,
      overlapped ? " (concurrent with LLM lane)" : "");
  free(b64);
  s->image_api.result_free(&qres);
}

static void images_edits(server *s, connection *c, const request *r) {
  if (!s->cfg->image_model_count || !s->image_api.generate_png) {
    respond_error(c, 404, "invalid_request_error", "no_image_model",
                  "no image model configured; start quench-server with --image-model");
    return;
  }
  if (!r->content_type ||
      strncasecmp(r->content_type, "multipart/form-data", 19) != 0) {
    respond_error(c, 400, "invalid_request_error", NULL,
                  "image edits require multipart/form-data");
    return;
  }
  qm_image_edit_parts *parts = calloc(1, sizeof *parts);
  if (!parts) {
    respond_error(c, 500, "server_error", NULL, "out of memory");
    return;
  }
  if (qm_multipart_extract_image_edit(r->content_type,
                                      (const uint8_t *)r->body, r->body_len,
                                      parts) != 0) {
    free(parts);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "multipart body must include image and prompt fields");
    return;
  }
  uint32_t slot = 0;
  if (parts->model[0]) {
    int idx = find_media_slot(s->cfg->image_models, s->cfg->image_model_count,
                              parts->model);
    if (idx < 0) {
      free(parts);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "image model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  if (parts->response_format[0] &&
      strcmp(parts->response_format, "b64_json") != 0) {
    free(parts);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "only response_format=\"b64_json\" is supported");
    return;
  }
  int w = 0, h = 0;
  if (parts->size[0]) {
    if (parse_size_str(parts->size, 256, 2048, 16, &w, &h)) {
      free(parts);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "size must be WxH with multiples of 16 in 256..2048");
      return;
    }
  }
  qi_request qreq = {
      .prompt = parts->prompt,
      .width = w,
      .height = h,
      .ref_image_data = parts->image_data,
      .ref_image_len = parts->image_len,
      .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
      .progress_user = (void *)r->request_id,
  };
  progress_start(r->request_id, "Preparing image edit");
  qi_engine *eng = s->image_engines[slot];
  uint64_t base_est = s->image_api.estimated_bytes(eng);
  uint64_t req_est = base_est + (4ull << 30);
  heavy_begin(s);
  int overlapped = ql_acquire(&s->lanes, QL_LANE_IMAGE, req_est);
  qi_result qres = {0};
  char error[512] = {0};
  int rc = s->image_api.generate_png(eng, &qreq, &qres, error, sizeof error);
  progress_finish(r->request_id);
  int still_loaded = s->image_api.is_loaded(eng);
  ql_release(&s->lanes, QL_LANE_IMAGE, still_loaded ? base_est : 0, still_loaded);
  heavy_end(s);
  free(parts);

  if (rc) {
    say("image edit failed: %s", error);
    respond_error(c, 500, "server_error", NULL,
                  error[0] ? error : "image editing failed");
    return;
  }
  char *b64 = qm_base64_encode(qres.png_data, qres.png_len);
  if (!b64) {
    s->image_api.result_free(&qres);
    respond_error(c, 500, "server_error", NULL, "out of memory encoding PNG");
    return;
  }
  json_t *meta = json_pack(
      "{s:I,s:i,s:i,s:f,s:f,s:f,s:f,s:f,s:b,s:b}", "seed",
      (json_int_t)qres.seed, "width", qres.width, "height", qres.height,
      "encode_s", qres.encode_s, "sample_s", qres.sample_s, "decode_s",
      qres.decode_s, "total_s", qres.total_s, "peak_mlx_gib", qres.peak_gib,
      "concurrent_with_llm", overlapped, "edited", 1);
  json_t *resp =
      json_pack("{s:I,s:s,s:[{s:s}],s:o}", "created", (json_int_t)time(NULL),
                "model", s->cfg->image_models[slot].name, "data", "b64_json",
                b64, "quench", meta);
  respond_json(c, 200, resp);
  say("image edit %s %dx%d seed %llu encode %.2fs sample %.2fs decode %.2fs total %.2fs "
      "peak %.2f GiB (%zu bytes PNG)%s",
      s->cfg->image_models[slot].name, qres.width, qres.height,
      (unsigned long long)qres.seed, qres.encode_s, qres.sample_s,
      qres.decode_s, qres.total_s, qres.peak_gib, qres.png_len,
      overlapped ? " (concurrent with LLM lane)" : "");
  free(b64);
  s->image_api.result_free(&qres);
}

static void audio_speech(server *s, connection *c, const request *r) {
  if (!s->cfg->tts_model_count || !s->voice_api.tts_synthesize_wav) {
    respond_error(c, 404, "invalid_request_error", "no_tts_model",
                  "no TTS model configured; start quench-server with --tts-model");
    return;
  }
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  const char *input = json_string_value(json_object_get(body, "input"));
  if (!input || !*input || strlen(input) > 8192) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "input must be a non-empty string up to 8192 bytes");
    return;
  }
  const char *requested = json_string_value(json_object_get(body, "model"));
  const char *voice = json_string_value(json_object_get(body, "voice"));
  uint32_t slot = 0;
  if (requested && *requested) {
    int idx = find_media_slot(s->cfg->tts_models, s->cfg->tts_model_count, requested);
    if (idx < 0) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "TTS model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  int as_json = 0;
  json_t *rf = json_object_get(body, "response_format");
  if (rf) {
    const char *fmt = json_string_value(rf);
    if (!fmt || (strcmp(fmt, "wav") && strcmp(fmt, "b64_json"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "response_format must be \"wav\" or \"b64_json\"");
      return;
    }
    as_json = !strcmp(fmt, "b64_json");
  }

  // Supertonic runs on the CPU. Qwen3-TTS runs its talker on Metal beside
  // the chat lane: it loads only when the process's Metal allocations leave
  // room (otherwise 503) and waits while image or video work holds the GPU
  // (heavy_begin unloads it).
  qv_tts *engine = s->tts_engines[slot];
  const char *device = tts_device(s, engine);
  progress_start(r->request_id, "Synthesizing speech");
  progress_cb("Synthesizing speech", 0, 0, 0.25f, (void *)r->request_id);
  qv_tts_result tres = {0};
  char error[512] = {0};
  // Supertonic has one voice: OpenAI clients send names such as "alloy".
  int native = !strcmp(device, "metal");
  int cold = native ? speech_begin(s, engine) : 0;
  int rc = s->voice_api.tts_synthesize_voice_wav
               ? s->voice_api.tts_synthesize_voice_wav(engine, input, native ? voice : NULL,
                                                       &tres, error, sizeof error)
               : s->voice_api.tts_synthesize_wav(engine, input, &tres, error, sizeof error);
  if (native)
    speech_end(s, cold);
  progress_finish(r->request_id);
  json_decref(body);
  if (rc) {
    say("tts request failed: %s", error);
    int status = rc == QV_TTS_NO_MEMORY ? 503 : rc == QV_TTS_BAD_REQUEST ? 400 : 500;
    respond_error(c, status, status == 500 ? "server_error" : "invalid_request_error", NULL,
                  error[0] ? error : "speech synthesis failed");
    return;
  }
  if (as_json) {
    char *b64 = qm_base64_encode(tres.wav_data, tres.wav_len);
    if (!b64) {
      s->voice_api.tts_result_free(&tres);
      respond_error(c, 500, "server_error", NULL, "out of memory encoding WAV");
      return;
    }
    json_t *resp = json_pack(
        "{s:s,s:s,s:{s:i,s:f,s:f}}", "model", s->cfg->tts_models[slot].name,
        "audio_b64", b64, "quench", "sample_rate", (int)tres.sample_rate,
        "duration_s", tres.duration_s, "total_s", tres.total_s);
    respond_json(c, 200, resp);
    free(b64);
  } else {
    respond(c, 200, "audio/wav", (const char *)tres.wav_data, tres.wav_len);
  }
  say("tts %s %.2fs audio in %.2fs (%zu bytes WAV, %s)",
      s->cfg->tts_models[slot].name, tres.duration_s, tres.total_s,
      tres.wav_len, device);
  s->voice_api.tts_result_free(&tres);
}

static void audio_transcriptions(server *s, connection *c, const request *r) {
  if (!s->cfg->asr_model_count || !s->voice_api.asr_transcribe_wav) {
    respond_error(c, 404, "invalid_request_error", "no_asr_model",
                  "no ASR model configured; start quench-server with --asr-model");
    return;
  }
  const uint8_t *wav = NULL;
  size_t wav_len = 0;
  uint8_t *owned_wav = NULL;
  char req_model[256] = {0};

  const char *ct = r->content_type ? r->content_type : "";
  if (strncasecmp(ct, "multipart/form-data", 19) == 0) {
    if (qm_multipart_extract(ct, (const uint8_t *)r->body, r->body_len, &wav,
                             &wav_len, req_model, sizeof req_model)) {
      respond_error(c, 400, "invalid_request_error", NULL,
                    "multipart/form-data request requires a non-empty \"file\" WAV part");
      return;
    }
  } else if (r->body_len >= 12 && memcmp(r->body, "RIFF", 4) == 0 &&
             memcmp(r->body + 8, "WAVE", 4) == 0) {
    wav = (const uint8_t *)r->body;
    wav_len = r->body_len;
  } else {
    json_error_t je;
    json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
    if (!json_is_object(body)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "expected audio/wav, multipart/form-data (file), or JSON {\"audio_b64\":...}");
      return;
    }
    const char *m = json_string_value(json_object_get(body, "model"));
    if (m)
      snprintf(req_model, sizeof req_model, "%s", m);
    const char *b64 = json_string_value(json_object_get(body, "audio_b64"));
    if (!b64 || !*b64 ||
        qm_base64_decode(b64, strlen(b64), &owned_wav, &wav_len) || !wav_len) {
      json_decref(body);
      free(owned_wav);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "invalid or missing audio_b64 field");
      return;
    }
    json_decref(body);
    wav = owned_wav;
  }

  uint32_t slot = 0;
  if (req_model[0]) {
    int idx = find_media_slot(s->cfg->asr_models, s->cfg->asr_model_count, req_model);
    if (idx < 0) {
      free(owned_wav);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "ASR model not found");
      return;
    }
    slot = (uint32_t)idx;
  }

  progress_start(r->request_id, "Transcribing audio");
  progress_cb("Transcribing audio", 0, 0, 0.25f, (void *)r->request_id);
  qv_asr_result ares = {0};
  char error[512] = {0};
  int rc = s->voice_api.asr_transcribe_wav(s->asr_engines[slot], wav, wav_len,
                                           &ares, error, sizeof error);
  progress_finish(r->request_id);
  free(owned_wav);
  if (rc) {
    say("asr request failed: %s", error);
    respond_error(c, 400, "invalid_request_error", NULL,
                  error[0] ? error : "transcription failed");
    return;
  }
  json_t *resp = json_pack(
      "{s:s,s:s,s:{s:f,s:f}}", "text", ares.text, "model",
      s->cfg->asr_models[slot].name, "quench", "audio_s", ares.audio_s,
      "total_s", ares.total_s);
  respond_json(c, 200, resp);
  say("asr %s %.2fs audio in %.2fs (cpu): \"%s\"",
      s->cfg->asr_models[slot].name, ares.audio_s, ares.total_s, ares.text);
  s->voice_api.asr_result_free(&ares);
}

static void videos_generations(server *s, connection *c, const request *r) {
  if (!s->cfg->video_model_count || !s->media_bin[0]) {
    respond_error(c, 404, "invalid_request_error", "no_video_model",
                  "no video model configured; start quench-server with --video-model");
    return;
  }
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  const char *prompt = json_string_value(json_object_get(body, "prompt"));
  if (!prompt || !*prompt || strlen(prompt) > 8192) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "prompt must be a non-empty string up to 8192 bytes");
    return;
  }
  const char *requested = json_string_value(json_object_get(body, "model"));
  uint32_t slot = 0;
  if (requested && *requested) {
    int idx = find_media_slot(s->cfg->video_models, s->cfg->video_model_count,
                              requested);
    if (idx < 0) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "model_not_found",
                    "video model not found");
      return;
    }
    slot = (uint32_t)idx;
  }
  int w = 768, h = 512;
  json_t *sz = json_object_get(body, "size");
  if (sz) {
    if (!json_is_string(sz) ||
        parse_size_str(json_string_value(sz), 256, 768, 32, &w, &h)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "size must be WxH with multiples of 32 in 256..768");
      return;
    }
  }
  json_t *wv = json_object_get(body, "width");
  json_t *hv = json_object_get(body, "height");
  if (wv || hv) {
    if (!json_is_integer(wv) || !json_is_integer(hv)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must both be integers");
      return;
    }
    long wl = json_integer_value(wv), hl = json_integer_value(hv);
    if (wl < 256 || wl > 768 || (wl % 32) != 0 || hl < 256 || hl > 768 ||
        (hl % 32) != 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "width and height must be multiples of 32 in 256..768");
      return;
    }
    w = (int)wl;
    h = (int)hl;
  }
  int seconds = 2;
  json_t *sec_v = json_object_get(body, "seconds");
  if (sec_v) {
    if (!json_is_integer(sec_v) || json_integer_value(sec_v) < 1 ||
        json_integer_value(sec_v) > 4) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "seconds must be an integer from 1 to 4");
      return;
    }
    seconds = (int)json_integer_value(sec_v);
  }
  char quality[16] = "balanced";
  json_t *qv = json_object_get(body, "quality");
  if (qv) {
    const char *qs = json_string_value(qv);
    if (!qs || (strcmp(qs, "fast") && strcmp(qs, "balanced") &&
                strcmp(qs, "high"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "quality must be fast, balanced, or high");
      return;
    }
    snprintf(quality, sizeof quality, "%s", qs);
  }
  const char *default_q6 =
      s->video_has_mlx_q6[slot]
          ? "mlx-q6"
          : (s->video_has_mlx_q4[slot] ? "mlx-q4" : "auto");
  const char *default_q4 =
      s->video_has_mlx_q4[slot]
          ? "mlx-q4"
          : (s->video_has_mlx_q6[slot] ? "mlx-q6" : "auto");
  char sampler[32];
  snprintf(sampler, sizeof sampler, "%s",
           strcmp(quality, "fast") == 0 ? default_q4 : default_q6);
  json_t *smp = json_object_get(body, "sampler");
  if (smp) {
    const char *sv = json_string_value(smp);
    if (!sv || (strcmp(sv, "auto") && strcmp(sv, "mlx-q4") &&
                strcmp(sv, "mlx-q6") && strcmp(sv, "mlx-mixed") &&
                strcmp(sv, "sd"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "sampler must be auto, mlx-q4, mlx-q6, mlx-mixed, or sd");
      return;
    }
    snprintf(sampler, sizeof sampler, "%s", sv);
  }
  int can_two_stage = s->video_has_upscaler[slot] &&
                      strcmp(sampler, "sd") != 0 && (w % 64) == 0 &&
                      (h % 64) == 0;
  int two_stage = 0;
  if (strcmp(quality, "fast") == 0)
    two_stage = can_two_stage;
  else if (strcmp(quality, "balanced") == 0)
    two_stage = can_two_stage && (w > 512 || h > 512);
  else
    two_stage = 0; // "high": full-resolution single-stage sampling
  json_t *ts_v = json_object_get(body, "two_stage");
  if (ts_v) {
    if (!json_is_boolean(ts_v)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "two_stage must be boolean");
      return;
    }
    two_stage = json_is_true(ts_v);
  }
  if (two_stage && ((w % 64) != 0 || (h % 64) != 0)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "two_stage requires width and height to be multiples of 64");
    return;
  }
  uint64_t seed = ((uint64_t)arc4random() << 32) | arc4random();
  json_t *seed_v = json_object_get(body, "seed");
  if (seed_v) {
    if (!json_is_integer(seed_v) || json_integer_value(seed_v) < 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "seed must be a non-negative integer");
      return;
    }
    seed = (uint64_t)json_integer_value(seed_v);
  }
  int raw_mp4 = 0;
  json_t *rf = json_object_get(body, "response_format");
  if (rf) {
    const char *fmt = json_string_value(rf);
    if (!fmt || (strcmp(fmt, "b64_json") && strcmp(fmt, "mp4"))) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "response_format must be \"b64_json\" or \"mp4\"");
      return;
    }
    raw_mp4 = !strcmp(fmt, "mp4");
  }

  // Optional I2V conditioning: either explicit base64 image ("image_b64") or
  // one-shot first-frame generation via the image lane ("init_image").
  json_t *img_b64_v = json_object_get(body, "image_b64");
  if (img_b64_v && json_is_null(img_b64_v))
    img_b64_v = NULL;
  if (img_b64_v &&
      (!json_is_string(img_b64_v) || !*json_string_value(img_b64_v))) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "image_b64 must be a non-empty base64 string");
    return;
  }
  int use_init_image = 0;
  const char *init_image_req = NULL;
  json_t *init_v = json_object_get(body, "init_image");
  if (init_v && !json_is_null(init_v)) {
    if (json_is_boolean(init_v)) {
      use_init_image = json_is_true(init_v);
    } else if (json_is_string(init_v) && *json_string_value(init_v)) {
      use_init_image = 1;
      init_image_req = json_string_value(init_v);
    } else {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "init_image must be boolean or an image model name");
      return;
    }
  }
  if (img_b64_v && use_init_image) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL,
                  "specify either image_b64 or init_image, not both");
    return;
  }
  const char *img_prompt = prompt;
  json_t *ip_v = json_object_get(body, "image_prompt");
  if (ip_v && !json_is_null(ip_v)) {
    const char *ips = json_string_value(ip_v);
    if (!ips || !*ips || strlen(ips) > 8192) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "image_prompt must be a non-empty string up to 8192 bytes");
      return;
    }
    img_prompt = ips;
  }
  uint64_t img_seed = seed;
  json_t *is_v = json_object_get(body, "image_seed");
  if (is_v && !json_is_null(is_v)) {
    if (!json_is_integer(is_v) || json_integer_value(is_v) < 0) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "image_seed must be a non-negative integer");
      return;
    }
    img_seed = (uint64_t)json_integer_value(is_v);
  }
  int return_first_frame = 0;
  json_t *rff_v = json_object_get(body, "return_first_frame");
  if (rff_v && !json_is_null(rff_v)) {
    if (!json_is_boolean(rff_v)) {
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "return_first_frame must be boolean");
      return;
    }
    return_first_frame = json_is_true(rff_v);
  }

  uint32_t img_slot = 0;
  char init_model_name[128] = {0};
  if (use_init_image) {
    if (!s->cfg->image_model_count || !s->image_api.generate_png) {
      json_decref(body);
      respond_error(c, 404, "invalid_request_error", "no_image_model",
                    "init_image requires an image model (--image-model)");
      return;
    }
    if (init_image_req) {
      int idx = find_media_slot(s->cfg->image_models, s->cfg->image_model_count,
                                init_image_req);
      if (idx < 0) {
        json_decref(body);
        respond_error(c, 404, "invalid_request_error", "model_not_found",
                      "init_image model not found");
        return;
      }
      img_slot = (uint32_t)idx;
    }
    snprintf(init_model_name, sizeof init_model_name, "%s",
             s->cfg->image_models[img_slot].name);
  }

  char tmp_i2v[256] = {0};
  char *first_frame_b64 = NULL;
  double first_frame_s = 0.0;
  char error[512] = {0};

  if (img_b64_v) {
    const char *b64_in = json_string_value(img_b64_v);
    if (strncmp(b64_in, "data:", 5) == 0) {
      const char *comma = strstr(b64_in, ";base64,");
      if (comma)
        b64_in = comma + 8;
    }
    uint8_t *dec = NULL;
    size_t dec_len = 0;
    if (qm_base64_decode(b64_in, strlen(b64_in), &dec, &dec_len) ||
        dec_len == 0 || dec_len > (32u << 20)) {
      free(dec);
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    "image_b64 is not valid base64 image data");
      return;
    }
    snprintf(tmp_i2v, sizeof tmp_i2v, "/tmp/quench-i2v-%d-%08x%08x.png",
             (int)getpid(), arc4random(), arc4random());
    int nrc =
        qm_normalize_png_to_file(dec, dec_len, w, h, tmp_i2v, error, sizeof error);
    free(dec);
    if (nrc) {
      unlink(tmp_i2v);
      json_decref(body);
      respond_error(c, 400, "invalid_request_error", NULL,
                    error[0] ? error : "failed to decode image_b64");
      return;
    }
    progress_start(r->request_id, "Preparing video model");
  } else if (use_init_image) {
    progress_start(r->request_id, "Generating first frame");
    qi_request qreq = {
        .prompt = img_prompt,
        .width = w,
        .height = h,
        .seed = img_seed,
        .has_seed = 1,
        .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
        .progress_user = (void *)r->request_id,
    };
    qi_engine *ieng = s->image_engines[img_slot];
    uint64_t base_est = s->image_api.estimated_bytes(ieng);
    heavy_begin(s);
    ql_acquire(&s->lanes, QL_LANE_IMAGE, base_est);
    qi_result qres = {0};
    int irc = s->image_api.generate_png(ieng, &qreq, &qres, error, sizeof error);
    int still_loaded = s->image_api.is_loaded(ieng);
    ql_release(&s->lanes, QL_LANE_IMAGE, still_loaded ? base_est : 0,
               still_loaded);
    heavy_end(s);
    if (irc) {
      progress_finish(r->request_id);
      json_decref(body);
      say("video init_image (%s) failed: %s", init_model_name, error);
      respond_error(c, 500, "server_error", NULL,
                    error[0] ? error : "first frame generation failed");
      return;
    }
    first_frame_s = qres.total_s;
    snprintf(tmp_i2v, sizeof tmp_i2v, "/tmp/quench-i2v-%d-%08x%08x.png",
             (int)getpid(), arc4random(), arc4random());
    int write_ok = 0;
    FILE *pf = fopen(tmp_i2v, "wb");
    if (pf) {
      size_t nw = fwrite(qres.png_data, 1, qres.png_len, pf);
      if (fclose(pf) == 0 && nw == qres.png_len)
        write_ok = 1;
    }
    if (!write_ok) {
      unlink(tmp_i2v);
      s->image_api.result_free(&qres);
      progress_finish(r->request_id);
      json_decref(body);
      respond_error(c, 500, "server_error", NULL,
                    "failed writing temporary first frame PNG");
      return;
    }
    if (return_first_frame && !raw_mp4)
      first_frame_b64 = qm_base64_encode(qres.png_data, qres.png_len);
    s->image_api.result_free(&qres);
    if (valid_progress_id(r->request_id))
      progress_cb("Preparing video model", 0, 0, 0.10f, (void *)r->request_id);
  } else {
    progress_start(r->request_id, "Preparing video model");
  }

  qm_video_request vreq = {
      .media_bin = s->media_bin,
      .model_dir = s->cfg->video_models[slot].dir,
      .prompt = prompt,
      .image_path = tmp_i2v[0] ? tmp_i2v : NULL,
      .sampler = sampler,
      .width = w,
      .height = h,
      .seconds = seconds,
      .two_stage = two_stage,
      .seed = seed,
      .progress_cb = valid_progress_id(r->request_id) ? progress_cb : NULL,
      .progress_user = (void *)r->request_id};

  // LTX-2.5 22B DiT + Gemma prompt encoder needs ~28 GiB (q4) or ~34 GiB (q6).
  // Subprocess exit releases 100% of GPU memory back to macOS on completion.
  uint64_t vid_est = (!strcmp(sampler, "mlx-q6") || !strcmp(sampler, "mlx-mixed"))
                         ? (34ull << 30)
                         : (28ull << 30);
  heavy_begin(s);
  ql_acquire(&s->lanes, QL_LANE_VIDEO, vid_est);
  qm_video_result vres = {0};
  int rc = qm_video_generate(&vreq, &vres, error, sizeof error);
  if (tmp_i2v[0])
    unlink(tmp_i2v);
  progress_finish(r->request_id);
  ql_release(&s->lanes, QL_LANE_VIDEO, 0, 0);
  heavy_end(s);
  json_decref(body);

  if (rc) {
    free(first_frame_b64);
    say("video request failed: %s", error);
    respond_error(c, 500, "server_error", NULL,
                  error[0] ? error : "video generation failed");
    return;
  }
  int is_i2v = tmp_i2v[0] != 0;
  if (raw_mp4) {
    respond(c, 200, "video/mp4", (const char *)vres.mp4_data, vres.mp4_len);
  } else {
    char *b64 = qm_base64_encode(vres.mp4_data, vres.mp4_len);
    if (!b64) {
      free(first_frame_b64);
      qm_video_result_free(&vres);
      respond_error(c, 500, "server_error", NULL, "out of memory encoding MP4");
      return;
    }
    json_t *meta = json_pack(
        "{s:I,s:i,s:i,s:i,s:s,s:s,s:b,s:b,s:f}", "seed", (json_int_t)vres.seed,
        "width", vres.width, "height", vres.height, "seconds", vres.seconds,
        "quality", quality, "sampler", sampler, "two_stage", vres.two_stage,
        "i2v", is_i2v, "total_s", vres.total_s + first_frame_s);
    if (init_model_name[0]) {
      json_object_set_new(meta, "init_image_model",
                          json_string(init_model_name));
      json_object_set_new(meta, "first_frame_s", json_real(first_frame_s));
      json_object_set_new(meta, "video_s", json_real(vres.total_s));
    }
    if (first_frame_b64)
      json_object_set_new(meta, "first_frame_b64", json_string(first_frame_b64));
    json_t *resp =
        json_pack("{s:I,s:s,s:[{s:s}],s:o}", "created", (json_int_t)time(NULL),
                  "model", s->cfg->video_models[slot].name, "data", "b64_json",
                  b64, "quench", meta);
    respond_json(c, 200, resp);
    free(b64);
  }
  free(first_frame_b64);
  if (init_model_name[0]) {
    say("video %s %dx%d %ds (%s/%s%s, init=%s %.2fs + video %.2fs) seed %llu (%zu bytes MP4)",
        s->cfg->video_models[slot].name, vres.width, vres.height, vres.seconds,
        quality, sampler, vres.two_stage ? ", two-stage" : "", init_model_name,
        first_frame_s, vres.total_s, (unsigned long long)vres.seed,
        vres.mp4_len);
  } else {
    say("video %s %dx%d %ds (%s/%s%s%s) seed %llu total %.2fs (%zu bytes MP4)",
        s->cfg->video_models[slot].name, vres.width, vres.height, vres.seconds,
        quality, sampler, vres.two_stage ? ", two-stage" : "",
        is_i2v ? ", i2v" : "", (unsigned long long)vres.seed, vres.total_s,
        vres.mp4_len);
  }
  qm_video_result_free(&vres);
}

static int hex_val(char c) {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F')
    return 10 + (c - 'A');
  return -1;
}

static void url_decode(const char *src, char *dst, size_t size) {
  size_t out = 0;
  for (; *src && out + 1 < size; ++src) {
    if (*src == '%' && src[1] && src[2]) {
      int hi = hex_val(src[1]), lo = hex_val(src[2]);
      if (hi >= 0 && lo >= 0 && (hi || lo)) {
        dst[out++] = (char)((hi << 4) | lo);
        src += 2;
        continue;
      }
    }
    dst[out++] = *src;
  }
  dst[out] = 0;
}

static json_t *describe_model(server *s, const model_slot *m, const qs_model_plan *plan,
                              int opencode) {
  uint32_t flags = qd_capabilities(m->arch);
  uint32_t media_caps = m->vision.ops ? m->vision.ops->capabilities : 0;
  flags = (flags & ~(QD_CAP_IMAGE | QD_CAP_AUDIO | QD_CAP_VIDEO)) |
          (flags & media_caps);
  // Match the tokenizer even for a renamed, text-only Dust checkpoint.
  // Its fixed single-turn protocol cannot handle OpenCode conversations.
  if (m->arch == QD_ARCH_QWEN35) {
    int consolidated;
    json_t *config = qd_load_model_config(m->dir, &consolidated, NULL, 0);
    int dust = qd_is_dust(config, m->dir);
    json_decref(config);
    if (dust) {
      if (opencode)
        return NULL;
      flags &= ~QD_CAP_TOOLS;
    }
  }
  if (opencode)
    return qs_opencode_model(m->name, m->cache.capacity, flags);
  static const struct { uint32_t flag; const char *key;
  } features[] = {{QD_CAP_CHAT, "chat"},
                  {QD_CAP_SAMPLING, "sampling"},
                  {QD_CAP_REUSE, "prefix_reuse"},
                  {QD_CAP_PARK, "parking"},
                  {QD_CAP_NVFP4, "nvfp4"},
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
      json_array_append_new(caps, json_string(features[j].key));
  ql_snapshot snap;
  ql_get_snapshot(&s->lanes, &snap);
  char draft[64] = "";
  int active = 0, dflash_cap = 8;
  pthread_mutex_lock(&s->meta_lock);
  if (snap.lanes[QL_LANE_LLM].loaded && s->published_stamp == m->stamp &&
      !strcmp(s->published_name, m->name)) {
    active = 1;
    snprintf(draft, sizeof draft, "%s", s->active_draft);
    if (s->active_dflash_cap)
      dflash_cap = s->active_dflash_cap;
  }
  pthread_mutex_unlock(&s->meta_lock);
  json_t *meta = json_pack("{s:s,s:s,s:o,s:b,s:s}", "architecture", qd_arch_name(m->arch),
                           "lane", "llm", "capabilities", caps, "active", active,
                           "kv_cache", m->cache.kv_cache_q4 ? "nvfp4" : "bf16");
  if (m->stamp)
    json_object_set_new(meta, "discovered", json_true());
  if (m->dflash[0])
    json_object_set_new(meta, "dflash_max_rows",
                        json_integer(m->dflash_max_rows ? m->dflash_max_rows :
                                     active ? dflash_cap : 8));
  if (active && draft[0])
    json_object_set_new(meta, "draft_mode", json_string(draft));
  json_t *memory = plan ? qs_memory_json(plan, &s->hardware) : NULL;
  if (memory)
    json_object_set_new(meta, "memory", memory);
  return json_pack("{s:s,s:s,s:i,s:s,s:i,s:i,s:o}", "id", m->name,
                   "object", "model", "created", 0, "owned_by", "quench",
                   "context_length", (int)m->cache.capacity, "max_model_len",
                   (int)m->cache.capacity, "quench", meta);
}

static json_t *model_json(server *s, uint32_t i, int opencode) {
  qs_model_plan plan;
  pthread_mutex_lock(&s->plan_lock);
  int planned = s->plan_ready[i];
  if (planned)
    plan = s->plans[i];
  pthread_mutex_unlock(&s->plan_lock);
  return describe_model(s, &s->cfg->models[i], planned ? &plan : NULL, opencode);
}

static json_t *discovered_json(server *s, const qs_entry *e, int opencode) {
  model_slot m;
  discovered_slot(s->cfg, &m, e);
  return describe_model(s, &m, &e->plan, opencode);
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
  json_t *meta = json_pack("{s:s,s:s,s:s,s:o,s:b}", "architecture", arch, "lane", "tts",
                           "device", tts_device(s, t), "capabilities", caps, "active", t != NULL);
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

static void list_models(server *s, connection *c, int opencode) {
  qs_entry *entries;
  int count = qs_catalog_list(s->catalog, &entries);
  if (count < 0) {
    respond_error(c, 503, "server_error", NULL, "model directory unavailable");
    return;
  }
  json_t *list = json_array();
  for (uint32_t i = 0; i < s->cfg->model_count; ++i) {
    json_t *row = model_json(s, i, opencode);
    if (row)
      json_array_append_new(list, row);
  }
  for (int i = 0; i < count; ++i) {
    json_t *row = discovered_json(s, &entries[i], opencode);
    if (row)
      json_array_append_new(list, row);
  }
  free(entries);
  if (!opencode) {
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
  respond_json(c, 200, json_pack("{s:s,s:o}", "object", "list", "data", list));
}

static json_t *lookup_non_llm(server *s, const char *id) {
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
  if (queue_enter(s, c, r, NULL, 0, 0, &(sq_pass){0}))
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
  json_t *loaded = rc ? NULL : model_json(s, target, 0);
  sq_gate_leave(&s->queue);
  if (rc) {
    respond_error(c, rc == -2 ? 503 : 500, "server_error",
                  rc == -2 ? "insufficient_memory" : NULL, error);
    return;
  }
  respond_json(c, 200, json_pack("{s:o,s:b,s:f}", "model", loaded,
                                 "changed", changed, "load_s", elapsed));
}

// GET /v1/quench/queue: the generation queue now and since startup. It takes
// only the queue's own lock, so it answers while a request generates.
static void queue_status(server *s, connection *c) {
  sq_stats q;
  sq_gate_stats(&s->queue, &q);
  respond_json(c, 200,
               json_pack("{s:s,s:b,s:f,s:s,s:i,s:i,s:i,s:f,s:I,s:I,s:I,s:I,s:f,s:f,s:f}",
                         "object", "quench.queue", "running", q.running, "running_s",
                         q.running_s, "running_client", q.running_client, "waiting",
                         (int)q.waiting, "waiting_clients", (int)q.clients, "max_waiting",
                         (int)q.max_waiting, "max_wait_s", s->cfg->queue_wait, "served",
                         (json_int_t)q.served, "rejected", (json_int_t)q.rejected,
                         "timed_out", (json_int_t)q.timed_out, "cancelled",
                         (json_int_t)q.cancelled, "last_wait_s", q.last_wait_s,
                         "longest_wait_s", q.longest_wait_s, "recent_request_s",
                         q.service_s));
}

static void handle(server *s, int fd) {
  connection c = {.fd = fd, .profile = getenv("QUENCH_PROFILE_DRAFT") != NULL};
  request r;
  int status = read_request(&c, &r);
  if (status) {
    if (status > 0)
      respond_error(&c, status, "invalid_request_error", NULL, status_text(status));
    request_free(&r);
    return;
  }
  char *query = strchr(r.path, '?');
  if (query)
    *query = 0;
  const char *path = r.path;
  if (!strncmp(path, "/v1/", 4))
    path += 3;
  if (!strcmp(r.method, "POST") && !strcmp(path, "/messages"))
    c.anthropic = 1;
  int key_ok = !s->cfg->key ||
               (r.authorization && !strncmp(r.authorization, "Bearer ", 7) &&
                !strcmp(r.authorization + 7, s->cfg->key)) ||
               (c.anthropic && r.x_api_key && !strcmp(r.x_api_key, s->cfg->key));
  if (!strcmp(r.method, "OPTIONS")) {
    const char *h = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: "
                    "GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
    send_all(&c, h, strlen(h));
  } else if (!strcmp(path, "/health")) {
    respond_json(&c, 200, json_pack("{s:s}", "status", "ok"));
  } else if (!key_ok) {
    respond_error(&c, 401, "invalid_request_error", "invalid_api_key",
                  "missing or wrong API key");
  } else if (!strcmp(r.method, "GET") && (!strcmp(path, "/models") ||
                                           !strcmp(path, "/opencode/models"))) {
    list_models(s, &c, !strcmp(path, "/opencode/models"));
  } else if (!strcmp(r.method, "GET") && !strncmp(path, "/models/", 8) &&
             path[8]) {
    char id[256];
    url_decode(path + 8, id, sizeof id);
    int idx = find_model(s->cfg, id);
    qs_entry entry;
    json_t *found;
    if (idx >= 0)
      found = model_json(s, (uint32_t)idx, 0);
    else if (qs_catalog_find(s->catalog, id, &entry))
      found = discovered_json(s, &entry, 0);
    else
      found = lookup_non_llm(s, id);
    if (found)
      respond_json(&c, 200, found);
    else
      respond_error(&c, 404, "invalid_request_error", "model_not_found",
                    "model not found");
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/models/load")) {
    load_model(s, &c, &r);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/chat/completions")) {
    chat(s, &c, &r);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/messages")) {
    anthropic_messages(s, &c, &r);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/embeddings")) {
    int status;
    const char *message;
    json_t *result = qe_request(&s->embeddings, s->cfg->embedding_model.name,
                                r.body, r.body_len, &status, &message);
    if (result)
      respond_json(&c, status, result);
    else
      respond_error(&c, status, status == 429 ? "rate_limit_error" :
                    status == 500 ? "server_error" : "invalid_request_error",
                    status == 404 ? "model_not_found" : NULL, message);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/systemone")) {
    systemone(s, &c, &r);
  } else if (!strcmp(r.method, "GET") && !strncmp(path, "/quench/progress/", 17) &&
             path[17]) {
    quench_progress_get(&c, path + 17);
  } else if (!strcmp(r.method, "GET") && !strcmp(path, "/quench/queue")) {
    queue_status(s, &c);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/images/generations")) {
    images_generations(s, &c, &r);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/images/edits")) {
    images_edits(s, &c, &r);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/audio/speech")) {
    audio_speech(s, &c, &r);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/audio/transcriptions")) {
    audio_transcriptions(s, &c, &r);
  } else if (!strcmp(r.method, "POST") && !strcmp(path, "/videos/generations")) {
    videos_generations(s, &c, &r);
  } else {
    respond_error(&c, 404, "invalid_request_error", NULL, "unknown endpoint");
  }
  request_free(&r);
}

// Each connection is served on its own thread, so a request that waits for
// the generation lane, or holds it, never keeps another connection (a health
// check, the catalog, the queue status, a media lane) from being read. The
// threads are bounded by the queue depth plus SPARE_CONNECTIONS; past that,
// or when no thread can start, the accepting thread serves the connection
// itself, as every worker did before.
typedef struct { server *s; int fd; } connection_args;
static atomic_uint connection_threads;

static void *serve_connection(void *ctx) {
  connection_args a = *(connection_args *)ctx;
  free(ctx);
  handle(a.s, a.fd);
  close(a.fd);
  atomic_fetch_sub(&connection_threads, 1);
  return NULL;
}

static int spawn_connection(server *s, int fd) {
  if (atomic_fetch_add(&connection_threads, 1) >= s->cfg->queue_depth + SPARE_CONNECTIONS) {
    atomic_fetch_sub(&connection_threads, 1);
    return -1;
  }
  connection_args *a = malloc(sizeof *a);
  pthread_attr_t attr;
  pthread_t thread;
  int failed = !a || pthread_attr_init(&attr);
  if (!failed) {
    *a = (connection_args){s, fd};
    // The main thread's stack size: it served every request of a one-worker
    // server, and the engine runs on whichever thread holds the lane.
    failed = pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) ||
             pthread_attr_setstacksize(&attr, 8u << 20);
#ifdef __APPLE__
    // Darwin threads start at QOS_CLASS_DEFAULT whatever their creator's
    // class; the engine runs here, so ask for performance cores.
    if (!failed)
      failed = pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
    failed = failed || pthread_create(&thread, &attr, serve_connection, a);
    pthread_attr_destroy(&attr);
  }
  if (failed) {
    free(a);
    atomic_fetch_sub(&connection_threads, 1);
    return -1;
  }
  return 0;
}

typedef struct { server *s; int listener; } worker_args;
static void *serve_worker(void *ctx) {
  worker_args *args = ctx;
#ifdef __APPLE__
  // A plain pthread starts at QOS_CLASS_DEFAULT whatever its creator's class.
  // An accept thread serves a connection itself when no thread can start.
  // Raise only: the main thread also runs here and may already be higher.
  if (qos_class_self() < QOS_CLASS_USER_INITIATED)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
  for (;;) {
    int fd = accept(args->listener, NULL, NULL);
    if (fd < 0) {
      if (errno == EINTR || errno == ECONNABORTED) continue;
      if (errno == EMFILE || errno == ENFILE) {
        // Every descriptor is in use: wait for a connection to finish.
        nanosleep(&(struct timespec){.tv_nsec = 50000000}, NULL);
        continue;
      }
      return NULL;
    }
    int one = 1;
    struct timeval wait = {.tv_sec = 60};
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof wait);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait);
    if (spawn_connection(args->s, fd)) {
      handle(args->s, fd);
      close(fd);
    }
  }
}

static char *read_key(const char *path) {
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

static int usage_exit(const char *message) {
  fprintf(stderr,
          "%s\nusage: quench-server MODEL [--host 127.0.0.1] [--port 8090] "
          "[--model-name NAME] [--models-dir DIR] [--alt-model [NAME=]MODEL] [--decision-model [NAME=]DIR] [--decision-device metal|cpu] [--embedding-model [NAME=]FILE] [--embedding-lane-lib PATH] [--image-model [NAME=]DIR] [--tts-model [NAME=]DIR] [--tts-voice WAV] [--asr-model [NAME=]DIR] [--video-model [NAME=]DIR] [--image-staged] [--gpu-budget-gib GIB] [--allow-overcommit] [--plan [--plan-memory-gib GIB] [--plan-gpu-family N]] [--image-lane-lib PATH] [--voice-lane-lib PATH] [--media-bin PATH] [--strict-model] [--cache-tokenizers] [--no-dspark] "
          "[--api-key KEY | --api-key-file PATH] "
          "[--adaptive-reasoning] [--step-reasoning] [--compact-opencode-tools] [--defer-opencode-background] [--early-prefix-mark] [--no-autotune] [--optimize auto|latency|throughput|memory] [--explain] [--chunk N] [--parallel N] [--queue-depth N] [--queue-wait S] [--queue-keepalive S] [--capacity [NAME=]N] [--no-reuse] [--park N] [--park-gib [NAME=]GIB] [--glimmer-prefix-dir DIR --glimmer-prefix-gib GIB] [--keep-warm S] "
          "[--kv-cache [NAME=]bf16|nvfp4] [--dflash DIR] [--alt-dflash NAME=DIR] "
          "[--dflash-max-rows [NAME=]N] [--omlx-tool-descriptions] "
          "[--temperature T] [--top-p P] [--top-k K] [--presence-penalty X] "
          "[--metallib PATH]\n",
          message);
  return 2;
}

static int parse_real(const char *s, double min, double max, double *result) {
  char *end;
  errno = 0;
  double v = strtod(s, &end);
  if (errno || s == end || *end || !isfinite(v) || v < min || v > max ||
      (v != 0 && (float)v == 0))
    return -1;
  *result = v;
  return 0;
}

static int parse_int(const char *s, long min, long max, long *result) {
  char *end;
  errno = 0;
  long v = strtol(s, &end, 10);
  if (errno || s == end || *end || v < min || v > max)
    return -1;
  *result = v;
  return 0;
}

static void default_model_name(const char *dir, char *out, size_t size) {
  const char *base = strrchr(dir, '/');
  snprintf(out, size, "%s", base && base[1] ? base + 1 : dir);
  if (!out[0])
    snprintf(out, size, "quench");
}

// Match a registration exactly, without the request-time provider prefix.
static model_slot *named_slot(config *cfg, const char *name, size_t len) {
  for (uint32_t i = 0; i < cfg->model_count; ++i) {
    model_slot *m = &cfg->models[i];
    if (len && strlen(m->name) == len && !memcmp(m->name, name, len))
      return m;
  }
  return NULL;
}

// Resolve per-model cache choices after all models are registered, just
// like named DFlash limits. Unqualified values remain server-wide defaults.
enum cache_key { CACHE_KV, CACHE_CAPACITY, CACHE_PARK, CACHE_KEYS };

static enum cache_key cache_key_for(const char *option) {
  if (!strcmp(option, "--kv-cache"))
    return CACHE_KV;
  if (!strcmp(option, "--capacity"))
    return CACHE_CAPACITY;
  if (!strcmp(option, "--park-gib"))
    return CACHE_PARK;
  return CACHE_KEYS;
}

static int cache_value(cache_settings *cache, enum cache_key key, const char *value) {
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
static int print_plan(server *s) {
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

int main(int argc, char **argv) {
  if (argc < 2)
    return usage_exit("missing model (a folder, or a name in ~/.quench/models)");
  const char *alt_drafts[MAX_MODELS - 1];
  const char *row_limits[MAX_MODELS];
  uint32_t draft_count = 0, limit_count = 0;
  config cfg = {.model_count = 1,
                .image_resident = 1, .gpu_budget_gib = 32.0,
                .queue_depth = 64,
                .reuse = 1, .park = 8, .warm = 300, .temperature = -1, .top_p = -1,
                .presence = NAN, .top_k = -1};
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
  char metallib[PATH_MAX];
  snprintf(metallib, sizeof metallib, "%s", argv[0]);
  char *slash = strrchr(metallib, '/');
  snprintf(slash ? slash + 1 : metallib,
           sizeof metallib - (size_t)(slash ? slash + 1 - metallib : 0),
           "stages.metallib");
  cfg.metallib = metallib;
  const char *prefix_dir = NULL;
  uint64_t prefix_bytes = 0;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i];
    const char *value = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--early-prefix-mark")) { cfg.early_mark = 1; continue; }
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
    if (!value)
      return usage_exit("missing value");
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
    else if (!strcmp(a, "--port")) {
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
      return usage_exit("unknown option");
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
    if (n[0] < '2' || n[0] > '8' || n[1])
      return usage_exit("invalid --dflash-max-rows (2 to 8, minimum 3 for Qwen4)");
    model_slot *m = eq ? named_slot(&cfg, arg, (size_t)(eq - arg)) : cfg.models;
    if (!m || !m->dflash[0] || m->dflash_max_rows)
      return usage_exit("invalid --dflash-max-rows (requires a unique DFlash2 model)");
    m->dflash_max_rows = (uint32_t)(n[0] - '0');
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
    if (slot->dflash_max_rows == 2 && slot->arch != QD_ARCH_MUSE_GLIMMER)
      return usage_exit("invalid --dflash-max-rows (minimum 3 outside Muse Glimmer)");
    if (i && slot->arch == QD_ARCH_UNKNOWN && decision_is_checkpoint(slot->dir))
      return usage_exit("register Nemotron Decision with --decision-model");
    if (i && slot->arch == QD_ARCH_UNKNOWN)
      fprintf(stderr, "warning: alternate %s is unavailable until it can be "
                      "detected: %s\n", slot->name, error);
    const qd_provider_policy *pol = qd_provider_policy_for_arch(slot->arch);
    if (i && slot->dflash[0] && !qd_policy_has(pol, QD_CAP_DFLASH))
      return usage_exit("--alt-dflash requires an alternate whose family supports DFlash2 (Qwen4 or Muse Glimmer)");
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
    }
    if (pol->supports_tuning && !global_kv && !specified[CACHE_KV][i])
      slot->cache.kv_cache_q4 = tune_default_nvfp4();
    // The default is the planner's one copy of the rule (65,536, or 131,072
    // for an eligible Qwen4 with NVFP4 KV). A plan never lowers it.
    slot->capacity_set = slot->cache.capacity != 0;
    if (!slot->capacity_set) {
      qs_model request = plan_request(&cfg, i);
      slot->cache.capacity = qs_default_capacity(&request, hardware_known ? &hardware : NULL);
    }
    slot->vision = qv_probe(slot->arch, slot->dir);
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
    int rc = qe_lane_open(&s.embeddings, cfg.embedding_lane_lib, argv[0],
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
    int rc = qm_load_image_lane_api(cfg.image_lane_lib, argv[0], &s.image_api,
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
    int rc = qm_load_voice_lane_api(cfg.voice_lane_lib, argv[0], &s.voice_api,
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
    if (qm_find_media_bin(cfg.media_bin, argv[0], s.media_bin,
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
  int listener = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
  if (inet_pton(AF_INET, host, &address.sin_addr) != 1 ||
      bind(listener, (struct sockaddr *)&address, sizeof address) ||
      listen(listener, 64)) {
    fprintf(stderr, "cannot listen on %s:%d: %s\n", host, port, strerror(errno));
    return 1;
  }
  if (cfg.model_count) {
    const qd_provider_policy *primary_pol =
        qd_provider_policy_for_arch(cfg.models[0].arch);
    say("serving %s (%s, ~%.1f GiB) on http://%s:%d/v1 (context %u, prefix reuse %s, kv-cache %s, draft %s, %u chat + %u image + %u tts + %u asr + %u video, gpu budget %.1f GiB) after %.1f s",
        cfg.models[0].name, qd_engine_arch(s.engine),
        (double)llm_resident_bytes(&s, 0) / (double)(1ull << 30), host, port,
        cfg.models[0].cache.capacity,
        cfg.reuse && qd_policy_has(primary_pol, QD_CAP_REUSE) ? "on" : "off",
        cfg.models[0].cache.kv_cache_q4 ? "nvfp4" : "bf16",
        qd_engine_draft_mode(s.engine), cfg.model_count, cfg.image_model_count,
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
  worker_args work = {&s, listener};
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
  if (cfg.parallel > 1 || atomic_load(&connection_threads)) exit(1);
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
  if (cfg.cache_tokenizers) {
    for (uint32_t i = 0; i < ENGINE_SLOTS; ++i)
      if (s.cached[i])
        qt_free(s.cached[i]);
  } else {
    qt_free(s.tokenizer);
  }
  return 0;
}
