// build/quench-server: an OpenAI-compatible chat server over the C engine.
//
// quench-server MODEL [--host 127.0.0.1] [--port 8090] [--model-name NAME]
//   [--api-key KEY | --api-key-file PATH] [--capacity [NAME=]N]
//   [--no-reuse] [--park N (8)] [--park-gib [NAME=]GIB] [--keep-warm S (300)]
//   [--metallib PATH]
//   [--temperature T] [--top-p P] [--top-k K] [--presence-penalty X]
//
// POST /v1/chat/completions (streaming or not), GET /v1/models,
// GET /v1/models/:id, GET /health.
// Concurrent HTTP workers share one engine in ticket order.
// IDs are sampled with the request's temperature, top_p, top_k, min_p,
// presence_penalty and seed (temperature 0 is greedy); a reasoning that
// loops is closed with </think>. Messages are rendered with the checkpoint's chat protocol
// (src/chat.c); reasoning comes back as reasoning_content and Qwen4's XML
// tool calls as OpenAI tool_calls. The engine keeps the state of recent
// prompts and continues from the longest one the next prompt extends.
#include "adapter.h"
#include "chat.h"
#include "chat_request.h"
#include "http_body.h"
#include "vision_input.h"
#include "engine.h"
#include "tuning.h"

#include <arpa/inet.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <libproc.h>
#include <mach/mach.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

enum { MAX_HEADER = 65536, MAX_BODY = 256 << 20, MAX_MODELS = 8 };

typedef struct {
  uint32_t capacity;
  int kv_cache_q4;
  double park_gib;
  int park_set;
} cache_settings;

typedef struct {
  qd_arch arch;
  cache_settings cache;
  qv_connector vision;
  char dir[PATH_MAX];
  char name[256];
  char dflash[PATH_MAX];
  uint32_t dflash_max_rows;
} model_slot;

typedef struct {
  const char *metallib, *key;
  model_slot models[MAX_MODELS];
  unsigned parallel;
  int adaptive_reasoning, step_reasoning, compact_tools, early_mark;
  tune_options tune;
  uint32_t chunk;
  uint32_t model_count;
  int reuse, omlx_tool_descriptions, strict_model, cache_tokenizers, no_dspark;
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

// Opt-in diagnostics only. Swap counters cover the host. Footprint,
// compression and page-ins cover the server process.
int stage_thermal(void);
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
  case 500: return "Internal Server Error";
  default: return "Error";
  }
}

static void respond(connection *c, int status, const char *type,
                    const char *body, size_t len) {
  char head[512];
  int n = snprintf(head, sizeof head,
                   "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                   "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                   status, status_text(status), type, len);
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
  respond_json(c, status,
               json_pack("{s:{s:s,s:s,s:s?}}", "error", "message", message,
                         "type", type, "code", code));
}

typedef struct {
  char method[16], path[256];
  char *authorization;
  char *body;
  size_t body_len;
} request;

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
  if (sscanf(buf, "%15s %255s", r->method, r->path) != 2) {
    free(buf);
    return 400;
  }
  end[2] = 0;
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
  free(r->body);
}

// ---- Chat completions -----------------------------------------------------

typedef struct {
  connection *c;
  int stream;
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

static void flush_sse(reply *x) {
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
  if (x->stops.stopped)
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
  if (x->stops.stopped)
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
    sse(x, chunk(x, json_pack("{s:[o]}", "tool_calls", call), NULL));
  } else {
    json_object_del(call, "index");
    json_array_append_new(x->calls, call);
  }
}

// SSE comments keep long Gemma prompts alive and surface a closed
// reader without treating a TCP write-half close as cancellation.
static int on_prefill(void *context, uint32_t done, uint32_t total) {
  reply *x = context;
  char buf[64];
  int n = snprintf(buf, sizeof buf, ": prefill %u/%u\n\n", done, total);
  if (gone(x->c) || (x->stream && send_all(x->c, buf, (size_t)n))) {
    say("Gemma prefill cancelled at %u/%u", done, total);
    return 1;
  }
  if (done == 2048 || done % 8192 == 0)
    say("Gemma prefill %u/%u", done, total);
  return 0;
}

static int on_ids(void *context, uint32_t *ids, uint32_t count) {
  reply *x = context;
  for (uint32_t i = 0; i < count && !x->ended && !x->stops.stopped; ++i) {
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
  return x->ended || x->stops.stopped || gone(x->c);
}

static const char *effort_name(const qt_tokenizer *t, const char *requested) {
  if (!requested)
    return NULL;
  if (qt_format(t) == QT_FORMAT_INKLING2) {
    static const struct { const char *from, *to; } map[] = {
        {"none", "none"},     {"off", "off"},         {"minimal", "minimal"},
        {"low", "low"},       {"medium", "medium"},   {"high", "high"},
        {"xhigh", "xhigh"},   {"max", "max"}};
    for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
      if (!strcasecmp(requested, map[i].from))
        return map[i].to;
    return requested;
  }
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
  const config *cfg;
  uint32_t active;
  qd_engine *engine;
  qt_tokenizer *tokenizer, *cached[MAX_MODELS];
  int report_setup;
  qv_cache *images;
} server;

// Active connections may read concurrently. The Metal stage and model
// switches have a single FIFO owner for the entire generation.
static pthread_mutex_t queue_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t turn = PTHREAD_COND_INITIALIZER;
static uint64_t next_ticket, serving;
static double last_request;

static void acquire_engine(void) {
  pthread_mutex_lock(&queue_lock);
  uint64_t ticket = next_ticket++;
  while (ticket != serving)
    pthread_cond_wait(&turn, &queue_lock);
  pthread_mutex_unlock(&queue_lock);
}

static void release_engine(void) {
  pthread_mutex_lock(&queue_lock);
  last_request = now();
  serving++;
  pthread_cond_broadcast(&turn);
  pthread_mutex_unlock(&queue_lock);
}

// Socket reads and competing accept calls can block for much longer than a
// second. Keep the timer independent of every connection. A ticket is held
// from generation through the last response write and across model changes.
static int timer_stop;

static int idle_window(const server *s) {
  return next_ticket == serving && now() - last_request < s->cfg->warm;
}

static void *keep_warm(void *ctx) {
  server *s = ctx;
  const int profile = getenv("QUENCH_PROFILE_WARM") != NULL;
  // A 1 s timeout can already pay the full device wake-up on M5 Max.
  const struct timespec interval = {.tv_nsec = 750000000};
  pthread_mutex_lock(&queue_lock);
  while (!timer_stop) {
    // Sleep indefinitely after expiry or while a request owns the engine.
    // Each release broadcasts and starts a fresh interval.
    int status = idle_window(s)
                     ? pthread_cond_timedwait_relative_np(&turn, &queue_lock, &interval)
                     : pthread_cond_wait(&turn, &queue_lock);
    if (status == ETIMEDOUT) {
      if (!timer_stop && idle_window(s) && s->engine) {
        if (profile)
          say("keep-warm start %.3f s idle", now() - last_request);
        double elapsed = qd_engine_warm(s->engine);
        if (profile || elapsed < 0)
          say("keep-warm %s %.3f ms", elapsed < 0 ? "failed" : "dispatch",
              elapsed * 1000);
      }
    } else if (status) {
      say("keep-warm wait failed: %s", strerror(status));
      break;
    }
  }
  pthread_mutex_unlock(&queue_lock);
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
  int format = qt_format(s->tokenizer);
  int plain = format == QT_FORMAT_NEMOTRON_H || format == QT_FORMAT_QWEN35 ||
              format == QT_FORMAT_GEMMA4;
  int mtp = format == QT_FORMAT_QWEN4 && !m->dflash[0];
  qd_engine_options o = {.capacity = m->cache.capacity,
                         .chunk = format == QT_FORMAT_INKLING2 ? 1024 : 2048,
                         .depth = mtp ? 2 : 0,
                         .batch_verify = !plain,
                         .vocab_limit = mtp ? 32768 : 0,
                         .copy_gram = plain ? 0 : 8, .prewarm = 1, .overlap = !plain,
                         .park_count = s->cfg->park,
                         .park_bytes = (uint64_t)(m->cache.park_gib * (1ull << 30)),
                         .kv_cache_q4 = m->cache.kv_cache_q4,
                         .no_dspark = s->cfg->no_dspark,
                         .dflash_max_rows = m->dflash_max_rows,
                         .dflash_dir = m->dflash[0] ? m->dflash : NULL};
  if (format == QT_FORMAT_GEMMA4) {
    o.batch_verify = 1;
    o.copy_gram = 8;
  }
  qd_plan = (tune_plan){0};
  if (format == QT_FORMAT_QWEN4) {
    if (s->cfg->chunk) o.chunk = s->cfg->chunk;
    tune_options tune = s->cfg->tune;
    tune.park_set = m->cache.park_set;
    tune_apply(tune, m->dir, s->cfg->metallib, &o);
  }
  s->engine = qd_engine_open(m->dir, s->cfg->metallib, &o, error, sizeof error);
  s->report_setup = s->engine != NULL;
  if (switching)
    say("engine close %.3f s, open %.3f s", closed - start, now() - closed);
  if (!s->engine)
    say("cannot open the engine: %s", error);
  return s->engine ? 0 : -1;
}

static int switch_model(server *s, uint32_t idx, char *error, size_t err_size) {
  if (idx == s->active && s->engine && s->tokenizer)
    return 0;
  double t0 = now();
  const model_slot *m = &s->cfg->models[idx];
  int hit = s->cached[idx] != NULL;
  qt_tokenizer *candidate = hit ? s->cached[idx] : qt_open(m->dir, error, err_size);
  double tokenizer_s = now() - t0;
  if (!candidate) {
    say("cannot open tokenizer for %s: %s", m->name, error);
    return -1;
  }
  if (m->arch == QD_ARCH_GEMMA4 && qt_format(candidate) != QT_FORMAT_GEMMA4) {
    snprintf(error, err_size, "Gemma 4 requires its tokenizer.json");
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

static void chat(server *s, connection *c, request *r) {
  json_error_t je;
  json_t *body = json_loadb(r->body ? r->body : "", r->body_len, JSON_ALLOW_NUL, &je);
  if (!json_is_object(body)) {
    json_decref(body);
    respond_error(c, 400, "invalid_request_error", NULL, "the body is not a JSON object");
    return;
  }
  json_t *messages = json_object_get(body, "messages");
  const char *requested = json_string_value(json_object_get(body, "model"));
  int want_idx = find_model(s->cfg, requested);
  if (s->cfg->strict_model && want_idx < 0 && json_object_get(body, "model")) {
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
  uint32_t target = want_idx >= 0 ? (uint32_t)want_idx : s->active;
  char error[512];
  if (switch_model(s, target, error, sizeof error)) {
    respond_error(c, 500, "server_error", NULL, error);
    json_decref(body);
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
  int format = qt_format(s->tokenizer);
  int plain = format == QT_FORMAT_NEMOTRON_H || format == QT_FORMAT_QWEN35 ||
              format == QT_FORMAT_GEMMA4;
  json_t *truncate = plain ? json_object_get(kwargs, "truncate_history_thinking") : NULL;
  qc_options o = {.generation_prompt = 1,
                  .preserve_thinking = plain
                      ? (json_is_boolean(truncate) ? json_is_false(truncate)
                                                   : json_is_true(preserve))
                      : !json_is_false(preserve)};
  if (qc_effort_for(s->tokenizer,
                    json_is_boolean(thinking) ? json_is_true(thinking) : -1,
                    effort_name(s->tokenizer, json_string_value(effort_v)),
                    &o.effort, error, sizeof error)) {
    respond_error(c, 400, "invalid_request_error", NULL, error);
    json_decref(body);
    return;
  }
  json_t *budget = json_object_get(body, "reasoning_budget");
  int adaptive = s->cfg->adaptive_reasoning && format == QT_FORMAT_QWEN4;
  int steps = s->cfg->step_reasoning && format == QT_FORMAT_QWEN4;
  const char *step = NULL;
  uint32_t limit_reasoning = 0;
  if (budget) {
    const char *mode = json_string_value(budget);
    steps = mode && json_string_length(budget) == 5 && !strcmp(mode, "steps");
    adaptive = mode && json_string_length(budget) == 4 && !strcmp(mode, "auto");
    int full = mode && json_string_length(budget) == 9 && !strcmp(mode, "unlimited");
    if (format != QT_FORMAT_QWEN4 ||
        (!steps && !adaptive && !full && (!json_is_integer(budget) ||
          json_integer_value(budget) < 1 || json_integer_value(budget) > QD_ENGINE_MAX_CAPACITY))) {
      respond_error(c, 400, "invalid_request_error", NULL,
                    "reasoning_budget requires Qwen4 and steps, auto, unlimited or 1-131200");
      json_decref(body);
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
    json_decref(body);
    return;
  }
  if (format == QT_FORMAT_QWEN4 && (compact ? json_is_true(compact) : s->cfg->compact_tools)
      && qc_compact_tools(tools)) {
    respond_error(c, 500, "server_error", NULL, "cannot shorten tool descriptions");
    json_decref(body);
    return;
  }
  // The pinned oMLX API fills absent top-level parameter descriptions
  // before invoking the Qwen4 template. Preserve the checkpoint default
  // unless the operator explicitly requests matching that serialization.
  if (s->cfg->omlx_tool_descriptions && format == QT_FORMAT_QWEN4) {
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
          json_decref(body);
          return;
        }
      }
    }
  }
  qt_ids ids = {0};
  if (qc_render(s->tokenizer, messages, tools, &o, &ids, NULL, error, sizeof error)) {
    respond_error(c, 400, "invalid_request_error", NULL, error);
    qt_ids_free(&ids);
    json_decref(body);
    return;
  }
  uint32_t capacity = qd_engine_capacity(s->engine);
  qv_prompt vision = {0};
  const model_slot *active = &s->cfg->models[s->active];
  int media_error =
      format == QT_FORMAT_GEMMA4
          ? qv_gemma_prepare(&active->vision, active->dir, s->tokenizer,
                             messages, &ids, capacity, &vision, error,
                             sizeof error)
          : qv_prepare(&active->vision, s->images, active->dir, messages, &ids,
                       capacity, &vision, error, sizeof error);
  if (media_error) {
    respond_error(c, 400, "invalid_request_error", NULL, error);
    qt_ids_free(&ids);
    json_decref(body);
    return;
  }
  if (vision.count)
    say("%s %u (cached features %u)", format == QT_FORMAT_GEMMA4 ? "media blocks" : "images",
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
    json_decref(body);
    return;
  }
  // Sampling: the request's settings, else the server's (--temperature
  // and so on), else for thinking replies temperature 0.6, top_p 0.95,
  // top_k 20 (the checkpoint suggests 1.0, which costs a third of the
  // decode speed at long context: a sampled ID matches a draft less often)
  // and for non-thinking ones the checkpoint's 0.7, 0.8, 20 and presence
  // penalty 1.5. temperature 0 is greedy.
  const config *cfg = s->cfg;
  int is_inkling = format == QT_FORMAT_INKLING2;
  int thinks = o.effort != QC_EFFORT_OFF;
  qd_engine_sampling sampling = {
      .temperature = cfg->temperature >= 0
                         ? (float)cfg->temperature
                         : plain ? 0.0f : (is_inkling ? 1.0f : (thinks ? 0.6f : 0.7f)),
      .top_p = cfg->top_p >= 0 ? (float)cfg->top_p
                               : (is_inkling ? 1.0f : (thinks ? 0.95f : 0.8f)),
      .top_k = cfg->top_k >= 0 ? (uint32_t)cfg->top_k : (is_inkling ? 0u : 20u),
      .presence = isfinite(cfg->presence)
                      ? (float)cfg->presence
                      : (plain || is_inkling || thinks ? 0.0f : 1.5f),
      .seed = ((uint64_t)arc4random() << 32) | arc4random()};
  if (format == QT_FORMAT_GEMMA4) {
    if (cfg->temperature < 0) sampling.temperature = 1.0f;
    if (cfg->top_k < 0) sampling.top_k = 64;
    if (cfg->top_p < 0) sampling.top_p = 0.95f;
  }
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
  qc_loop *loop =
      (thinks || format == QT_FORMAT_GEMMA4) ? calloc(1, sizeof *loop) : NULL;
  if (loop && (step || format == QT_FORMAT_GEMMA4))
    loop->detect_cycles = 1;
  reply x = {.c = c, .budget = limit_reasoning, .step = step,
             .report_budget = adaptive || steps || budget,
             .stream = json_is_true(json_object_get(body, "stream")),
             .created = (long)time(NULL), .calls = json_array(), .loop = loop,
             .think_close = qc_reasoning_close_id(s->tokenizer)};
  char id[48];
  snprintf(id, sizeof id, "chatcmpl-%08x%08x", arc4random(), arc4random());
  x.id = id;
  x.model = requested ? requested : s->cfg->models[s->active].name;
  x.parser = qc_parser_new(s->tokenizer, tools, o.effort != QC_EFFORT_OFF,
                           (qc_sink){out_reasoning, out_content, out_call, &x});
  if (!x.parser || !x.calls || (thinks && !loop) ||
      qc_stops_init(&x.stops, json_object_get(body, "stop"))) {
    respond_error(c, 500, "server_error", NULL, "out of memory preparing reply");
    qc_parser_free(x.parser);
    free(loop);
    json_decref(x.calls);
    qv_free(&vision);
    qt_ids_free(&ids);
    json_decref(body);
    return;
  }
  if (x.stream) {
    const char *head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                       "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n"
                       "Connection: close\r\n\r\n";
    send_all(c, head, strlen(head));
    sse(&x, chunk(&x, json_pack("{s:s,s:s}", "role", "assistant", "content", ""), NULL));
  }
  uint32_t stops[3];
  uint32_t stop_count = qc_stop_ids(s->tokenizer, stops);
  qd_engine_request q = {.ids = ids.ids, .count = count, .max_tokens = max_tokens,
                         .stops = stops, .stop_count = stop_count, .emit = on_ids,
                         .context = &x, .reuse = !vision.count && s->cfg->reuse &&
                                  format != QT_FORMAT_QWEN35,
                         .early_mark = s->cfg->early_mark && format == QT_FORMAT_QWEN4,
                         .prefill_progress = format == QT_FORMAT_GEMMA4 ? on_prefill : NULL,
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
  if (!status && !x.parse_failed) {
    if (!x.stops.stopped)
      qc_parser_finish(x.parser);
    qc_stops_flush(&x.stops, deliver_content, &x);
    if (x.stream)
      flush_sse(&x);
  }
  const char *finish = x.call_count ? "tool_calls"
                       : (x.ended || x.stops.stopped) ? "stop"
                                                       : "length";
  // The engine may have verified a suffix beyond a string stop.
  uint32_t completion = x.stops.stopped ? x.generated : result.generated;
  if (status || x.parse_failed) {
    const char *why = status ? qd_engine_error(s->engine) : "cannot decode generated ID";
    say("request failed: %s", why);
    if (x.stream)
      sse(&x, json_pack("{s:{s:s,s:s}}", "error", "message", why, "type", "server_error"));
    else
      respond_error(c, 500, "server_error", NULL, why);
    if (status)
      reopen(s);
  } else if (x.stream) {
    sse(&x, chunk(&x, json_object(), finish));
    json_t *options = json_object_get(body, "stream_options");
    if (json_is_true(json_object_get(options, "include_usage")))
      sse(&x, json_pack("{s:s,s:s,s:I,s:s,s:[],s:o}", "id", x.id, "object",
                        "chat.completion.chunk", "created", (json_int_t)x.created,
                        "model", x.model, "choices", "usage",
                        usage(count, completion, result.reused, &x)));
    send_all(c, "data: [DONE]\n\n", 14);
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
                                          "parked"};
    double tps = result.decode_wall_s > 0 ? completion / result.decode_wall_s : 0;
    char fork[32] = "";
    if (result.fork)
      snprintf(fork, sizeof fork, ", save point %u", result.fork);
    // drafts: accepted of proposed (head and copied), then the copied drafts
    // alone and their blocks; gpu: decode GPU time per output token.
    say("prompt %u (reused %u, %s) first token %.2f s, %u tokens at %.1f/s, "
        "%s%s%s, %.2f s; t %.2g p %.2g k %u pp %.2g; drafts %u/%u (copied %u/%u "
        "in %u blocks), gpu %.2f "
        "ms/token; %u parked (%.1f GiB, %.2f s), shares %u%s",
        count, result.reused, sources[result.reuse_source % 5],
        result.first_id_s, completion, tps, finish,
        x.closed_loop ? " (reasoning loop closed)" : x.closed_budget ? " (reasoning budget reached)" : "",
        c->broken ? " (client left)" : "", wall, sampling.temperature,
        sampling.top_p, sampling.top_k, sampling.presence, result.mtp[1],
        result.mtp[0], result.copy[2], result.copy[1], result.copy[0], completion ? result.decode_gpu_s * 1e3 / completion : 0,
        result.parked, (double)result.parked_bytes / (1ull << 30), result.park_s,
        result.shared, fork);
  }
  qc_parser_free(x.parser);
  free(loop);
  qc_buf_free(&x.reasoning);
  qc_buf_free(&x.content);
  qc_buf_free(&x.sse_reasoning);
  qc_buf_free(&x.sse_content);
  qc_stops_free(&x.stops);
  json_decref(x.calls);
  qt_ids_free(&ids);
  json_decref(body);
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

static json_t *model_json(const server *s, uint32_t i) {
  const config *cfg = s->cfg;
  const model_slot *m = &cfg->models[i];
  uint32_t flags = qd_capabilities(m->arch);
  uint32_t media_caps = m->vision.ops ? m->vision.ops->capabilities : 0;
  flags = (flags & ~(QD_CAP_IMAGE | QD_CAP_AUDIO | QD_CAP_VIDEO)) |
          (flags & media_caps);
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
  int active = s->engine && s->active == i;
  json_t *meta = json_pack("{s:s,s:o,s:b,s:s}", "architecture", qd_arch_name(m->arch),
                           "capabilities", caps, "active", active, "kv_cache",
                           m->cache.kv_cache_q4 ? "nvfp4" : "bf16");
  if (m->dflash[0])
    json_object_set_new(meta, "dflash_max_rows",
                        json_integer(m->dflash_max_rows ? m->dflash_max_rows :
                                     active && qd_plan.cap ? qd_plan.cap : 8));
  if (active)
    json_object_set_new(meta, "draft_mode", json_string(qd_engine_draft_mode(s->engine)));
  return json_pack("{s:s,s:s,s:i,s:s,s:i,s:i,s:o}", "id", m->name,
                   "object", "model", "created", 0, "owned_by", "quench",
                   "context_length", (int)m->cache.capacity, "max_model_len",
                   (int)m->cache.capacity, "quench", meta);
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
  json_decref(body);
  if (idx < 0) {
    respond_error(c, 404, "invalid_request_error", "model_not_found", "model not found");
    return;
  }
  uint32_t target = (uint32_t)idx;
  int changed = !s->engine || target != s->active;
  double begin = now();
  char error[512];
  if (switch_model(s, target, error, sizeof error)) {
    respond_error(c, 500, "server_error", NULL, error);
    return;
  }
  double elapsed = now() - begin;
  respond_json(c, 200, json_pack("{s:o,s:b,s:f}", "model", model_json(s, target),
                                 "changed", changed, "load_s", elapsed));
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
  if (!strcmp(r.method, "OPTIONS")) {
    const char *h = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: "
                    "GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
    send_all(&c, h, strlen(h));
  } else if (!strcmp(path, "/health")) {
    respond_json(&c, 200, json_pack("{s:s}", "status", "ok"));
  } else if (s->cfg->key && (!r.authorization || strncmp(r.authorization, "Bearer ", 7) ||
                             strcmp(r.authorization + 7, s->cfg->key))) {
    respond_error(&c, 401, "invalid_request_error", "invalid_api_key",
                  "missing or wrong API key");
  } else {
    acquire_engine();
    if (!strcmp(r.method, "GET") && !strcmp(path, "/models")) {
      json_t *list = json_array();
      for (uint32_t i = 0; i < s->cfg->model_count; ++i)
        json_array_append_new(list, model_json(s, i));
      respond_json(&c, 200, json_pack("{s:s,s:o}", "object", "list", "data", list));
    } else if (!strcmp(r.method, "GET") && !strncmp(path, "/models/", 8) &&
               path[8]) {
      char id[256];
      url_decode(path + 8, id, sizeof id);
      int idx = find_model(s->cfg, id);
      if (idx >= 0)
        respond_json(&c, 200, model_json(s, (uint32_t)idx));
      else
        respond_error(&c, 404, "invalid_request_error", "model_not_found",
                      "model not found");
    } else if (!strcmp(r.method, "POST") && !strcmp(path, "/models/load")) {
      load_model(s, &c, &r);
    } else if (!strcmp(r.method, "POST") && !strcmp(path, "/chat/completions")) {
      chat(s, &c, &r);
    } else {
      respond_error(&c, 404, "invalid_request_error", NULL, "unknown endpoint");
    }
    release_engine();
  }
  request_free(&r);
}

typedef struct { server *s; int listener; } worker_args;
static void *serve_worker(void *ctx) {
  worker_args *args = ctx;
  for (;;) {
    int fd = accept(args->listener, NULL, NULL);
    if (fd < 0) {
      if (errno == EINTR) continue;
      return NULL;
    }
    int one = 1;
    struct timeval wait = {.tv_sec = 30};
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof wait);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait);
    handle(args->s, fd);
    close(fd);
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
          "[--model-name NAME] [--alt-model [NAME=]MODEL] [--strict-model] [--cache-tokenizers] [--no-dspark] "
          "[--api-key KEY | --api-key-file PATH] "
          "[--adaptive-reasoning] [--step-reasoning] [--compact-opencode-tools] [--early-prefix-mark] [--no-autotune] [--optimize auto|latency|throughput|memory] [--explain] [--chunk N] [--parallel N] [--capacity [NAME=]N] [--no-reuse] [--park N] [--park-gib [NAME=]GIB] [--keep-warm S] "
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

int main(int argc, char **argv) {
  if (argc < 2)
    return usage_exit("missing model (a folder, or a name in ~/.quench/models)");
  const char *alt_drafts[MAX_MODELS - 1];
  const char *row_limits[MAX_MODELS];
  uint32_t draft_count = 0, limit_count = 0;
  config cfg = {.model_count = 1,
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
  char metallib[PATH_MAX];
  snprintf(metallib, sizeof metallib, "%s", argv[0]);
  char *slash = strrchr(metallib, '/');
  snprintf(slash ? slash + 1 : metallib,
           sizeof metallib - (size_t)(slash ? slash + 1 - metallib : 0),
           "stages.metallib");
  cfg.metallib = metallib;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i];
    const char *value = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--early-prefix-mark")) { cfg.early_mark = 1; continue; }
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
    if (!value)
      return usage_exit("missing value");
    ++i;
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
    } else if (!strcmp(a, "--api-key"))
      cfg.key = value;
    else if (!strcmp(a, "--api-key-file")) {
      if (!(cfg.key = read_key(value)))
        return usage_exit("cannot read the API key file");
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
  for (uint32_t i = 0; i < cfg.model_count; ++i)
    cfg.models[i].cache = defaults;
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
    if (n[0] < '3' || n[0] > '8' || n[1])
      return usage_exit("invalid --dflash-max-rows (3 to 8)");
    model_slot *m = eq ? named_slot(&cfg, arg, (size_t)(eq - arg)) : cfg.models;
    if (!m || !m->dflash[0] || m->dflash_max_rows)
      return usage_exit("--dflash-max-rows requires a unique DFlash2 model");
    m->dflash_max_rows = (uint32_t)(n[0] - '0');
  }
  signal(SIGPIPE, SIG_IGN);
  char error[512];
  // Config detection reads no weight payloads. A missing alternate is
  // still allowed to fail lazily, without taking down the primary.
  for (uint32_t i = 0; i < cfg.model_count; ++i) {
    cfg.models[i].arch = qd_detect_arch(cfg.models[i].dir, error, sizeof error);
    if (i && cfg.models[i].dflash[0] && cfg.models[i].arch != QD_ARCH_QWEN4)
      return usage_exit("--alt-dflash requires a Qwen4 alternate");
    if (cfg.models[i].arch == QD_ARCH_QWEN35) {
      char loop[4096];
      snprintf(loop, sizeof loop, "%s/loop/config.json", cfg.models[i].dir);
      if (access(loop, F_OK) == 0)
        return usage_exit("ACE loop models require quench-music or quench-generate");
      if ((!i || specified[CACHE_KV][i]) && cfg.models[i].cache.kv_cache_q4)
        return usage_exit("Qwen3.5 requires --kv-cache bf16");
      cfg.models[i].cache.kv_cache_q4 = 0;
    }
    if (cfg.models[i].arch == QD_ARCH_GEMMA4) {
      if ((!i || specified[CACHE_KV][i]) && cfg.models[i].cache.kv_cache_q4)
        return usage_exit("Gemma 4 requires --kv-cache bf16");
      cfg.models[i].cache.kv_cache_q4 = 0;
    }
    model_slot *slot = &cfg.models[i];
    if (slot->arch == QD_ARCH_QWEN4 && !global_kv && !specified[CACHE_KV][i])
      slot->cache.kv_cache_q4 = tune_default_nvfp4();
    if (!slot->cache.capacity)
      slot->cache.capacity = slot->arch == QD_ARCH_QWEN4 && slot->cache.kv_cache_q4
                                 ? tune_qwen4_capacity(slot->dir, slot->dflash, cfg.tune)
                                 : 65536;
    cfg.models[i].vision = qv_probe(cfg.models[i].arch, cfg.models[i].dir);
    const char *backend = getenv("QUENCH_VISION_BACKEND");
    cfg.models[i].vision.metal = !backend || strcmp(backend, "cpu");
    for (uint32_t j = 0; j < i; ++j)
      if (!strcmp(cfg.models[i].name, cfg.models[j].name))
        return usage_exit("duplicate model name");
  }
  server s = {.cfg = &cfg, .active = 0};
  double t0 = now();
  if (!(s.tokenizer = qt_open(cfg.models[0].dir, error, sizeof error))) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  if (cfg.cache_tokenizers)
    s.cached[0] = s.tokenizer;
  if (reopen(&s))
    return 1;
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
  say("serving %s (%s) on http://%s:%d/v1 (context %u, prefix reuse %s, kv-cache %s, draft %s, %u model%s) after %.1f s",
      cfg.models[0].name, qd_engine_arch(s.engine), host, port, cfg.models[0].cache.capacity,
      cfg.reuse && cfg.models[0].arch != QD_ARCH_QWEN35 ? "on" : "off", cfg.models[0].cache.kv_cache_q4 ? "nvfp4" : "bf16",
      qd_engine_draft_mode(s.engine), cfg.model_count,
      cfg.model_count == 1 ? "" : "s", now() - t0);
  worker_args work = {&s, listener};
  last_request = now();
  pthread_t timer;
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
  if (cfg.parallel > 1) exit(1);
  if (cfg.warm > 0) {
    pthread_mutex_lock(&queue_lock);
    timer_stop = 1;
    pthread_cond_broadcast(&turn);
    pthread_mutex_unlock(&queue_lock);
    pthread_join(timer, NULL);
  }
  qv_cache_close(s.images);
  qd_engine_close(s.engine);
  if (cfg.cache_tokenizers) {
    for (uint32_t i = 0; i < cfg.model_count; ++i)
      if (s.cached[i])
        qt_free(s.cached[i]);
  } else {
    qt_free(s.tokenizer);
  }
  return 0;
}
