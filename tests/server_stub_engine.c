// A scripted engine for build/quench-server-stub (tests/server_stub_engine.h):
// it opens nothing, submits nothing to the GPU and "generates" the alphabet,
// one ID every QUENCH_STUB_TOKEN_MS milliseconds (default 20), up to the
// request's max_tokens. With tests/server_queue_http_test.py's byte-level
// tokenizer the ID of a letter is its ASCII code.
//
// Two optional files script a real tokenizer's requests (tests/mistral5_server_test.py):
// QUENCH_STUB_PROMPTS, when set, gets one line per request with the prompt's
// IDs separated by commas; QUENCH_STUB_SCRIPT holds one line of comma-separated
// output IDs per request, in request order. A scripted request stops after a
// stop ID, as the engines do (the stop ID is emitted, then generation ends).
// Where the request's constraint refuses the next ID, the first later one of
// the script that may stand there takes its place, then a stop ID or whatever
// closes the reply.
//
// An engine with more context than QUENCH_STUB_MAX_CAPACITY, when set, does not open.
//
// More settings stand in for a slow or warm engine: QUENCH_STUB_OPEN_MS and
// QUENCH_STUB_CLOSE_MS are how long opening and closing take,
// QUENCH_STUB_PREFILL_MS how long each of the 100 chunks of a prompt takes, and
// QUENCH_STUB_REUSED how many IDs of it count as cached.
#include "server_stub_engine.h"

#include "../src/engine.h"
#include "../src/logit_sampler.h"
#include "../src/turn_state.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct qd_engine {
  uint32_t capacity;
  long token_ms;
};

static uint32_t g_requests; // requests started in this process (stub engines come and go)
static atomic_int g_streaming; // a qd_engine_stream call is running

// The request's scripted output IDs (line g_requests of QUENCH_STUB_SCRIPT), or 0.
static uint32_t scripted(uint32_t **out) {
  const char *path = getenv("QUENCH_STUB_SCRIPT");
  FILE *f = path ? fopen(path, "r") : NULL;
  if (!f)
    return 0;
  char *line = NULL;
  size_t cap = 0;
  uint32_t n = 0;
  for (uint32_t i = 0; getline(&line, &cap, f) >= 0; ++i) {
    if (i != g_requests)
      continue;
    *out = malloc((strlen(line) / 2 + 3) * sizeof **out); // one more for the place in it
    for (char *p = line, *end; *out; p = end) {
      unsigned long v = strtoul(p, &end, 10);
      if (end == p)
        break;
      (*out)[n++] = (uint32_t)v;
      if (*end == ',')
        ++end;
    }
    break;
  }
  free(line);
  fclose(f);
  return n;
}

static void record_prompt(const qd_engine_request *q) {
  const char *path = getenv("QUENCH_STUB_PROMPTS");
  FILE *f = path ? fopen(path, "a") : NULL;
  if (!f)
    return;
  for (uint32_t i = 0; i < q->count; ++i)
    fprintf(f, i ? ",%u" : "%u", q->ids[i]);
  fputc('\n', f);
  fprintf(stderr, "stub: request reuse=%d\n", !!q->reuse);
  fclose(f);
}

// Picks from made-up logits: what the script says next, then what comes later
// in it, then the stop IDs and closing characters. at is the place in it.
static uint32_t held(const qd_constraint *c, uint32_t wanted, const uint32_t *script,
                     uint32_t count, uint32_t *at, const uint32_t *stops, uint32_t stop_count) {
  enum { VOCAB = 1 << 18 };
  static const char closers[] = "}]\"";
  static uint16_t logits[VOCAB];
  const uint16_t least = 0xc100, half = 0x3f00; // -8 and 0.5
  for (uint32_t i = 0; i < VOCAB; ++i)
    logits[i] = least;
  for (uint32_t i = 0; closers[i]; ++i)
    logits[(uint8_t)closers[i]] = (uint16_t)(half - i);
  for (uint32_t i = 0; i < stop_count; ++i)
    logits[stops[i]] = 0x3f80; // 1
  // Every step of the bits is a smaller positive number.
  for (uint32_t i = count; script && i-- > *at;)
    logits[script[i]] = (uint16_t)(0x4f00 - (i - *at));
  uint32_t id = qs_hold(c, wanted, logits, VOCAB, NULL);
  for (uint32_t i = *at; script && i < count; ++i)
    if (script[i] == id) {
      *at = i + 1;
      break;
    }
  return id;
}

static long env_number(const char *name) {
  const char *text = getenv(name);
  return text ? strtol(text, NULL, 10) : 0;
}

static void rest_ms(long ms) {
  nanosleep(&(struct timespec){.tv_sec = ms / 1000, .tv_nsec = ms % 1000 * 1000000L}, NULL);
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

qd_engine *qd_engine_open(const char *directory, const char *metallib,
                          const qd_engine_options *options, char *error,
                          size_t error_size) {
  fprintf(stderr, "stub: open %s park_bytes=%llu\n", directory,
          (unsigned long long)options->park_bytes);
  (void)metallib;
  if (options->save_chats)
    fprintf(stderr, "stub: conversations go to %s\n", options->prefix_dir);
  long open_ms = env_number("QUENCH_STUB_OPEN_MS");
  if (open_ms)
    fprintf(stderr, "stub: opening\n");
  rest_ms(open_ms);
  long most = env_number("QUENCH_STUB_MAX_CAPACITY");
  qd_engine *e = most && options->capacity > most ? NULL : calloc(1, sizeof *e);
  if (!e) {
    snprintf(error, error_size, "out of memory");
    return NULL;
  }
  const char *ms = getenv("QUENCH_STUB_TOKEN_MS");
  e->capacity = options->capacity;
  e->token_ms = ms ? strtol(ms, NULL, 10) : 20;
  return e;
}

int qd_engine_stream(qd_engine *e, const qd_engine_request *q, qd_engine_result *r) {
  double start = now();
  const qd_turn_state *ts = q->resume_turn;
  uint32_t n = 0, max_tokens = q->max_tokens, *script = NULL, scripted_count = 0, at = 0;
  uint32_t stop_count = q->stop_count;
  uint32_t stops[QD_TURN_MAX_STOPS] = {0};
  if (stop_count > QD_TURN_MAX_STOPS)
    stop_count = QD_TURN_MAX_STOPS;
  if (stop_count && q->stops)
    memcpy(stops, q->stops, (size_t)stop_count * sizeof *stops);
  if (q->turn_out)
    *q->turn_out = NULL;
  atomic_store(&g_streaming, 1);
  if (ts) {
    n = ts->generated;
    max_tokens = ts->max_tokens;
    stop_count = ts->stop_count;
    memcpy(stops, ts->stops, (size_t)stop_count * sizeof *stops);
    r->first_id_s = ts->first_id_s;
    r->decode_gpu_s = ts->decode_gpu_s;
    if (ts->aux && ts->aux_bytes > sizeof(uint32_t)) { // the script and the place in it
      scripted_count = (uint32_t)(ts->aux_bytes / sizeof(uint32_t)) - 1;
      script = malloc(ts->aux_bytes);
      if (script) {
        memcpy(script, ts->aux, ts->aux_bytes);
        at = script[scripted_count];
      }
    }
    fprintf(stderr, "stub: a %u-ID prompt resumes at %u IDs\n", ts->prompt_count, n);
  } else {
    fprintf(stderr, "stub: a %u-ID prompt starts\n", q->count);
    record_prompt(q);
    scripted_count = scripted(&script);
    ++g_requests;
  }
  uint32_t prompt_count = ts ? ts->prompt_count : q->count;
  long chunk_ms = env_number("QUENCH_STUB_PREFILL_MS"), reused = env_number("QUENCH_STUB_REUSED");
  r->reused = reused < (long)prompt_count ? (uint32_t)reused : prompt_count;
  for (uint32_t i = 1; !ts && chunk_ms && i <= 100; ++i) {
    rest_ms(chunk_ms);
    if (q->prefill_progress && q->prefill_progress(q->context, i, 100)) {
      fprintf(stderr, "stub: a %u-ID prompt cancelled at chunk %u\n", prompt_count, i);
      max_tokens = 0;
      break;
    }
  }
  int paused = 0;
  while (n < max_tokens && (!script || at < scripted_count || q->constraint)) {
    struct timespec pause = {.tv_sec = e->token_ms / 1000,
                             .tv_nsec = e->token_ms % 1000 * 1000000L};
    nanosleep(&pause, NULL);
    uint32_t id = !script ? 'a' + n % 26 : at < scripted_count ? script[at] : stops[0];
    if (q->constraint)
      id = held(q->constraint, id, script, scripted_count, &at, stops, stop_count);
    else
      ++at;
    if (!n++ && !ts)
      r->first_id_s = now() - start;
    int stop = 0;
    for (uint32_t i = 0; (script || q->constraint) && i < stop_count; ++i)
      stop |= stops[i] == id;
    if (q->emit(q->context, &id, 1) || stop)
      break;
    if (n < max_tokens && (!script || at < scripted_count) && q->preempt_check &&
        q->turn_out && q->preempt_check(q->context, n)) {
      qd_turn_state *out = qd_turn_state_new();
      if (out) {
        out->arch = 0;
        out->version = QD_TURN_STATE_VERSION;
        out->capacity = e->capacity;
        out->prompt_count = prompt_count;
        out->generated = n;
        out->max_tokens = max_tokens;
        out->stop_count = stop_count;
        if (stop_count)
          memcpy(out->stops, stops, (size_t)stop_count * sizeof *stops);
        out->first_id_s = r->first_id_s;
        out->decode_gpu_s = r->decode_gpu_s;
        if (script && scripted_count)
          script[scripted_count] = at;
        if (script && scripted_count &&
            qd_turn_state_set_bytes(&out->aux, &out->aux_bytes, script,
                                    ((size_t)scripted_count + 1) * sizeof *script)) {
          qd_turn_state_free(out);
          out = NULL;
        }
        if (out && q->turn_max_bytes &&
            qd_turn_state_bytes(out) > q->turn_max_bytes) {
          qd_turn_state_free(out);
          out = NULL;
        }
        if (out) {
          *q->turn_out = out;
          paused = 1;
          fprintf(stderr, "stub: a %u-ID prompt paused after %u IDs\n",
                  prompt_count, n);
          break;
        }
      }
    }
  }
  free(script);
  atomic_store(&g_streaming, 0);
  r->generated = n;
  r->decode_wall_s = now() - start;
  if (!paused)
    fprintf(stderr, "stub: a %u-ID prompt ends after %u IDs\n", prompt_count, n);
  return 0;
}

uint32_t qd_engine_capacity(const qd_engine *e) { return e->capacity; }
double qd_engine_warm(qd_engine *e) { return e ? 0 : -1; }
const char *qd_engine_error(const qd_engine *e) { return e ? "stub engine" : "no engine"; }
const char *qd_engine_arch(const qd_engine *e) { return e ? "stub" : "unknown"; }
const char *qd_engine_draft_mode(const qd_engine *e) { return e ? "none" : "none"; }
const char *qd_engine_prefill(const qd_engine *e) { return e ? "bf16" : "bf16"; }
// Reports whether the server ever sheds while a request runs; pretends to
// drop two parked conversations of 1.5 MiB each.
uint32_t qd_engine_shed_parked(qd_engine *e, int level, uint64_t *freed) {
  fprintf(stderr, "stub: shed level %d %s\n", level,
          atomic_load(&g_streaming) ? "during a request" : "between requests");
  if (freed)
    *freed = e ? 3u << 20 : 0;
  return e ? 2 : 0;
}
void qd_engine_close(qd_engine *e) {
  if (!e)
    return;
  fprintf(stderr, "stub: closing %s\n",
          atomic_load(&g_streaming) ? "during a request" : "between requests");
  rest_ms(env_number("QUENCH_STUB_CLOSE_MS"));
  fprintf(stderr, "stub: closed\n");
  free(e);
}
