// Fair admission to quench-server's generation lane. See server_queue.h.
#include "server_queue.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

// The turn of a client whose request holds the lane: its other requests stay
// out of the round until that one ends.
#define SQ_HELD UINT64_MAX

void sq_init(sq_queue *q, uint32_t max_waiting) {
  memset(q, 0, sizeof *q);
  q->max_waiting = max_waiting < SQ_MAX_WAITING ? max_waiting : SQ_MAX_WAITING;
}

static void set_label(sq_request *r, const char *label) {
  snprintf(r->label, sizeof r->label, "%s", label ? label : "");
}

// Keep the ordinary round intact within each class. Bound the number
// of times a new foreground request can pass a background request.
enum { BACKGROUND_YIELDS = 16 };
static const double idle_grace = 0.35;

static void start_turn(sq_queue *q) {
  for (uint32_t i = 0; i < q->waiting_count; ++i) {
    if (q->waiting[i].client == q->running.client)
      q->waiting[i].turn = SQ_HELD;
    if (!q->running.yields && q->waiting[i].yields)
      --q->waiting[i].yields;
  }
}

static uint64_t paused_model_key(const sq_queue *q) {
  for (uint32_t i = 0; i < q->waiting_count; ++i)
    if (q->waiting[i].paused && q->waiting[i].model_key)
      return q->waiting[i].model_key;
  return 0;
}

static sq_result submit(sq_queue *q, uint64_t client, uint64_t model_key,
                        const char *label, double now, uint64_t *ticket,
                        unsigned yields) {
  *ticket = 0;
  uint64_t paused_model = paused_model_key(q);
  int model_ok = !paused_model || !model_key || model_key == paused_model;
  // An idle queue can contain only requests in the grace interval; still
  // refuse immediate admission for a different model while a turn is paused.
  if (!q->running.ticket && (!yields || !q->max_waiting) && model_ok) {
    q->running = (sq_request){.ticket = ++q->next_ticket,
                              .client = client,
                              .model_key = model_key,
                              .since = now};
    set_label(&q->running, label);
    start_turn(q);
    *ticket = q->running.ticket;
    q->last_wait_s = 0;
    ++q->served;
    return SQ_RUN;
  }
  if (q->waiting_count >= q->max_waiting) {
    ++q->rejected;
    return SQ_FULL;
  }
  // A client already in the round keeps its place; the running client's
  // requests are held out of it; anyone else joins at the back.
  uint64_t turn = 0;
  for (uint32_t i = 0; i < q->waiting_count && !turn; ++i)
    if (q->waiting[i].client == client)
      turn = q->waiting[i].turn;
  if (!turn)
    turn = q->running.ticket && q->running.client == client ? SQ_HELD : ++q->next_turn;
  if (!q->running.ticket && !q->waiting_count)
    q->idle_until = now + idle_grace;
  sq_request *r = &q->waiting[q->waiting_count++];
  *r = (sq_request){.ticket = ++q->next_ticket,
                    .client = client,
                    .model_key = model_key,
                    .turn = turn,
                    .since = now};
  r->yields = yields;
  set_label(r, label);
  *ticket = r->ticket;
  return SQ_WAIT;
}

sq_result sq_submit(sq_queue *q, uint64_t client, const char *label,
                    double now, uint64_t *ticket) {
  return submit(q, client, 0, label, now, ticket, 0);
}

sq_result sq_defer(sq_queue *q, uint64_t client, const char *label,
                   double now, uint64_t *ticket) {
  return submit(q, client, 0, label, now, ticket, BACKGROUND_YIELDS);
}

int sq_running(const sq_queue *q, uint64_t ticket) {
  return ticket && q->running.ticket == ticket;
}

static int find(const sq_queue *q, uint64_t ticket) {
  for (uint32_t i = 0; ticket && i < q->waiting_count; ++i)
    if (q->waiting[i].ticket == ticket)
      return (int)i;
  return -1;
}

static void remove_at(sq_queue *q, uint32_t i) {
  memmove(&q->waiting[i], &q->waiting[i + 1],
          (size_t)(q->waiting_count - i - 1) * sizeof *q->waiting);
  --q->waiting_count;
}

// The waiting request that runs next: the earliest arrival of the client
// whose turn is lowest. -1 when none waits. Requests targeting a different
// model wait behind any paused turn so an engine switch cannot invalidate it.
static int next_index(const sq_queue *q) {
  uint64_t paused_model = paused_model_key(q);
  int best = -1;
  for (uint32_t i = 0; i < q->waiting_count; ++i) {
    if (paused_model && q->waiting[i].model_key &&
        q->waiting[i].model_key != paused_model)
      continue;
    if (best < 0 ||
        (!q->waiting[i].yields && q->waiting[best].yields) ||
        (!!q->waiting[i].yields == !!q->waiting[best].yields &&
         q->waiting[i].turn < q->waiting[best].turn))
      best = (int)i;
  }
  return best;
}

uint32_t sq_ahead(const sq_queue *q, uint64_t ticket) {
  int at = find(q, ticket);
  if (at < 0)
    return 0;
  // Replay the round on a copy: each pick sends the picked client's other
  // requests behind every client then waiting, as sq_finish will.
  sq_queue copy = *q;
  uint32_t ahead = 0;
  for (;;) {
    for (uint32_t i = 0, rejoined = 0; i < copy.waiting_count; ++i)
      if (copy.waiting[i].turn == SQ_HELD) {
        if (!rejoined++)
          ++copy.next_turn;
        copy.waiting[i].turn = copy.next_turn;
      }
    int pick = next_index(&copy);
    if (pick < 0 || copy.waiting[pick].ticket == ticket)
      return ahead;
    copy.running = copy.waiting[pick];
    remove_at(&copy, (uint32_t)pick);
    start_turn(&copy);
    ++ahead;
  }
}

int sq_abandon(sq_queue *q, uint64_t ticket, sq_result why) {
  int at = find(q, ticket);
  if (at < 0)
    return 0;
  remove_at(q, (uint32_t)at);
  if (why == SQ_TIMEOUT)
    ++q->timed_out;
  else
    ++q->cancelled;
  return 1;
}

uint64_t sq_finish(sq_queue *q, double now) {
  if (!q->running.ticket)
    return 0;
  double held = now - q->running.since;
  if (held >= 0)
    q->service_s = q->service_s > 0 ? 0.75 * q->service_s + 0.25 * held : held;
  q->idle_until = now + (q->running.yields ? 0.0 : idle_grace);
  q->running = (sq_request){0};
  // The client that ran rejoins the round behind everyone already waiting.
  for (uint32_t i = 0, rejoined = 0; i < q->waiting_count; ++i)
    if (q->waiting[i].turn == SQ_HELD) {
      if (!rejoined++)
        ++q->next_turn;
      q->waiting[i].turn = q->next_turn;
    }
  return sq_poll(q, now);
}

uint64_t sq_poll(sq_queue *q, double now) {
  if (q->running.ticket)
    return 0;
  int pick = next_index(q);
  if (pick < 0 || (q->waiting[pick].yields && now < q->idle_until))
    return 0;
  q->running = q->waiting[pick];
  int resumed = q->running.paused;
  q->running.paused = 0;
  remove_at(q, (uint32_t)pick);
  double waited = now - q->running.since;
  q->last_wait_s = waited > 0 ? waited : 0;
  if (q->last_wait_s > q->longest_wait_s)
    q->longest_wait_s = q->last_wait_s;
  q->running.since = now;
  q->running.turn = 0;
  if (!resumed)
    ++q->served;
  start_turn(q);
  return q->running.ticket;
}

int sq_should_yield(const sq_queue *q, uint64_t ticket, double now,
                    double min_slice_s) {
  if (!ticket || q->running.ticket != ticket || q->waiting_count >= SQ_MAX_WAITING)
    return 0;
  int pick = next_index(q);
  if (pick < 0)
    return 0;
  const sq_request *w = &q->waiting[pick];
  if (w->turn == SQ_HELD)
    return 0;
  if (w->model_key && q->running.model_key && w->model_key != q->running.model_key)
    return 0;
  // Do not yield while any queued request targets another model or load, so
  // pausing cannot trap an engine switch behind the yielded slice or starve it.
  if (q->running.model_key)
    for (uint32_t i = 0; i < q->waiting_count; ++i)
      if (q->waiting[i].model_key &&
          q->waiting[i].model_key != q->running.model_key)
        return 0;
  if (!q->running.yields && w->yields)
    return 0;
  if (q->running.yields && !w->yields)
    return 1;
  return min_slice_s >= 0 && (now - q->running.since) >= min_slice_s;
}

sq_result sq_yield(sq_queue *q, uint64_t ticket, double now) {
  if (!ticket || q->running.ticket != ticket || q->waiting_count >= SQ_MAX_WAITING)
    return SQ_RUN;
  sq_request y = q->running;
  y.paused = 1;
  y.since = now;
  y.turn = ++q->next_turn;
  q->waiting[q->waiting_count++] = y;
  ++q->preemptions;
  q->running = (sq_request){0};
  sq_poll(q, now);
  return SQ_WAIT;
}

void sq_set_model(sq_queue *q, uint64_t ticket, uint64_t model_key) {
  if (ticket && q->running.ticket == ticket)
    q->running.model_key = model_key;
}

uint64_t sq_skip(sq_queue *q, double now) {
  if (!q->running.ticket)
    return 0;
  double service = q->service_s;
  --q->served;
  ++q->cancelled;
  uint64_t next = sq_finish(q, now);
  q->service_s = service;
  return next;
}

uint32_t sq_retry_after(const sq_queue *q) {
  double s = ceil(q->service_s);
  return s < 1 ? 1 : s > 60 ? 60 : (uint32_t)s;
}

uint32_t sq_clients(const sq_queue *q) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < q->waiting_count; ++i) {
    uint32_t j = 0;
    while (j < i && q->waiting[j].client != q->waiting[i].client)
      ++j;
    count += j == i;
  }
  return count;
}

// FNV-1a over each part and a separator, so ("ab", "c") and ("a", "bc") differ.
static uint64_t mix(uint64_t h, const char *text) {
  for (const unsigned char *p = (const unsigned char *)(text ? text : ""); *p; ++p)
    h = (h ^ *p) * 0x100000001b3ull;
  return (h ^ 0xff) * 0x100000001b3ull;
}

// Printable ASCII only: the label goes to the log and the status endpoint.
static void put_label(char *label, size_t size, const char *prefix, const char *text) {
  if (!size)
    return;
  size_t n = (size_t)snprintf(label, size, "%s", prefix);
  if (n >= size)
    n = size - 1;
  for (const unsigned char *p = (const unsigned char *)text; *p && n + 1 < size; ++p)
    label[n++] = *p >= 0x20 && *p < 0x7f && *p != '"' && *p != '\\' ? (char)*p : '_';
  label[n] = 0;
}

uint64_t sq_client_id(const char *user, const char *authorization,
                      const char *user_agent, const char *peer, char *label,
                      size_t label_size) {
  uint64_t h = 0xcbf29ce484222325ull;
  if (user && *user) {
    put_label(label, label_size, "user:", user);
    return mix(mix(h, "user"), user);
  }
  h = mix(mix(mix(mix(h, "peer"), peer), authorization), user_agent);
  char text[SQ_LABEL];
  // Tools that differ only by token still log differently, without the token.
  uint64_t token = mix(0xcbf29ce484222325ull, authorization);
  if (authorization && *authorization)
    snprintf(text, sizeof text, "%s#%04x %s", peer && *peer ? peer : "-",
             (unsigned)(token & 0xffff), user_agent && *user_agent ? user_agent : "-");
  else
    snprintf(text, sizeof text, "%s %s", peer && *peer ? peer : "-",
             user_agent && *user_agent ? user_agent : "-");
  put_label(label, label_size, "", text);
  return h;
}

// ---- Blocking gate -------------------------------------------------------

static double mono_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int sq_gate_init(sq_gate *g, uint32_t max_waiting) {
  sq_init(&g->q, max_waiting);
  if (pthread_mutex_init(&g->mu, NULL))
    return -1;
  if (pthread_cond_init(&g->cv, NULL)) {
    pthread_mutex_destroy(&g->mu);
    return -1;
  }
  return 0;
}

void sq_gate_destroy(sq_gate *g) {
  pthread_cond_destroy(&g->cv);
  pthread_mutex_destroy(&g->mu);
}

// Waits for a broadcast or about seconds, whichever comes first. The deadline
// is on the wall clock (the portable condition clock); a clock step only
// makes one wait shorter or longer, and every duration reported is monotonic.
static void wait_for(sq_gate *g, double seconds) {
  struct timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  if (seconds < 0.001)
    seconds = 0.001;
  time_t whole = (time_t)seconds;
  t.tv_sec += whole;
  t.tv_nsec += (long)((seconds - (double)whole) * 1e9);
  if (t.tv_nsec >= 1000000000L) {
    t.tv_nsec -= 1000000000L;
    ++t.tv_sec;
  }
  pthread_cond_timedwait(&g->cv, &g->mu, &t);
}

static void describe(const sq_queue *q, double start, double now, sq_pass *pass) {
  pass->wait_s = now - start;
  pass->waiting = q->waiting_count;
  pass->running_s = q->running.ticket ? now - q->running.since : 0;
  snprintf(pass->running, sizeof pass->running, "%s", q->running.label);
}

static sq_result wait_for_turn(sq_gate *g, const sq_wait *w, uint64_t ticket,
                               double start, double now, double max_wait_s,
                               sq_pass *pass) {
  sq_result r = SQ_WAIT;
  double poll_s = w->poll_s > 0 ? w->poll_s : 0.1;
  double counted = -1;
  while (r == SQ_WAIT) {
    // The tick runs without the lock: once queued, about every poll_s, and
    // once more with the lane in hand, so a client that left while waiting
    // is noticed before its request runs.
    int turn = sq_running(&g->q, ticket);
    describe(&g->q, start, now, pass);
    // Replaying the round is quadratic in the depth: refresh it once a second.
    if (!turn && (counted < 0 || now - counted >= 1)) {
      pass->ahead = sq_ahead(&g->q, ticket);
      counted = now;
    }
    pass->turn = turn;
    if (turn)
      pass->ahead = 0;
    pthread_mutex_unlock(&g->mu);
    int gone = w->tick ? w->tick(w->context, pass) : 0;
    pthread_mutex_lock(&g->mu);
    now = mono_now();
    if (sq_running(&g->q, ticket)) {
      if (gone) {
        if (sq_skip(&g->q, now))
          pthread_cond_broadcast(&g->cv);
        r = SQ_GONE;
      } else if (turn) {
        r = SQ_RUN;
      }
      continue; // a turn that came during the tick gets its own tick
    }
    double left = max_wait_s > 0 ? max_wait_s - (now - start) : poll_s;
    if (gone || left <= 0) {
      r = gone ? SQ_GONE : SQ_TIMEOUT;
      sq_abandon(&g->q, ticket, r);
      pass->waiting = g->q.waiting_count;
      pass->retry_after_s = sq_retry_after(&g->q);
      break;
    }
    if (!g->q.running.ticket && sq_poll(&g->q, now)) {
      pthread_cond_broadcast(&g->cv);
      continue;
    }
    wait_for(g, left < poll_s ? left : poll_s);
    now = mono_now();
  }
  pass->wait_s = now - start;
  return r;
}

sq_result sq_gate_enter(sq_gate *g, const sq_wait *w, sq_pass *pass) {
  sq_pass local;
  if (!pass)
    pass = &local;
  memset(pass, 0, sizeof *pass);
  double poll_s = w->poll_s > 0 ? w->poll_s : 0.1;
  pthread_mutex_lock(&g->mu);
  double start = mono_now(), now = start;
  uint64_t ticket;
  // A very short queue timeout cannot absorb the grace interval, even
  // on an idle server. Preserve ordinary scheduling for that configuration.
  // Compare in milliseconds so the 0.45 s boundary includes one 0.1 s poll.
  int defer = w->background &&
              (w->max_wait_s <= 0 || 1000 * w->max_wait_s > 1000 * idle_grace + 1000 * poll_s);
  sq_result r = submit(&g->q, w->client, w->model_key, w->label, now, &ticket,
                       defer ? BACKGROUND_YIELDS : 0);
  pass->ticket = ticket;
  if (r == SQ_FULL) {
    pass->waiting = g->q.waiting_count;
    pass->retry_after_s = sq_retry_after(&g->q);
    pass->wait_s = now - start;
  } else if (r == SQ_WAIT) {
    r = wait_for_turn(g, w, ticket, start, now, w->max_wait_s, pass);
  }
  pthread_mutex_unlock(&g->mu);
  return r;
}

int sq_gate_should_yield(sq_gate *g, uint64_t ticket, double min_slice_s) {
  pthread_mutex_lock(&g->mu);
  int yes = sq_should_yield(&g->q, ticket, mono_now(), min_slice_s);
  pthread_mutex_unlock(&g->mu);
  return yes;
}

sq_result sq_gate_yield(sq_gate *g, const sq_wait *w, uint64_t ticket,
                        sq_pass *pass) {
  sq_pass local;
  if (!pass)
    pass = &local;
  memset(pass, 0, sizeof *pass);
  pass->ticket = ticket;
  pthread_mutex_lock(&g->mu);
  double start = mono_now();
  sq_result r = sq_yield(&g->q, ticket, start);
  if (r == SQ_WAIT) {
    pthread_cond_broadcast(&g->cv);
    // Never time out an already-started request while paused (only disconnect).
    r = wait_for_turn(g, w, ticket, start, start, 0, pass);
  }
  pthread_mutex_unlock(&g->mu);
  return r;
}

void sq_gate_set_model(sq_gate *g, uint64_t ticket, uint64_t model_key) {
  pthread_mutex_lock(&g->mu);
  sq_set_model(&g->q, ticket, model_key);
  pthread_mutex_unlock(&g->mu);
}

void sq_gate_leave(sq_gate *g) {
  pthread_mutex_lock(&g->mu);
  if (sq_finish(&g->q, mono_now()))
    pthread_cond_broadcast(&g->cv);
  pthread_mutex_unlock(&g->mu);
}

void sq_gate_stats(sq_gate *g, sq_stats *out) {
  pthread_mutex_lock(&g->mu);
  const sq_queue *q = &g->q;
  double now = mono_now();
  uint32_t paused = 0;
  for (uint32_t i = 0; i < q->waiting_count; ++i)
    paused += q->waiting[i].paused != 0;
  *out = (sq_stats){.running = q->running.ticket != 0,
                    .running_s = q->running.ticket ? now - q->running.since : 0,
                    .waiting = q->waiting_count,
                    .paused = paused,
                    .clients = sq_clients(q),
                    .max_waiting = q->max_waiting,
                    .served = q->served,
                    .rejected = q->rejected,
                    .timed_out = q->timed_out,
                    .cancelled = q->cancelled,
                    .preemptions = q->preemptions,
                    .last_wait_s = q->last_wait_s,
                    .longest_wait_s = q->longest_wait_s,
                    .service_s = q->service_s};
  snprintf(out->running_client, sizeof out->running_client, "%s", q->running.label);
  pthread_mutex_unlock(&g->mu);
}
