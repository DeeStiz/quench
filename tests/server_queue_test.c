// quench-server's generation queue (src/server_queue.c): the scheduler on an
// injected clock, the client identity, and the blocking gate under threads.
// No engine, no sockets.
#include "../src/server_queue.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

enum { A = 1, B, C, D, FIRST_NEWCOMER = 1000 };

static uint64_t submit(sq_queue *q, uint64_t client, double now, sq_result want) {
  uint64_t ticket;
  char label[16];
  snprintf(label, sizeof label, "c%llu", (unsigned long long)client);
  CHECK(sq_submit(q, client, label, now, &ticket) == want);
  CHECK((want == SQ_FULL) == (ticket == 0));
  return ticket;
}

// One client is served in arrival order, as before the queue existed.
static void test_fifo(void) {
  sq_queue q;
  sq_init(&q, 8);
  uint64_t t[5];
  t[0] = submit(&q, A, 0, SQ_RUN);
  for (int i = 1; i < 5; ++i)
    t[i] = submit(&q, A, i, SQ_WAIT);
  CHECK(sq_running(&q, t[0]) && !sq_running(&q, t[1]) && !sq_running(&q, 0));
  for (int i = 1; i < 5; ++i) {
    CHECK(sq_ahead(&q, t[i]) == (uint32_t)(i - 1));
    CHECK(sq_clients(&q) == 1);
  }
  for (int i = 1; i < 5; ++i) {
    CHECK(sq_finish(&q, 10 + i) == t[i]);
    CHECK(sq_running(&q, t[i]));
  }
  CHECK(sq_finish(&q, 20) == 0 && sq_finish(&q, 21) == 0);
  CHECK(q.served == 5 && !q.waiting_count && !q.running.ticket);
  // The lane is free again: the next request runs at once.
  submit(&q, B, 30, SQ_RUN);
}

// A burst from one client does not hold the others back: each waiting client
// gets one request per round, and the client that just ran goes last.
static void test_round_robin(void) {
  sq_queue q;
  sq_init(&q, 16);
  uint64_t a1 = submit(&q, A, 0, SQ_RUN);
  uint64_t a2 = submit(&q, A, 1, SQ_WAIT), a3 = submit(&q, A, 1, SQ_WAIT);
  uint64_t a4 = submit(&q, A, 1, SQ_WAIT), a5 = submit(&q, A, 1, SQ_WAIT);
  uint64_t b1 = submit(&q, B, 2, SQ_WAIT);
  uint64_t c1 = submit(&q, C, 3, SQ_WAIT), c2 = submit(&q, C, 3, SQ_WAIT);
  CHECK(sq_running(&q, a1) && sq_clients(&q) == 3);
  const uint64_t order[] = {b1, c1, a2, c2, a3, a4, a5};
  for (uint32_t i = 0; i < 7; ++i)
    CHECK(sq_ahead(&q, order[i]) == i);
  for (uint32_t i = 0; i < 7; ++i)
    CHECK(sq_finish(&q, 10 + i) == order[i]);
  CHECK(sq_finish(&q, 20) == 0);

  // A client that sends its next request as soon as one ends (never more
  // than one outstanding) alternates with a client that has a backlog.
  sq_init(&q, 16);
  submit(&q, A, 0, SQ_RUN);
  uint64_t b[4];
  for (int i = 0; i < 4; ++i)
    b[i] = submit(&q, B, 1, SQ_WAIT);
  CHECK(sq_finish(&q, 2) == b[0]);
  uint64_t a = submit(&q, A, 3, SQ_WAIT);
  CHECK(sq_finish(&q, 4) == a);
  CHECK(sq_finish(&q, 5) == b[1]);
  a = submit(&q, A, 6, SQ_WAIT);
  CHECK(sq_finish(&q, 7) == a);
  CHECK(sq_finish(&q, 8) == b[2] && sq_finish(&q, 9) == b[3]);

  // The running client's later request yields to a client that arrives
  // after it but before the running request ends.
  sq_init(&q, 16);
  submit(&q, A, 0, SQ_RUN);
  a = submit(&q, A, 1, SQ_WAIT);
  uint64_t late = submit(&q, B, 2, SQ_WAIT);
  CHECK(sq_ahead(&q, late) == 0 && sq_ahead(&q, a) == 1);
  CHECK(sq_finish(&q, 3) == late && sq_finish(&q, 4) == a);
}

// sq_ahead predicts the service order from any state: drive a random
// workload, and at each step replay the queue to its end on a copy.
static void test_ahead_matches_service(int mixed) {
  sq_queue q;
  sq_init(&q, 24);
  uint64_t seed = 0x9e3779b97f4a7c15ull, live[64];
  uint32_t live_count = 0;
  double now = 0;
  for (int step = 0; step < 4000; ++step) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    uint32_t roll = (uint32_t)(seed >> 33);
    now += 0.25;
    if (roll % 8 < 5) {
      uint64_t ticket;
      uint64_t client = 1 + (roll >> 3) % 5;
      sq_result r = mixed && (roll & 512)
          ? sq_defer(&q, client, "background", now, &ticket)
          : sq_submit(&q, client, "c", now, &ticket);
      CHECK(r != SQ_FULL || q.waiting_count == 24);
      if (r == SQ_WAIT)
        live[live_count++] = ticket;
    } else if (roll % 8 < 7) {
      sq_finish(&q, now);
    } else if (live_count) {
      uint32_t at = (roll >> 3) % live_count;
      // 0 when it already ran or runs now.
      sq_abandon(&q, live[at], roll & 4096 ? SQ_GONE : SQ_TIMEOUT);
      live[at] = live[--live_count];
    }
    if (mixed)
      sq_poll(&q, now);
    // Keep only the tickets still waiting (the rest ran or run now).
    for (uint32_t i = 0; i < live_count;) {
      uint32_t at = 0;
      while (at < q.waiting_count && q.waiting[at].ticket != live[i])
        ++at;
      if (at == q.waiting_count)
        live[i] = live[--live_count];
      else
        ++i;
    }
    CHECK(q.waiting_count <= 24 && live_count == q.waiting_count);
    sq_queue replay = q;
    for (uint32_t position = 0; replay.waiting_count; ++position) {
      uint64_t expected = 0;
      for (uint32_t i = 0; i < q.waiting_count; ++i)
        if (sq_ahead(&q, q.waiting[i].ticket) == position) {
          CHECK(!expected); // one request per position
          expected = q.waiting[i].ticket;
        }
      double t = now + position;
      uint64_t next = sq_finish(&replay, t);
      if (mixed && !next)
        next = sq_poll(&replay, t + 0.5);
      CHECK(expected && next == expected);
    }
  }
  CHECK(q.served > 500 && q.cancelled > 50 && q.timed_out > 50);
}

// A waiting client is served after at most the clients ahead of it when it
// joined, however many newcomers and bursts arrive afterwards.
static void test_no_starvation(void) {
  for (uint32_t ahead = 0; ahead <= 6; ++ahead) {
    sq_queue q;
    sq_init(&q, SQ_MAX_WAITING);
    double now = 0;
    submit(&q, A, now, SQ_RUN);
    for (uint32_t i = 0; i < 5; ++i)
      submit(&q, A, now, SQ_WAIT); // the running client's burst
    for (uint32_t i = 0; i < ahead; ++i)
      for (int k = 0; k < 3; ++k)
        submit(&q, 10 + i, now, SQ_WAIT); // clients already waiting, with backlogs
    uint64_t victim = submit(&q, D, now, SQ_WAIT);
    CHECK(sq_ahead(&q, victim) == ahead);
    uint64_t newcomer = FIRST_NEWCOMER;
    uint32_t grants = 0;
    for (;;) {
      // Every step: three new clients and more of the hog's requests.
      for (int k = 0; k < 3 && q.waiting_count < q.max_waiting; ++k)
        submit(&q, newcomer++, now, SQ_WAIT);
      if (q.waiting_count < q.max_waiting)
        submit(&q, A, now, SQ_WAIT);
      now += 1;
      if (sq_finish(&q, now) == victim)
        break;
      CHECK(++grants <= ahead);
    }
    CHECK(grants == ahead);
  }
}

static void test_limits(void) {
  sq_queue q;
  sq_init(&q, 2);
  uint64_t a = submit(&q, A, 0, SQ_RUN);
  uint64_t b = submit(&q, B, 1, SQ_WAIT), c = submit(&q, C, 2, SQ_WAIT);
  submit(&q, D, 3, SQ_FULL);
  submit(&q, A, 3, SQ_FULL);
  CHECK(q.rejected == 2 && q.waiting_count == 2);
  CHECK(sq_finish(&q, 4) == b); // room for one more
  uint64_t d = submit(&q, D, 5, SQ_WAIT);
  submit(&q, D, 5, SQ_FULL);
  CHECK(sq_finish(&q, 6) == c && sq_finish(&q, 7) == d && sq_finish(&q, 8) == 0);
  CHECK(q.served == 4 && q.rejected == 3 && sq_running(&q, a) == 0);

  // Depth 0: a request runs at once or is refused.
  sq_init(&q, 0);
  submit(&q, A, 0, SQ_RUN);
  submit(&q, B, 1, SQ_FULL);
  CHECK(sq_finish(&q, 2) == 0);
  submit(&q, B, 3, SQ_RUN);

  // The depth is clamped to what the fixed table holds.
  sq_init(&q, 1u << 30);
  CHECK(q.max_waiting == SQ_MAX_WAITING);
  submit(&q, A, 0, SQ_RUN);
  for (uint32_t i = 0; i < SQ_MAX_WAITING; ++i)
    submit(&q, 100 + i % 7, 1, SQ_WAIT);
  submit(&q, B, 2, SQ_FULL);
  for (uint32_t i = 0; i < SQ_MAX_WAITING; ++i)
    CHECK(sq_finish(&q, 3) != 0);
  CHECK(sq_finish(&q, 4) == 0);
}

// A queued request that is cancelled or times out never runs, and the rest
// keep their order.
static void test_abandon(void) {
  sq_queue q;
  sq_init(&q, 8);
  uint64_t a1 = submit(&q, A, 0, SQ_RUN);
  uint64_t b1 = submit(&q, B, 1, SQ_WAIT), c1 = submit(&q, C, 2, SQ_WAIT);
  uint64_t b2 = submit(&q, B, 3, SQ_WAIT), d1 = submit(&q, D, 4, SQ_WAIT);
  CHECK(sq_abandon(&q, c1, SQ_GONE) == 1 && sq_abandon(&q, c1, SQ_GONE) == 0);
  CHECK(sq_abandon(&q, b1, SQ_TIMEOUT) == 1);
  CHECK(sq_abandon(&q, a1, SQ_GONE) == 0 && sq_running(&q, a1)); // it holds the lane
  CHECK(sq_abandon(&q, 0, SQ_GONE) == 0 && sq_abandon(&q, 999, SQ_GONE) == 0);
  CHECK(q.cancelled == 1 && q.timed_out == 1 && q.waiting_count == 2);
  CHECK(sq_ahead(&q, b2) == 0 && sq_ahead(&q, d1) == 1 && sq_ahead(&q, c1) == 0);
  CHECK(sq_finish(&q, 5) == b2 && sq_finish(&q, 6) == d1 && sq_finish(&q, 7) == 0);
  CHECK(q.served == 3);
  // The last waiter leaving frees nothing early: the lane is still held.
  sq_init(&q, 8);
  submit(&q, A, 0, SQ_RUN);
  b1 = submit(&q, B, 1, SQ_WAIT);
  CHECK(sq_abandon(&q, b1, SQ_GONE) == 1 && q.running.ticket && !q.waiting_count);
  submit(&q, C, 2, SQ_WAIT);
}

static void test_times(void) {
  sq_queue q;
  sq_init(&q, 8);
  CHECK(sq_retry_after(&q) == 1);
  submit(&q, A, 100, SQ_RUN);
  CHECK(q.last_wait_s == 0);
  uint64_t b = submit(&q, B, 101, SQ_WAIT), c = submit(&q, C, 103, SQ_WAIT);
  CHECK(sq_finish(&q, 108) == b);
  CHECK(q.last_wait_s == 7 && q.longest_wait_s == 7 && q.service_s == 8);
  CHECK(q.running.since == 108 && sq_retry_after(&q) == 8);
  CHECK(sq_finish(&q, 112) == c);
  CHECK(q.last_wait_s == 9 && q.longest_wait_s == 9 && q.service_s == 7); // 0.75 * 8 + 0.25 * 4
  CHECK(sq_finish(&q, 512) == 0 && sq_retry_after(&q) == 60);
  submit(&q, A, 600, SQ_RUN);
  CHECK(q.last_wait_s == 0 && q.longest_wait_s == 9);
  CHECK(sq_finish(&q, 600.25) == 0 && sq_retry_after(&q) > 1);
  // A request that gives its turn up unrun is cancelled, not served, and
  // its instant on the lane does not shorten the retry advice.
  sq_init(&q, 8);
  submit(&q, A, 0, SQ_RUN);
  b = submit(&q, B, 1, SQ_WAIT);
  c = submit(&q, C, 2, SQ_WAIT);
  CHECK(sq_finish(&q, 10) == b && q.service_s == 10 && q.served == 2);
  CHECK(sq_skip(&q, 10.5) == c && sq_running(&q, c));
  CHECK(q.service_s == 10 && q.served == 2 && q.cancelled == 1 && q.last_wait_s == 8.5);
  CHECK(sq_skip(&q, 11) == 0 && q.served == 1 && q.cancelled == 2 && !q.running.ticket);
  CHECK(sq_skip(&q, 12) == 0 && q.served == 1 && q.cancelled == 2);
}

static void test_client_id(void) {
  char label[SQ_LABEL], other[SQ_LABEL];
  const char *peer = "127.0.0.1";
  uint64_t opencode = sq_client_id(NULL, "Bearer unused", "opencode/2.5.1", peer, label, sizeof label);
  CHECK(!strcmp(label + strcspn(label, " "), " opencode/2.5.1") && !strstr(label, "unused"));
  CHECK(opencode == sq_client_id("", "Bearer unused", "opencode/2.5.1", peer, other, sizeof other));
  CHECK(!strcmp(label, other));
  // Another tool, another token or another machine is another client.
  CHECK(opencode != sq_client_id(NULL, "Bearer unused", "codex_cli_rs/0.80", peer, label, sizeof label));
  CHECK(opencode != sq_client_id(NULL, "Bearer other", "opencode/2.5.1", peer, label, sizeof label));
  CHECK(strcmp(label, other) && !strstr(label, "other"));
  CHECK(opencode != sq_client_id(NULL, "Bearer unused", "opencode/2.5.1", "10.0.0.2", label, sizeof label));
  CHECK(opencode != sq_client_id(NULL, NULL, "opencode/2.5.1", peer, label, sizeof label));
  CHECK(!strcmp(label, "127.0.0.1 opencode/2.5.1"));
  // The parts do not run together.
  CHECK(sq_client_id(NULL, "ab", "c", peer, label, sizeof label) !=
        sq_client_id(NULL, "a", "bc", peer, label, sizeof label));
  // "user" names the client whatever sent the request.
  uint64_t user = sq_client_id("batch-7", "Bearer unused", "opencode/2.5.1", peer, label, sizeof label);
  CHECK(!strcmp(label, "user:batch-7") && user != opencode);
  CHECK(user == sq_client_id("batch-7", NULL, "curl/8.7.1", "10.0.0.2", label, sizeof label));
  CHECK(user != sq_client_id("batch-8", NULL, "curl/8.7.1", "10.0.0.2", label, sizeof label));
  // Nothing known: one shared client, and a printable label.
  CHECK(sq_client_id(NULL, NULL, NULL, NULL, label, sizeof label) ==
        sq_client_id("", "", "", "", other, sizeof other));
  CHECK(!strcmp(label, "- -"));
  sq_client_id("tab\there \"quoted\" \xc3\xa9", NULL, NULL, NULL, label, sizeof label);
  CHECK(!strcmp(label, "user:tab_here _quoted_ __"));
  char tiny[8];
  sq_client_id("a-long-user-name", NULL, NULL, NULL, tiny, sizeof tiny);
  CHECK(!strcmp(tiny, "user:a-"));

  // The burst that motivated the queue, on real identities: one tool sends
  // eight requests (separate conversations, one identity), then another
  // tool sends one, which runs as soon as the request in progress ends.
  sq_queue q;
  sq_init(&q, 64);
  uint64_t codex = sq_client_id(NULL, "Bearer unused", "codex_cli_rs/0.80", peer, label, sizeof label);
  uint64_t ticket, first = 0, short_one;
  CHECK(sq_submit(&q, opencode, "opencode", 0, &ticket) == SQ_RUN);
  for (int i = 0; i < 7; ++i) {
    CHECK(sq_submit(&q, opencode, "opencode", 0, &ticket) == SQ_WAIT);
    if (!first)
      first = ticket;
  }
  CHECK(sq_submit(&q, codex, "codex", 1, &short_one) == SQ_WAIT);
  CHECK(sq_ahead(&q, short_one) == 0 && sq_ahead(&q, first) == 1);
  CHECK(sq_finish(&q, 2) == short_one && sq_finish(&q, 3) == first);
}

// ---- The gate under threads ----------------------------------------------

static void nap(void) {
  struct timespec t = {.tv_nsec = 1000000};
  nanosleep(&t, NULL);
}

static double clock_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void until_waiting(sq_gate *g, uint32_t count) {
  double deadline = clock_s() + 30;
  for (;;) {
    sq_stats s;
    sq_gate_stats(g, &s);
    if (s.waiting == count)
      return;
    CHECK(clock_s() < deadline);
    nap();
  }
}

typedef struct {
  sq_gate *gate;
  uint64_t client;
  int name;
  double max_wait_s;
  int background;
  int leave_after;   // tick: the client leaves on this call (0: never)
  int leave_at_turn; // tick: the client leaves when its turn comes
  // Results.
  sq_result result;
  sq_pass pass;
  int ticks, first_ahead, last_ahead;
  double first_running_s;
} fake_client;

static pthread_mutex_t order_mu = PTHREAD_MUTEX_INITIALIZER;
static int order[64], order_count;

static int fake_tick(void *context, const sq_pass *state) {
  fake_client *c = context;
  if (!c->ticks++) {
    c->first_ahead = (int)state->ahead;
    c->first_running_s = state->running_s;
  }
  c->last_ahead = (int)state->ahead;
  if (c->leave_after && c->ticks >= c->leave_after)
    return 1;
  return c->leave_at_turn && state->turn;
}

static void *fake_request(void *context) {
  fake_client *c = context;
  char label[16];
  snprintf(label, sizeof label, "client-%d", c->name);
  sq_wait w = {.background = c->background, .client = c->client, .label = label, .max_wait_s = c->max_wait_s,
               .poll_s = 0.005, .tick = fake_tick, .context = c};
  c->result = sq_gate_enter(c->gate, &w, &c->pass);
  if (c->result != SQ_RUN)
    return NULL;
  pthread_mutex_lock(&order_mu);
  order[order_count++] = c->name;
  pthread_mutex_unlock(&order_mu);
  // "Generate": hold the lane long enough that a wrong grant would interleave.
  sq_stats s;
  sq_gate_stats(c->gate, &s);
  CHECK(s.running && !strcmp(s.running_client, label));
  nap();
  sq_gate_leave(c->gate);
  return NULL;
}

// Several clients at once: the lane serves them in round-robin order, one at
// a time, and each learns how long it waited.
static void test_gate_order(void) {
  sq_gate g;
  CHECK(sq_gate_init(&g, 16) == 0);
  sq_wait holder = {.client = A, .label = "holder"};
  sq_pass pass;
  CHECK(sq_gate_enter(&g, &holder, &pass) == SQ_RUN && pass.wait_s == 0);
  // Arrivals: A A A (the holder's client), B, C C, B, D.
  const uint64_t who[] = {A, A, A, B, C, C, B, D};
  const int expected[] = {3, 4, 7, 0, 6, 5, 1, 2}; // B C D A B C A A by index
  enum { N = 8 };
  fake_client clients[N] = {0};
  pthread_t threads[N];
  for (int i = 0; i < N; ++i) {
    clients[i] = (fake_client){.gate = &g, .client = who[i], .name = i};
    CHECK(!pthread_create(&threads[i], NULL, fake_request, &clients[i]));
    until_waiting(&g, (uint32_t)i + 1);
  }
  sq_stats s;
  sq_gate_stats(&g, &s);
  CHECK(s.running && s.waiting == N && s.clients == 4 && s.max_waiting == 16);
  CHECK(!strcmp(s.running_client, "holder") && s.served == 1);
  order_count = 0;
  nap();
  sq_gate_leave(&g);
  for (int i = 0; i < N; ++i)
    CHECK(!pthread_join(threads[i], NULL));
  CHECK(order_count == N);
  for (int i = 0; i < N; ++i) {
    CHECK(order[i] == expected[i]);
    const fake_client *c = &clients[expected[i]];
    CHECK(c->result == SQ_RUN && c->pass.wait_s > 0 && c->ticks >= 2);
    CHECK(c->last_ahead == 0 && c->first_running_s >= 0);
  }
  // What each was told on arrival was its place among those then waiting.
  const int on_arrival[] = {0, 1, 2, 0, 1, 3, 3, 2};
  for (int i = 0; i < N; ++i)
    CHECK(clients[i].first_ahead == on_arrival[i]);
  sq_gate_stats(&g, &s);
  CHECK(!s.running && !s.waiting && s.served == N + 1 && !s.cancelled && !s.timed_out);
  CHECK(s.longest_wait_s > 0 && s.service_s > 0 && s.running_client[0] == 0);
  sq_gate_destroy(&g);
}

// Depth and wait limits, and a client that leaves while queued or just as
// its turn comes: none of them runs, and the lane goes to the next request.
static void test_gate_limits(void) {
  sq_gate g;
  CHECK(sq_gate_init(&g, 3) == 0);
  sq_wait holder = {.client = A, .label = "holder"};
  CHECK(sq_gate_enter(&g, &holder, NULL) == SQ_RUN);
  fake_client timeout = {.gate = &g, .client = B, .name = 0, .max_wait_s = 0.05};
  fake_client leaver = {.gate = &g, .client = C, .name = 1, .leave_after = 3};
  fake_client at_turn = {.gate = &g, .client = D, .name = 2, .leave_at_turn = 1};
  fake_client second = {.gate = &g, .client = B, .name = 3};
  fake_client third = {.gate = &g, .client = C, .name = 4};
  pthread_t threads[5];
  order_count = 0;
  double began = clock_s();
  CHECK(!pthread_create(&threads[0], NULL, fake_request, &timeout));
  CHECK(!pthread_create(&threads[1], NULL, fake_request, &leaver));
  CHECK(!pthread_join(threads[0], NULL) && !pthread_join(threads[1], NULL));
  CHECK(timeout.result == SQ_TIMEOUT && timeout.pass.wait_s >= 0.05);
  CHECK(timeout.pass.retry_after_s >= 1 && clock_s() - began < 20);
  CHECK(leaver.result == SQ_GONE && leaver.ticks == 3 && !order_count);
  sq_stats s;
  sq_gate_stats(&g, &s);
  CHECK(s.running && !s.waiting && s.timed_out == 1 && s.cancelled == 1 && s.served == 1);
  double age = s.running_s;
  nap();
  sq_gate_stats(&g, &s);
  CHECK(s.running_s > age);

  CHECK(!pthread_create(&threads[2], NULL, fake_request, &at_turn));
  until_waiting(&g, 1);
  CHECK(!pthread_create(&threads[3], NULL, fake_request, &second));
  until_waiting(&g, 2);
  CHECK(!pthread_create(&threads[4], NULL, fake_request, &third));
  until_waiting(&g, 3);
  // Full: one more is refused at once, without a tick, and told when to retry.
  fake_client refused = {.gate = &g, .client = D, .name = 5};
  began = clock_s();
  fake_request(&refused);
  CHECK(refused.result == SQ_FULL && !refused.ticks && clock_s() - began < 5);
  CHECK(refused.pass.retry_after_s >= 1 && refused.pass.waiting == 3);
  sq_gate_leave(&g);
  for (int i = 2; i < 5; ++i)
    CHECK(!pthread_join(threads[i], NULL));
  // The request whose client had left got its turn, gave it up unrun, and
  // the two behind it ran in order.
  CHECK(at_turn.result == SQ_GONE && at_turn.ticks >= 2);
  CHECK(order_count == 2 && order[0] == 3 && order[1] == 4);
  CHECK(second.result == SQ_RUN && third.result == SQ_RUN);
  sq_gate_stats(&g, &s);
  CHECK(!s.running && !s.waiting && s.served == 3 && s.cancelled == 2);
  CHECK(s.timed_out == 1 && s.rejected == 1);
  // The lane is free: a new request runs without waiting or ticking.
  fake_client after = {.gate = &g, .client = D, .name = 6};
  fake_request(&after);
  CHECK(after.result == SQ_RUN && !after.ticks && after.pass.wait_s == 0);
  sq_gate_destroy(&g);
}

static void test_background(void) {
  sq_queue q;
  uint64_t a, b, c;
  sq_init(&q, 0);
  CHECK(sq_defer(&q, A, "title", 0, &a) == SQ_RUN);
  CHECK(!sq_finish(&q, 1));

  sq_init(&q, 2);
  CHECK(sq_defer(&q, A, "title", 0, &a) == SQ_WAIT);
  CHECK(!sq_poll(&q, 0.25));
  uint64_t first = submit(&q, A, 0.26, SQ_RUN);
  CHECK(sq_defer(&q, A, "checkpoint", 0.27, &b) == SQ_WAIT);
  CHECK(sq_defer(&q, A, "extra", 0.28, &c) == SQ_FULL);
  CHECK(sq_running(&q, first) && !sq_finish(&q, 11.0));
  CHECK(!sq_poll(&q, 11.1));
  uint64_t tool = submit(&q, A, 11.2, SQ_RUN);
  CHECK(sq_running(&q, tool) && !sq_finish(&q, 12.0));
  CHECK(sq_poll(&q, 12.5) == a && sq_finish(&q, 13) == b);
  CHECK(!sq_finish(&q, 14) && q.served == 4 && q.rejected == 1);
  CHECK(q.longest_wait_s > 12);

  sq_init(&q, 4);
  submit(&q, B, 0, SQ_RUN);
  CHECK(sq_defer(&q, A, "checkpoint", 0.1, &a) == SQ_WAIT);
  b = submit(&q, B, 0.2, SQ_WAIT);
  c = submit(&q, C, 0.3, SQ_WAIT);
  CHECK(sq_ahead(&q, a) == 2 && sq_ahead(&q, b) == 1);
  CHECK(sq_finish(&q, 1) == c && sq_finish(&q, 2) == b);
  CHECK(!sq_finish(&q, 3) && sq_abandon(&q, a, SQ_GONE));
  CHECK(!sq_poll(&q, 4) && q.cancelled == 1);

  sq_init(&q, 4);
  CHECK(sq_defer(&q, A, "title", 0, &a) == SQ_WAIT);
  for (int n = 0; n < 16; ++n) {
    submit(&q, A, n, SQ_RUN);
    CHECK(sq_finish(&q, n + 1) == (n == 15 ? a : 0));
  }
  CHECK(sq_running(&q, a) && !sq_finish(&q, 20));
}

static void test_background_gate(void) {
  order_count = 0;
  sq_gate g;
  CHECK(!sq_gate_init(&g, 3));
  sq_wait holder = {.client = A, .label = "holder"};
  CHECK(sq_gate_enter(&g, &holder, NULL) == SQ_RUN);
  fake_client title = {.gate = &g, .client = A, .name = 1, .background = 1};
  fake_client tool = {.gate = &g, .client = A, .name = 2};
  pthread_t bg, fg;
  CHECK(!pthread_create(&bg, NULL, fake_request, &title));
  until_waiting(&g, 1);
  CHECK(!pthread_create(&fg, NULL, fake_request, &tool));
  until_waiting(&g, 2);
  sq_gate_leave(&g);
  CHECK(!pthread_join(fg, NULL));
  CHECK(!pthread_join(bg, NULL));
  CHECK(order_count == 2 && order[0] == 2 && order[1] == 1);
  CHECK(title.result == SQ_RUN && title.pass.wait_s >= 0.35 && title.ticks > 1);
  CHECK(tool.result == SQ_RUN);
  holder.background = 1;
  holder.max_wait_s = 0.45;
  CHECK(sq_gate_enter(&g, &holder, NULL) == SQ_RUN);
  sq_gate_leave(&g);
  fake_client leaver = {.gate = &g, .client = B, .background = 1, .leave_after = 2};
  fake_request(&leaver);
  CHECK(leaver.result == SQ_GONE);
  sq_stats stats;
  sq_gate_stats(&g, &stats);
  CHECK(!stats.running && !stats.waiting && stats.served == 4 && stats.cancelled == 1);
  sq_gate_destroy(&g);
}

typedef struct {
  sq_gate *g;
  sq_result r;
} other_ctx;

static void *run_other_model(void *p) {
  other_ctx *c = p;
  sq_wait ow = {.client = C, .model_key = 2, .label = "other", .poll_s = 0.02};
  c->r = sq_gate_enter(c->g, &ow, NULL);
  order[order_count++] = 2;
  sq_gate_leave(c->g);
  return NULL;
}

static void test_preemption(void) {
  sq_queue q;
  sq_init(&q, 8);
  uint64_t a1, a2, b1, c1;
  CHECK(sq_submit(&q, A, "a1", 0.0, &a1) == SQ_RUN);
  sq_set_model(&q, a1, 1);
  // No waiter -> never yield.
  CHECK(!sq_should_yield(&q, a1, 10.0, 0.5));
  // Same-client waiter (SQ_HELD) -> never yield.
  CHECK(sq_submit(&q, A, "a2", 0.1, &a2) == SQ_WAIT);
  CHECK(!sq_should_yield(&q, a1, 10.0, 0.5));
  // Other-client waiter on same model -> wait until min_slice_s.
  CHECK(sq_submit(&q, B, "b1", 0.2, &b1) == SQ_WAIT);
  CHECK(!sq_should_yield(&q, a1, 0.4, 0.5));
  CHECK(sq_should_yield(&q, a1, 0.5, 0.5));
  // Different model waiter -> do not preempt.
  sq_set_model(&q, a1, 1);
  q.waiting[1].model_key = 2;
  CHECK(!sq_should_yield(&q, a1, 10.0, 0.5));
  q.waiting[1].model_key = 1;
  // Different model waiter queued behind same-model waiter -> do not preempt.
  CHECK(sq_submit(&q, C, "c_other", 0.5, &c1) == SQ_WAIT);
  q.waiting[2].model_key = 2;
  CHECK(!sq_should_yield(&q, a1, 10.0, 0.5));
  CHECK(sq_abandon(&q, c1, SQ_GONE));
  // Yield hands lane to B without double-counting served; A resumes before A's held a2.
  CHECK(sq_yield(&q, a1, 0.5) == SQ_WAIT);
  CHECK(sq_running(&q, b1) && q.preemptions == 1 && q.served == 2);
  // Cross-model request from another client arriving while A is paused waits
  // behind A, even if foreground.
  uint64_t other = 0;
  CHECK(sq_submit(&q, C + 1, "other", 0.55, &other) == SQ_WAIT);
  q.waiting[q.waiting_count - 1].model_key = 2;
  // Same-model C arrives while A is paused and B is running.
  CHECK(sq_submit(&q, C, "c1", 0.6, &c1) == SQ_WAIT);
  // B finishes -> paused A resumes before other and C.
  CHECK(sq_finish(&q, 0.7) == a1);
  CHECK(sq_running(&q, a1) && q.served == 2);
  CHECK(sq_finish(&q, 1.0) == other);
  CHECK(sq_finish(&q, 1.1) == c1);
  CHECK(sq_finish(&q, 1.2) == a2);
  CHECK(sq_finish(&q, 1.3) == 0 && q.served == 5);

  // Background request yields immediately to foreground waiter.
  sq_init(&q, 8);
  uint64_t bg, fg;
  CHECK(sq_defer(&q, A, "bg", 0.0, &bg) == SQ_WAIT);
  q.waiting[0].model_key = 1;
  CHECK(sq_poll(&q, 0.4) == bg && sq_running(&q, bg));
  CHECK(sq_submit(&q, B, "fg", 0.41, &fg) == SQ_WAIT);
  q.waiting[0].model_key = 1;
  CHECK(sq_should_yield(&q, bg, 0.41, 5.0));
  CHECK(sq_yield(&q, bg, 0.41) == SQ_WAIT);
  CHECK(sq_running(&q, fg) && q.preemptions == 1);
  CHECK(sq_finish(&q, 0.5) == 0); // idle grace holds paused bg briefly
  CHECK(sq_poll(&q, 0.9) == bg && q.served == 2);
  CHECK(sq_finish(&q, 1.0) == 0);

  // Idle-grace admission via sq_gate_enter must not admit another model ahead
  // of a paused background request.
  {
    sq_gate g2;
    CHECK(!sq_gate_init(&g2, 4));
    uint64_t gbg, gfg;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double t0 = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    pthread_mutex_lock(&g2.mu);
    CHECK(sq_defer(&g2.q, A, "bg", t0 - 1.0, &gbg) == SQ_WAIT);
    g2.q.waiting[0].model_key = 1;
    CHECK(sq_poll(&g2.q, t0) == gbg);
    CHECK(sq_submit(&g2.q, B, "fg", t0, &gfg) == SQ_WAIT);
    g2.q.waiting[0].model_key = 1;
    CHECK(sq_yield(&g2.q, gbg, t0) == SQ_WAIT);
    CHECK(sq_finish(&g2.q, t0) == 0);
    g2.q.idle_until = t0 + 5.0; // keep bg in idle grace until test resumes it
    pthread_mutex_unlock(&g2.mu);

    order_count = 0;
    other_ctx ctx = {.g = &g2};
    pthread_t to;
    CHECK(!pthread_create(&to, NULL, run_other_model, &ctx));
    until_waiting(&g2, 2);
    pthread_mutex_lock(&g2.mu);
    CHECK(!g2.q.running.ticket); // other model stayed queued behind paused bg
    CHECK(sq_poll(&g2.q, t0 + 6.0) == gbg);
    order[order_count++] = 1;
    pthread_mutex_unlock(&g2.mu);
    sq_gate_leave(&g2);
    CHECK(!pthread_join(to, NULL));
    CHECK(ctx.r == SQ_RUN && order_count == 2 && order[0] == 1 && order[1] == 2);
    sq_gate_destroy(&g2);
  }

  // Foreground request never yields to background waiter.
  sq_init(&q, 8);
  CHECK(sq_submit(&q, A, "fg", 0.0, &fg) == SQ_RUN);
  CHECK(sq_defer(&q, B, "bg", 0.1, &bg) == SQ_WAIT);
  CHECK(!sq_should_yield(&q, fg, 10.0, 0.0));
  CHECK(sq_finish(&q, 10.0) == 0);

  // Gate yield / resume + disconnect while paused.
  sq_gate g;
  CHECK(!sq_gate_init(&g, 4));
  sq_wait hw = {.client = A, .model_key = 1, .label = "a"};
  sq_pass hp;
  CHECK(sq_gate_enter(&g, &hw, &hp) == SQ_RUN);
  CHECK(sq_gate_should_yield(&g, hp.ticket, 0.0) == 0);
  fake_client waiter = {.gate = &g, .client = B, .name = 9};
  order_count = 0;
  pthread_t tb;
  CHECK(!pthread_create(&tb, NULL, fake_request, &waiter));
  until_waiting(&g, 1);
  CHECK(sq_gate_should_yield(&g, hp.ticket, 0.0) == 1);
  sq_pass yp;
  CHECK(sq_gate_yield(&g, &hw, hp.ticket, &yp) == SQ_RUN);
  CHECK(!pthread_join(tb, NULL));
  CHECK(waiter.result == SQ_RUN && order_count == 1 && order[0] == 9);
  sq_gate_leave(&g);
  sq_stats st;
  sq_gate_stats(&g, &st);
  CHECK(st.preemptions == 1 && st.paused == 0 && st.served == 2 && !st.running);
  sq_gate_destroy(&g);
}

int main(void) {
  test_background();
  test_preemption();
  test_fifo();
  test_round_robin();
  test_ahead_matches_service(0);
  test_ahead_matches_service(1);
  test_no_starvation();
  test_limits();
  test_abandon();
  test_times();
  test_client_id();
  test_gate_order();
  test_gate_limits();
  test_background_gate();
  puts("server queue: FIFO per client, round-robin across clients, limits, cancellation and the gate passed");
  return 0;
}
