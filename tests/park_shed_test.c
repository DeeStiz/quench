// Memory-pressure shedding with no model and no GPU: the selection policy
// (src/park_shed.h), a fake adapter that sheds through qd_adapter_ops, and the
// server's scheduling (src/server_memory.c) against a fake engine lane.
#include "../src/adapter.h"
#include "../src/park_shed.h"
#include "../src/server_memory.h"

#include <assert.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint32_t select_n(int level, const qd_shed_entry *e, uint32_t n, uint32_t *drop) {
  return qd_shed_select(level, e, n, drop);
}

static void policy(void) {
  uint32_t drop[8];
  qd_shed_entry four[] = {{10, 4}, {10, 1}, {10, 3}, {10, 2}};
  assert(select_n(QD_SHED_NONE, four, 4, drop) == 0);
  assert(select_n(QD_SHED_WARN, four, 0, drop) == 0);
  // A warning keeps at most half of the bytes, least recent first.
  assert(select_n(QD_SHED_WARN, four, 4, drop) == 2 && drop[0] == 1 && drop[1] == 3);
  // Critical drops all of them, least recent first.
  assert(select_n(QD_SHED_CRITICAL, four, 4, drop) == 4 && drop[0] == 1 && drop[1] == 3 &&
         drop[2] == 2 && drop[3] == 0);
  // One conversation goes even when it alone is more than half.
  qd_shed_entry one[] = {{100, 7}};
  assert(select_n(QD_SHED_WARN, one, 1, drop) == 1 && drop[0] == 0);
  // Small old entries go until the bytes are at most half: 1+1+1 of 103 is
  // not enough, the large recent entry goes too.
  qd_shed_entry skew[] = {{100, 9}, {1, 1}, {1, 2}, {1, 3}};
  assert(select_n(QD_SHED_WARN, skew, 4, drop) == 4 && drop[3] == 0);
  // A large old entry alone satisfies a warning.
  qd_shed_entry big_old[] = {{1, 5}, {100, 1}, {1, 6}};
  assert(select_n(QD_SHED_WARN, big_old, 3, drop) == 1 && drop[0] == 1);
  // Equal ticks keep index order.
  qd_shed_entry tie[] = {{5, 1}, {5, 1}, {5, 0}};
  assert(select_n(QD_SHED_CRITICAL, tie, 3, drop) == 3 && drop[0] == 2 && drop[1] == 0 &&
         drop[2] == 1);
  assert(!strcmp(qd_shed_name(QD_SHED_WARN), "warning") &&
         !strcmp(qd_shed_name(QD_SHED_CRITICAL), "critical"));
}

// ---- A fake adapter with a live conversation and parked ones --------------

typedef struct {
  int live; // the in-device conversation: never shed
  uint32_t count;
  qd_shed_entry parked[8];
  uint32_t ids[8]; // a name per parked conversation
} fake_engine;

static uint32_t fake_shed(qd_adapter *a, int level, uint64_t *freed) {
  fake_engine *e = (fake_engine *)a;
  uint32_t drop[8], k = qd_shed_select(level, e->parked, e->count, drop);
  uint8_t gone[8] = {0};
  uint64_t bytes = 0;
  for (uint32_t j = 0; j < k; ++j)
    gone[drop[j]] = 1;
  uint32_t kept = 0;
  for (uint32_t i = 0; i < e->count; ++i) {
    if (gone[i]) {
      bytes += e->parked[i].bytes;
      continue;
    }
    e->parked[kept] = e->parked[i];
    e->ids[kept++] = e->ids[i];
  }
  e->count = kept;
  if (freed)
    *freed = bytes;
  return k;
}

static void fake_adapter(void) {
  const qd_adapter_ops ops = {.name = "fake", .shed_parked = fake_shed};
  const qd_adapter_ops none = {.name = "no parking"};
  fake_engine e = {.live = 1, .count = 5,
                   .parked = {{4, 50}, {4, 10}, {4, 40}, {4, 20}, {4, 30}},
                   .ids = {'e', 'a', 'd', 'b', 'c'}};
  uint64_t freed = 0;
  // 20 bytes, keep at most 10: the three least recent go.
  assert(ops.shed_parked((qd_adapter *)&e, QD_SHED_WARN, &freed) == 3 && freed == 12);
  assert(e.count == 2 && e.ids[0] == 'e' && e.ids[1] == 'd' && e.live);
  assert(ops.shed_parked((qd_adapter *)&e, QD_SHED_WARN, &freed) == 1 && e.ids[0] == 'e');
  assert(ops.shed_parked((qd_adapter *)&e, QD_SHED_CRITICAL, &freed) == 1 && freed == 4);
  assert(e.count == 0 && e.live);
  assert(ops.shed_parked((qd_adapter *)&e, QD_SHED_CRITICAL, &freed) == 0 && freed == 0);
  // qd_engine_shed_parked returns 0 when the family has no hook.
  assert(!none.shed_parked);
}

// ---- The server's scheduling against a fake lane --------------------------

typedef struct {
  int held;    // someone holds the engine lane
  int running; // a request's GPU work is in progress
  int sheds, last_level, bad;
} fake_server;

static int try_lock(void *context) {
  fake_server *s = context;
  if (s->held)
    return 0;
  s->held = 1;
  return 1;
}

static void unlock(void *context) { ((fake_server *)context)->held = 0; }

static void shed(void *context, int level) {
  fake_server *s = context;
  s->bad |= !s->held || s->running; // never outside the lane or during a request
  s->sheds++;
  s->last_level = level;
}

static void scheduling(void) {
  fake_server s = {0};
  qsm_monitor m;
  qsm_init(&m, &(qsm_hooks){try_lock, unlock, shed, &s});
  // Idle: the event sheds at once and gives the lane back.
  assert(qsm_signal(&m, QD_SHED_WARN) == 1 && s.sheds == 1 && s.last_level == QD_SHED_WARN &&
         !s.held);
  assert(qsm_signal(&m, QD_SHED_NONE) == 0 && s.sheds == 1);
  assert(qsm_drain(&m) == 0 && qsm_retry(&m) == 0);
  // A request holds the lane: events wait, and the highest level wins.
  s.held = s.running = 1;
  assert(qsm_signal(&m, QD_SHED_WARN) == 0 && qsm_signal(&m, QD_SHED_CRITICAL) == 0 &&
         qsm_signal(&m, QD_SHED_WARN) == 0 && s.sheds == 1);
  assert(atomic_load(&m.deferred) == 3 && atomic_load(&m.pending) == QD_SHED_CRITICAL);
  // The request's GPU work ends; it drains before giving the lane back.
  s.running = 0;
  assert(qsm_drain(&m) == 1 && s.sheds == 2 && s.last_level == QD_SHED_CRITICAL);
  assert(qsm_drain(&m) == 0);
  s.held = 0;
  assert(qsm_retry(&m) == 0 && s.sheds == 2);
  // An event between the drain and the release is caught by the retry.
  s.held = 1;
  assert(qsm_drain(&m) == 0);
  assert(qsm_signal(&m, QD_SHED_WARN) == 0);
  s.held = 0;
  assert(qsm_retry(&m) == 1 && s.sheds == 3 && !s.held);
  assert(!s.bad && atomic_load(&m.events) == 5 && atomic_load(&m.sheds) == 3);
}

// The platform source: on macOS SIGUSR2 and SIGUSR1 simulate events.
static void platform(void) {
  fake_server s = {0};
  qsm_monitor m;
  qsm_init(&m, &(qsm_hooks){try_lock, unlock, shed, &s});
  int started = qsm_start(&m);
#ifdef __APPLE__
  assert(started == 1);
  kill(getpid(), SIGUSR2);
  for (int i = 0; i < 400 && atomic_load(&m.sheds) < 1; ++i)
    nanosleep(&(struct timespec){.tv_nsec = 5000000}, NULL);
  assert(atomic_load(&m.sheds) == 1);
  kill(getpid(), SIGUSR1);
  for (int i = 0; i < 400 && atomic_load(&m.sheds) < 2; ++i)
    nanosleep(&(struct timespec){.tv_nsec = 5000000}, NULL);
  qsm_stop(&m);
  assert(atomic_load(&m.sheds) == 2 && s.last_level == QD_SHED_CRITICAL && !s.bad);
#else
  assert(started == 0);
  qsm_stop(&m);
#endif
}

int main(void) {
  policy();
  fake_adapter();
  scheduling();
  platform();
  puts("park_shed_test: policy, fake adapter, scheduling and platform source passed");
  return 0;
}
