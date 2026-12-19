// Memory-pressure shedding for quench-server. See server_memory.h.
#include "server_memory.h"
#include "park_shed.h"

#include <stdlib.h>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <signal.h>

typedef struct {
  dispatch_queue_t queue;
  dispatch_source_t pressure, warn, critical;
} qsm_platform;
#endif

void qsm_init(qsm_monitor *m, const qsm_hooks *hooks) {
  m->hooks = *hooks;
  atomic_init(&m->pending, QD_SHED_NONE);
  atomic_init(&m->events, 0);
  atomic_init(&m->sheds, 0);
  atomic_init(&m->deferred, 0);
  m->platform = NULL;
}

static void raise_level(qsm_monitor *m, int level) {
  int old = atomic_load(&m->pending);
  while (old < level && !atomic_compare_exchange_weak(&m->pending, &old, level))
    ;
}

// The caller holds the lane.
static int run_pending(qsm_monitor *m) {
  int level = atomic_exchange(&m->pending, QD_SHED_NONE);
  if (level <= QD_SHED_NONE)
    return 0;
  atomic_fetch_add(&m->sheds, 1);
  m->hooks.shed(m->hooks.context, level);
  return 1;
}

int qsm_signal(qsm_monitor *m, int level) {
  if (level <= QD_SHED_NONE)
    return 0;
  atomic_fetch_add(&m->events, 1);
  raise_level(m, level);
  if (!m->hooks.try_lock(m->hooks.context)) {
    // The lane holder drains it when its request ends.
    atomic_fetch_add(&m->deferred, 1);
    return 0;
  }
  int ran = run_pending(m);
  m->hooks.unlock(m->hooks.context);
  return ran;
}

int qsm_drain(qsm_monitor *m) {
  return atomic_load(&m->pending) > QD_SHED_NONE ? run_pending(m) : 0;
}

int qsm_retry(qsm_monitor *m) {
  if (atomic_load(&m->pending) <= QD_SHED_NONE || !m->hooks.try_lock(m->hooks.context))
    return 0;
  int ran = run_pending(m);
  m->hooks.unlock(m->hooks.context);
  return ran;
}

#ifdef __APPLE__
static dispatch_source_t simulate(qsm_monitor *m, dispatch_queue_t queue, int sig,
                                  int level) {
  signal(sig, SIG_IGN); // the dispatch source receives it instead
  dispatch_source_t s =
      dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, (uintptr_t)sig, 0, queue);
  if (s) {
    dispatch_source_set_event_handler(s, ^{
      qsm_signal(m, level);
    });
    dispatch_resume(s);
  }
  return s;
}
#endif

int qsm_start(qsm_monitor *m) {
#ifdef __APPLE__
  qsm_platform *p = calloc(1, sizeof *p);
  if (!p)
    return -1;
  p->queue = dispatch_queue_create("quench.memory-pressure", DISPATCH_QUEUE_SERIAL);
  p->pressure = p->queue ? dispatch_source_create(
                               DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                               DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                               p->queue)
                         : NULL;
  if (!p->pressure) {
    free(p);
    return -1;
  }
  dispatch_source_t source = p->pressure;
  dispatch_source_set_event_handler(source, ^{
    uintptr_t flags = dispatch_source_get_data(source);
    qsm_signal(m, flags & DISPATCH_MEMORYPRESSURE_CRITICAL ? QD_SHED_CRITICAL
                  : flags & DISPATCH_MEMORYPRESSURE_WARN   ? QD_SHED_WARN
                                                           : QD_SHED_NONE);
  });
  dispatch_resume(source);
  p->warn = simulate(m, p->queue, SIGUSR2, QD_SHED_WARN);
  p->critical = simulate(m, p->queue, SIGUSR1, QD_SHED_CRITICAL);
  m->platform = p;
  return 1;
#else
  (void)m;
  return 0;
#endif
}

void qsm_stop(qsm_monitor *m) {
#ifdef __APPLE__
  qsm_platform *p = m->platform;
  if (!p)
    return;
  dispatch_source_t sources[] = {p->pressure, p->warn, p->critical};
  for (unsigned i = 0; i < 3; ++i)
    if (sources[i])
      dispatch_source_cancel(sources[i]);
  // Wait for a running handler before the monitor goes away.
  dispatch_sync(p->queue, ^{
                });
  free(p);
  m->platform = NULL;
#else
  (void)m;
#endif
}
