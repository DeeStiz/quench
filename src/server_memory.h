// Memory-pressure shedding for quench-server (docs/server.md#memory-pressure).
//
// On macOS a DISPATCH_SOURCE_TYPE_MEMORYPRESSURE source reports warning and
// critical levels; SIGUSR2 and SIGUSR1 simulate a warning and a critical
// event. Each event raises a pending level (the highest wins) and tries to
// take the engine lane without waiting. When the lane is free the shed runs
// at once on the monitor's serial queue; when a request holds the lane it
// stays pending and the request runs it after its GPU work (qsm_drain),
// before giving the lane back, or right after (qsm_retry) when the event
// came in between. A shed therefore never overlaps a request.
//
// Elsewhere qsm_start installs nothing and returns 0; qsm_signal and
// qsm_drain still work, which the unit test uses.
#ifndef QUENCH_SERVER_MEMORY_H
#define QUENCH_SERVER_MEMORY_H

#include <stdatomic.h>
#include <stdint.h>

typedef struct {
  // Non-blocking: nonzero when the caller now holds the engine lane.
  int (*try_lock)(void *context);
  void (*unlock)(void *context);
  // Runs with the lane held; level is QD_SHED_WARN or QD_SHED_CRITICAL.
  void (*shed)(void *context, int level);
  void *context;
} qsm_hooks;

typedef struct {
  qsm_hooks hooks;
  atomic_int pending; // QD_SHED_NONE when nothing waits
  atomic_uint events, sheds, deferred;
  void *platform; // dispatch queue and sources (macOS)
} qsm_monitor;

void qsm_init(qsm_monitor *m, const qsm_hooks *hooks);
// Starts the system source and the simulation signals. Returns 1 when
// watching, 0 when this platform has no source, -1 on failure.
int qsm_start(qsm_monitor *m);
void qsm_stop(qsm_monitor *m);
// An event at level: runs the shed now when the lane is free, otherwise
// leaves it pending. Returns 1 when it ran here.
int qsm_signal(qsm_monitor *m, int level);
// Call with the engine lane held, after a request's GPU work: runs a pending
// shed. Returns 1 when it ran.
int qsm_drain(qsm_monitor *m);
// Call right after giving the lane back: an event that arrived between
// qsm_drain and the release found the lane taken, so try once more.
int qsm_retry(qsm_monitor *m);

#endif
