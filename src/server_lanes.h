// Pure-C23 multi-lane GPU memory budget and FIFO concurrency coordinator.
// Allows independent GPU lanes (e.g. Metal 4 LLM + MLX C image) to remain
// co-resident and execute simultaneously when their combined footprint fits
// within budget_bytes, and automatically drains + evicts conflicting idle
// lanes before loading a larger model.
#ifndef QUENCH_SERVER_LANES_H
#define QUENCH_SERVER_LANES_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
  QL_LANE_LLM = 0,
  QL_LANE_IMAGE = 1,
  QL_LANE_VIDEO = 2,
  QL_LANE_DECISION = 3,
  QL_LANE_COUNT = 4,
} ql_lane;

typedef void (*ql_evict_fn)(void *ctx);

typedef struct {
  uint64_t next_ticket;
  uint64_t serving;
  int active;
  int loaded;
  int evicting;
  uint32_t pinned; // non-evictable while paused snapshots depend on this lane
  uint64_t resident_bytes;
  double last_used;
  ql_evict_fn evict;
  void *evict_ctx;
} ql_lane_state;

typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t cv;
  uint64_t budget_bytes; // 0 = strict single-lane exclusion
  uint64_t evictions;
  uint64_t concurrent_overlaps;
  ql_lane_state lanes[QL_LANE_COUNT];
} ql_coordinator;

typedef struct {
  uint64_t budget_bytes;
  uint64_t evictions;
  uint64_t concurrent_overlaps;
  struct {
    int active;
    int loaded;
    uint64_t resident_bytes;
  } lanes[QL_LANE_COUNT];
} ql_snapshot;

int ql_init(ql_coordinator *c, uint64_t budget_bytes);
void ql_destroy(ql_coordinator *c);
void ql_set_evict(ql_coordinator *c, ql_lane lane, ql_evict_fn fn, void *ctx);

// Mark initial resident state during single-threaded server startup.
void ql_mark_loaded(ql_coordinator *c, ql_lane lane, uint64_t resident_bytes);

// Acquire lane in FIFO order, ensuring combined resident memory fits within
// budget_bytes (evicting idle conflicting lanes as needed). Returns 1 if
// another lane was active concurrently when acquired, 0 otherwise.
int ql_acquire(ql_coordinator *c, ql_lane lane, uint64_t needed_bytes);

// Release lane after request completion and record post-request residency.
void ql_release(ql_coordinator *c, ql_lane lane, uint64_t resident_bytes,
                int still_loaded);
void ql_pin(ql_coordinator *c, ql_lane lane);
void ql_unpin(ql_coordinator *c, ql_lane lane);

// Non-blocking acquire for background keep-warm ticks (only succeeds if lane
// is loaded, idle, non-evicting, and has no queued requests).
int ql_try_acquire_idle(ql_coordinator *c, ql_lane lane);
void ql_release_idle(ql_coordinator *c, ql_lane lane);

// Wait for an idle keep-warm interval on lane without blocking other lanes.
// Returns 1 if the timed interval elapsed while idle within warm_s, 0 if
// woken early (request arrived or stop signaled).
int ql_wait_warm(ql_coordinator *c, ql_lane lane, double warm_s,
                 long interval_ns, const int *stop_flag);
void ql_wake_all(ql_coordinator *c);

// Non-blocking snapshot of all lane states for /v1/models and telemetry.
void ql_get_snapshot(ql_coordinator *c, ql_snapshot *out);

// Sum sizes of .safetensors files in dir and one level of subdirectories.
uint64_t ql_estimate_safetensors_bytes(const char *dir);

#endif
