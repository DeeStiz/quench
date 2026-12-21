// Pure-C23 multi-lane GPU memory budget and FIFO concurrency coordinator.
#include "server_lanes.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static double mono_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int ql_init(ql_coordinator *c, uint64_t budget_bytes) {
  memset(c, 0, sizeof *c);
  if (pthread_mutex_init(&c->mu, NULL) != 0)
    return -1;
  if (pthread_cond_init(&c->cv, NULL) != 0) {
    pthread_mutex_destroy(&c->mu);
    return -1;
  }
  c->budget_bytes = budget_bytes;
  double t = mono_now();
  for (int i = 0; i < QL_LANE_COUNT; ++i)
    c->lanes[i].last_used = t;
  return 0;
}

void ql_destroy(ql_coordinator *c) {
  pthread_cond_destroy(&c->cv);
  pthread_mutex_destroy(&c->mu);
}

void ql_set_evict(ql_coordinator *c, ql_lane lane, ql_evict_fn fn, void *ctx) {
  if ((unsigned)lane >= QL_LANE_COUNT)
    return;
  pthread_mutex_lock(&c->mu);
  c->lanes[lane].evict = fn;
  c->lanes[lane].evict_ctx = ctx;
  pthread_mutex_unlock(&c->mu);
}

void ql_mark_loaded(ql_coordinator *c, ql_lane lane, uint64_t resident_bytes) {
  if ((unsigned)lane >= QL_LANE_COUNT)
    return;
  pthread_mutex_lock(&c->mu);
  c->lanes[lane].loaded = resident_bytes > 0 ? 1 : 0;
  c->lanes[lane].resident_bytes = resident_bytes;
  c->lanes[lane].last_used = mono_now();
  pthread_mutex_unlock(&c->mu);
}

int ql_acquire(ql_coordinator *c, ql_lane lane, uint64_t needed_bytes) {
  pthread_mutex_lock(&c->mu);
  ql_lane_state *self = &c->lanes[lane];
  uint64_t ticket = self->next_ticket++;
  int overlapped = 0;

  for (;;) {
    // 1. Wait for our FIFO turn on this lane and ensure nobody is evicting us.
    while (ticket != self->serving || self->evicting)
      pthread_cond_wait(&c->cv, &c->mu);

    // 2. Inspect all other lanes.
    uint64_t other_bytes = 0;
    int other_active = 0;
    int other_evicting = 0, stage_conflict = 0;
    int evict_target = -1;
    for (int i = 0; i < QL_LANE_COUNT; ++i) {
      if (i == (int)lane)
        continue;
      ql_lane_state *o = &c->lanes[i];
      other_bytes += o->resident_bytes;
      if (o->active)
        other_active++;
      if (o->evicting)
        other_evicting++;
      if (!o->active && !o->evicting && !o->pinned &&
          (o->loaded || o->resident_bytes > 0)) {
        if (evict_target < 0 ||
            o->resident_bytes > c->lanes[evict_target].resident_bytes)
          evict_target = i;
      }
    }

    // Chat and Decision both own the singleton stage device. Always drain
    // the other owner first, even if both models fit within the GPU budget.
    if (lane == QL_LANE_LLM || lane == QL_LANE_DECISION) {
      int peer = lane == QL_LANE_LLM ? QL_LANE_DECISION : QL_LANE_LLM;
      ql_lane_state *owner = &c->lanes[peer];
      if (owner->active || owner->evicting || owner->pinned) {
        pthread_cond_wait(&c->cv, &c->mu);
        continue;
      }
      if (owner->loaded || owner->resident_bytes) {
        evict_target = peer;
        stage_conflict = 1;
      }
    }

    // 3. Check whether this lane can run now:
    //    - Alone (all other lanes unloaded & idle): always allowed even if
    //      needed_bytes exceeds budget_bytes.
    //    - Co-resident (budget_bytes > 0): allowed whenever combined footprint
    //      fits in budget_bytes and no other lane is mid-eviction.
    //    - Strict exclusive (budget_bytes == 0): requires other lanes unloaded.
    int alone = (other_active == 0 && other_bytes == 0 && other_evicting == 0);
    int fits = alone;
    if (!fits && c->budget_bytes > 0 && other_evicting == 0 &&
        needed_bytes <= c->budget_bytes &&
        other_bytes <= c->budget_bytes - needed_bytes) {
      fits = 1;
    }

    if (fits && !stage_conflict) {
      self->active = 1;
      if (needed_bytes > self->resident_bytes)
        self->resident_bytes = needed_bytes;
      self->loaded = 1;
      if (other_active > 0) {
        overlapped = 1;
        c->concurrent_overlaps++;
      }
      pthread_mutex_unlock(&c->mu);
      return overlapped;
    }

    // 4. Need headroom: evict an idle conflicting lane outside the lock if
    //    possible, otherwise wait for active/evicting lanes to settle.
    if (evict_target >= 0) {
      ql_lane_state *victim = &c->lanes[evict_target];
      victim->evicting = 1;
      ql_evict_fn fn = victim->evict;
      void *ctx = victim->evict_ctx;
      pthread_mutex_unlock(&c->mu);
      if (fn)
        fn(ctx);
      pthread_mutex_lock(&c->mu);
      victim->loaded = 0;
      victim->resident_bytes = 0;
      victim->evicting = 0;
      c->evictions++;
      pthread_cond_broadcast(&c->cv);
      continue;
    }

    pthread_cond_wait(&c->cv, &c->mu);
  }
}

void ql_pin(ql_coordinator *c, ql_lane lane) {
  pthread_mutex_lock(&c->mu);
  c->lanes[lane].pinned++;
  pthread_mutex_unlock(&c->mu);
}

void ql_unpin(ql_coordinator *c, ql_lane lane) {
  pthread_mutex_lock(&c->mu);
  if (c->lanes[lane].pinned && --c->lanes[lane].pinned == 0)
    pthread_cond_broadcast(&c->cv);
  pthread_mutex_unlock(&c->mu);
}

void ql_release(ql_coordinator *c, ql_lane lane, uint64_t resident_bytes,
                int still_loaded) {
  pthread_mutex_lock(&c->mu);
  ql_lane_state *self = &c->lanes[lane];
  self->active = 0;
  self->loaded = still_loaded ? 1 : 0;
  self->resident_bytes = still_loaded ? resident_bytes : 0;
  self->last_used = mono_now();
  self->serving++;
  pthread_cond_broadcast(&c->cv);
  pthread_mutex_unlock(&c->mu);
}

int ql_try_acquire_idle(ql_coordinator *c, ql_lane lane) {
  pthread_mutex_lock(&c->mu);
  ql_lane_state *self = &c->lanes[lane];
  if (!self->loaded || self->active || self->evicting ||
      self->next_ticket != self->serving) {
    pthread_mutex_unlock(&c->mu);
    return 0;
  }
  self->next_ticket++;
  self->active = 1;
  pthread_mutex_unlock(&c->mu);
  return 1;
}

void ql_release_idle(ql_coordinator *c, ql_lane lane) {
  pthread_mutex_lock(&c->mu);
  ql_lane_state *self = &c->lanes[lane];
  self->active = 0;
  self->serving++;
  pthread_cond_broadcast(&c->cv);
  pthread_mutex_unlock(&c->mu);
}

int ql_wait_warm(ql_coordinator *c, ql_lane lane, double warm_s,
                 long interval_ns, const int *stop_flag) {
  pthread_mutex_lock(&c->mu);
  ql_lane_state *self = &c->lanes[lane];
  if (*stop_flag) {
    pthread_mutex_unlock(&c->mu);
    return 0;
  }
  int idle = self->loaded && !self->active && !self->evicting &&
             self->next_ticket == self->serving &&
             (mono_now() - self->last_used) < warm_s;
  int timed_out = 0;
  if (idle) {
#ifdef __APPLE__
    struct timespec rel = {.tv_sec = interval_ns / 1000000000L,
                           .tv_nsec = interval_ns % 1000000000L};
    int rc = pthread_cond_timedwait_relative_np(&c->cv, &c->mu, &rel);
    timed_out = (rc == ETIMEDOUT);
#else
    struct timespec abs;
    clock_gettime(CLOCK_REALTIME, &abs);
    abs.tv_nsec += interval_ns;
    abs.tv_sec += abs.tv_nsec / 1000000000L;
    abs.tv_nsec %= 1000000000L;
    int rc = pthread_cond_timedwait(&c->cv, &c->mu, &abs);
    timed_out = (rc == ETIMEDOUT);
#endif
  } else {
    pthread_cond_wait(&c->cv, &c->mu);
  }
  pthread_mutex_unlock(&c->mu);
  return timed_out;
}

void ql_wake_all(ql_coordinator *c) {
  pthread_mutex_lock(&c->mu);
  pthread_cond_broadcast(&c->cv);
  pthread_mutex_unlock(&c->mu);
}

void ql_get_snapshot(ql_coordinator *c, ql_snapshot *out) {
  pthread_mutex_lock(&c->mu);
  out->budget_bytes = c->budget_bytes;
  out->evictions = c->evictions;
  out->concurrent_overlaps = c->concurrent_overlaps;
  for (int i = 0; i < QL_LANE_COUNT; ++i) {
    out->lanes[i].active = c->lanes[i].active;
    out->lanes[i].loaded = c->lanes[i].loaded;
    out->lanes[i].resident_bytes = c->lanes[i].resident_bytes;
  }
  pthread_mutex_unlock(&c->mu);
}

static uint64_t sum_safetensors_in(const char *dir, int depth) {
  DIR *d = opendir(dir);
  if (!d)
    return 0;
  uint64_t total = 0;
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    if (ent->d_name[0] == '.')
      continue;
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s", dir, ent->d_name) >=
        (int)sizeof path)
      continue;
    struct stat st;
    if (stat(path, &st) != 0)
      continue;
    if (S_ISREG(st.st_mode)) {
      size_t len = strlen(ent->d_name);
      if (len > 12 && !strcmp(ent->d_name + len - 12, ".safetensors"))
        total += (uint64_t)st.st_size;
    } else if (S_ISDIR(st.st_mode) && depth > 0) {
      total += sum_safetensors_in(path, depth - 1);
    }
  }
  closedir(d);
  return total;
}

uint64_t ql_estimate_safetensors_bytes(const char *dir) {
  if (!dir || !*dir)
    return 0;
  return sum_safetensors_in(dir, 1);
}
