// Live media progress registry for GET /v1/quench/progress/:id.
#include "server_internal.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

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

int valid_progress_id(const char *id) {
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

void progress_start(const char *id, const char *stage) {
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

void progress_cb(const char *stage, int step, int total_steps,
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

void progress_finish(const char *id) {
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

void quench_progress_get(connection *c, const char *id) {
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
