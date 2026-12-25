#include "growing_kv.h"
#include "stage_device.h"

#include <stdio.h>
#include <time.h>

int qd_kv_add(qd_growing_kv *g, size_t row, uint32_t parts, uint32_t count) {
  if (g->groups == QD_KV_GROUPS || g->ready)
    return -1;
  int first = stage_growing_buffers(row * g->capacity * parts, parts, count);
  if (first < 0)
    return -1;
  g->group[g->groups].first = (uint32_t)first;
  g->group[g->groups++].row = row;
  return first;
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6;
}

int qd_kv_reserve(void *ctx, uint32_t end) {
  qd_growing_kv *g = ctx;
  if (!g->groups || end <= g->ready)
    return 0;
  if (end > g->capacity)
    return -1;
  double start = now_ms();
  uint32_t from = g->ready;
  int grown = 0;
  // One step for each doubling, so that qd_kv_trim can stop at any of them.
  while (g->ready < end) {
    uint32_t want = g->ready ? g->ready * 2u : QD_KV_START;
    if (want > g->capacity)
      want = g->capacity;
    for (uint32_t i = 0; i < g->groups; ++i) {
      int status = stage_grow(g->group[i].first, want * g->group[i].row);
      if (status < 0)
        return -1;
      grown |= status;
    }
    g->ready = want;
  }
  if (grown && from)
    fprintf(stderr, "%s conversation memory: %u to %u positions in %.0f ms\n",
            g->name, from, g->ready, now_ms() - start);
  return 0;
}

int qd_kv_trim(qd_growing_kv *g, uint32_t count, uint32_t keep) {
  uint32_t want = QD_KV_START;
  while (want < 2u * count || want < keep)
    want *= 2u;
  if (!g->groups || g->ready / 2u < want)
    return 0;
  for (uint32_t i = 0; i < g->groups; ++i)
    if (stage_trim(g->group[i].first, want * g->group[i].row))
      return -1;
  g->ready = want;
  return 0;
}
