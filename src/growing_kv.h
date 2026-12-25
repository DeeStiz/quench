// Key-value caches that get their memory as a conversation grows
// (docs/memory-planning.md). A long conversation is rare, so the caches start
// with memory for QD_KV_START positions and double. The plan reserves them in full.
#ifndef QUENCH_GROWING_KV_H
#define QUENCH_GROWING_KV_H

#include <stddef.h>
#include <stdint.h>

enum { QD_KV_START = 16384, QD_KV_GROUPS = 2 };

// Zero-initialize it, then set name and capacity.
typedef struct {
  const char *name;         // for the log
  uint32_t capacity, ready; // positions: the most, and those with memory
  uint32_t groups;
  struct {
    uint32_t first;
    size_t row; // bytes of a position in one part of a buffer
  } group[QD_KV_GROUPS];
} qd_growing_kv;

// Add `count` buffers of `parts` equal parts, each with a row of `row` bytes for
// every position. Returns the first of their consecutive handles, or -1.
int qd_kv_add(qd_growing_kv *g, size_t row, uint32_t parts, uint32_t count);
// Have memory for positions below `end`. ctx is the qd_growing_kv, so that this
// can be a callback. Without groups there is nothing to do.
int qd_kv_reserve(void *ctx, uint32_t end);
// Give memory back when a prompt of `count` would fit in a quarter of it, but
// keep the positions below `keep`.
int qd_kv_trim(qd_growing_kv *g, uint32_t count, uint32_t keep);

#endif
