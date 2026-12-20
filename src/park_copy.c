// Parallel parking copies. See park_copy.h.
#include "park_copy.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <stdlib.h>
#include <string.h>

typedef struct {
  const pc_span *spans;
  const size_t *start; // start[i]: offset of span i in the joined batch
  size_t count, chunk, total;
} chunk_job;

// Copy bytes [c * chunk, min((c + 1) * chunk, total)) of the joined batch.
static void copy_chunk(void *context, size_t c) {
  const chunk_job *j = context;
  size_t lo = c * j->chunk, hi = lo + j->chunk < j->total ? lo + j->chunk : j->total;
  size_t a = 0, b = j->count; // last span starting at or before lo
  while (b - a > 1) {
    size_t mid = a + (b - a) / 2;
    if (j->start[mid] <= lo)
      a = mid;
    else
      b = mid;
  }
  for (size_t i = a; i < j->count && j->start[i] < hi; ++i) {
    size_t first = j->start[i] > lo ? j->start[i] : lo;
    size_t end = j->start[i] + j->spans[i].bytes;
    if (end > hi)
      end = hi;
    if (end > first) {
      size_t at = first - j->start[i];
      memcpy((uint8_t *)j->spans[i].dst + at, (const uint8_t *)j->spans[i].src + at,
             end - first);
    }
  }
}

static void copy_serial(const pc_span *spans, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (spans[i].bytes)
      memcpy(spans[i].dst, spans[i].src, spans[i].bytes);
}

void pc_copy_tuned(const pc_span *spans, size_t count, size_t chunk_bytes,
                   size_t parallel_bytes) {
  size_t total = 0;
  for (size_t i = 0; i < count; ++i)
    total += spans[i].bytes;
  if (chunk_bytes && total >= parallel_bytes && total > chunk_bytes) {
    size_t *start = malloc(count * sizeof *start);
    if (start) {
      size_t at = 0;
      for (size_t i = 0; i < count; ++i) {
        start[i] = at;
        at += spans[i].bytes;
      }
      chunk_job job = {spans, start, count, chunk_bytes, total};
      size_t chunks = (total + chunk_bytes - 1) / chunk_bytes;
#ifdef __APPLE__
      dispatch_apply_f(chunks, DISPATCH_APPLY_AUTO, &job, copy_chunk);
#else
      // No thread pool here: walk the same chunks in order, which keeps the
      // chunk arithmetic covered by the portable tests.
      for (size_t c = 0; c < chunks; ++c)
        copy_chunk(&job, c);
#endif
      free(start);
      return;
    }
  }
  copy_serial(spans, count);
}

void pc_copy(const pc_span *spans, size_t count) {
  pc_copy_tuned(spans, count, PC_CHUNK_BYTES, PC_PARALLEL_BYTES);
}

void pc_add(pc_batch *b, void *dst, const void *src, size_t bytes) {
  if (!bytes)
    return;
  if (b->count == b->capacity) {
    size_t capacity = b->capacity ? 2 * b->capacity : 64;
    pc_span *grown = realloc(b->spans, capacity * sizeof *grown);
    if (!grown) {
      memcpy(dst, src, bytes);
      return;
    }
    b->spans = grown;
    b->capacity = capacity;
  }
  b->spans[b->count++] = (pc_span){dst, src, bytes};
}

void pc_run(pc_batch *b) {
  pc_copy(b->spans, b->count);
  b->count = 0;
}

void pc_free(pc_batch *b) {
  free(b->spans);
  *b = (pc_batch){0};
}
