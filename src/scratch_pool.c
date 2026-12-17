// Graph scratch pool (src/scratch_pool.h).
#include "scratch_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void qd_scratch_reset(qd_scratch_pool *s) {
  for (uint32_t i = 0; i < s->size_count; ++i) {
    qd_scratch_size *p = &s->sizes[i];
    p->cursor = p->saved = 0;
    p->older = p->count;
  }
}

void qd_scratch_save(qd_scratch_pool *s) {
  for (uint32_t i = 0; i < s->size_count; ++i)
    s->sizes[i].saved = s->sizes[i].cursor;
}

void qd_scratch_restore(qd_scratch_pool *s) {
  for (uint32_t i = 0; i < s->size_count; ++i)
    s->sizes[i].cursor = s->sizes[i].saved;
}

static uint32_t fail(char *error, size_t size, const char *message) {
  if (size)
    snprintf(error, size, "%s", message);
  return 0;
}

// Room for one more handle: 4, then doubling.
static int grow_handles(qd_scratch_size *p) {
  if (p->count < p->cap)
    return 0;
  uint32_t cap = p->cap ? 2 * p->cap : 4;
  uint32_t *handles = realloc(p->handles, cap * sizeof *handles);
  if (!handles)
    return -1;
  p->handles = handles;
  p->cap = cap;
  return 0;
}

// A new, empty size at index at, keeping the sizes in ascending order. The
// table has room for it.
static qd_scratch_size *insert_size(qd_scratch_pool *s, uint32_t at, qd_scratch_size fresh) {
  memmove(&s->sizes[at + 1], &s->sizes[at], (s->size_count - at) * sizeof *s->sizes);
  ++s->size_count;
  s->sizes[at] = fresh;
  return &s->sizes[at];
}

uint32_t qd_scratch_alloc(qd_scratch_pool *s, uint64_t bytes, char *error,
                          size_t error_size) {
  bytes = bytes < 64 ? 64 : (bytes + 63u) & ~63ull;
  // The first size at least bytes: bytes itself, or the smallest larger one.
  uint32_t at = 0;
  while (at < s->size_count && s->sizes[at].size < bytes)
    ++at;
  qd_scratch_size *p = at < s->size_count && s->sizes[at].size == bytes ? &s->sizes[at] : NULL;
  if (p && p->cursor < p->count)
    return p->handles[p->cursor++];
  // A larger free buffer an earlier graph created. Each size hands its
  // buffers out in creation order, so the one under the cursor is free, and
  // it is older than this graph when the cursor is below older.
  for (uint32_t i = at; i < s->size_count; ++i)
    if (s->sizes[i].cursor < s->sizes[i].older)
      return s->sizes[i].handles[s->sizes[i].cursor++];
  if (s->limit && s->bytes + bytes > s->limit)
    return fail(error, error_size, "scratch limit exceeded");
  // Room for a new size: 32, then doubling.
  if (!p && s->size_count == s->size_cap) {
    uint32_t cap = s->size_cap ? 2 * s->size_cap : 32;
    qd_scratch_size *sizes = realloc(s->sizes, cap * sizeof *sizes);
    if (!sizes)
      return fail(error, error_size, "out of memory");
    s->sizes = sizes;
    s->size_cap = cap;
  }
  int h;
  if (s->create_first) {
    h = s->create(s->context, bytes);
    if (h < s->lowest_handle)
      return fail(error, error_size, "cannot allocate scratch buffer");
    // A new size is recorded only once its first handle is stored.
    qd_scratch_size fresh = {.size = bytes};
    if (grow_handles(p ? p : &fresh))
      return fail(error, error_size, "out of memory");
    if (!p)
      p = insert_size(s, at, fresh);
  } else {
    if (!p)
      p = insert_size(s, at, (qd_scratch_size){.size = bytes});
    if (grow_handles(p))
      return fail(error, error_size, "out of memory");
    h = s->create(s->context, bytes);
    if (h < s->lowest_handle)
      return fail(error, error_size, "cannot allocate scratch buffer");
  }
  p->handles[p->count++] = (uint32_t)h;
  p->cursor = p->count;
  s->bytes += bytes;
  return (uint32_t)h;
}

void qd_scratch_free(qd_scratch_pool *s) {
  for (uint32_t i = 0; i < s->size_count; ++i)
    free(s->sizes[i].handles);
  free(s->sizes);
  s->sizes = NULL;
  s->size_count = s->size_cap = 0;
}
