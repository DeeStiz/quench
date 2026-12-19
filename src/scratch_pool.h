// Graph scratch pool shared by the Nemotron-H, Qwen3.5 and Inkling-2 adapters.
//
// A graph builder asks for scratch by byte size. Sizes are rounded up to a
// multiple of 64 bytes (at least 64) and each rounded size keeps its own list
// of buffers with a cursor. A request takes, in this order:
//   1. the free buffer under its own size's cursor;
//   2. else the free buffer of the smallest larger size that has one created
//      before the current graph began (before the last reset);
//   3. else a new buffer of its own size from the backend.
// Resetting the cursors reuses every buffer for the next graph; save and
// restore reuse the buffers taken since the save, which is how the adapters
// share per-layer scratch below the buffers that live for a whole forward
// pass. Buffers are never cleared, released or resized, so a buffer can be
// larger than the request and holds whatever an earlier graph wrote.
//
// Step 2 lets a graph with fewer rows run in the buffers of a larger one, so
// after the engine has built its largest graph (a whole prefill chunk, which
// each adapter builds once when it opens: nh_graph_prime, q35_forward_prime,
// ink_graph_prime) the pool stops growing whatever lengths it prefills.
// Without step 2 every distinct chunk length kept buffers of its own sizes.
// Step 2 skips the buffers the current graph created itself: within one
// graph a small request taking a larger buffer would only push a later
// larger request into a new one, so the first graph of a shape takes what
// exact sizes give it.
//
// The pool has no Metal or stage_* dependency: the adapters pass a backend
// that calls stage_buffer, and a test or a planner can pass one that only
// counts.
#ifndef QUENCH_SCRATCH_POOL_H
#define QUENCH_SCRATCH_POOL_H

#include <stddef.h>
#include <stdint.h>

// Create a buffer of bytes (already rounded) and return its handle, or a
// negative value when it cannot be created.
typedef int (*qd_scratch_create)(void *context, uint64_t bytes);

// The buffers of one rounded size, in creation order. Handles below cursor
// are taken; the first older were created before the last reset.
typedef struct {
  uint64_t size;
  uint32_t *handles;
  uint32_t count, cap, cursor, saved, older;
} qd_scratch_size;

// Zero-initialize, then set create (and the fields below that differ from
// zero) before the first request.
typedef struct {
  qd_scratch_create create;
  void *context;
  // The smallest handle taken as a buffer; the backend returning less fails
  // the request. 1 for Nemotron-H and Qwen3.5, which treat handle 0 as a
  // failure; 0 for Inkling-2, which takes it as a buffer.
  int lowest_handle;
  // When a buffer must be created: 0 records the new size and grows its
  // handle list first, then calls the backend (Nemotron-H, Qwen3.5); 1 calls
  // the backend first (Inkling-2). The two differ only when a step fails:
  // with 0 a refused buffer leaves an empty size behind, with 1 a buffer
  // whose handle cannot be stored stays with the backend, uncounted.
  int create_first;
  // Created bytes may not pass limit (0: no limit). bytes is their sum.
  uint64_t limit, bytes;
  // In ascending order of size.
  qd_scratch_size *sizes;
  uint32_t size_count, size_cap;
} qd_scratch_pool;

// Start a graph: every buffer is free again and nothing is saved.
void qd_scratch_reset(qd_scratch_pool *s);
// Remember the cursors; restore returns to them. A size first seen after the
// save restores to its first buffer.
void qd_scratch_save(qd_scratch_pool *s);
void qd_scratch_restore(qd_scratch_pool *s);

// A buffer of at least bytes, valid until the next reset or restore frees it.
// Returns its handle, or 0 with "scratch limit exceeded", "out of memory" or
// "cannot allocate scratch buffer" in error (when error_size is not 0).
uint32_t qd_scratch_alloc(qd_scratch_pool *s, uint64_t bytes, char *error,
                          size_t error_size);

// Free the pool's tables. The buffers belong to the backend.
void qd_scratch_free(qd_scratch_pool *s);

#endif
