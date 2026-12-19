// Host <-> device state copies for conversation parking. A batch collects
// non-overlapping (dst, src, bytes) spans and copies them all. Large batches
// split into fixed-size chunks that run in parallel (dispatch_apply on Apple
// platforms); small batches and other platforms copy serially. Either way the
// destination bytes equal a serial memcpy of each span.
#ifndef QUENCH_PARK_COPY_H
#define QUENCH_PARK_COPY_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
  void *dst;
  const void *src;
  size_t bytes;
} pc_span;

// Chunk size and the smallest batch worth splitting across threads.
#define PC_CHUNK_BYTES ((size_t)1 << 20)
#define PC_PARALLEL_BYTES ((size_t)8 << 20)

// Copy every span. Spans must not overlap one another.
void pc_copy(const pc_span *spans, size_t count);
// The same with explicit tuning (tests and benchmarks). parallel_bytes of
// SIZE_MAX always copies serially. chunk_bytes must be nonzero.
void pc_copy_tuned(const pc_span *spans, size_t count, size_t chunk_bytes,
                   size_t parallel_bytes);

// A growable list of spans. pc_add copies a span immediately when the list
// cannot grow, so a batch never loses a copy. pc_run copies what remains and
// empties the batch; pc_free releases it.
typedef struct {
  pc_span *spans;
  size_t count, capacity;
} pc_batch;

void pc_add(pc_batch *b, void *dst, const void *src, size_t bytes);
void pc_run(pc_batch *b);
void pc_free(pc_batch *b);

#endif
