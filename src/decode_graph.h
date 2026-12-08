#pragma once
#include <stdint.h>

// Buffer slot count and writable-slot mask of a kernel, or NULL if unknown.
typedef struct {
  const char *name;
  uint8_t count;
  uint16_t writes;
} qd_signature;
const qd_signature *qd_lookup(const char *kernel);
// The i-th table entry, or NULL past the end.
const qd_signature *qd_signature_at(uint32_t i);

// One flag per op: keep the dispatch barrier before it. ops[i] uses
// buffers[offsets[i] .. offsets[i + 1]). Same rule as the Python planner: keep
// a barrier before an op that touches a buffer written since the last barrier
// or writes one read since then; unknown kernels are fenced on both sides.
// Returns 0, or -1 if a handle is >= limit or memory runs out.
int qd_barrier_plan(const char *const *kernels, const uint32_t *buffers,
                    const uint32_t *offsets, uint32_t count, uint32_t limit,
                    uint8_t *plan);
