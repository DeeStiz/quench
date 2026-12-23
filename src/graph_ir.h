// Architecture-neutral Metal compute op IR, kernel signature registry, and
// dispatch hazard barrier planner (src/decode_graph.c).
#ifndef QUENCH_GRAPH_IR_H
#define QUENCH_GRAPH_IR_H

#include "engine.h"
#include <stddef.h>
#include <stdint.h>

// Buffer slot count, writable-slot mask and the slots that read through
// byte-aligned loads (ForwardDevice._byte_reader_slots), or NULL if unknown.
typedef struct {
  const char *name;
  uint8_t count;
  uint16_t writes;
  uint16_t byte_reads;
} qd_signature;

const qd_signature *qd_lookup(const char *kernel);
// The i-th built-in table entry, or NULL past the end.
const qd_signature *qd_signature_at(uint32_t i);
// Modules with their own kernels (adapters, audio, diffusion) register a
// static table here instead of growing the built-in one; qd_lookup searches
// the built-in table first, then registered tables in order. Registering the
// same table twice is a no-op. qd_registered_signature_at enumerates the
// registered entries for tests and pipeline compilation.
int qd_register_signatures(const qd_signature *table, uint32_t count);
const qd_signature *qd_registered_signature_at(uint32_t i);

// One flag per op: keep the dispatch barrier before it. ops[i] uses
// buffers[offsets[i] .. offsets[i + 1]). Keep a barrier before an op that
// touches a buffer written since the last barrier or writes one read since
// then; unknown kernels are fenced on both sides.
int qd_barrier_plan(const char *const *kernels, const uint32_t *buffers,
                    const uint32_t *offsets, uint32_t count, uint32_t limit,
                    uint8_t *plan);

// One recorded dispatch. Kernel names are static strings.
typedef struct {
  const char *kernel;
  uint32_t buffers[15];
  uint32_t params[8];
  uint32_t groups[3];
  uint32_t width;
  uint8_t count;
} qd_op;

// Hazard-barrier planner over recorded ops.
int qd_plan_ops(const qd_op *ops, uint32_t count, uint8_t *plan);

enum {
  QD_POSITION_LIMIT = QD_BASE_POSITIONS, // families still at the first limit
  QD_MAX_CHUNK = 2048,
  QD_INDEX_MIN_BAND_BYTES = 32u << 20,
  QD_VERIFY_ROWS = 8,
  QD_MAX_OPS = 4096,
  QD_STOP_IDS = 8,
};

#endif
