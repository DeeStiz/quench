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

// One recorded dispatch. Kernel names are static strings.
typedef struct {
  const char *kernel;
  uint32_t buffers[15];
  uint32_t params[8];
  uint32_t groups[3];
  uint32_t width;
  uint8_t count;
} qd_op;

// Same planner over recorded ops.
int qd_plan_ops(const qd_op *ops, uint32_t count, uint8_t *plan);

// One-row decode graph for the Qwen4 text model in the short-context regime:
// one row, fused experts, dense attention while position + 1 < 1024.
typedef struct qd_model qd_model;

enum { QD_LINEAR = 0, QD_ATTENTION = 1 };

// capacity: attention cache length in tokens. kinds: one QD_* per layer.
qd_model *qd_model_new(uint32_t capacity, uint32_t layers, const uint8_t *kinds,
                       uint32_t ple_layer);
void qd_model_free(qd_model *m);
const char *qd_error(const qd_model *m);

// Name a buffer: a checkpoint tensor by its full name (a column slice as
// "<name>[first:end]"), or a role such as "state.layers.0.conv.1".
int qd_bind(qd_model *m, const char *name, uint32_t handle, uint64_t size);
// Resolve and validate every binding the graph reads.
int qd_prepare(qd_model *m);
// Record the ops for one decode token at `position` reading recurrent bank
// `bank`. Scratch comes from the model's size-keyed arena.
int qd_build(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
             uint32_t max, uint32_t *count);
// Encode, plan and run ops as one submission. Returns GPU seconds or < 0.
double qd_submit(const qd_op *ops, uint32_t count);
