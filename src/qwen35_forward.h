// Qwen3.5 forward graph: the ops and the scratch requests of one step,
// recorded without Metal. The adapter (src/qwen35.c) binds the handles and
// runs what is recorded; the memory planner (src/plan_qwen35.c) runs the same
// function on a scratch pool that only counts, so a plan's scratch is what
// the engine would request.
#ifndef QUENCH_QWEN35_FORWARD_H
#define QUENCH_QWEN35_FORWARD_H

#include "adapter.h"
#include "qwen35.h"
#include "qwen35_ops.h"
#include "scratch_pool.h"
#include "vision.h"

#include <stddef.h>
#include <stdint.h>

enum {
  Q35_MAX_OPS = 4096, // the ops one graph may hold
  Q35_MAX_TAPS = 8,
  Q35_MAX_RANGES = 16,
};

typedef struct {
  uint32_t in_norm, post_norm;
  q35_matrix gate, up, down;
  // GatedDeltaNet
  q35_matrix qkv, z, a, b, out;
  uint32_t a_log, dt_bias, conv_w, gnorm;
  // Attention
  q35_matrix q, k, v, o;
  uint32_t q_norm, k_norm;
} q35_layer;

typedef struct {
  uint32_t conv, rec;      // GatedDeltaNet: BF16 [K - 1, C], F32 [Hv, Dv, Dk]
  uint32_t k_cache, v_cache; // attention: BF16 [kv_heads, cap, D]
} q35_state;

// What a forward graph is built from. The handles only name buffers in the
// recorded ops.
typedef struct q35_forward q35_forward;
struct q35_forward {
  q35_config c;
  q35_loop loop;
  uint32_t capacity; // positions the attention caches hold
  uint32_t norm_flags;

  q35_matrix embed, head, loop_proj;
  uint32_t norm_f, loop_scale, loop_decay, loop_initial;
  q35_router router; // Sabi LoopRes (loop.loopres)
  q35_layer layer[Q35_MAX_LAYERS];
  uint16_t visits[Q35_MAX_VISITS];
  uint32_t visit_count;
  q35_state state[Q35_MAX_VISITS];

  uint32_t io_ids, dummy, logits, pairs, token, allow, image_positions;
  // Image input for the step (NULL for text): attention takes its positions
  // from image_positions, and overlay writes the image rows of xa (rows of
  // the hidden width from start) before anything is recorded. overlay returns
  // nonzero with error set when it cannot.
  const qv_prompt *vision;
  int (*overlay)(q35_forward *f, uint32_t xa, uint32_t start, uint32_t rows);

  // Output head restriction (adapter.h): allowed ranges (none: all) and the
  // bitmap the argmax reads when anything is restricted.
  qd_id_range allow_ranges[Q35_MAX_RANGES];
  uint32_t allow_count, restricted;

  // Hidden taps: rows of the last forward after these logical layers.
  uint32_t taps[Q35_MAX_TAPS], tap_buf[Q35_MAX_TAPS], tap_count;

  qd_scratch_pool scratch;
  char error[512];
};

// Record rows starting at start into ops, with the head and argmax when
// logits is set, taking scratch from f->scratch. Returns 0 with the op count,
// or -1 with f->error set.
int q35_forward_build(q35_forward *f, uint32_t start, uint32_t rows, int logits,
                      qd_op *ops, uint32_t max_ops, uint32_t *out_count);

// Build, without running it, the largest graph the engine takes: a whole
// chunk (or the capacity when smaller) at position 0 with the head. The
// engine does this once when it opens, before any other graph, and the
// planner does the same, so every later graph takes its scratch from these
// buffers (src/scratch_pool.h) and the pool stays at one chunk's working set.
int q35_forward_prime(q35_forward *f, uint32_t chunk, qd_op *ops, uint32_t max_ops);

#endif
