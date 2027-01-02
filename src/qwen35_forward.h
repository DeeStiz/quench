// Qwen3.5 forward graph: the ops and the scratch requests of one step,
// recorded without Metal. The adapter (src/qwen35.c) binds the handles and
// runs what is recorded; the memory planner (src/plan_qwen35.c) runs the same
// function on a scratch pool that only counts, so a plan's scratch is what
// the engine would request.
#ifndef QUENCH_QWEN35_FORWARD_H
#define QUENCH_QWEN35_FORWARD_H

#include "adapter.h"
#include "block_draft.h"
#include "expert_layer.h"
#include "moe_experts.h"
#include "qwen35.h"
#include "layer_ops.h"
#include "step_ops.h"
#include "scratch_pool.h"
#include "vision.h"

#include <stddef.h>
#include <stdint.h>

enum {
  Q35_MAX_OPS = 52 * Q35_MAX_LAYERS + 128, // EXL3 shared and routed experts during verify
  Q35_MAX_TAPS = 8,
  Q35_MAX_RANGES = 16,
};

typedef struct {
  uint32_t in_norm, post_norm;
  qd_matrix gate, up, down; // dense or shared expert
  qd_matrix shared_gate;    // one sigmoid gate per token
  qd_expert_layer experts;
  // GatedDeltaNet
  qd_matrix qkv, z, a, b, qkvz, ba, out;
  uint32_t a_log, dt_bias, conv_w, gnorm;
  // Attention
  qd_matrix q, k, v, o;
  uint32_t q_norm, k_norm;
} q35_layer;

typedef struct {
  uint32_t conv, rec;      // GatedDeltaNet: BF16 [K - 1, C], F32 [Hv, Dv, Dk]
  uint32_t k_cache, v_cache; // attention: [kv_heads, cap, D] BF16, or NVFP4
                             // rows of D / 2 + D / 8 bytes (kv_q4)
  // Copy-draft verification (0 when the engine runs without copies): the
  // state before the verify block, and the block's GatedDeltaNet inputs
  // (projected qkv, conv output, a and b rows), so a rollback can rerun the
  // accepted rows' conv and recurrence from the saved state.
  uint32_t conv_save, rec_save, in_qkv, in_conv, in_a, in_b;
} q35_state;

// What a forward graph is built from. The handles only name buffers in the
// recorded ops.
typedef struct q35_forward q35_forward;
struct q35_forward {
  q35_config c;
  q35_loop loop;
  uint32_t capacity; // positions the attention caches hold
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  uint32_t norm_flags;
  // Prefill chunks of QD_STAGED_ROWS rows or more take the matrix-unit
  // kernels where the shapes fit. Off: every row keeps the row kernels' bits.
  // The scratch requests are the same either way.
  int matrix_prefill;
  // Opt-in 8-bit activation prefill (--prefill int8 / auto on M5+): uses
  // int8_pack_g64 + int8_affine_q{4,8}_g64[_swiglu] for MLX affine g64 layers.
  int int8_prefill;
  int kv_q4; // NVFP4 attention caches (opt-in; head_dim 256)
  // Decode steps and verify blocks take the src/step_ops.metal kernels
  // (needs q35_forward_steps). Off: the kernels of a one-row prefill chunk.
  int step;
  int fused_qkvz, fused_ba; // Qwen3-Next fused GDN input projections
  // SSD-paged experts: split each MoE layer between route/plan and expert matmuls.
  int split, step_mode;
  uint32_t last_rows, cut_count;
  uint32_t cuts[Q35_MAX_LAYERS], cut_layer[Q35_MAX_LAYERS];
  uint32_t expert_ids, expert_owner, expert_runs;

  qd_matrix embed, head, loop_proj;
  uint32_t exl3_input, exl3_product; // FP32, shared by the row projections
  uint32_t norm_f, loop_scale, loop_decay, loop_initial;
  qd_router router; // Sabi LoopRes (loop.loopres)
  q35_layer layer[Q35_MAX_LAYERS];
  uint16_t visits[QD_MAX_VISITS];
  uint32_t visit_count;
  q35_state state[QD_MAX_VISITS];

  uint32_t io_ids, dummy, logits, pairs, token, allow, image_positions;
  // Verify blocks (Q35_VERIFY): per-row argmax partials and IDs. logits
  // then holds one row per verified ID.
  uint32_t row_vals, row_ids, row_tokens;
  // DFlash2 draft (NULL: none): every forward taps the layers it reads and
  // extends its K and V.
  const block_draft *draft;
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
// or -1 with f->error set. logits Q35_VERIFY (at most Q35_VERIFY_ROWS rows)
// writes every row's logits and greedy ID (row_tokens), saves the
// GatedDeltaNet state and inputs into the per-visit save buffers, and
// requires them to be bound.
enum { Q35_VERIFY = 2, Q35_STEP = 3, Q35_VERIFY_ROWS = 8 };
int q35_forward_build(q35_forward *f, uint32_t start, uint32_t rows, int logits,
                      qd_op *ops, uint32_t max_ops, uint32_t *out_count);

// Rows of the longest verify block the capacity holds.
uint32_t q35_verify_rows(const q35_forward *f);

// Whether every shape of the checkpoint fits the decode kernels.
int q35_forward_steps(const q35_forward *f);

// Build, without running them, the graphs an engine takes its scratch from:
// a whole chunk (or the capacity when smaller) at position 0 with the head,
// then with drafts of either kind a whole verify block, then a decode step,
// then a pass of the draft model. The engine does
// this once when it opens, before any other graph, and the memory planner
// does the same, so scratch_bytes and the plan cover every later graph
// (src/scratch_pool.h).
int q35_forward_prime(q35_forward *f, uint32_t chunk, int verify, qd_op *ops, uint32_t max_ops);

// What a DFlash2 draft for this model must fit.
static inline block_draft_target q35_draft_target(const q35_config *c) {
  return (block_draft_target){BLOCK_DRAFT_QWEN3, c->hidden, c->vocab, c->layers};
}

// After a Q35_VERIFY block, return every GatedDeltaNet visit to its state
// after the block's first keep rows: restore the saved state and rerun the
// conv and recurrence over those rows' saved inputs. Attention caches need
// nothing (the next block overwrites the rejected positions).
int q35_forward_rollback(q35_forward *f, uint32_t keep, qd_op *ops, uint32_t max_ops,
                         uint32_t *out_count);

// Describe the SSD-paged routed expert banks of a Qwen3.5 / Qwen3-Next MoE
// checkpoint (prefix NULL probes the checkpoint for its model prefix).
int q35_moe_map(const q35_config *c, const struct qd_checkpoint *ck, const char *prefix,
                qd_moe_map *m, char *error, size_t size);

#endif
