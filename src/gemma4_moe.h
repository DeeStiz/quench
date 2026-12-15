// Modular Gemma 4 Mixture-of-Experts subsystem (router + sparse SwitchGLU
// experts). Completely decoupled from dense Gemma 4 layers; allocated and
// emitted only when cfg->enable_moe is nonzero.
#ifndef QUENCH_GEMMA4_MOE_H
#define QUENCH_GEMMA4_MOE_H

#include "gemma4_config.h"
#include "qwen35_ops.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
  uint32_t r_in;       // [padded_m, H] BF16 router normalized input
  uint32_t r_logits;   // [padded_m, E] BF16 router projection output
  uint32_t ids;        // [chunk * K] U32 top-k expert indices
  uint32_t wts;        // [chunk * K] F32 top-k routing weights (with per_expert_scale)
  uint32_t h2_in;      // [padded_m, H] BF16 pre_feedforward_layernorm_2 output
  uint32_t h2_out;     // [padded_m, H] BF16 post_feedforward_layernorm_2 output
  uint32_t mid_small;  // [8 * K, moe_ff] BF16 decode/short-batch GeGLU mid
  // Prefill expert-grouped buffers (allocated when chunk > 8)
  uint32_t pos;        // [chunk * K] U32 packed row index per slot
  uint32_t owner;      // [max_tiles] U32 expert owner per 32-row tile
  uint32_t runs;       // [max_bound + 1] U32 run table for affine_staged_q4
  uint32_t packed_in;  // [max_cap, H] BF16 expert-grouped input rows
  uint32_t g_buf;      // [max_cap, moe_ff] BF16 expert-grouped gate / geglu
  uint32_t u_buf;      // [max_cap, moe_ff] BF16 expert-grouped up
  uint32_t packed_out; // [max_cap, H] BF16 expert-grouped down output
  uint32_t max_cap;
  uint32_t max_bound;
} gemma4_moe_scratch;

// Register gemma4_moe_* kernel signatures with the barrier planner (idempotent).
int gemma4_moe_register(void);

// Kernel names to precompile when warming a Gemma 4 MoE model.
const char *const *gemma4_moe_kernels(uint32_t *count);

// Allocate MoE scratch buffers on the active stage device and accumulate bytes
// into *scratch_bytes, enforcing limit.
int gemma4_moe_alloc(const gemma4_config *c, uint32_t chunk,
                     gemma4_moe_scratch *s, uint64_t *scratch_bytes,
                     uint64_t limit, char *error, size_t error_size);

// Emit the parallel MoE branch and combine with the dense branch h1:
//   x_in      : [m, H] post-attention residual stream (unmodified)
//   h1_in     : [m, H] post_feedforward_layernorm_1(mlp(pre_ff(x_in)))
//   work_buf  : [m, H] scratch buffer (receives raw expert output, then h1 + h2)
// On return, work_buf holds h1 + post_feedforward_layernorm_2(experts(pre_ff2(x_in))).
void gemma4_moe_emit(q35_graph *g, const gemma4_config *c,
                     const gemma4_moe_layer *ml, const gemma4_moe_scratch *s,
                     uint32_t x_in, uint32_t h1_in, uint32_t work_buf,
                     uint32_t m, uint32_t pos);

#endif
