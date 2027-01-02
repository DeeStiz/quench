// The scratch buffers Gemma 4 allocates once at open, as byte sizes in the
// order the adapter creates them (src/gemma4.c state(), then
// gemma4_moe_alloc in src/gemma4_moe.c). quench check adds up the same lists
// (src/plan_gemma4.c).
#ifndef QUENCH_GEMMA4_SCRATCH_H
#define QUENCH_GEMMA4_SCRATCH_H

#include "expert_layer.h"
#include "gemma4_config.h"
#include "gemma4_step.h"
#include "gemma4_table.h"
#include "int8_prefill.h"

#include <stddef.h>
#include <stdint.h>

// Scratch for opt-in 8-bit prompt projections (int8_pack_g64 + int8_affine_q*_g64).
// Zero when chunk < 64.
static inline void gemma4_int8_scratch_sizes(const gemma4_config *c, uint32_t chunk,
                                             size_t *codes, size_t *steps) {
  if (chunk < 64u) {
    *codes = *steps = 0;
    return;
  }
  uint32_t max_d =
      c->global_head_dim > c->head_dim ? c->global_head_dim : c->head_dim;
  uint32_t max_k = c->hidden;
  uint32_t max_q = c->heads * max_d;
  uint32_t max_ff = gemma4_max_ff(c);
  if (max_q > max_k)
    max_k = max_q;
  if (max_ff > max_k)
    max_k = max_ff;
  if (c->layer_inputs > max_k)
    max_k = c->layer_inputs;
  max_k = (max_k + 63u) & ~63u;
  *codes = (size_t)qd_int8_code_bytes(max_k, chunk);
  *steps = (size_t)qd_int8_step_bytes_g64(max_k, chunk);
}

enum {
  GEMMA4_PARTS = 256,              // split-K parts of a global attention step
  GEMMA4_GLOBAL_RECORD = 512 + 2,  // values each part keeps for a head
  GEMMA4_SCRATCH = 26,             // buffers state() creates (zero: none)
  GEMMA4_PARTIAL = 15,             // the one with the parts of attention
  GEMMA4_MOE_SCRATCH = 13,         // buffers gemma4_moe_alloc creates (zero: none)
};

static inline uint32_t gemma4_row_global_parts(uint32_t gpu_cores) {
  return qd_hardware_scale_parts_pow2(GEMMA4_PARTS, 32u, 512u, gpu_cores);
}
static inline uint32_t gemma4_row_local_parts(uint32_t gpu_cores) {
  return qd_hardware_scale_parts_pow2(16u, 4u, 32u, gpu_cores);
}

// chunk: the most rows of a step (at most the capacity). copy_limit: the most
// copied drafts a verify step checks, 0 without copying.
static inline void gemma4_scratch_sizes_for(const gemma4_config *c, uint32_t chunk,
                                            uint32_t capacity, uint32_t copy_limit,
                                            uint32_t gpu_cores,
                                            size_t bytes[GEMMA4_SCRATCH]) {
  uint32_t H = c->hidden, FF = gemma4_max_ff(c), V = c->vocab, HEADS = c->heads;
  // The inputs of every layer for a row, unpacked in the gate buffer.
  uint32_t P = c->layers * c->layer_inputs;
  uint32_t gate = FF > P ? FF : P, summed = H > P ? H : P;
  size_t table[GEMMA4_TABLE_PARTS];
  gemma4_table_strides(c, table);
  // The packed projection writes complete 16-row fragments, including
  // the tail. Only real rows reach normalization, attention and the cache.
  uint32_t m = (chunk + 15u) & ~15u;
  uint32_t max_d =
      c->global_head_dim > c->head_dim ? c->global_head_dim : c->head_dim;
  uint32_t max_q = HEADS * max_d;
  uint32_t loc_kv = c->kv_heads * c->head_dim;
  uint32_t glb_kv = c->global_kv_heads * c->global_head_dim;
  uint32_t max_kv = loc_kv > glb_kv ? loc_kv : glb_kv;
  // Decode steps have kernels of their own (gemma4_step.h) at these sizes. A
  // file whose widths those lack keeps the row kernels and the same buffers.
  uint32_t rows = gemma4_step_shapes(c) ? copy_limit + 1u : 0u;
  size_t partial =
      capacity > 128
          ? (size_t)gemma4_row_global_parts(gpu_cores) * HEADS * GEMMA4_GLOBAL_RECORD * 4u
          : 4u;
  size_t step_parts = (size_t)gemma4_step_part_bytes_for(c, rows, gpu_cores);
  const size_t sizes[GEMMA4_SCRATCH] = {
      (size_t)m * 4u,          // ids
      (size_t)m * 4u,          // ends
      (size_t)m * H * 2u,      // x
      (size_t)m * H * 2u,      // hidden
      (size_t)m * H * 2u,      // update
      (size_t)m * max_q * 2u,  // q
      (size_t)m * max_q * 2u,  // qr
      (size_t)m * max_q * 2u,  // context
      (size_t)m * max_kv * 2u, // k
      (size_t)m * max_kv * 2u, // v
      (size_t)m * max_kv * 2u, // kr
      (size_t)m * max_kv * 2u, // vr
      (size_t)m * gate * 2u,   // gate
      (size_t)m * FF * 2u,     // up
      (size_t)H * 2u,          // last
      partial > step_parts ? partial : step_parts, // partial
      (size_t)V * 2u * (copy_limit + 1u),        // logits
      (size_t)(V / QD_ARGMAX_SPAN) * 8u,        // pairs
      4u * ((size_t)copy_limit + 1u),            // token
      (size_t)rows * (H / 16u) * 4u,             // squares
      (size_t)rows * (summed / 16u) * 4u,        // update_squares
      P ? (size_t)m * 4u : 0u,                   // table_rows
      (size_t)m * table[0],                      // table_codes
      (size_t)m * table[1],                      // table_scales
      (size_t)m * table[2],                      // table_biases
      (size_t)m * P * 2u,                        // inputs
  };
  for (uint32_t i = 0; i < GEMMA4_SCRATCH; i++)
    bytes[i] = sizes[i];
}

static inline void gemma4_scratch_sizes(const gemma4_config *c, uint32_t chunk,
                                        uint32_t capacity, uint32_t copy_limit,
                                        size_t bytes[GEMMA4_SCRATCH]) {
  gemma4_scratch_sizes_for(c, chunk, capacity, copy_limit, 0, bytes);
}

// The parts of attention where short prompt chunks check the drafts of a draft
// model (a GGUF file, whose formats the decode steps lack). Each row then has as
// many parts as it has alone, so that it computes the same bits.
static inline size_t gemma4_row_part_bytes_for(const gemma4_config *c, uint32_t capacity,
                                               uint32_t rows, uint32_t gpu_cores) {
  uint32_t max_parts = gemma4_row_global_parts(gpu_cores);
  uint32_t parts = (capacity + 63u) / 64u;
  if (parts > max_parts)
    parts = max_parts;
  size_t each = (size_t)parts * c->heads * GEMMA4_GLOBAL_RECORD * 4u;
  size_t step = (size_t)gemma4_step_part_bytes_for(c, rows, gpu_cores);
  return rows * each > step ? rows * each : step;
}

static inline size_t gemma4_row_part_bytes(const gemma4_config *c, uint32_t capacity,
                                           uint32_t rows) {
  return gemma4_row_part_bytes_for(c, capacity, rows, 0);
}

// The MoE block's buffers. Steps of at most eight rows take only the first
// seven; the grouped buffers are zero then.
static inline void gemma4_moe_scratch_sizes(const gemma4_config *c, uint32_t chunk,
                                            size_t bytes[GEMMA4_MOE_SCRATCH]) {
  uint32_t m = (chunk + 15u) & ~15u;
  uint32_t H = c->hidden, E = c->num_experts, K = c->top_k, MF = c->moe_ff;
  uint32_t max_slots = chunk * K;
  uint32_t small_slots = (chunk < 8u ? chunk : 8u) * K;
  uint32_t max_cap = chunk > 8u ? qd_expert_rows(max_slots, E) : 0u;
  uint32_t max_bound = chunk > 8u ? qd_expert_runs(max_slots, E) : 0u;
  const size_t sizes[GEMMA4_MOE_SCRATCH] = {
      (size_t)m * H * 2u,                                  // r_in
      (size_t)m * E * 2u,                                  // r_logits
      (size_t)max_slots * 4u,                              // ids
      (size_t)max_slots * 4u,                              // wts
      (size_t)m * H * 2u,                                  // h2_in
      (size_t)m * H * 2u,                                  // h2_out
      (size_t)small_slots * MF * 2u,                       // mid_small
      chunk > 8u ? (size_t)max_slots * 4u : 0u,            // pos
      chunk > 8u ? (size_t)(max_cap / 16u) * 4u : 0u,      // owner
      chunk > 8u ? (size_t)(max_bound + 1u) * 4u : 0u,     // runs
      chunk > 8u ? (size_t)max_cap * 4u : 0u,              // source
      chunk > 8u ? (size_t)max_cap * MF * 2u : 0u,         // mid
      chunk > 8u ? (size_t)max_cap * H * 2u : 0u,          // packed_out
  };
  for (uint32_t i = 0; i < GEMMA4_MOE_SCRATCH; i++)
    bytes[i] = sizes[i];
}

#endif
