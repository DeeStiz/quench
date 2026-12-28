// Prompt projections on 8-bit inputs (pure C23). docs/int8-prefill.md.
//
// The matrix units of Apple GPU family 10 (M5) multiply small integers about
// twice as fast as BF16. A prompt batch's projection inputs are rounded to
// signed 8-bit codes once, with one step and base per row and block of 256, and
// every projection that reads them multiplies those codes by the stored 4-bit
// weight codes. A weight group's sum is an exact 32-bit integer. Steps, scales
// and offsets are applied to it in FP32, so the only new rounding is the
// input's.
//
// Only prompt batches use this. Decoding and draft verification multiply too
// few rows to gain, and keep the kernels whose rows agree with each other.
//
// Nothing here knows a model family. An adapter asks qd_int8_prefill once,
// while it opens, and adds the pack and the product to its own graph.
#ifndef QUENCH_INT8_PREFILL_H
#define QUENCH_INT8_PREFILL_H

#include "graph_ir.h"
#include "hardware.h"

#include <stddef.h>
#include <stdint.h>

// The precision asked for (--prefill, qd_engine_options.prefill).
typedef enum {
  QD_PREFILL_DEFAULT = 0, // what QD_PREFILL_UNSET says
  QD_PREFILL_AUTO,        // 8-bit where qd_gpu_support.int8_prefill holds
  QD_PREFILL_BF16,
  QD_PREFILL_INT8, // 8-bit on any GPU with the integer matrix units
} qd_prefill;

// What an unset choice means.
#define QD_PREFILL_UNSET QD_PREFILL_BF16

// "auto", "bf16" or "int8". Returns -1 for anything else.
int qd_prefill_parse(const char *text, qd_prefill *out);

// 1 when prompt batches take the 8-bit kernels on this Mac. why, when given,
// says in one line what decided it.
int qd_int8_prefill(qd_prefill choice, const qd_hardware *h, char *why, size_t size);

// Shapes the kernels take: k inputs in whole blocks of 256 (packed INT4) or 64
// (MLX affine g64), n outputs in whole tiles, and enough rows to repay packing.
int qd_int8_fits(uint32_t k, uint32_t n, uint32_t m);
int qd_int8_fits_g64(uint32_t k, uint32_t n, uint32_t m);

// Scratch for the codes and the steps of m rows of k inputs.
uint64_t qd_int8_code_bytes(uint32_t k, uint32_t m);
uint64_t qd_int8_step_bytes(uint32_t k, uint32_t m);
uint64_t qd_int8_step_bytes_g64(uint32_t k, uint32_t m);

// Register the kernels' signatures (idempotent), and their names.
int qd_int8_register(void);
const char *const *qd_int8_kernels(uint32_t *count);

// Each sets op's kernel, params, grid, width and count.
//
// Codes and steps of x[m, k] in blocks of 256. The buffers are x, codes, steps.
void qd_int8_pack(uint32_t k, uint32_t m, qd_op *op);
// y[m, n] = x[m, k] W^T for packed INT4 weights in groups of 256, a weight
// being (code + offset) * scale with FP16 tables. The buffers are codes, W's
// three, y, steps.
void qd_int8_packed(uint32_t k, uint32_t n, uint32_t m, qd_op *op);
// y[m, n] = silu(y) * (x W^T), after a product left the gate in y. The same
// buffers. Both products and the SiLU round to BF16 before they are used.
void qd_int8_packed_swiglu(uint32_t k, uint32_t n, uint32_t m, qd_op *op);

// Codes and steps of x[m, k] in blocks of 64 (for MLX affine g64 weights).
void qd_int8_pack_g64(uint32_t k, uint32_t m, qd_op *op);
// y[m, n] = x[m, k] W^T for MLX affine 4 or 8-bit weights in groups of 64,
// a weight being code * scale + bias with BF16 (f16 == 0) or F16 (f16 != 0)
// tables. Buffers: codes, W's three, y, steps.
void qd_int8_affine_g64(uint32_t k, uint32_t n, uint32_t m, uint32_t bits, int f16, qd_op *op);
// y[m, n] = silu(y) * (x W^T) for 4-bit MLX affine g64 weights.
void qd_int8_affine_g64_swiglu(uint32_t k, uint32_t n, uint32_t m, int f16, qd_op *op);

#endif
