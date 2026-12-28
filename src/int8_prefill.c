#include "int8_prefill.h"

#include <stdio.h>
#include <string.h>

enum {
  BLOCK = 256, // inputs that share a step, and codes in a packed INT4 group
  G64 = 64,    // inputs in an MLX affine g64 group
  TILE = 64,   // rows and outputs of a tile
  // Fewer rows spend more on packing than the products save.
  MIN_ROWS = 64,
};

#define BIT(n) ((uint16_t)(1u << (n)))
#define AFFINE_SIG(NAME) {NAME, 6, BIT(4), BIT(1) | BIT(2) | BIT(3)}

static const qd_signature k_signatures[] = {
    {"int8_pack", 3, BIT(1) | BIT(2), 0},
    {"int8_packed_q4", 6, BIT(4), BIT(0) | BIT(1)},
    {"int8_packed_q4_swiglu", 6, BIT(4), BIT(0) | BIT(1)},
    {"int8_pack_g64", 3, BIT(1) | BIT(2), 0},
    AFFINE_SIG("int8_affine_q4_g64"),
    AFFINE_SIG("int8_affine_q4_g64_f16"),
    AFFINE_SIG("int8_affine_q4_g64_swiglu"),
    AFFINE_SIG("int8_affine_q4_g64_swiglu_f16"),
    AFFINE_SIG("int8_affine_q8_g64"),
    AFFINE_SIG("int8_affine_q8_g64_f16"),
};

static const char *const k_kernels[] = {
    "int8_pack", "int8_packed_q4", "int8_packed_q4_swiglu",
    "int8_pack_g64",
    "int8_affine_q4_g64", "int8_affine_q4_g64_f16",
    "int8_affine_q4_g64_swiglu", "int8_affine_q4_g64_swiglu_f16",
    "int8_affine_q8_g64", "int8_affine_q8_g64_f16",
};

int qd_int8_register(void) {
  return qd_register_signatures(k_signatures,
                                (uint32_t)(sizeof k_signatures / sizeof *k_signatures));
}

const char *const *qd_int8_kernels(uint32_t *count) {
  *count = (uint32_t)(sizeof k_kernels / sizeof *k_kernels);
  return k_kernels;
}

int qd_prefill_parse(const char *text, qd_prefill *out) {
  if (!strcmp(text, "auto"))
    *out = QD_PREFILL_AUTO;
  else if (!strcmp(text, "bf16"))
    *out = QD_PREFILL_BF16;
  else if (!strcmp(text, "int8"))
    *out = QD_PREFILL_INT8;
  else
    return -1;
  return 0;
}

int qd_int8_prefill(qd_prefill choice, const qd_hardware *h, char *why, size_t size) {
  qd_gpu_support support;
  qd_hardware_support(h, &support);
  if (choice == QD_PREFILL_DEFAULT)
    choice = QD_PREFILL_UNSET;
  int on = 0;
  const char *reason = "--prefill bf16";
  if (choice != QD_PREFILL_BF16) {
    // An assumed Mac with no family makes no claim, so it plans for BF16.
    if (!support.integer_units)
      reason = "the GPU has no fast integer matrix units; they start with the M5";
    else if (choice == QD_PREFILL_INT8)
      on = 1, reason = "--prefill int8";
    else if (!support.int8_prefill)
      reason = "the 8-bit kernels have not been tested on this macOS; --prefill int8 uses them";
    else
      on = 1, reason = "an M5 or newer";
  }
  if (why && size)
    snprintf(why, size, "%s", reason);
  return on;
}

int qd_int8_fits(uint32_t k, uint32_t n, uint32_t m) {
  // Weight codes and outputs are indexed in 32 bits.
  return m >= MIN_ROWS && k && k % BLOCK == 0 && n && n % TILE == 0 &&
         (uint64_t)k * n <= UINT32_MAX;
}

int qd_int8_fits_g64(uint32_t k, uint32_t n, uint32_t m) {
  return m >= MIN_ROWS && k && k % G64 == 0 && n && n % TILE == 0 &&
         (uint64_t)k * n <= UINT32_MAX;
}

static uint32_t tiles(uint32_t n, uint32_t size) { return (n + size - 1u) / size; }
static uint32_t padded(uint32_t m) { return tiles(m, TILE) * TILE; }

uint64_t qd_int8_code_bytes(uint32_t k, uint32_t m) { return (uint64_t)k * padded(m); }

uint64_t qd_int8_step_bytes(uint32_t k, uint32_t m) {
  return (uint64_t)(k / BLOCK) * padded(m) * 4u * sizeof(float);
}

uint64_t qd_int8_step_bytes_g64(uint32_t k, uint32_t m) {
  return (uint64_t)(k / G64) * padded(m) * 4u * sizeof(float);
}

static void set(qd_op *op, const char *kernel, uint8_t count, uint32_t k, uint32_t n,
                uint32_t m, uint32_t gx, uint32_t gy, uint32_t width) {
  op->kernel = kernel;
  op->count = count;
  op->params[0] = k;
  op->params[1] = n;
  op->params[2] = m;
  op->groups[0] = gx;
  op->groups[1] = gy;
  op->groups[2] = 1u;
  op->width = width;
}

void qd_int8_pack(uint32_t k, uint32_t m, qd_op *op) {
  // Rows past m repeat the last one, so a tile never multiplies stale codes.
  set(op, "int8_pack", 3, k, 0, m, k / BLOCK, padded(m), 32u);
}

void qd_int8_packed(uint32_t k, uint32_t n, uint32_t m, qd_op *op) {
  set(op, "int8_packed_q4", 6, k, n, m, n / TILE, tiles(m, TILE), 128u);
}

void qd_int8_packed_swiglu(uint32_t k, uint32_t n, uint32_t m, qd_op *op) {
  set(op, "int8_packed_q4_swiglu", 6, k, n, m, n / TILE, tiles(m, TILE), 128u);
}

void qd_int8_pack_g64(uint32_t k, uint32_t m, qd_op *op) {
  // One SIMD group packs four consecutive 64-input blocks of one row.
  set(op, "int8_pack_g64", 3, k, 0, m, tiles(k / G64, 4u), padded(m), 32u);
}

void qd_int8_affine_g64(uint32_t k, uint32_t n, uint32_t m, uint32_t bits, int f16, qd_op *op) {
  const char *kernel = bits == 8u ? (f16 ? "int8_affine_q8_g64_f16" : "int8_affine_q8_g64")
                                  : (f16 ? "int8_affine_q4_g64_f16" : "int8_affine_q4_g64");
  set(op, kernel, 6, k, n, m, n / TILE, tiles(m, TILE), 128u);
}

void qd_int8_affine_g64_swiglu(uint32_t k, uint32_t n, uint32_t m, int f16, qd_op *op) {
  const char *kernel = f16 ? "int8_affine_q4_g64_swiglu_f16" : "int8_affine_q4_g64_swiglu";
  set(op, kernel, 6, k, n, m, n / TILE, tiles(m, TILE), 128u);
}
