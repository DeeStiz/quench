// Formats and kernels of MLX affine matrices. See affine_format.h.
#include "affine_format.h"
#include "checkpoint.h"

#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (size) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
  }
  return -1;
}

// An absent field takes MLX's own default, not the file's: that is what
// mlx.nn.quantize does with an entry that names only some of them.
static json_int_t field(const json_t *entry, const char *key, json_int_t fallback) {
  const json_t *v = json_object_get(entry, key);
  return !v || json_is_null(v) ? fallback : json_is_integer(v) ? json_integer_value(v) : -1;
}

int qd_affine_parse(const json_t *quantization, const char *module,
                    const char *key, qd_affine *out, char *error, size_t size) {
  *out = (qd_affine){0};
  if (!json_is_object(quantization))
    return fail(error, size, "config.json: quantization must be an object");
  const json_t *entry = json_object_get(quantization, key ? key : module);
  // An entry of true quantizes the module with the file's defaults.
  if (!entry || json_is_true(entry))
    entry = quantization;
  if (json_is_false(entry))
    return fail(error, size, "%s is not quantized; Quench reads " QD_AFFINE_SUPPORTED, module);
  if (!json_is_object(entry))
    return fail(error, size, "config.json: the quantization entry of %s must be an object", module);
  const json_t *mode = json_object_get(entry, "mode");
  const char *name = !mode || json_is_null(mode) ? "affine" : json_string_value(mode);
  if (!name || strcmp(name, "affine"))
    return fail(error, size, "%s has quantization mode '%s'; Quench reads " QD_AFFINE_SUPPORTED,
                module, name ? name : "");
  json_int_t bits = field(entry, "bits", 4), group = field(entry, "group_size", 64);
  if (group != 64 || (bits != 4 && bits != 5 && bits != 6 && bits != 8))
    return fail(error, size,
                "%s has %" JSON_INTEGER_FORMAT "-bit codes in groups of %" JSON_INTEGER_FORMAT
                "; Quench reads " QD_AFFINE_SUPPORTED,
                module, bits, group);
  *out = (qd_affine){.bits = (uint8_t)bits, .group = (uint16_t)group};
  return 0;
}

// stages.metal, ple.metal and staged.metal hold the 4 and 8-bit kernels with
// BF16 tables. affine_rows.metal adds the other row kernels and the embedding.
#define KERNELS(BITS, TABLE)                                                    \
  {"affine_vector_rows_q" BITS "_r4" TABLE, "affine_vector_n_2_q" BITS "_r2" TABLE, \
   "affine_vector_three_q" BITS "_r2" TABLE, "affine_vector_four_q" BITS "_r2" TABLE, \
   "affine_vector_n_5_q" BITS "_r2" TABLE, "affine_short_nax_fast_q" BITS TABLE, \
   "affine_staged_rows_q" BITS TABLE, "affine_staged_rows_q" BITS "_swiglu" TABLE}
// Six to eight rows, for qd_affine_rows.
#define MORE_ROWS(BITS, TABLE)                                                  \
  {"affine_vector_n_6_q" BITS "_r2" TABLE, "affine_vector_n_7_q" BITS "_r2" TABLE, \
   "affine_vector_n_8_q" BITS "_r2" TABLE}
#define FORMATS                                                                 \
  FORMAT(0, "4", "") FORMAT(1, "5", "") FORMAT(2, "6", "") FORMAT(3, "8", "")    \
  FORMAT(4, "4", "_f16") FORMAT(5, "5", "_f16") FORMAT(6, "6", "_f16")          \
  FORMAT(7, "8", "_f16")

static const char *const k_kernels[][QD_AFFINE_KERNELS] = {
#define FORMAT(I, BITS, TABLE) [I] = KERNELS(BITS, TABLE),
    FORMATS
#undef FORMAT
};
static const char *const k_more_rows[][8 - QD_AFFINE_ROWS] = {
#define FORMAT(I, BITS, TABLE) [I] = MORE_ROWS(BITS, TABLE),
    FORMATS
#undef FORMAT
};

#define BIT(n) ((uint16_t)(1u << (n)))
#define LINEAR(NAME) {NAME, 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
#define SWIGLU(NAME)                                                            \
  {NAME, 8, BIT(4), BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
static const qd_signature k_signatures[] = {
#define FORMAT(I, BITS, TABLE)                                                  \
  LINEAR("affine_vector_rows_q" BITS "_r4" TABLE)                               \
  LINEAR("affine_vector_n_2_q" BITS "_r2" TABLE)                                \
  LINEAR("affine_vector_three_q" BITS "_r2" TABLE)                              \
  LINEAR("affine_vector_four_q" BITS "_r2" TABLE)                               \
  LINEAR("affine_vector_n_5_q" BITS "_r2" TABLE)                                \
  LINEAR("affine_vector_n_6_q" BITS "_r2" TABLE)                                \
  LINEAR("affine_vector_n_7_q" BITS "_r2" TABLE)                                \
  LINEAR("affine_vector_n_8_q" BITS "_r2" TABLE)                                \
  LINEAR("affine_short_nax_fast_q" BITS TABLE)                                  \
  LINEAR("affine_staged_rows_q" BITS TABLE)                                     \
  SWIGLU("affine_staged_rows_q" BITS "_swiglu" TABLE)
    FORMATS
#undef FORMAT
    LINEAR("affine_embed")
};

int qd_affine_register(void) {
  return qd_register_signatures(k_signatures,
                                (uint32_t)(sizeof k_signatures / sizeof *k_signatures));
}

// Row of the tables above, or -1.
static int slot(qd_affine f) {
  static const int8_t widths[9] = {[4] = 1, [5] = 2, [6] = 3, [8] = 4};
  if (f.group != 64u || f.bits > 8u || !widths[f.bits] ||
      (f.table != QD_TYPE_BF16 && f.table != QD_TYPE_F16))
    return -1;
  return widths[f.bits] - 1 + (f.table == QD_TYPE_F16 ? 4 : 0);
}

const char *const *qd_affine_kernels(qd_affine f) {
  int at = slot(f);
  return at < 0 ? NULL : k_kernels[at];
}

static uint32_t tiles(uint32_t n, uint32_t size) { return (n + size - 1u) / size; }

static void set(qd_op *op, const char *kernel, uint8_t count, const uint32_t params[6],
                uint32_t gx, uint32_t gy, uint32_t width) {
  op->kernel = kernel;
  op->count = count;
  memcpy(op->params, params, 6 * sizeof *params);
  op->groups[0] = gx;
  op->groups[1] = gy;
  op->groups[2] = 1u;
  op->width = width;
}

// Codes and weights are indexed in 32 bits.
static int fits(uint32_t k, uint32_t n, uint32_t m) {
  return k && k % 64u == 0 && n && n % 64u == 0 && m && (uint64_t)k * n <= UINT32_MAX;
}

int qd_affine_rows(qd_affine f, uint32_t k, uint32_t n, uint32_t m, qd_op *op) {
  int at = slot(f);
  if (at < 0 || !fits(k, n, m) || m > 8u)
    return -1;
  // Four output channels a SIMD group and four groups for one row, two and
  // two for more.
  uint32_t channels = m == 1u ? 16u : 4u;
  set(op, m <= QD_AFFINE_ROWS ? k_kernels[at][m - 1u] : k_more_rows[at][m - 1u - QD_AFFINE_ROWS],
      5, (uint32_t[6]){k, n, f.bits, f.group}, n / channels, 1u, m == 1u ? 128u : 64u);
  return 0;
}

int qd_affine_project(qd_affine f, uint32_t k, uint32_t n, uint32_t m, qd_op *op) {
  const char *const *names = qd_affine_kernels(f);
  if (!names || !fits(k, n, m))
    return -1;
  if (m <= QD_AFFINE_ROWS)
    return qd_affine_rows(f, k, n, m, op);
  if (m <= 16u)
    set(op, names[QD_AFFINE_TILE], 5, (uint32_t[6]){k, n, f.bits, f.group, m}, n / 32u, 1u, 256u);
  else
    set(op, names[QD_AFFINE_STAGED], 5, (uint32_t[6]){k, n, m, f.group, n, 0u}, n / 64u,
        tiles(m, 64u), 128u);
  return 0;
}

int qd_affine_swiglu(qd_affine f, uint32_t k, uint32_t n, uint32_t m, qd_op *op) {
  const char *const *names = qd_affine_kernels(f);
  if (!names || !fits(k, n, m))
    return -1;
  set(op, names[QD_AFFINE_SWIGLU], 8, (uint32_t[6]){k, n, m, f.group, n, 0u}, n / 64u,
      tiles(m, 64u), 128u);
  return 0;
}

int qd_affine_embed(qd_affine f, uint32_t k, uint32_t m, float eps, qd_op *op) {
  if (slot(f) < 0 || !fits(k, 64u, m))
    return -1;
  uint32_t eps_bits;
  memcpy(&eps_bits, &eps, sizeof eps_bits);
  set(op, "affine_embed", 5,
      (uint32_t[6]){k, m, eps_bits, f.bits, f.group, f.table == QD_TYPE_F16}, 1u, m, 256u);
  return 0;
}

static float from_bf16(uint32_t v) {
  float out;
  v <<= 16;
  memcpy(&out, &v, sizeof out);
  return out;
}

// To the nearest BF16, ties to even.
static float round_bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return from_bf16((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void qd_affine_weights(qd_affine f, const uint32_t *codes, const uint16_t *scales,
                       const uint16_t *biases, size_t count, float *out) {
  uint32_t mask = (1u << f.bits) - 1u;
  for (size_t at = 0; at < count; at += 32) {
    // 32 codes fill f.bits words and share a scale and a bias.
    const uint32_t *words = codes + at / 32 * f.bits;
    float scale = from_bf16(scales[at / f.group]), bias = from_bf16(biases[at / f.group]);
    float q[32];
    for (uint32_t i = 0; i < 32; ++i) {
      uint32_t bit = i * f.bits, shift = bit % 32, code = words[bit / 32] >> shift;
      if (shift + f.bits > 32u)
        code |= words[bit / 32 + 1] << (32u - shift);
      q[i] = (float)(code & mask);
    }
    for (uint32_t i = 0; i < 32; ++i)
      out[at + i] = round_bf16(fmaf(q[i], scale, bias));
  }
}
