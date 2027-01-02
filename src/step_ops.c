// Decode ops; see step_ops.h.
#include "step_ops.h"
#include "checkpoint.h"
#include "ggml_types.h"
#include "gguf.h"
#include "hardware.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define BIT(n) (1u << (n))

// As declared in src/step_ops.metal (tests/qwen35_signature_test.py).
#define FORMAT(NAME, FORMAT, COUNT, WRITES)                                                        \
  {"q35_step_" NAME "_" FORMAT, COUNT, WRITES, 0}, {"q35_step_" NAME "_" FORMAT "_rows", COUNT, WRITES, 0}
#define FORMATS(NAME, COUNT, WRITES)                                                               \
  FORMAT(NAME, "q3", COUNT, WRITES), QD_STEP_Q4_SIGNATURES("q35_step_" NAME, COUNT, WRITES),       \
      FORMAT(NAME, "q5", COUNT, WRITES), FORMAT(NAME, "q6", COUNT, WRITES),                        \
      FORMAT(NAME, "q8", COUNT, WRITES), FORMAT(NAME, "bf16", COUNT, WRITES)
#define F16_TABLES(NAME, COUNT, WRITES)                                                            \
  FORMAT(NAME, "q3_f16", COUNT, WRITES), FORMAT(NAME, "q4_f16", COUNT, WRITES),                    \
      FORMAT(NAME, "q5_f16", COUNT, WRITES), FORMAT(NAME, "q6_f16", COUNT, WRITES),                \
      FORMAT(NAME, "q8_f16", COUNT, WRITES)
static const qd_signature signatures[] = {
    {"q35_step_inverse", 1, BIT(0), 0},
#define X(TYPE, TYPE_NAME)                                                                         \
  FORMAT("project", #TYPE_NAME, 6, BIT(5)), FORMAT("glu", #TYPE_NAME, 9, BIT(8)),                  \
      FORMAT("residual", #TYPE_NAME, 8, BIT(5) | BIT(6) | BIT(7)),                                 \
      FORMAT("conv", #TYPE_NAME, 9, BIT(6) | BIT(7) | BIT(8)),
    QD_GGML_TYPES(X)
#undef X
    QD_STEP_Q4_SIGNATURES("q35_step_head", 6, BIT(5)),
    FORMAT("head", "q4_f16", 6, BIT(5)),
    FORMATS("project", 6, BIT(5)),
    FORMATS("glu", 9, BIT(8)),
    FORMATS("residual", 8, BIT(5) | BIT(6) | BIT(7)),
    FORMATS("conv", 9, BIT(6) | BIT(7) | BIT(8)),
    F16_TABLES("project", 6, BIT(5)),
    F16_TABLES("glu", 9, BIT(8)),
    F16_TABLES("residual", 8, BIT(5) | BIT(6) | BIT(7)),
    {"q35_step_norm", 4, BIT(2) | BIT(3), 0},
    {"q35_step_recur", 9, BIT(7) | BIT(8), 0},
    {"q35_step_heads", 9, BIT(6) | BIT(7) | BIT(8), 0},
    {"q35_step_spans_2", 4, BIT(3), 0},
    {"q35_step_spans_4", 4, BIT(3), 0},
    {"q35_step_spans_6", 4, BIT(3), 0},
    {"q35_step_spans_8", 4, BIT(3), 0},
    {"q35_step_spans_12", 4, BIT(3), 0},
    {"q35_step_spans_16", 4, BIT(3), 0},
    {"q35_step_merge", 3, BIT(2), 0},
};
#undef F16_TABLES
#undef FORMATS
#undef FORMAT

int qd_step_register(void) {
  return qd_register_signatures(signatures, sizeof signatures / sizeof *signatures);
}

const qd_signature *qd_step_signatures(uint32_t *count) {
  *count = sizeof signatures / sizeof *signatures;
  return signatures;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, k, bufs, params, gx, gy, gz, w)                                                    \
  qd_emit((g), (k), bufs, (uint32_t)(sizeof(bufs) / sizeof(uint32_t)), params,                    \
          (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

// BF16 matrices have no scales or biases; their slots repeat the weight.
static uint32_t scales(qd_matrix w) { return w.bits ? w.scales : w.weight; }
static uint32_t biases(qd_matrix w) { return w.bits ? w.biases : w.weight; }

#define ROWS(NAME, verify) ((verify) ? "q35_step_" NAME "_rows" : "q35_step_" NAME)

// The kernels of the packed types, for one row and for a verify block.
typedef struct {
  const char *project[2], *glu[2], *residual[2], *conv[2];
} packed_kernels;
static const packed_kernels *packed(uint32_t bits) {
#define PAIR(NAME) {"q35_step_" NAME, "q35_step_" NAME "_rows"}
#define X(TYPE, TYPE_NAME)                                                                         \
  [TYPE] = {PAIR("project_" #TYPE_NAME), PAIR("glu_" #TYPE_NAME), PAIR("residual_" #TYPE_NAME),    \
            PAIR("conv_" #TYPE_NAME)},
  static const packed_kernels kernels[] = {QD_GGML_TYPES(X)};
#undef X
#undef PAIR
  return &kernels[bits - QD_TYPE_GGML];
}

#define PICK(KIND, w, verify, rows)                                                                \
  ((w).bits >= QD_TYPE_GGML ? packed((w).bits)->KIND[(verify) != 0]                                \
   : (w).bits == 3          ? ROWS(#KIND "_q3", verify)                                            \
   : (w).bits == 4          ? QD_STEP_Q4_KERNEL("q35_step_" #KIND, verify, rows)                   \
   : (w).bits == 5          ? ROWS(#KIND "_q5", verify)                                            \
   : (w).bits == 6          ? ROWS(#KIND "_q6", verify)                                            \
   : (w).bits == 8          ? ROWS(#KIND "_q8", verify)                                            \
                            : ROWS(#KIND "_bf16", verify))
#define PICK_TABLE(KIND, w, s)                                                                     \
  (!(s)->f16 || !(w).bits ? PICK(KIND, w, (s)->verify, (s)->rows)                                  \
   : (w).bits == 3        ? ROWS(#KIND "_q3_f16", (s)->verify)                                     \
   : (w).bits == 4        ? ROWS(#KIND "_q4_f16", (s)->verify)                                     \
   : (w).bits == 5        ? ROWS(#KIND "_q5_f16", (s)->verify)                                     \
   : (w).bits == 6        ? ROWS(#KIND "_q6_f16", (s)->verify)                                     \
                          : ROWS(#KIND "_q8_f16", (s)->verify))

// Weight columns per SIMD group (STEP_FORMAT in src/step_ops.metal). Four
// SIMD groups share a threadgroup, except where the 16 residual channels of
// one threadgroup need more.
static uint32_t columns(const qd_step *s) { return s->verify ? 4u : 2u; }

void qd_step_norm(qd_graph *g, qd_step *s, uint32_t w) {
  s->norm = w;
  s->has_norm = 1;
  EMIT(g, "q35_step_norm", B(s->x, w, s->scaled, s->squares), B(s->H, s->offset),
       s->H / QD_STEP_SPAN, s->rows, 1, 32);
}

// Q5_K and Q5_1 can give a large common weight to every channel, amplifying
// the rounding in bf16(x * norm). Form that product in F32 in the dot instead.
// GGML has no external scale table or group size, so pass norm and its flags
// in those slots. If x was reused, scaled is still the original weighted row.
static uint32_t step_input(const qd_step *s, qd_matrix *w) {
  if (w->bits != QD_TYPE_GGML + QG_TYPE_Q5_K && w->bits != QD_TYPE_GGML + QG_TYPE_Q5_1)
    return s->scaled;
  w->group = s->has_norm ? 2u | s->offset : 0;
  if (!s->has_norm)
    return s->scaled;
  w->scales = s->norm;
  return s->x;
}

static void project(qd_graph *g, const qd_step *s, qd_matrix w, uint32_t y, uint32_t N,
                    int head, int tuned) {
  // Process configuration is fixed before constructing any saved graph.
  static thread_local uint32_t simds;
  if (!simds) {
    const char *width = getenv("QUENCH_PROJECT_SIMDS");
    simds = width && !strcmp(width, "8") ? 8u : width && !strcmp(width, "2") ? 2u : 4u;
  }
  const char *mode = head ? getenv("QUENCH_HEAD_RMS") : NULL;
  int shared = w.bits == 4 && (mode ? !strcmp(mode, "1") : tuned);
  if (shared)
    EMIT(g, "q35_step_inverse", B(s->squares), B(s->H, qd_f32_bits(s->eps)), 1, s->rows, 1, 32);
  uint32_t x = step_input(s, &w);
  EMIT(g,
       !shared  ? PICK_TABLE(project, w, s)
       : s->f16 ? ROWS("head_q4_f16", s->verify)
                : QD_STEP_Q4_KERNEL("q35_step_head", s->verify, s->rows),
       B(x, s->squares, w.weight, scales(w), biases(w), y),
       B(s->H, N, s->rows, w.group, qd_f32_bits(s->eps)),
       up(N, simds * columns(s)), 1, 1, simds * 32u);
}

void qd_step_project(qd_graph *g, const qd_step *s, qd_matrix w, uint32_t y, uint32_t N) {
  project(g, s, w, y, N, 0, 0);
}

void qd_step_head(qd_graph *g, const qd_step *s, qd_matrix w, uint32_t y, uint32_t N, int tuned) {
  project(g, s, w, y, N, 1, tuned);
}

void qd_step_glu(qd_graph *g, const qd_step *s, qd_matrix gate, qd_matrix upw, uint32_t y,
                 uint32_t N) {
  uint32_t x = step_input(s, &gate);
  EMIT(g, PICK_TABLE(glu, gate, s),
       B(x, s->squares, gate.weight, scales(gate), biases(gate), upw.weight, scales(upw),
         biases(upw), y),
       B(s->H, N, s->rows, gate.group, qd_f32_bits(s->eps)), up(N, 2u * columns(s)), 1, 1, 128);
}

void qd_step_residual(qd_graph *g, qd_step *s, uint32_t in, qd_matrix w, uint32_t K,
                      int normed, uint32_t next) {
  s->norm = next;
  s->has_norm = normed;
  EMIT(g, PICK_TABLE(residual, w, s),
       B(in, w.weight, scales(w), biases(w), normed ? next : in, s->x, s->scaled, s->squares),
       B(K, s->H, s->rows, w.group, s->offset | (normed ? 2u : 0u)), s->H / QD_STEP_SPAN, 1, 1,
       32u * QD_STEP_SPAN / columns(s));
}

void qd_step_conv(qd_graph *g, const qd_step *s, qd_matrix w, uint32_t taps, uint32_t state,
                  uint32_t y, uint32_t save, uint32_t C, uint32_t T) {
  uint32_t x = step_input(s, &w);
  EMIT(g, PICK(conv, w, s->verify, s->rows),
       B(x, s->squares, w.weight, scales(w), biases(w), taps, state, y, save ? save : y),
       B(s->H, C, s->rows, w.group, qd_f32_bits(s->eps), T), up(C, 4u * columns(s)), 1, 1, 128);
}

void qd_step_recur(qd_graph *g, uint32_t conv, uint32_t a, uint32_t b, uint32_t z,
                   uint32_t a_log, uint32_t dt_bias, uint32_t w, uint32_t state, uint32_t out,
                   uint32_t rows, uint32_t Hk, uint32_t Hv, float qk_eps, float eps) {
  EMIT(g, "q35_step_recur", B(conv, a, b, z, a_log, dt_bias, w, state, out),
       B(rows, Hk, Hv, qd_f32_bits(qk_eps), qd_f32_bits(eps)), Hv, 1, 1, 256);
}

void qd_step_heads(qd_graph *g, const qd_step *s, uint32_t qp, uint32_t k, uint32_t v,
                   uint32_t q_norm, uint32_t k_norm, uint32_t positions, uint32_t q,
                   uint32_t k_cache, uint32_t v_cache, uint32_t heads, uint32_t kv_heads,
                   uint32_t pos0, uint32_t cap, float theta) {
  EMIT(g, "q35_step_heads",
       B(qp, k, v, q_norm, k_norm, positions ? positions : qp, q, k_cache, v_cache),
       B(heads, kv_heads, pos0, cap, qd_f32_bits((float)log2((double)theta)),
         qd_f32_bits(s->eps), s->offset | (positions ? 2u : 0u)),
       heads + 2u * kv_heads, s->rows, 1, 256);
}

// Runs the keys split into. More query heads make a key cost more registers
// and time, and gain from more runs (docs/experiments.md, December 22, 2026).
// Always a power of two >= 8 so n / simds (simds 4 or 8) is exact.
static uint32_t spans_for(uint32_t heads, uint32_t kv_heads, uint32_t gpu_cores) {
  uint32_t base = heads / kv_heads > 4u ? 128u : 64u;
  return qd_hardware_scale_parts_pow2(base, 8u, 256u, gpu_cores);
}

uint64_t qd_step_record_bytes_for(uint32_t rows, uint32_t heads, uint32_t kv_heads,
                                  uint32_t gpu_cores) {
  return (uint64_t)rows * heads * spans_for(heads, kv_heads, gpu_cores) * 258u * 4u;
}

uint64_t qd_step_record_bytes(uint32_t rows, uint32_t heads, uint32_t kv_heads) {
  return qd_step_record_bytes_for(rows, heads, kv_heads, 0);
}

void qd_step_attention_for(qd_graph *g, uint32_t q, uint32_t k_cache, uint32_t v_cache,
                           uint32_t rec, uint32_t qp, uint32_t out, uint32_t pos0, uint32_t rows,
                           uint32_t cap, uint32_t heads, uint32_t kv_heads, float scale,
                           uint32_t gpu_cores) {
  uint32_t G = heads / kv_heads, n = spans_for(heads, kv_heads, gpu_cores);
  uint32_t parts = (G == 12 || G == 16) ? 2u : 1u;
  // Eight pairs of queries and value accumulators need more registers per lane.
  uint32_t simds = (G == 8 || G == 16) ? 4u : 8u;
  const char *kernel = G == 2    ? "q35_step_spans_2"
                       : G == 4  ? "q35_step_spans_4"
                       : G == 6  ? "q35_step_spans_6"
                       : G == 12 ? "q35_step_spans_12"
                       : G == 16 ? "q35_step_spans_16"
                                 : "q35_step_spans_8";
  EMIT(g, kernel, B(q, k_cache, v_cache, rec), B(pos0, n, cap, heads, qd_f32_bits(scale)),
       kv_heads * parts, n / simds, rows, 32u * simds);
  EMIT(g, "q35_step_merge", B(rec, qp, out), B(n, heads), heads, rows, 1, 256);
}

void qd_step_attention(qd_graph *g, uint32_t q, uint32_t k_cache, uint32_t v_cache, uint32_t rec,
                       uint32_t qp, uint32_t out, uint32_t pos0, uint32_t rows, uint32_t cap,
                       uint32_t heads, uint32_t kv_heads, float scale) {
  qd_step_attention_for(g, q, k_cache, v_cache, rec, qp, out, pos0, rows, cap, heads, kv_heads,
                        scale, 0);
}
