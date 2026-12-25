// Reusable Qwen3.5 hybrid-block ops (src/qwen35_ops.metal): the kernels'
// signature table and one emit helper per op. The helpers record qd_op
// dispatches with explicit buffer handles into a q35_graph; callers own
// buffer allocation, submission and barrier planning (qd_plan_ops), so any
// adapter or component (the Qwen3.5 LM, a drafter, a DiT tower or text
// encoder) can compose them.
//
// Shapes are parameters: head counts, head dimensions (attention D <= 256,
// % 32; GatedDeltaNet Dk <= 256, % 32; Dv % 4), rotary width, conv kernel
// (<= 8). BF16 linear rows require 8-byte alignment and K % 8 == 0.
// Packed affine rows have K divisible by the group size (32, 64 or 128).
#ifndef QUENCH_QWEN35_OPS_H
#define QUENCH_QWEN35_OPS_H

#include "decode_graph.h"

#include <stddef.h>
#include <stdint.h>

// Register the q35_* signatures with qd_register_signatures (idempotent).
int q35_ops_register(void);
// The signature table and the kernels the helpers can emit (for pipeline
// precompilation); *count receives the length.
const qd_signature *q35_ops_signatures(uint32_t *count);
const char *const *q35_ops_kernels(uint32_t *count);
// The kernels of 5 and 6-bit matrices, which neither of the lists has.
const qd_signature *q35_wide_table(uint32_t *count);

typedef struct {
  qd_op *ops;
  uint32_t count, max;
  int failed;
  char *error;
  size_t error_size;
} q35_graph;

void q35_emit(q35_graph *g, const char *kernel, const uint32_t *buffers,
              uint32_t nbuf, const uint32_t *params, uint32_t nparam,
              uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width);

uint32_t q35_f32_bits(float v);
uint16_t q35_bf16_bits(float v); // round to nearest even
float q35_bf16_round(float v);

// Set in the key heads (Hk) of the recurrences when value heads that share a key
// head are apart (q35_config.tiled_heads).
#define Q35_TILED_HEADS 0x80000000u

// RMSNorm flags.
enum { Q35_NORM_OFFSET = 1u, Q35_NORM_NO_WEIGHT = 2u };

// out[r] = table[ids[r]] (BF16 rows of width H).
typedef struct {
  uint32_t weight, scales, biases, bits, group; // bits 0: BF16, from QD_TYPE_GGML: packed
} q35_matrix;

void q35_matrix_embed(q35_graph *g, uint32_t ids, q35_matrix w, uint32_t out,
                      uint32_t H, uint32_t rows);
void q35_matrix_range(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                      uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                      uint32_t y_row, uint32_t y_col);
void q35_matrix_linear(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                       uint32_t K, uint32_t N, uint32_t M);

// q35_matrix_range for projections that may have many rows. At
// Q35_ROWS_MIN rows or more, BF16 and affine matrices with K % 8 == 0
// take q35_matrix_rows; fewer rows keep the row kernels. Same bits either way.
enum { Q35_ROWS_MIN = 8 };
void q35_matrix_project(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                        uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                        uint32_t y_row, uint32_t y_col);
// The same product through q35_linear_rows / q35_affine_rows_q4/q8 at any M:
// every output has the bits of q35_op_linear / q35_matrix_range (the lanes
// split K and nest the FMAs as the row kernels do), but each weight load
// serves 8 rows and each input load 4 columns. Returns -1 (nothing emitted)
// for other code widths or K % 8 != 0.
int q35_matrix_rows(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                    uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                    uint32_t y_row, uint32_t y_col);

// Matrix-unit prefill (src/staged.metal, src/qwen35_prefill.metal). Each
// returns -1 with nothing emitted when the shape does not fit (fewer than
// Q35_STAGED_ROWS rows, K or N not divisible by 64, BF16 weights, a head_dim
// other than 256) and the caller takes the row kernels. Rounding differs from
// those by about one BF16 step, so a prompt's logits depend slightly on where
// its chunks end; Qwen3.5's verify blocks and decode steps never come here.
enum { Q35_STAGED_ROWS = 16 };
int q35_matrix_staged(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                      uint32_t K, uint32_t N, uint32_t M, uint32_t y_row,
                      uint32_t y_col);
// y[M, N] = silu(x . gate^T) * (x . up^T).
int q35_glu_staged(q35_graph *g, uint32_t x, q35_matrix gate, q35_matrix upw,
                   uint32_t y, uint32_t K, uint32_t N, uint32_t M);
// The same two for any number of rows. A tile costs the same for 1 to 64, so
// this pays from about nine (LFM3's verify blocks).
int q35_matrix_tile(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                    uint32_t K, uint32_t N, uint32_t M, uint32_t y_row,
                    uint32_t y_col);
int q35_glu_tile(q35_graph *g, uint32_t x, q35_matrix gate, q35_matrix upw,
                 uint32_t y, uint32_t K, uint32_t N, uint32_t M);
// Causal attention over BF16 caches, as q35_op_attention with kv_len 0.
int q35_op_attention_prefill(q35_graph *g, uint32_t q, uint32_t k_cache,
                             uint32_t v_cache, uint32_t out, uint32_t pos0,
                             uint32_t rows, uint32_t cap, uint32_t heads,
                             uint32_t kv_heads, uint32_t D, float scale);
const qd_signature *q35_prefill_table(uint32_t *count);
const char *const *q35_prefill_kernels(uint32_t *count);

void q35_op_embed(q35_graph *g, uint32_t ids, uint32_t table, uint32_t out,
                  uint32_t H, uint32_t rows);
// y[M, N] = x[M, K] . W[N, K]^T.
void q35_op_linear(q35_graph *g, uint32_t x, uint32_t w, uint32_t y,
                   uint32_t K, uint32_t N, uint32_t M);
// y[r * y_row + y_col + n] = x[r] . W[w_row + n] for n < N (same bits as
// q35_op_linear for those rows).
void q35_op_linear_range(q35_graph *g, uint32_t x, uint32_t w, uint32_t y,
                         uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                         uint32_t y_row, uint32_t y_col);
// RMSNorm of `vectors` vectors of n values; vector v is head v % heads of
// row v / heads at x + row * in_row + head * in_head (elements), written at
// out + row * out_row + head * out_head.
void q35_op_rmsnorm(q35_graph *g, uint32_t x, uint32_t w, uint32_t out,
                    uint32_t n, float eps, uint32_t flags, uint32_t vectors,
                    uint32_t heads, uint32_t in_row, uint32_t in_head,
                    uint32_t out_row, uint32_t out_head);
// sum = x + r (+ r2 when r2 is nonzero); normed = rmsnorm(sum, w) when
// normed is nonzero. dummy stands in for absent buffers.
void q35_op_add_rmsnorm(q35_graph *g, uint32_t x, uint32_t r, uint32_t r2,
                        uint32_t w, uint32_t sum, uint32_t normed,
                        uint32_t dummy, uint32_t H, float eps, uint32_t flags,
                        uint32_t rows);
// In-place rotary embedding of the first rot channels of each head at
// positions pos0 + row.
void q35_op_mrope(q35_graph *g, uint32_t x, uint32_t heads,
                  uint32_t head_stride, uint32_t row_stride,
                  uint32_t positions, float theta, uint32_t rows);
void q35_op_rope(q35_graph *g, uint32_t x, uint32_t heads,
                 uint32_t head_stride, uint32_t row_stride, uint32_t rot,
                 uint32_t pos0, float theta, uint32_t rows);
// The same rotation with the frequencies and channel pairs of a span-wide
// head, applied to its first rot / 2 pairs only (partial_rotary_factor).
void q35_op_rope_prefix(q35_graph *g, uint32_t x, uint32_t heads,
                        uint32_t head_stride, uint32_t row_stride, uint32_t rot,
                        uint32_t span, uint32_t pos0, float theta, uint32_t rows);
// Rotates adjacent channels (2i, 2i + 1) instead of the two halves of a head.
void q35_op_rope_pairs(q35_graph *g, uint32_t x, uint32_t heads,
                       uint32_t head_stride, uint32_t row_stride, uint32_t rot,
                       uint32_t pos0, float theta, uint32_t rows);
void q35_op_kv_append(q35_graph *g, uint32_t k, uint32_t v, uint32_t k_cache,
                      uint32_t v_cache, uint32_t start, uint32_t cap,
                      uint32_t kv_heads, uint32_t D, uint32_t rows);
// kv_len 0: causal at positions pos0 + row; else bidirectional over kv_len
// keys.
void q35_op_attention(q35_graph *g, uint32_t q, uint32_t k_cache,
                      uint32_t v_cache, uint32_t out, uint32_t pos0,
                      uint32_t rows, uint32_t cap, uint32_t heads,
                      uint32_t kv_heads, uint32_t D, float scale,
                      uint32_t kv_len);
// NVFP4 caches (src/nvfp4.h rows of D / 2 + D / 8 bytes, [kv_heads, cap,
// row]): q35_op_kv_append quantizing each row (D <= 256, % 32), and causal
// q35_op_attention over them for D == 256. Each row is still computed
// independently of the others, so a chunk gives the bits of one-row steps.
void q35_op_kv_append_q4(q35_graph *g, uint32_t k, uint32_t v, uint32_t k_cache,
                         uint32_t v_cache, uint32_t start, uint32_t cap,
                         uint32_t kv_heads, uint32_t D, uint32_t rows);
void q35_op_attention_q4(q35_graph *g, uint32_t q, uint32_t k_cache,
                         uint32_t v_cache, uint32_t out, uint32_t pos0,
                         uint32_t rows, uint32_t cap, uint32_t heads,
                         uint32_t kv_heads, float scale);
void q35_op_gate_mul(q35_graph *g, uint32_t a, uint32_t gate, uint32_t y,
                     uint32_t width, uint32_t D, uint32_t g_row,
                     uint32_t g_head, uint32_t g_off, uint32_t rows);
// The gate with one value per head: y = a * sigmoid(gate[row, head]).
void q35_op_head_gate(q35_graph *g, uint32_t a, uint32_t gate, uint32_t y,
                      uint32_t heads, uint32_t D, uint32_t rows);
void q35_op_swiglu(q35_graph *g, uint32_t gate, uint32_t up, uint32_t y,
                   uint32_t count);
void q35_op_conv_silu(q35_graph *g, uint32_t x, uint32_t w, uint32_t state,
                      uint32_t y, uint32_t rows, uint32_t C, uint32_t K,
                      uint32_t x_row);
// a_log contains one F32 log decay rate per value head.
void q35_op_gdn_recur(q35_graph *g, uint32_t conv, uint32_t a, uint32_t b,
                      uint32_t a_log, uint32_t dt_bias, uint32_t state,
                      uint32_t y, uint32_t rows, uint32_t Hk, uint32_t Hv,
                      uint32_t Dk, uint32_t Dv, uint32_t x_row, float eps);
void q35_op_gated_rmsnorm(q35_graph *g, uint32_t y, uint32_t z, uint32_t w,
                          uint32_t out, uint32_t Dv, float eps, uint32_t heads,
                          uint32_t z_row, uint32_t rows);
// Sabi-Noema 1.5 router. Saved rows and their inverse RMS are local to
// one forward chunk. The two passes never share KV or GatedDeltaNet state.
typedef struct {
  uint32_t a[9], b[9], query_norm, key_norm, keys, pseudo, bias;
} q35_router;

typedef struct {
  uint32_t bank, inv, low, query;
} q35_route_work;

void q35_op_loopres(q35_graph *g, const q35_router *r, q35_route_work w,
                    uint32_t x, uint32_t slot, uint32_t rows, float eps);

void q35_op_loop_boundary(q35_graph *g, uint32_t h, uint32_t proj,
                          uint32_t write, uint32_t initial, uint32_t scale,
                          uint32_t decay, uint32_t out, uint32_t H, int first,
                          int ortho, uint32_t pos0, float eps, uint32_t rows);
// Greedy ID over V logits into token[0]: allow (bitmap, nonzero handle) and
// an optional inclusive block range [lo, hi] (block 0 for none). pairs must
// hold (V + 4095) / 4096 uint2 entries.
void q35_op_argmax(q35_graph *g, uint32_t logits, uint32_t allow,
                   uint32_t pairs, uint32_t token, uint32_t dummy, uint32_t V,
                   int block, uint32_t lo, uint32_t hi);
void q35_op_copy(q35_graph *g, uint32_t src, uint32_t dst, uint32_t count,
                 uint32_t src_off, uint32_t dst_off);

// ---- Bidirectional (diffusion) tower entries --------------------------------
// y[r * y_row + y_off + c] = bf16(y + bias[c]) (bias nonzero), then
// bf16(. + res[r * res_row + c]) (res nonzero), for c < N; in place.
void q35_op_bias_add(q35_graph *g, uint32_t y, uint32_t bias, uint32_t res,
                     uint32_t dummy, uint32_t N, uint32_t y_row,
                     uint32_t y_off, uint32_t res_row, uint32_t rows);
// y = bf16(x * bf16(sigmoid(x))) over count BF16 values.
void q35_op_silu(q35_graph *g, uint32_t x, uint32_t y, uint32_t count);
// Depthwise conv + SiLU of a whole sequence from a zero state; reverse scans
// the rows last to first (the output stays in row order).
void q35_op_conv_silu_dir(q35_graph *g, uint32_t x, uint32_t w, uint32_t y,
                          uint32_t rows, uint32_t C, uint32_t K,
                          uint32_t x_row, int reverse);
// GatedDeltaNet recurrence of a whole sequence from a zero state with the
// ACE DiT's L2 normalization (rsqrt(sum(x^2) + eps), query times Dk^-0.5) and
// F32 gates; reverse scans the rows last to first.
void q35_op_gdn_scan(q35_graph *g, uint32_t conv, uint32_t a, uint32_t b,
                     uint32_t a_log, uint32_t dt_bias, uint32_t y,
                     uint32_t rows, uint32_t Hk, uint32_t Hv, uint32_t Dk,
                     uint32_t Dv, uint32_t x_row, float eps, int reverse);
// Per head: out_row += scale * softmax(q K^T / sqrt(D)) V against `slots`
// fixed rows (key, value: [heads, slots, D]); rows query rows starting at
// element q_off (stride q_row), written from out_off (stride out_row).
void q35_op_refiner(q35_graph *g, uint32_t q, uint32_t key, uint32_t value,
                    uint32_t out, uint32_t rows, uint32_t heads,
                    uint32_t slots, uint32_t D, uint32_t q_row,
                    uint32_t q_off, uint32_t out_row, uint32_t out_off,
                    float scale);

// Offset RMSNorm computed in F32 with the F32 weight (1 + w) and one BF16
// rounding (upstream ACE `_rms`); strided vectors as q35_op_rmsnorm.
void q35_op_rmsnorm_f32(q35_graph *g, uint32_t x, uint32_t w, uint32_t out,
                        uint32_t n, float eps, uint32_t vectors,
                        uint32_t heads, uint32_t in_row, uint32_t in_head,
                        uint32_t out_row, uint32_t out_head);
// sum = bf16(x + r) (sum must not alias x or r); normed = the F32 offset
// RMSNorm of sum.
void q35_op_add_rmsnorm_f32(q35_graph *g, uint32_t x, uint32_t r, uint32_t w,
                            uint32_t sum, uint32_t normed, uint32_t H,
                            float eps, uint32_t rows);

// BF16 addmm with one rounding, writing to a column range of y.
void q35_op_linear_bias_range(q35_graph *g, uint32_t x, uint32_t w, uint32_t bias,
                              uint32_t y, uint32_t K, uint32_t N, uint32_t M,
                              uint32_t y_row, uint32_t y_off);

enum { Q35_ARGMAX_SPAN = 4096 };

#endif
