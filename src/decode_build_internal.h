// Internal types and helpers shared by decode_build.c, decode_build_layers.c,
// and decode_build_draft.c. Pure C23, zero Metal dependency.
#ifndef QUENCH_DECODE_BUILD_INTERNAL_H
#define QUENCH_DECODE_BUILD_INTERNAL_H

#include "decode_graph.h"
#include "affine_widen.h"
#include "qwen4_mlx.h"
#include "checkpoint.h"
#include "ple_layout.h"
#include "target_sampling.h"
#include "tuning.h"
#include "dflash.h"
#include "qwen4_config.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The dimensions come from src/qwen4_config.h, which the config check
// compares a checkpoint against; docs/qwen4-dimensions.md lists the kernels
// and thread-group shapes below that are written for the same values.
enum {
  HIDDEN = Q4_HIDDEN,
  STREAMS = Q4_STREAMS,
  PADDED = 32, // one row padded to a 32-row tile
  LOW = Q4_HC_LOWRANK,
  VOCAB = Q4_VOCAB_IDS,
  MAX_LAYERS = 64,
  TABLE = 8192, // binding hash slots, a power of two
};
_Static_assert(Q4_MAX_LAYERS <= MAX_LAYERS, "the per-layer tables hold every accepted model");

typedef struct {
  char *name;
  uint32_t handle;
  uint32_t rank;
  uint64_t size;
  uint64_t rows, columns;
  uint8_t dtype;
} binding;

typedef struct {
  uint32_t w, s, b;
  uint32_t k, n, bits, group;
  uint32_t exl3_bits2, book, offsets, plain; // packed rate or expert offsets, or plain dtype
  uint32_t code, isign, osign, skip; // trellis words per tile, signs and output offset
  // Of experts in ggml's packed blocks; NULL for MLX's codes. s and b are then w,
  // and bits and group those of the Q4 kernels that these stand in for.
  const struct qd_expert_kernels *packed;
} affine;

// The kernels of routed experts, which differ only in how they unpack weights.
typedef struct qd_expert_kernels {
  uint32_t type;                             // GGML type
  const char *glu, *down[2];                 // few rows; down with m->rows_mtp or without
  const char *prompt_glu, *prompt_linear;
} qd_expert_kernels;

typedef struct {
  uint32_t norm;
  affine down, up, inject;
  uint8_t has_inject; // the final mixer has no block injection
} hyper;

typedef struct {
  affine qkv, z, a, b, out;
  uint32_t conv1d, a_log, dt_bias, norm;
  uint32_t conv[2], state[2];
  uint32_t conv_snapshots, state_snapshots; // batched verification only
  uint32_t verify_conv[2], verify_gb[2];    // deferred DeltaNet rollback
} delta;

typedef struct {
  affine q, k, v, index, o;
  affine index_full; // all 640 columns: index queries and keys (sparse)
  uint32_t q_norm, k_norm, index_norm, index_q_norm;
  uint32_t keys, values, index_cache, positions;
  uint32_t bank, pooled, block_positions;
  uint8_t has_bank; // a block index exists when capacity / 4 > 512
} attention;

typedef struct {
  uint32_t gate;              // BF16 router
  uint32_t glu[12], down[6];  // switch then shared expert, (w, s, b) each
  affine shared_gate;
  // Prefill: gate, up and down of the routed (switch) and shared experts,
  // and the aligned shared down projection for the 8-row staged kernel.
  affine expert[3], shared[3];
  uint32_t shared_down_aligned[3];
} moe;

typedef struct {
  hyper attn_hyper, mlp_hyper;
  delta delta;
  attention attention;
  moe moe;
} layer;

typedef struct {
  uint32_t packed, packed_alt, scale, conv_state, conv1d;
  affine key, value;
  uint32_t norm_key, norm_query, norm_conv;
} ple;

typedef struct {
  uint32_t input_norm, post_norm;
  uint32_t attn_conv_base, attn_conv_proj;
  uint32_t q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
  uint32_t mlp_conv_base, mlp_conv_proj;
  uint32_t gate_proj, up_proj, down_proj;
  uint32_t keys, values; // [2, QD_DFLASH_WINDOW, 128] BF16
} dflash_layer;

typedef struct {
  uint64_t size;
  uint32_t *handles;
  uint32_t count, capacity, cursor;
} pool;

struct qd_model {
  qd_stage_hooks hooks;
  uint32_t capacity, layers, ple_layer;
  uint8_t kinds[MAX_LAYERS];
  uint32_t layer_start[MAX_LAYERS + 1];
  qd_kv_schedule *kv_schedule;
  binding table[TABLE];
  uint32_t bound;
  int prepared, trellis;
  layer layer[MAX_LAYERS];
  hyper mixer;
  ple ple;
  uint32_t embed[3], head[3];
  int exl3;
  affine exl3_head;
  uint32_t dummy, ids, embedded, positions, boundary, output, gate, mixed;
  uint32_t residual[2], scores, winners, token;
  // Checkpoint draft head (optional): one attention layer, its own cache.
  int has_head;
  layer draft;
  hyper head_mixer;
  uint32_t head_norm[2]; // pre-FC norms: embedding, hidden
  affine head_fc[2];     // fc_embedding, fc_hidden
  uint32_t head_ids, head_embedded, head_hidden, head_positions, row_token;
  // Chained drafts in one submission: draft i reads draft_ids (i = 0) or
  // draft_token[i - 1], draft_hidden[i] and draft_positions[i], and writes
  // draft_token[i]; its residual is copied to draft_hidden[i + 1].
  uint32_t draft_ids, draft_hidden[3], draft_positions[3], draft_token[3];
  // Batched verification (optional): per-row states and outputs.
  int has_batch;
  // batch_scores[r - 3] holds the logits of an r-row verification, 3 <= r <= 8.
  uint32_t verify_normed, accepted, batch_scores[QD_VERIFY_ROWS - 2],
      row_tokens[QD_VERIFY_ROWS];
  // Scratch pools by exact size, as ForwardDevice keeps them: sparse
  // attention adds sizes as the index grows, so the table grows too.
  pool *pools;
  uint32_t pool_count, pool_capacity;
  uint32_t *pool_slots, pool_slot_count; // size hash -> pool index + 1
  uint32_t *touched, touched_count;      // pools used since the last scope
  // Per build.
  int max_class; // the GPU architecture name ends in "s" (Max class)
  int verify_rows; // NativeTarget.verify: per-row projections for 2-8 rows
  uint32_t ple_row;  // bytes of a packed n-gram row (QD_PLE_ROW_*)
  uint32_t ple_rows; // rows of packed PLE n-grams the bound buffer holds
  uint32_t max_rows; // largest prefill chunk (qd_model_max_rows), 8 by default
  // qd_model_long_attention: partitions over the selected keys for up to
  // QD_VERIFY_ROWS sparse rows (0: the masked plan), and wider block selection.
  uint32_t picked_parts;
  int wide_select;
  // qd_model_deferred_delta: replay accepted DeltaNet rows on the next verify
  // instead of writing per-row state_snapshots (516 MiB).
  int deferred_delta;
  uint32_t pending_delta;
  // qd_model_fast_decode: fused HC down+inject, simd_sum up+mix, router-overlapped MoE.
  int fast_decode;
  uint32_t resume_at; // Start of a split full-K prompt chunk, or zero.
  int resume_full_k;
  // qd_model_int8_prefill: prompt chunks multiply 8-bit inputs.
  int int8_prefill;
  // qd_model_matrix_verify: verify seven or more rows on the matrix units.
  int matrix_verify;
  int rows_mtp;  // Strict depth-two verification with corrected draft state.
  // qd_model_quant_kv: QAT-native NVFP4 KV cache (160 B/row, 3.2x smaller).
  int quant_kv;
  uint32_t ple_slot;
  // DFlash2 block-diffusion draft model (optional).
  int has_dflash;
  uint32_t dflash_mask_token;
  uint32_t dflash_tap_layers[5];
  uint32_t dflash_fc, dflash_hidden_norm, dflash_norm, dflash_hidden_proj;
  dflash_layer dflash_layer[5];
  uint32_t dflash_taps, dflash_ids, dflash_proj_h;
  uint32_t dflash_topk_p1_vals, dflash_topk_p1_ids, dflash_topk_p1_bad;
  uint32_t dflash_topk_vals, dflash_topk_ids, dflash_topk_meta;
  // GPU top-64 and stochastic draft sampling (own_state + has_batch).
  int has_topk, sampling_mode;
  qd_sampling sample;
  uint32_t vocab_seen, topk_p1_vals, topk_p1_ids, topk_p1_bad;
  uint32_t topk_vals, topk_ids, topk_meta;
  uint32_t draft_dist_ids[3], draft_dist_probs[3], draft_dist_n[3];
  // Scratch buffers created so far, and the most allowed (0: no limit).
  uint64_t scratch_bytes, scratch_limit;
  int capture;     // keep each verified row's recurrent and PLE state
  qd_op *ops;
  uint32_t op_count, op_max;
  // qd_model_reserve: asked for memory before rows are appended to the caches.
  int (*reserve)(void *ctx, uint32_t end);
  void *reserve_ctx;
  // Handles of byte-aligned weight views, one bit each.
  uint8_t *byte_aligned;
  uint32_t byte_aligned_size;
  // qd_model_own_state: create unbound roles (and the batch roles).
  int own_state, own_batch;
  // Buffers created here, zeroed again by qd_model_reset_state.
  struct created {
    uint32_t handle;
    uint64_t size;
  } *created;
  uint32_t created_count, created_capacity;
  char error[256];
};

typedef struct {
  uint32_t mixed, residual, injection;
} hyper_out;

// Where Stage.linear runs a projection above eight rows: the stage, and
// within it the projections that take their own kernels.
enum {
  IN_HYPER,     // hyper-connection mix projections
  IN_MIX_DOWN,  // the hyper-connection's input_mix_weight_down
  IN_DELTA,     // DeltaNet qkv, z and out projections
  IN_DELTA_AB,  // DeltaNet a and b gate projections
  IN_ATTENTION, // self-attention projections
  IN_MLP,       // shared expert and router
};

#define LIST(...) ((const uint32_t[]){__VA_ARGS__})
#define LEN(...) (sizeof((uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t))
#define B(...) LIST(__VA_ARGS__), LEN(__VA_ARGS__)
#define P(...) LIST(__VA_ARGS__), LEN(__VA_ARGS__)
#define NONE LIST(0), 0
#define OP(m, kernel, buffers, params, gx, gy, gz, width)                      \
  qd_db_emit(m, kernel, buffers, params, gx, gy, gz, width)
// Device.flat: one thread per element in 128-wide groups.
#define FLAT(m, kernel, buffers, count, params)                                \
  qd_db_emit(m, kernel, buffers, params, ((count) + 127) / 128, 1, 1, 128)

// Rows padded to 32-row tiles.
static inline uint32_t tile_rows(uint32_t n) { return (n + 31) / 32 * 32; }

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

// decode_build.c
int qd_db_fail(qd_model *m, const char *format, ...);
uint32_t qd_db_need(qd_model *m, uint64_t size, const char *format, ...);
int qd_db_has_binding(qd_model *m, const char *name);

// decode_build_layers.c
void qd_db_scope(qd_model *m);
void qd_db_embed(qd_model *m, uint32_t ids, uint32_t out, uint32_t rows, uint32_t copies);
uint32_t qd_db_alloc(qd_model *m, uint64_t size);
void qd_db_emit(qd_model *m, const char *kernel, const uint32_t *buffers,
                uint32_t count, const uint32_t *params, uint32_t param_count,
                uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width);
uint32_t qd_db_linear_rows(qd_model *m, uint32_t x, const affine *a,
                           int window, uint32_t rows);
uint32_t qd_db_linear_rows_nax(qd_model *m, uint32_t x, const affine *a,
                               int window, uint32_t rows, int nax);
void qd_db_int8_weights(qd_model *m);
uint32_t qd_db_linear_large(qd_model *m, uint32_t x, const affine *a,
                            uint32_t rows, int where);
hyper_out qd_db_hyper_rows(qd_model *m, const hyper *h, uint32_t x,
                           const uint32_t *write, uint32_t residual_to,
                           uint32_t mixed_to, uint32_t injection_to,
                           uint32_t rows);
hyper_out qd_db_hyper_block(qd_model *m, const hyper *h, uint32_t x,
                            const uint32_t *write, uint32_t residual_to,
                            uint32_t mixed_to, uint32_t injection_to);
uint32_t qd_db_normalized_rows(qd_model *m, uint32_t x, uint32_t weight,
                               uint32_t positions, uint32_t dim, uint32_t heads,
                               uint32_t stride, uint32_t step, uint32_t rows);
void qd_db_append_rows(qd_model *m, const attention *a, uint32_t k,
                       uint32_t value, uint32_t raw, uint32_t pos,
                       uint32_t start, uint32_t rows, uint32_t stride);
uint32_t qd_db_attention_block(qd_model *m, const attention *a, uint32_t x,
                               uint32_t start, uint32_t pos, uint32_t rows);
void qd_db_moe_block(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                     uint32_t rows);
void qd_db_head_project(qd_model *m, uint32_t rows, uint32_t row);
void qd_db_fast_head(qd_model *m, uint32_t x, uint32_t out, uint32_t limit,
                     uint32_t row, uint32_t rows);

#endif
