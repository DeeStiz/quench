// NemoChonk latent MoE on Metal: the ncm_* kernel signatures
// (src/nemochonk_moe.metal) and emit helpers that record one MoE block into a
// qd_graph (docs/nemochonk.md#latent-moe-on-metal-srcnemochonk_moe).
// Metal-free: the planner and the CPU tests build the same op lists.
//
// One block, rows tokens. Inputs are the F32 residual streams [rows, S, dim]
// at the block input (streams_in, before the mixer's write) and after the
// mixer's write (streams_mid). Output out [rows, dim] F32 = routed + shared,
// the update the stream writer takes.
//   ncm_read_norm   shortcut input sc = rmsnorm(read(streams_in)) and shared
//                   input xf = rmsnorm(read(streams_mid)), BF16;
//   ncm_router_logits, ncm_route   F32 gate logits, sigmoid, top K by score
//                   plus the load-balancing bias, weights normalised times
//                   routed_scale;
//   latent down     sc -> lat [rows, latent] (q4g64 or q8g64);
//   routed experts  decode (rows <= NCM_DECODE_ROWS): ncm_expert_up and
//                   ncm_expert_down, one slot per simdgroup row set; prefill:
//                   ncm_plan, ncm_pack and ncm_expert_mm over expert-grouped
//                   16-row tiles in runs of up to four;
//                   MXFP4 experts take the *_mxfp4 kernels and a BF16 router
//                   ncm_router_logits_bf16, over the same grids. GGUF keeps
//                   the up and down matrices in independent ggml formats;
//   ncm_combine_norm   weighted sum of the K expert outputs, latent RMSNorm;
//   latent up, shared expert (w1, ncm_act, w2), ncm_add.
// Other projections use q35_affine_linear for rows <= NCM_DECODE_ROWS and
// affine_staged_q4/q8 above, or the packed kernels of qd_matrix_range.
#ifndef QUENCH_NEMOCHONK_MOE_H
#define QUENCH_NEMOCHONK_MOE_H

#include "layer_ops.h"

#include <stddef.h>
#include <stdint.h>

enum {
  NCM_RECORD = 5,         // table words per expert (see ncm_expert_table)
  NCM_QGROUP = 128,       // expert affine group
  NCM_TILE_ROWS = 16,     // prefill tile rows
  NCM_RUN_TILES = 4,      // tiles per run (64 rows)
  NCM_DECODE_ROWS = 8,    // most rows the decode path takes
  NCM_MAX_EXPERTS = 512,  // ncm_route's threadgroup
  NCM_MAX_TOPK = 16,
  NCM_MAX_STREAMS = 4,
  NCM_MAX_LATENT = 1024,  // ncm_combine_norm holds four values a thread
  NCM_OPS_DECODE = 13,
  NCM_OPS_PREFILL = 15,
};

typedef struct {
  uint32_t dim, latent, hidden, shared_hidden, experts, topk, streams;
  float routed_scale, clamp, eps;
} ncm_dims;

// 0 when the kernels support d; else -1 with a message.
int ncm_dims_check(const ncm_dims *d, char *error, size_t size);

// Expert table record: bits (2, 3 or 4), up code word, up scale index, down
// code word, down scale index. Up is [hidden, latent], down [latent,
// hidden]; each matrix's BF16 scales [rows, cols / 128] are followed by its
// biases. Offsets index the layer's code buffer (uint32 words) and scale
// buffer (BF16 values).
enum { NCM_REC_BITS, NCM_REC_UP, NCM_REC_UP_SB, NCM_REC_DOWN, NCM_REC_DOWN_SB };
uint64_t ncm_expert_code_words(const ncm_dims *d, uint32_t bits); // up + down
uint64_t ncm_expert_scale_values(const ncm_dims *d);              // up + down
// Fills table[experts * NCM_RECORD] for experts packed in ID order, each its
// up then down codes, and returns the code words and scale values in *words
// and *values. -1 for a width other than 2, 3 or 4.
int ncm_expert_table(const ncm_dims *d, const uint8_t *bits, uint32_t *table,
                     uint64_t *words, uint64_t *values);

// Grouped prefill bounds for rows tokens: packed rows (16-row tiles) and runs.
uint32_t ncm_grouped_rows(const ncm_dims *d, uint32_t rows);
uint32_t ncm_grouped_runs(const ncm_dims *d, uint32_t rows);
uint32_t ncm_pad_rows(uint32_t rows); // to a multiple of 16

typedef struct {
  uint64_t sc, xf, logits, ids, wts, lat, mid, y, normed, routed, sh_mid,
      shared, pos, runs, packed;
} ncm_scratch_bytes;
// Scratch for rows tokens in a mode (NCM_DECODE needs rows <= 8; the
// grouped buffers pos, runs and packed are zero there).
ncm_scratch_bytes ncm_scratch_size(const ncm_dims *d, uint32_t rows,
                                   uint32_t mode);

int ncm_ops_register(void);
const qd_signature *ncm_ops_signatures(uint32_t *count);
const char *const *ncm_ops_kernels(uint32_t *count);

typedef struct {
  qd_matrix gate;        // router [experts, dim], BF16 or 4 or 8 bits, group 64
  uint32_t router_bias;   // F32 [experts]
  qd_matrix down, up;    // latent [latent, dim] and [dim, latent]
  qd_matrix shared_w1;   // [shared_hidden, dim]
  qd_matrix shared_w2;   // [dim, shared_hidden]
  uint32_t latent_norm;   // BF16 [latent]
  uint32_t sc_read, ffn_read; // F32 [streams] read logits
  uint32_t sc_norm, ffn_norm; // BF16 [dim]
  uint32_t table, codes, scales; // routed experts (see NCM_REC_*)
  // Separate expert matrices when table is 0. MXFP4: codes U32
  // [experts, rows, cols / 8] and exponents U8 [experts, rows, cols / 32].
  // GGUF: codes point to packed blocks including scales. Both *_ggml
  // fields are the GGUF type numbers (zero for other formats).
  uint32_t up_codes, up_scales, down_codes, down_scales;
  uint32_t up_ggml, down_ggml;
  uint32_t up_stride, down_stride; // GGUF slot bytes, zero for contiguous tensors
} ncm_weights;

typedef struct {
  uint32_t sc, xf, logits, ids, wts, lat, mid, y, normed, routed, sh_mid,
      shared, pos, runs, packed;
} ncm_scratch;

enum { NCM_PREFILL = 0, NCM_DECODE = 1 };

// The two halves of a block. NCM_ROUTE needs only streams_in: it picks the
// experts (ids, and runs for a prefill) and leaves lat. NCM_EXPERTS does the
// rest, so an engine can read missing experts in between.
enum { NCM_ROUTE = 1, NCM_EXPERTS = 2, NCM_WHOLE = NCM_ROUTE | NCM_EXPERTS };

// Records the block's ops into g. NCM_DECODE takes 1 to 8 rows, NCM_PREFILL
// any. Returns 0, or -1 (g->failed set) for unsupported input.
int ncm_emit_block(qd_graph *g, const ncm_dims *d, const ncm_weights *w,
                   const ncm_scratch *s, uint32_t streams_in,
                   uint32_t streams_mid, uint32_t out, uint32_t rows,
                   uint32_t mode);
int ncm_emit_halves(qd_graph *g, const ncm_dims *d, const ncm_weights *w,
                    const ncm_scratch *s, uint32_t streams_in,
                    uint32_t streams_mid, uint32_t out, uint32_t rows,
                    uint32_t mode, uint32_t halves);

#endif
