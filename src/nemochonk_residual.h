// NemoChonk wide residual on Metal: the ncr_* kernel signatures
// (src/nemochonk_residual.metal) and emit helpers that wire the GDP, attention,
// MoE and dense blocks to the three residual streams
// (docs/nemochonk.md#wide-residual-on-metal-srcnemochonk_residual).
// Metal-free: the planner and the CPU tests build the same op lists.
//
// The streams are F32 [rows, S, dim], S = 3. Every branch reads them through
// a connection: x = bf16(rmsnorm(sum_s sigmoid(read[s]) * stream_s) * norm)
// (ncm_read_norm, shared with the MoE block), and writes
//   stream_s <- (1 - max_forget * sigmoid(-keep[s])) * stream_s
//               + 2 * sigmoid(write[s]) * update            (ncr_write).
// Block input and output contracts:
//   GDP and attention mixers  in: x BF16 [rows, dim]; out: BF16 [rows, dim];
//   dense FFN                 in: x BF16 [rows16, dim] from the streams after
//                             the mixer's write; out: BF16 [rows16, dim];
//   MoE                       in: the F32 streams at the block input and after
//                             the mixer's write (two buffers); out: F32
//                             [rows, dim] (routed + shared).
// ncr_write takes a BF16 or an F32 update. In a MoE block the mixer writes the
// block input A into the second stream buffer B (the shortcut reader still
// needs A) and the MoE writes B back into A; other blocks write A in place.
// Either way the block's output is in A.
// The model starts with ncr_embed (affine embedding rows, F32, copied into
// every stream) and ends with ncr_readout (the readout read in F32, before the
// final norm, and its RMSNorm in BF16 for the head).
#ifndef QUENCH_NEMOCHONK_RESIDUAL_H
#define QUENCH_NEMOCHONK_RESIDUAL_H

#include "nemochonk_attn.h"
#include "nemochonk_gdp.h"
#include "nemochonk_moe.h"
#include "qwen35_ops.h"

#include <stddef.h>
#include <stdint.h>

enum {
  NCR_MAX_STREAMS = 4,
  NCR_DECODE_ROWS = 8, // most rows NCR_DECODE takes (GDP, MoE, dense)
};

typedef struct {
  uint32_t dim, streams, dense_hidden;
  float max_forget, eps, clamp;
} ncr_dims;

// 0 when the kernels support d; else -1 with a message.
int ncr_dims_check(const ncr_dims *d, char *error, size_t size);
uint64_t ncr_stream_bytes(const ncr_dims *d, uint32_t rows); // one buffer
uint32_t ncr_pad_rows(uint32_t rows); // to a multiple of 16

int ncr_ops_register(void);
const qd_signature *ncr_ops_signatures(uint32_t *count);
const char *const *ncr_ops_kernels(uint32_t *count);

// The streams [rows, S, dim]: every stream of row r = the affine embedding
// row ids[r] (4 or 8 bits, group 64), fma(code, scale, bias) in F32.
int ncr_emit_embed(q35_graph *g, const ncr_dims *d, uint32_t ids,
                   q35_matrix table, uint32_t streams, uint32_t rows);
// out BF16 [rows, dim] = rmsnorm(read(streams)) * norm (ncm_read_norm).
int ncr_emit_read_norm(q35_graph *g, const ncr_dims *d, uint32_t streams,
                       uint32_t read_logit, uint32_t norm, uint32_t out,
                       uint32_t rows);
// dst = keep * src + wr * update; update BF16 (update_f32 0) or F32.
// dst may be src.
int ncr_emit_write(q35_graph *g, const ncr_dims *d, uint32_t src,
                   uint32_t update, uint32_t update_f32, uint32_t write_logit,
                   uint32_t keep_logit, uint32_t dst, uint32_t rows);
// pre F32 [rows, dim] = read(streams) with the readout logits (before the
// final norm); out BF16 [rows, dim] = rmsnorm(pre) * norm, the head's input.
int ncr_emit_readout(q35_graph *g, const ncr_dims *d, uint32_t streams,
                     uint32_t read_logit, uint32_t norm, uint32_t pre,
                     uint32_t out, uint32_t rows);

// Per-branch connection: read logits F32 [S], norm BF16 [dim], write and
// retention logits F32 [S].
typedef struct {
  uint32_t read, norm, write, keep;
} ncr_connection;

typedef struct {
  q35_matrix w1, w2; // [dense_hidden, dim] and [dim, dense_hidden], 4/8 bits g64
} ncr_dense_weights;

enum { NCR_MIX_GDP = 0, NCR_MIX_ATTN = 1 };
enum { NCR_FFN_NONE = 0, NCR_FFN_DENSE = 1, NCR_FFN_MOE = 2 };

// One block: a mixer and at most one FFN. For a MoE block the FFN reader is
// ffn.read and ffn.norm (they replace moe->ffn_read and moe->ffn_norm); the
// shortcut reader stays moe->sc_read and moe->sc_norm.
typedef struct {
  uint32_t mixer, ffn;
  ncr_connection mix, ffn_conn;
  const ncg_weights *gdp;
  const ncg_cache *gdp_cache;
  const nca_weights *attn;
  const nca_cache *attn_cache;
  const ncm_weights *moe;
  const ncr_dense_weights *dense;
} ncr_block;

typedef struct {
  ncr_dims res;
  ncg_dims gdp;
  nca_dims attn;
  ncm_dims moe;
} ncr_model_dims;

// Scratch shared by every block: x BF16 [rows16, dim] (a reader's output),
// mix BF16 [rows16, dim] (the mixer's output), upd F32 [rows, dim] (the MoE
// update), dense_mid BF16 [rows16, dense_hidden], dense_out BF16 [rows16,
// dim], alt F32 [rows, S, dim] (the second stream buffer), and each kernel
// family's own scratch.
typedef struct {
  uint32_t x, mix, upd, dense_mid, dense_out, alt;
  const ncg_scratch *gdp;
  const nca_scratch *attn;
  const ncm_scratch *moe;
} ncr_scratch;

typedef struct {
  uint64_t x, mix, upd, dense_mid, dense_out, alt;
} ncr_scratch_bytes;
ncr_scratch_bytes ncr_scratch_size(const ncr_dims *d, uint32_t rows);

enum { NCR_PREFILL = 0, NCR_DECODE = 1, NCR_CAPTURE = 2 };

// The dense FFN on x (already read and normed): w1, the clamped squared ReLU,
// w2, BF16 out. NCR_DECODE (rows <= 8) uses q35_affine_linear, NCR_PREFILL
// affine_staged_q4/q8 over rows padded to 16.
int ncr_emit_dense(q35_graph *g, const ncr_dims *d, const ncr_dense_weights *w,
                   uint32_t x, uint32_t mid, uint32_t out, uint32_t rows,
                   uint32_t mode);

// Ops one block records (for graph sizing); 0 for unsupported input.
uint32_t ncr_block_ops(const ncr_model_dims *d, const ncr_block *b,
                       uint32_t pos0, uint32_t rows, uint32_t mode);

// Records one block for rows tokens at positions pos0 .. on the streams in
// buffer streams (the block's input and output). mode NCR_PREFILL (any rows)
// or NCR_DECODE (1 to 8 rows), optionally | NCR_CAPTURE (decode only: the GDP
// mixer writes per-row checkpoints for MTP rollback). Returns 0, or -1
// (g->failed set).
int ncr_emit_block(q35_graph *g, const ncr_model_dims *d, const ncr_block *b,
                   const ncr_scratch *s, uint32_t streams, uint32_t pos0,
                   uint32_t rows, uint32_t mode);
// A MoE block that routes before its mixer runs, with the same result. cut gets
// g->count after the routing and after the mixer: the experts must be in memory
// from the second on. The MoE scratch ids, wts, lat, normed, pos and runs and s->upd
// must not share memory with the mixer's scratch.
int ncr_emit_split_block(q35_graph *g, const ncr_model_dims *d, const ncr_block *b,
                         const ncr_scratch *s, uint32_t streams, uint32_t pos0,
                         uint32_t rows, uint32_t mode, uint32_t cut[2]);

#endif
