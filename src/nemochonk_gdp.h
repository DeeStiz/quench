// NemoChonk gated DeltaProduct (GDP) mixer on Metal: the ncg_* kernel
// signatures (src/nemochonk_gdp.metal) and emit helpers that record one GDP
// block into a q35_graph (docs/nemochonk.md#gdp-mixer-on-metal-srcnemochonk_gdp). Metal-free:
// the planner and the CPU tests build the same op lists.
//
// One block, rows tokens of BF16 input x [rows, dim] to BF16 out [rows, dim]:
//   q, k, v  q4g64 projections into one [rows, C] buffer (C = H * 128 *
//            (1 + J) + H * J * Dv), decay and beta (q8g64) into [rows, H *
//            (1 + J)], output gate z (q4g64) into [rows, H * Dv];
//   ncg_conv  causal depthwise conv + SiLU over the C channels;
//   ncg_prefill (chunked, any rows) or ncg_decode (rows <= NCG_DECODE_ROWS,
//            optional per-row checkpoints) for the F32 recurrence;
//   ncg_gate_norm, then wo (q4g64).
// The state is F32 [H, Dv, 128]; the conv window BF16 [conv - 1, C]. Both are
// read and written in place.
#ifndef QUENCH_NEMOCHONK_GDP_H
#define QUENCH_NEMOCHONK_GDP_H

#include "qwen35_ops.h"

#include <stddef.h>
#include <stdint.h>

enum {
  NCG_KEY_DIM = 128,     // fixed by the kernels' lane layout
  NCG_CHUNK = 8,         // tokens ncg_prefill stages per step
  NCG_DECODE_ROWS = 8,   // most rows one ncg_decode dispatch takes
  NCG_MAX_HOUSEHOLDER = 4,
  NCG_MAX_CONV = 8,
  NCG_OPS_PER_BLOCK = 10,
};

typedef struct {
  uint32_t heads, key_dim, value_dim, householder, conv, dim;
  float eps; // the output norm's (params.json norm_eps)
} ncg_dims;

// 0 when the kernels support d; else -1 with a message.
int ncg_dims_check(const ncg_dims *d, char *error, size_t size);
uint32_t ncg_channels(const ncg_dims *d);  // C, the conv width
uint32_t ncg_gate_width(const ncg_dims *d); // H * (1 + J)
uint64_t ncg_state_bytes(const ncg_dims *d);
uint64_t ncg_conv_bytes(const ncg_dims *d);
// Scratch for a given number of rows: qkv, ab, z, conv_out, y (F32), normed.
typedef struct {
  uint64_t qkv, ab, z, conv_out, y, normed;
} ncg_scratch_bytes;
ncg_scratch_bytes ncg_scratch_size(const ncg_dims *d, uint32_t rows);

int ncg_ops_register(void);
const qd_signature *ncg_ops_signatures(uint32_t *count);
const char *const *ncg_ops_kernels(uint32_t *count);

typedef struct {
  q35_matrix wq, wk, wv, wo_gate, w_decay, w_beta, wo;
  uint32_t conv_w;  // BF16 [C, conv]: cat(q_conv1d, k_conv1d, v_conv1d)
  uint32_t a_log;   // F32 [H]
  uint32_t dt_bias; // F32 [H]
  uint32_t o_norm;  // BF16 [H * Dv]
  // First row of each input projection. oQ files hold wq, wk, wv and wo_gate
  // in one matrix and w_decay and w_beta in another.
  struct {
    uint32_t wk, wv, wo_gate, w_beta;
  } row;
} ncg_weights;

typedef struct {
  uint32_t qkv, ab, z, conv_out, y, normed;
} ncg_scratch;

// state, conv: the layer's recurrent state and conv window. With capture,
// state_ckpt [rows, H, Dv, 128] F32 and conv_ckpt [rows, conv - 1, C] BF16
// receive the state after each row; dummy stands in for them otherwise.
typedef struct {
  uint32_t state, conv, state_ckpt, conv_ckpt, dummy;
} ncg_cache;

enum { NCG_PREFILL = 0, NCG_DECODE = 1, NCG_CAPTURE = 2 };

// Records the block's ops into g. mode NCG_PREFILL (chunked kernel, any
// rows) or NCG_DECODE (rows <= NCG_DECODE_ROWS), optionally | NCG_CAPTURE
// (decode only). Returns 0, or -1 (g->failed set) for unsupported input.
int ncg_emit_block(q35_graph *g, const ncg_dims *d, const ncg_weights *w,
                   const ncg_scratch *s, const ncg_cache *c, uint32_t x,
                   uint32_t out, uint32_t rows, uint32_t mode);

// The recurrence alone (conv output and gates already in s).
int ncg_emit_recurrence(q35_graph *g, const ncg_dims *d, const ncg_weights *w,
                        const ncg_scratch *s, const ncg_cache *c,
                        uint32_t rows, uint32_t mode);

// Rollback after a captured decode of more rows than were accepted: copy
// checkpoint row (accepted - 1), 1 <= accepted <= 8, into the state and the
// conv window.
int ncg_emit_restore(q35_graph *g, const ncg_dims *d, const ncg_cache *c,
                     uint32_t accepted);

#endif
