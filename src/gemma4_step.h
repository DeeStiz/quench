// Gemma 4 decode steps: the graph of a one-row step or a copied-draft verify
// block (pure C, so tests can build it without Metal) and one emit helper per
// kernel of src/gemma4_step.metal.
//
// A residual row travels as three buffers, as in qwen35_step.h: x (BF16
// [rows, H]), and for the norm that reads it next, scaled (x times that norm's
// weight) and squares (F32 [rows, H / 16] sums of squares of x). The output of
// a block does too, until gemma4_step_join has normalized and added it.
//
// Every row of a verify block goes through the operations of a one-row step in
// the same order, attention parts included, so it has the same bits.
#ifndef QUENCH_GEMMA4_STEP_H
#define QUENCH_GEMMA4_STEP_H

#include "gemma4_config.h"
#include "qwen35_step.h"

#include <stdint.h>

enum {
  GEMMA4_STEP_ROWS = Q35_STEP_ROWS,
  // Runs the keys of a row split into, whatever its position: a full layer's
  // and a sliding layer's.
  GEMMA4_STEP_GLOBAL_PARTS = 64,
  GEMMA4_STEP_LOCAL_PARTS = 16,
  GEMMA4_STEP_RECORD = 512 + 2, // F32 values a full layer keeps per head and run
};

// The adapter's buffers a step uses, each for up to GEMMA4_STEP_ROWS rows.
typedef struct {
  uint32_t ids, x, scaled, squares, update, update_squares;
  uint32_t q, k, v, query, parts, context, act;
  uint32_t logits, pairs, token;
} gemma4_step_buffers;

// Register the signatures (idempotent). gemma4_step_build also names kernels
// that src/gemma4.c and src/qwen35_ops.c register.
int gemma4_step_register(void);
const qd_signature *gemma4_step_signatures(uint32_t *count);

// Whether a model has decode steps of its own. The sizes of its layers decide
// (the memory plan needs no more), then the formats of its matrices.
int gemma4_step_shapes(const gemma4_config *c);
int gemma4_step_formats(const gemma4_config *c, const gemma4_roles *r);

// Bytes of the attention records of a step.
uint64_t gemma4_step_part_bytes(const gemma4_config *c, uint32_t rows);

// One row at pos, or with verify a block of 1 to GEMMA4_STEP_ROWS rows from
// pos. Both leave capped logits and the greedy ID of every row.
void gemma4_step_build(q35_graph *g, const gemma4_config *c, const gemma4_roles *r,
                       const gemma4_step_buffers *b, uint32_t pos, uint32_t rows, int verify);

// ---- Kernels, for tests ----------------------------------------------------------

// y[rows, H] = in[rows, K] . W^T and its sums of squares.
void gemma4_step_out(q35_graph *g, uint32_t in, q35_matrix w, uint32_t y, uint32_t squares,
                     uint32_t K, uint32_t H, uint32_t rows, int verify);
// s->x = (s->x + norm(update) * post) * scale, then scaled and squares for the
// norm with weight next. scale 0: none.
void gemma4_step_join(q35_graph *g, const q35_step *s, uint32_t update, uint32_t squares,
                      uint32_t post, uint32_t scale, uint32_t next);
// y[rows, N] = gelu(norm(x) . gate^T) * (norm(x) . up^T).
void gemma4_step_geglu(q35_graph *g, const q35_step *s, q35_matrix gate, q35_matrix up, uint32_t y,
                       uint32_t N);
// Query and key norms, rotary embedding and cache append. full: a full layer
// (512-wide heads), whose keys and values share a projection.
void gemma4_step_heads(q35_graph *g, uint32_t q, uint32_t k, uint32_t v, uint32_t q_norm,
                       uint32_t k_norm, uint32_t query, uint32_t k_cache, uint32_t v_cache,
                       uint32_t heads, uint32_t kv_heads, int full, uint32_t pos, uint32_t slots,
                       uint32_t rows, float eps);
void gemma4_step_attention(q35_graph *g, uint32_t query, uint32_t k_cache, uint32_t v_cache,
                           uint32_t parts, uint32_t out, uint32_t heads, uint32_t kv_heads,
                           int full, uint32_t pos, uint32_t slots, uint32_t rows);

#endif
