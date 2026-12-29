// Mixture-of-experts layers with sigmoid or softmax routing: graph ops
// for one-row steps, verify blocks and prompt chunks (src/expert_layer.metal).
// Any model family can compose them. Sizes and buffers are parameters, and
// nothing here knows a model.
//
// Rank by sigmoid(score) + bias and normalize the selected sigmoids, or rank
// by score and softmax the top_k scores. Both sum the experts with those weights.
#ifndef QUENCH_EXPERT_LAYER_H
#define QUENCH_EXPERT_LAYER_H

#include "exl3.h"
#include "step_ops.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum { QD_EXPERTS_MAX = 512, QD_EXPERTS_TOP_MAX = 32 };

typedef struct {
  uint32_t hidden, inter; // channels of the model and of an expert, both % 64
  uint32_t experts, top_k;
  float scale; // of the weighted sum
  int softmax; // renormalize over selected experts, no correction bias
  int exl3;    // top eight, widths divisible by 128, projections stay in slot order
  int mxfp4;   // biased softmax logits, MXFP4 banks and clamped SwiGLU
} qd_expert_shape;

// gate, up and down hold one matrix per expert. For MLX affine and ggml,
// gate and up share a format and down may differ. A ggml bank repeats its
// weight handle for scales and biases and must fit 32-bit weight indices.
// EXL3 stores the offset, bit rate and codebook per expert.
// MXFP4 stores 32 E2M1 codes per exponent byte, with a BF16 projection
// bias per expert and output channel in each matrix's biases buffer.
typedef struct {
  qd_matrix router; // [experts, hidden]
  uint32_t bias;     // [experts], FP32 sigmoid correction or BF16 MXFP4 logit bias
  qd_matrix gate, up, down;
  uint32_t offsets[3]; // EXL3 gate, up and down tables
} qd_expert_layer;

// Bind the router and the three virtual banks produced by the EXL3 reader.
// The engine owns the weights. The graph only sees their buffer handles.
int qd_expert_bind_exl3(const qd_weights *weights, const char *stem,
                         qd_expert_layer *l, char *error, size_t size);

// Scratch that every layer of a graph can share.
typedef struct {
  uint32_t scores, ids, weights, mid;
  uint32_t pos, owner, runs, source, packed; // chunks
  uint32_t rot, dots;                        // EXL3 FP32 input and product
  uint32_t out;                              // chunks: the sum, BF16 [rows, hidden]
} qd_expert_work;

int qd_expert_register(void); // kernel signatures (idempotent)

// A chunk computes the experts in tiles of 16 slots (a row's choice of one
// expert) and in runs of up to four tiles of one expert. The most rows of all
// tiles, and the most runs: each expert in use takes a tile (or run) for its
// first slot, then one more for every full one of further slots.
static inline uint32_t qd_expert_rows(uint32_t slots, uint32_t experts) {
  uint32_t active = slots < experts ? slots : experts;
  return (active + (slots - active) / 16u) * 16u;
}
static inline uint32_t qd_expert_runs(uint32_t slots, uint32_t experts) {
  uint32_t active = slots < experts ? slots : experts;
  return active + (slots - active) / 64u;
}
// Group the slots of ids by expert, and add the outputs of their experts up
// again. Any router can use them.
void qd_expert_plan(qd_graph *g, uint32_t ids, uint32_t pos, uint32_t owner, uint32_t runs,
                    uint32_t source, uint32_t slots, uint32_t experts, uint32_t top_k);
void qd_expert_combine(qd_graph *g, uint32_t packed, uint32_t pos, uint32_t weights, uint32_t out,
                       uint32_t hidden, uint32_t top_k, uint32_t rows);

// y = the experts ids [rows, top_k] of x by their weights, for matrices in ggml's
// packed types and up to 8 rows: x [rows, K], N channels in between. Without scales
// the activation is Gemma's GeGLU. With them it is Inkling's capped SwiGLU, and
// if used, input and result hold a factor for each expert (FP32): of gate and up,
// and of down.
typedef struct {
  int used;
  uint32_t input, result;
} qd_expert_scales;
void qd_expert_packed_rows(qd_graph *g, qd_matrix gate, qd_matrix up, qd_matrix down,
                           const qd_expert_scales *scales, uint32_t x, uint32_t ids,
                           uint32_t weights, uint32_t mid, uint32_t y, uint32_t K, uint32_t N,
                           uint32_t top_k, uint32_t rows);

// Take the scratch of a step (up to QD_STEP_ROWS rows) or of a chunk. -1 with
// a message.
int qd_expert_take_step(qd_expert_work *w, const qd_expert_shape *e, qd_scratch_pool *pool,
                        uint32_t rows, char *error, size_t size);
int qd_expert_take_chunk(qd_expert_work *w, const qd_expert_shape *e, qd_scratch_pool *pool,
                         uint32_t rows, char *error, size_t size);

// Split routing and execution for SSD-backed experts (src/moe_experts.h): the
// caller stops between route and run to load the selected experts into the
// pool and remap w->ids (steps) or w->owner (chunks) to pool slot indices.
void qd_expert_step_route(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                          const qd_expert_work *w, const qd_step *s);
void qd_expert_step_run(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                        const qd_expert_work *w, const qd_step *s);
void qd_expert_chunk_route(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                           const qd_expert_work *w, uint32_t x, uint32_t rows);
void qd_expert_chunk_run(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                         const qd_expert_work *w, uint32_t x, uint32_t rows);

// One row, or a verify block: s->x += the experts of the normed residual that s
// holds. The caller adds what else the layer has and prepares the next norm. A
// row's result does not depend on the others.
void qd_expert_step(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                    const qd_expert_work *w, const qd_step *s);
// A prompt chunk of any number of rows: w->out = the experts of x, normed.
void qd_expert_chunk(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                     const qd_expert_work *w, uint32_t x, uint32_t rows);

#endif
