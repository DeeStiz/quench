// Latent attention (DeepSeek's MLA): graph ops for one-row steps, verify blocks
// and prompt chunks (src/latent_attention.metal). Any model family can compose
// them. Sizes and buffers are parameters, and nothing here knows a model.
//
// All heads share one cached row per position, BF16 [capacity, QD_LATENT_ROW]:
// the normed latent, then the rotated part of the key. A head's plain key is
// latent . embed[head] and its value latent . unembed[head]^T. Neither is ever
// cached, so the cache stays small whatever the heads. Few rows don't compute
// them at all: the query goes through embed instead, the softmax averages
// latents, and unembed maps the average. That costs each row 1,088 products per
// head and cached row. A longer prompt chunk computes keys and values for some
// heads at a time, 448 x 512 products per head and cached row, and then needs
// 512 per row, on the attention kernel that Qwen3.5 has.
#ifndef QUENCH_LATENT_ATTENTION_H
#define QUENCH_LATENT_ATTENTION_H

#include "step_ops.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

// The default sizes (GLM-4.7-Flash) and the smaller MLA variant (Mistral Small 4:
// latent 256, plain 64, value 128).
enum {
  QD_LATENT = 512,       // default kv_lora_rank
  QD_LATENT_ROTARY = 64, // qk_rope_head_dim
  QD_LATENT_PLAIN = 192, // default qk_nope_head_dim
  QD_LATENT_VALUE = 256, // default v_head_dim
  QD_LATENT_QUERY = QD_LATENT_PLAIN + QD_LATENT_ROTARY,
  QD_LATENT_ROW = QD_LATENT + QD_LATENT_ROTARY,
  QD_LATENT_HEADS = 4,  // heads are a multiple of this
  QD_LATENT_EXPAND_ROWS = 192, // chunks from here on compute keys and values (latent 512)
};

typedef struct {
  uint32_t hidden, heads;
  uint32_t q_rank;      // the queries' bottleneck
  uint32_t frequencies; // FP32 [QD_LATENT_ROTARY / 2]: the angle per position of
                        // each pair of adjacent channels
  float eps;            // of both norms
  // Zero takes the default GLM-4.7-Flash geometry (512 / 192 / 256, scale 1/16).
  uint32_t latent, plain, value;
  float scale;          // softmax scale (includes YaRN mscale_all_dim^2 when set)
  float llama4_beta;    // 0: off; >0: 1 + beta * log(1 + floor(pos / llama4_orig))
  uint32_t llama4_orig;
  uint32_t gpu_cores;   // 0: reference 40-core M5 Max split-K budget
} qd_latent_shape;

// Packed matrices with BF16 scales and biases, or BF16 (bits == 0) for embed/unembed.
// embed and unembed hold one matrix per head: [heads, latent, plain] and [heads, value, latent].
typedef struct {
  qd_matrix q_down, q_up, kv_down, embed, unembed;
  uint32_t q_norm, kv_norm;
  uint32_t cache;
} qd_latent_layer;

// Scratch that every layer of a graph can share.
typedef struct {
  uint32_t low, scaled, squares; // the queries' bottleneck and its norm
  uint32_t query, plain, rotary, embedded;
  uint32_t kv, partial, averaged, values;
  uint32_t owner, runs; // short chunks: the head of each tile of 16 rows
  uint32_t embed, unembed, keys, heads_values; // long chunks: the matrices, BF16, and
                                               // some heads' keys and values
  uint64_t room;        // how many rows of 256 channels both of the last hold
  uint32_t context;     // the result, BF16 [rows, heads * value]
  uint32_t parts;       // steps: threadgroups that split a row's keys
} qd_latent_work;

int qd_latent_register(void); // kernel signatures (idempotent)

static inline uint32_t qd_latent_dim(const qd_latent_shape *a) {
  return a->latent ? a->latent : QD_LATENT;
}
static inline uint32_t qd_latent_plain(const qd_latent_shape *a) {
  return a->plain ? a->plain : QD_LATENT_PLAIN;
}
static inline uint32_t qd_latent_value(const qd_latent_shape *a) {
  return a->value ? a->value : QD_LATENT_VALUE;
}
static inline uint32_t qd_latent_row_dim(uint32_t latent) {
  return (latent ? latent : QD_LATENT) + QD_LATENT_ROTARY;
}
static inline uint64_t qd_latent_cache_bytes_for(uint32_t capacity, uint32_t latent) {
  return (uint64_t)capacity * qd_latent_row_dim(latent) * 2u;
}
static inline uint64_t qd_latent_cache_bytes(uint32_t capacity) {
  return qd_latent_cache_bytes_for(capacity, QD_LATENT);
}

// Take the scratch of a step (up to QD_STEP_ROWS rows, `keys` positions with
// them) or of a chunk in a cache of `capacity` rows. -1 with a message.
int qd_latent_take_step(qd_latent_work *w, const qd_latent_shape *a, qd_scratch_pool *pool,
                        uint32_t rows, uint32_t keys, char *error, size_t size);
int qd_latent_take_chunk(qd_latent_work *w, const qd_latent_shape *a, qd_scratch_pool *pool,
                         uint32_t rows, uint32_t capacity, char *error, size_t size);

// One row, or a verify block: cache rows start .. start + s->rows of the
// residual that s holds, and attend. A row's result does not depend on the
// others.
void qd_latent_step(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                    const qd_latent_work *w, const qd_step *s, uint32_t start);

// A prompt chunk of any number of rows, x normed. begin once per graph, then
// for each layer append, and attend unless nothing reads the result.
void qd_latent_begin(qd_graph *g, const qd_latent_shape *a, const qd_latent_work *w,
                     uint32_t rows);
void qd_latent_append(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                      const qd_latent_work *w, uint32_t x, uint32_t start, uint32_t rows);
void qd_latent_attend(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                      const qd_latent_work *w, uint32_t x, uint32_t start, uint32_t rows);

#endif
