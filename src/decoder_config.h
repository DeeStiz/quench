// Configuration of the shared decoder: pre-norm language models with grouped or
// latent attention, rotary embeddings and a gated MLP or expert layers, such as
// Qwen3, Llama and GLM-4.7-Flash (pure C23 + jansson, no Metal). See
// docs/roadmap-models.md.
#ifndef QUENCH_DECODER_CONFIG_H
#define QUENCH_DECODER_CONFIG_H

#include "affine_format.h"
#include "checkpoint.h"
#include "latent_attention.h"
#include "moe_experts.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { QD_DECODER_MAX_LAYERS = 160, QD_DECODER_MAX_EOS = 8 };

typedef enum { QD_ROPE_DEFAULT, QD_ROPE_LLAMA3, QD_ROPE_YARN } qd_rope_type;

typedef struct {
  qd_rope_type type;
  float theta, factor;
  uint32_t original_positions; // the context the factor extends
  float low_freq, high_freq;   // llama3
  float beta_fast, beta_slow;  // yarn
  float attention_factor;      // yarn: scales sine and cosine
  float attn_factor;           // yarn: DeepSeek's key, 0 if absent. The references ignore it.
  float mscale_all_dim;        // yarn MLA: folds yarn_scale(factor, mscale_all_dim)^2 into softmax
  float llama4_beta;           // Mistral 4: 1 + beta * log(1 + floor(pos / original_positions))
  bool fractional; // YaRN truncate=false keeps the fractional correction bounds
} qd_rope;

typedef struct {
  uint32_t hidden, inter, vocab, layers;
  uint32_t heads, kv_heads, head_dim, max_positions;
  float eps;
  qd_rope rope;
  bool lastkv; // Experimental fixed-token runner only.
  bool qk_norm; // RMS norm of each query and key head
  bool latent;  // latent attention: head_dim is the query's, and kv_heads is 1
  uint32_t latent_dim, latent_plain, latent_value; // kv_lora_rank, qk_nope, v_head_dim
  bool kv_b_proj; // single 2D kv_b_proj matrix unpacked into BF16 embed/unembed on load
  bool prefixed;  // multimodal wrapper: backbone tensors sit under language_model.
  uint32_t sliding_window; // GPT-OSS: even layers use this many keys, odd layers use all
  uint32_t q_rank;       // latent: the queries' bottleneck
  uint32_t experts;      // routed experts of a layer, 0: none
  uint32_t top_k;        // experts a token takes
  uint32_t expert_inter; // width of one
  uint32_t shared_inter; // width of the MLP that every token takes besides
  uint32_t dense_layers; // leading layers with a plain MLP instead
  float expert_scale;    // of the routed experts' sum
  bool mxfp4;   // biased routed experts with clamped SwiGLU and E8M0 scales
  bool softmax;          // normalize the selected logits, without a correction bias
  bool tied;    // the output head is the embedding unless EXL3 supplies its own
  bool exl3;    // packed trellis projections and optional routed banks
  uint32_t eos[QD_DECODER_MAX_EOS], eos_count;
  // Set by qd_decoder_check_tensors:
  bool steps;  // the decode kernels have the weights' formats
  bool copied; // but not at their file offsets, so they are bound as aligned copies
  bool f16;    // and their scales and biases are F16, not BF16
} qd_decoder_config;

// Read <directory>/config.json. 0, or -1 with a message. A setting that would
// change the output and isn't supported is refused, and so is a draft model,
// which declares its target's model_type.
int qd_decoder_config_load(const char *directory, qd_decoder_config *c, char *error, size_t size);

// Channels of a query or key head that are rotated.
static inline uint32_t qd_decoder_rotary(const qd_decoder_config *c) {
  return c->latent ? QD_LATENT_ROTARY : c->head_dim;
}
static inline bool qd_decoder_has_experts(const qd_decoder_config *c, uint32_t layer) {
  return c->experts && layer >= c->dense_layers;
}

// The angle per position of each of the qd_decoder_rotary / 2 rotated pairs.
void qd_decoder_rope_frequencies(const qd_decoder_config *c, float *frequencies);

// The last dimension of a matrix, or of a bank of them (three dimensions, of
// which the readers keep two), whose elements have `size` bytes.
static inline uint64_t qd_decoder_width(uint32_t rank, uint64_t rows, uint64_t columns,
                                        uint64_t bytes, uint32_t size) {
  return rank < 3u ? columns : rows && columns ? bytes / size / rows / columns : 0;
}

// The format of a matrix with K inputs, from the types and columns of its
// .weight and .scales (0 columns: none). bits is 0 for BF16. -1 when the
// decoder can't read it.
int qd_decoder_matrix_format(uint32_t dtype, uint64_t columns, uint32_t scale_dtype,
                             uint64_t scale_columns, uint32_t K, qd_affine *out);

// Every tensor that the config calls for by name, type and shape, and no others.
// Sets steps: one-row steps and verify blocks can take the kernels of
// src/step_ops.h, which want BF16 or 4 or 8-bit codes (any width with latent
// attention, which has no other path), and one type for all scales and biases:
// f16 says which. They load whole words, so weights at offsets not divisible by
// 8, or tables at odd ones, also set copied. MLX files have either, by the
// length of their header.
int qd_decoder_check_tensors(qd_decoder_config *c, const qd_checkpoint *ck, char *error,
                             size_t size);

// The config and the tensors of a directory (the planner's check).
int qd_decoder_validate_checkpoint(const char *directory, char *error, size_t size);

// Map routed expert banks for SSD paging (0 with empty map when dense or EXL3).
int qd_decoder_moe_map(const qd_decoder_config *c, const qd_checkpoint *ck, qd_moe_map *m,
                       char *error, size_t size);

#endif
