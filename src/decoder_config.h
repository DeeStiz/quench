// Configuration of the shared decoder: pre-norm language models with grouped
// attention, rotary embeddings and a gated MLP, such as Qwen3 and Llama
// (pure C23 + jansson, no Metal). See docs/roadmap-models.md.
#ifndef QUENCH_DECODER_CONFIG_H
#define QUENCH_DECODER_CONFIG_H

#include "checkpoint.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { QD_DECODER_MAX_LAYERS = 160, QD_DECODER_MAX_EOS = 8, QD_DECODER_MAX_HEAD = 256 };

typedef enum { QD_ROPE_DEFAULT, QD_ROPE_LLAMA3, QD_ROPE_YARN } qd_rope_type;

typedef struct {
  qd_rope_type type;
  float theta, factor;
  uint32_t original_positions; // the context the factor extends
  float low_freq, high_freq;   // llama3
  float beta_fast, beta_slow;  // yarn
  float attention_factor;      // yarn: scales sine and cosine
  float attn_factor;           // yarn: DeepSeek's key, 0 if absent. The references ignore it.
} qd_rope;

typedef struct {
  uint32_t hidden, inter, vocab, layers;
  uint32_t heads, kv_heads, head_dim, max_positions;
  float eps;
  qd_rope rope;
  bool qk_norm; // RMS norm of each query and key head
  bool tied;    // the output head is the embedding
  uint32_t eos[QD_DECODER_MAX_EOS], eos_count;
} qd_decoder_config;

// Read <directory>/config.json. 0, or -1 with a message. A setting that would
// change the output and isn't supported is refused, and so is a draft model,
// which declares its target's model_type.
int qd_decoder_config_load(const char *directory, qd_decoder_config *c, char *error, size_t size);

// The angle per position of each of the head_dim / 2 rotated pairs.
void qd_decoder_rope_frequencies(const qd_decoder_config *c, float *frequencies);

// Code width and group of a K-column matrix from its stored shape: BF16 rows
// of K values (bits 0), or MLX affine words. 0, or -1 when it is neither.
int qd_decoder_matrix_format(uint32_t dtype, uint64_t columns, uint64_t scale_columns, uint32_t K,
                             uint32_t *bits, uint32_t *group);

// Every tensor that the config calls for by name, type and shape, and no others.
int qd_decoder_check_tensors(const qd_decoder_config *c, const qd_checkpoint *ck, char *error,
                             size_t size);

// Whether the weights have to be copied, because the kernels can't read them
// where they are in the file.
bool qd_decoder_unaligned(const qd_checkpoint *ck);

// The config and the tensors of a directory (the planner's check).
int qd_decoder_validate_checkpoint(const char *directory, char *error, size_t size);

#endif
