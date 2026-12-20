// Clean-room pure-C23 config.json and safetensors manifest validator for
// dense GQA causal language models (Qwen3 and Llama families).
// Zero Metal dependencies and no model_family.c registration until a Metal
// adapter is built and GPU-validated.
#ifndef QUENCH_DENSE_GQA_H
#define QUENCH_DENSE_GQA_H

#include <stddef.h>
#include <stdint.h>

enum {
  DG_MAX_LAYERS = 160,
  DG_MAX_EOS = 8,
  DG_MAX_FILES = 64,
  DG_MAX_DIMS = 4,
};

typedef enum {
  DG_VARIANT_UNKNOWN = 0,
  DG_VARIANT_QWEN3 = 1,
  DG_VARIANT_LLAMA = 2,
} dg_variant;

typedef enum {
  DG_ROPE_DEFAULT = 0,
  DG_ROPE_LLAMA3 = 1,
} dg_rope_type;

typedef struct {
  dg_variant variant;
  uint32_t quant_bits, quant_group; // uniform MLX affine, 0 for BF16
  uint32_t hidden, layers, vocab, inter;
  uint32_t n_heads, n_kv, head_dim;
  float eps, rope_theta;
  dg_rope_type rope_type;
  float rope_factor, rope_low_freq, rope_high_freq;
  uint32_t rope_orig_max_pos;
  uint32_t max_position_embeddings;
  int qk_norm; // qwen3: q_norm/k_norm RMSNorm per head
  int tied;    // lm_head shares embed_tokens
  uint32_t eos[DG_MAX_EOS], eos_count;
} dg_config;

typedef struct {
  char name[160];
  uint32_t file;
  uint64_t offset, bytes;
  uint32_t dims, shape[DG_MAX_DIMS];
  char dtype[8];
  uint32_t bits, scale_index, bias_index;
  int role;
} dg_tensor;

typedef struct {
  char files[DG_MAX_FILES][256];
  uint32_t file_count;
  dg_tensor *tensors;
  uint32_t count, bound;
  uint64_t bound_bytes;
} dg_manifest;

// Read <directory>/config.json and validate supported Qwen3 or Llama fields.
int dg_config_load(const char *directory, dg_config *c, char *error,
                   size_t error_size);

// Read safetensors headers in <directory> and verify every expected tensor
// name, dtype, shape, and optional packed affine (.scales/.biases) trio.
int dg_manifest_check(const char *directory, const dg_config *c, dg_manifest *m,
                      char *error, size_t error_size);
void dg_manifest_free(dg_manifest *m);

#endif
