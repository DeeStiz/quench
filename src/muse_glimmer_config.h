// Muse Glimmer 1.5 configuration and tensor validator (pure C23 + jansson).
// Reads the text tower of two checkpoint layouts:
//   - Meta's official packed INT4 (fractional_q4, group_size 256,
//     packed_quant_config.json / qat_quantization_spec.json);
//   - MLX affine weights (mlx-community, lmstudio-community, oQ), 4, 5, 6 or
//     8 bits per module in groups of 64 (affine_format.h);
//   - GGUF (gguf_muse_glimmer.c), where most matrices have a packed type of ggml.
#ifndef QUENCH_MUSE_GLIMMER_CONFIG_H
#define QUENCH_MUSE_GLIMMER_CONFIG_H

#include "affine_format.h"
#include "checkpoint.h"

#include <stddef.h>
#include <stdint.h>

enum {
  MG15_MAX_LAYERS = 128,
  MG15_GROUP_SIZE = 256,
  MG15_HEAD_DIM = 128,
};

// The matrices of a decoder layer.
enum {
  MG15_Q, MG15_K, MG15_V, MG15_GATE, MG15_O,
  MG15_MLP_GATE, MG15_MLP_UP, MG15_MLP_DOWN, MG15_PROJECTIONS
};

typedef struct {
  uint32_t hidden;
  uint32_t intermediate;
  uint32_t vocab;
  uint32_t layers;
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t sliding_window;
  uint32_t max_positions;
  uint32_t bos_token_id;
  uint32_t eos_token_id;
  uint32_t pad_token_id;
  uint32_t group_size; // packed INT4 only
  float rms_norm_eps;
  float post_norm_eps;
  float qk_scale_factor;
  float output_multiplier;
  float final_logit_softcapping;
  uint8_t is_sliding[MG15_MAX_LAYERS];
  float rope_theta[MG15_MAX_LAYERS]; // 0 for NoPE (full_attention) layers
  // MLX affine checkpoints: the format of every matrix. All zero for packed
  // INT4. mg15_check_tensors fills in how the scales and biases are stored.
  uint8_t affine;
  // Query and key rows have the two halves of a rotary pair next to each other,
  // not half a head apart ("rotary_pairs": "adjacent", from GGUF).
  uint8_t adjacent_pairs;
  qd_affine embed, head, projection[MG15_MAX_LAYERS][MG15_PROJECTIONS];
  // Tensor names, set by mg15_check_tensors: the text tower's prefix, as in
  // "<text>layers.0.mlp.up_proj.weight", and the head's module.
  const char *text, *head_name;
} mg15_config;

// Parse and validate <directory>/config.json (model_type muse_glimmer or
// muse_glimmer_text, packed INT4 or MLX affine weights).
// Returns 0 on success, or -1 with a descriptive message in error.
int mg15_parse_config(const char *directory, mg15_config *c, char *error,
                      size_t error_size);

// Validate every backbone tensor in checkpoint against config: exact names,
// dtypes and shapes. Packed INT4 has U8 codes with F16 scales and offsets,
// and its codes must be 8-byte aligned (zero-copy uint2 reads). MLX affine has
// U32 codes with BF16 or F16 scales and biases at any byte. Norms are BF16.
int mg15_check_tensors(mg15_config *c, const qd_checkpoint *ckpt,
                       char *error, size_t error_size);

// Parse config.json and validate the tensors with it.
int mg15_read_checkpoint(const char *directory, mg15_config *c, char *error,
                         size_t error_size);
// The same without the result (used by planner validate).
int mg15_validate_checkpoint(const char *directory, char *error,
                             size_t error_size);

// A layer matrix: its module below "layers.N." and its shape.
typedef struct {
  const char *name;
  uint32_t rows, columns;
} mg15_projection;
mg15_projection mg15_layer_projection(const mg15_config *c, uint32_t which);

static inline uint32_t mg15_q_dim(const mg15_config *c) {
  return c->heads * c->head_dim;
}

static inline uint32_t mg15_kv_dim(const mg15_config *c) {
  return c->kv_heads * c->head_dim;
}

static inline uint32_t mg15_sliding_slots(const mg15_config *c,
                                          uint32_t capacity, uint32_t chunk) {
  uint64_t ring = (uint64_t)c->sliding_window + chunk - 1u;
  return capacity < ring ? capacity : (uint32_t)ring;
}

static inline uint32_t mg15_sliding_layers(const mg15_config *c) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < c->layers; ++i)
    n += c->is_sliding[i] != 0;
  return n;
}

#endif
