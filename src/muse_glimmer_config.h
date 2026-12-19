// Muse Glimmer 1.5 configuration and tensor validator (pure C23 + jansson).
// Reads Meta's official INT4 checkpoint layout (fractional_q4, group_size 256,
// packed_quant_config.json / qat_quantization_spec.json) for the text tower.
#ifndef QUENCH_MUSE_GLIMMER_CONFIG_H
#define QUENCH_MUSE_GLIMMER_CONFIG_H

#include "checkpoint.h"

#include <stddef.h>
#include <stdint.h>

enum {
  MG15_MAX_LAYERS = 128,
  MG15_GROUP_SIZE = 256,
  MG15_HEAD_DIM = 128,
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
  uint32_t group_size;
  float rms_norm_eps;
  float post_norm_eps;
  float qk_scale_factor;
  float output_multiplier;
  float final_logit_softcapping;
  uint8_t is_sliding[MG15_MAX_LAYERS];
  float rope_theta[MG15_MAX_LAYERS]; // 0 for NoPE (full_attention) layers
} mg15_config;

// Parse and validate <directory>/config.json (model_type muse_glimmer or
// muse_glimmer_text, fractional_q4 packed INT4 group_size 256).
// Returns 0 on success, or -1 with a descriptive message in error.
int mg15_parse_config(const char *directory, mg15_config *c, char *error,
                      size_t error_size);

// Validate every backbone tensor in checkpoint against config: exact names,
// dtypes (U8 packed, F16 scale/offset, BF16 norms), shapes, and 8-byte
// alignment of packed weight tensors (needed for zero-copy uint2 reads).
int mg15_check_tensors(const mg15_config *c, const qd_checkpoint *ckpt,
                       char *error, size_t error_size);

// Validate both config.json and checkpoint tensors (used by planner validate).
int mg15_validate_checkpoint(const char *directory, char *error,
                             size_t error_size);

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
