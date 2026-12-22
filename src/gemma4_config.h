// Gemma 4 architecture configuration and checkpoint role validator.
// Pure C23 (no Metal dependency): parses config.json and validates unbound or
// bound safetensors layouts for Gemma 4 Unified (12B), Gemma 4 MoE (26B-A4B),
// and Gemma 4 Dense (31B).
#ifndef QUENCH_GEMMA4_CONFIG_H
#define QUENCH_GEMMA4_CONFIG_H

#include "affine_format.h"
#include "checkpoint.h"
#include "decode_graph.h"
#include "qwen35_ops.h"

#include <stddef.h>
#include <stdint.h>

enum { GEMMA4_MAX_LAYERS = 64 };

// The matrices of a layer. An MLX file may give each one its own width.
enum {
  GEMMA4_Q,
  GEMMA4_K,
  GEMMA4_V, // sliding layers only
  GEMMA4_O,
  GEMMA4_GATE,
  GEMMA4_UP,
  GEMMA4_DOWN,
  GEMMA4_ROUTER, // from here on in MoE files only
  GEMMA4_EXPERT_GATE,
  GEMMA4_EXPERT_UP,
  GEMMA4_EXPERT_DOWN,
  GEMMA4_MATRICES
};

typedef struct {
  int is_unified; // 1: gemma4_unified, 0: gemma4 / gemma4_text
  int enable_moe;
  uint32_t hidden;
  uint32_t ff;
  uint32_t vocab;
  uint32_t layers;
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t global_kv_heads;
  uint32_t head_dim;
  uint32_t global_head_dim;
  uint32_t window;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t moe_ff;
  uint32_t max_position;
  float embed_scale;
  float rms_eps;
  float softcap;
  float local_theta;
  float global_theta;
  float global_partial_rotary;
  uint8_t layer_is_full[GEMMA4_MAX_LAYERS];
  // Formats from config.json. gemma4_bind_refs checks them against the tensors
  // and finds the routers a file leaves in BF16, which config.json omits.
  qd_affine embed;
  qd_affine formats[GEMMA4_MAX_LAYERS][GEMMA4_MATRICES];
} gemma4_config;

typedef struct {
  q35_matrix router_proj;
  q35_matrix gate, up, down; // 3D [E, N, K_packed]
  uint32_t router_scale;
  uint32_t per_expert_scale;
  uint32_t pre_ff2;
  uint32_t post_ff1;
  uint32_t post_ff2;
} gemma4_moe_layer;

typedef struct {
  q35_matrix q, k, v, o, gate, up, down;
  uint32_t input, post, pre_ff, post_ff, qn, kn, scalar, kc, vc, slots;
  gemma4_moe_layer moe;
} gemma4_layer;

typedef struct {
  q35_matrix table;
  uint32_t norm;
  gemma4_layer layers[GEMMA4_MAX_LAYERS];
} gemma4_roles;

typedef struct {
  const char *name;
  uint64_t rows, cols, bytes;
  uint32_t rank, handle, remainder;
  uint8_t dtype;
} gemma4_tensor_ref;

// Parse and validate <directory>/config.json into *out. Returns 0 on success.
int gemma4_parse_config(const char *directory, gemma4_config *out, char *error,
                        size_t error_size);

// Check every text tensor's type and shape, and that refs holds no others.
// Messages name the tensor, what it is and what config.json says it should be.
// Fills *out (may be NULL) with handles and formats. When bound, refs come
// from a binder and their remainders must be zero.
int gemma4_bind_refs(const gemma4_config *c, const gemma4_tensor_ref *refs,
                     uint32_t count, int bound, gemma4_roles *out, char *error,
                     size_t error_size);

// Whether the engine loads a text tensor. oQ files may add a draft head
// (language_model.mtp.*), which Quench does not run for Gemma.
int gemma4_loads(const char *name);

// gemma4_bind_refs for the loaded tensors of a checkpoint index.
int gemma4_validate_checkpoint(const gemma4_config *c, const qd_checkpoint *ck,
                               char *error, size_t error_size);

// Helper for computing BF16-rounded sqrt(H) matching MLX embed scaling.
float gemma4_embed_scale(uint32_t hidden);

#endif
