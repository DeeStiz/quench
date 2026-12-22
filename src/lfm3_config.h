// Liquid LFM3 / LFM3-VL configuration and tensor check (pure C23 + jansson,
// headers only, no Metal). Text decoder: gated causal short convolutions
// interleaved with full and sliding-window GQA attention, sandwich RMSNorm and
// a SiLU-GLU MLP. Reads the original BF16 checkpoint (model.language_model.*)
// and MLX affine exports (language_model.model.*). See docs/lfm3.md.
#ifndef QUENCH_LFM3_CONFIG_H
#define QUENCH_LFM3_CONFIG_H

#include "checkpoint.h"

#include <stddef.h>
#include <stdint.h>

enum {
  LFM3_MAX_LAYERS = 64,
  LFM3_HEAD_DIM = 128, // the attention kernels' head width
};

enum { LFM3_CONV = 'C', LFM3_FULL = 'A', LFM3_SLIDING = 'S' };

typedef struct {
  uint32_t hidden, inter, vocab, layers;
  uint32_t heads, kv_heads, head_dim;
  uint32_t conv_kernel, window, max_positions;
  float eps;
  // Rotary base and rotated channels per head of each attention kind. The
  // frequencies always step over the whole head.
  float full_theta, sliding_theta;
  uint32_t full_rot, sliding_rot;
  uint32_t image_token; // 0 for a text-only checkpoint
  uint32_t convs, fulls, slidings;
  char kind[LFM3_MAX_LAYERS]; // LFM3_CONV, LFM3_FULL or LFM3_SLIDING
} lfm3_config;

static inline uint32_t lfm3_q_dim(const lfm3_config *c) { return c->heads * c->head_dim; }
static inline uint32_t lfm3_kv_dim(const lfm3_config *c) { return c->kv_heads * c->head_dim; }

// Read <directory>/config.json. 0, or -1 with a message.
int lfm3_config_load(const char *directory, lfm3_config *c, char *error, size_t size);

// Code width and group of a K-column matrix from its stored shape: BF16 rows
// of K values (bits 0), or MLX affine U32 words with scale_columns groups.
// 0, or -1 when it is neither.
int lfm3_matrix_format(uint32_t dtype, uint64_t columns, uint64_t scale_columns, uint32_t K,
                       uint32_t *bits, uint32_t *group);

// Tensor name prefix of the text decoder in this checkpoint, or NULL.
const char *lfm3_prefix(const qd_checkpoint *ck);

// Every text tensor by name, type, shape and 8-byte alignment, and no others.
int lfm3_check_tensors(const lfm3_config *c, const qd_checkpoint *ck, char *error, size_t size);

// Both of the above on a directory (the planner's check).
int lfm3_validate_checkpoint(const char *directory, char *error, size_t size);

#endif
