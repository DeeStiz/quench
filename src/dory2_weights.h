// Dory2.0 weights: every tensor checked by name, type and shape, matrices of
// NVIDIA's NVFP4 checkpoint repacked for the kernels, and the loop conditioning
// worked out once, since it depends on the loop and not on the text. The memory
// planner runs the same code with a host that only counts. Pure C, no Metal.
#ifndef QUENCH_DORY2_WEIGHTS_H
#define QUENCH_DORY2_WEIGHTS_H

#include "checkpoint.h"
#include "dory2_config.h"
#include "layer_ops.h"

typedef struct {
  uint32_t norm;
  qd_matrix q, k, v, out;     // attention and GDP
  qd_matrix gate, logits;     // GDP: output gate, then decay and beta logits in one matrix
  uint32_t conv, a_log, dt_bias, out_norm; // GDP
  qd_matrix up, down;         // MLP
  qd_matrix adapter_down, adapter_up; // layers after the input block
} dory2_layer;

typedef struct {
  uint32_t embed, norm, entry_norm;
  qd_matrix head, update;
  uint32_t table; // F32, see below
  dory2_layer layer[DORY2_MAX_LAYERS];
} dory2_weights;

// The table starts with a block of 3 H + rank floats for each layer and loop:
// scale, shift, gate and adapter gate. Block 0 is 1, 0, 1 for the input layers.
// Then come 4 H for each loop (the scale, shift and share of the input block that
// start it, and the step of the state that ends it) and H for the update's bias.
static inline uint32_t dory2_block_floats(const dory2_config *c) { return 3u * c->hidden + c->rank; }
static inline uint32_t dory2_blocks(const dory2_config *c) {
  return 1u + c->loops * c->middle + c->last;
}
static inline uint32_t dory2_block_at(const dory2_config *c, uint32_t layer, uint32_t loop) {
  if (layer < c->first)
    return 0;
  uint32_t i = layer < c->first + c->middle ? loop * c->middle + layer - c->first
                                            : (c->loops - 1u) * c->middle + layer - c->first;
  return (1u + i) * dory2_block_floats(c);
}
static inline uint32_t dory2_seam_at(const dory2_config *c, uint32_t loop) {
  return dory2_blocks(c) * dory2_block_floats(c) + loop * 4u * c->hidden;
}
static inline uint32_t dory2_bias_at(const dory2_config *c) { return dory2_seam_at(c, c->loops); }
static inline uint32_t dory2_table_floats(const dory2_config *c) {
  return dory2_bias_at(c) + c->hidden;
}

// Gives out the buffers. data comes back NULL when nothing is to be read.
typedef struct {
  void *context;
  int (*buffer)(void *context, uint64_t bytes, uint32_t *handle, void **data);
} dory2_host;

// 0, or -1 with a message. The checkpoint must hold these tensors and no others.
int dory2_weights_load(const dory2_config *c, const qd_checkpoint *ck, const dory2_host *host,
                       dory2_weights *w, char *error, size_t size);

// Config and tensors of a directory (the planner's check).
int dory2_validate_checkpoint(const char *directory, char *error, size_t size);

#endif
