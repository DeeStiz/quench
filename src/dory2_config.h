// Nemotron-Labs-Dory2.0 configuration (pure C23 + jansson). A block of input
// layers, a recurrent block that runs once for each loop, and a block of output
// layers. Every layer is one residual step: a gated delta product (GDP), full
// attention without positions, or a squared-ReLU MLP. See docs/dory2.md.
#ifndef QUENCH_DORY2_CONFIG_H
#define QUENCH_DORY2_CONFIG_H

#include <stddef.h>
#include <stdint.h>

enum {
  DORY2_MAX_LAYERS = 96,
  DORY2_MAX_LOOPS = 8,
  DORY2_HEAD_DIM = 128,   // of attention, fixed by its kernels
  DORY2_KEY_DIM = 64,     // of a GDP key head, fixed by dory2_gdp
  DORY2_VALUE_DIM = 32,   // of a GDP value head, fixed by dory2_gdp
  DORY2_STEPS = 3,        // Householder steps for a token
  DORY2_CONV = 4,         // taps of the causal convolution
};

enum { DORY2_GDP = 'G', DORY2_ATTENTION = 'A', DORY2_MLP = 'M' };

typedef struct {
  uint32_t hidden, inter, vocab, layers, max_positions;
  uint32_t heads, kv_heads;          // attention
  uint32_t value_heads, key_heads;   // GDP
  uint32_t first, middle, last;      // layers of the input, recurrent and output block
  uint32_t loops, max_loops;
  uint32_t condition, rank;          // conditioning vector and adapter
  float eps;
  char kind[DORY2_MAX_LAYERS];
} dory2_config;

static inline uint32_t dory2_kv_dim(const dory2_config *c) { return c->kv_heads * DORY2_HEAD_DIM; }
// Channels of the values, keys and query that share a convolution.
static inline uint32_t dory2_channels(const dory2_config *c) {
  return DORY2_STEPS * c->hidden + (DORY2_STEPS + 1u) * c->key_heads * DORY2_KEY_DIM;
}
// Logits of the decay and of the steps' betas, for each value head.
static inline uint32_t dory2_gates(const dory2_config *c) {
  return (1u + DORY2_STEPS) * c->value_heads;
}
// Times a layer runs for a token.
static inline uint32_t dory2_loops_of(const dory2_config *c, uint32_t layer) {
  return layer >= c->first && layer < c->first + c->middle ? c->loops : 1u;
}

// Read <directory>/config.json. 0, or -1 with a message.
int dory2_config_load(const char *directory, dory2_config *c, char *error, size_t size);

#endif
