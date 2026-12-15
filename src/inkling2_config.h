// Inkling-2-Loop configuration and visit-schedule loader (pure C23, zero Metal).
#ifndef QUENCH_INKLING2_CONFIG_H
#define QUENCH_INKLING2_CONFIG_H

#include <stddef.h>
#include <stdint.h>

enum {
  INK_MAX_LAYERS = 32,
  INK_MAX_VISITS = 64,
  INK_RING_PAD = 8, // extra sliding slots so R<=8 rollback preserves live window
};

typedef struct {
  uint32_t hidden, layers, vocab_size, unpadded_vocab;
  uint32_t n_heads, n_kv, head_dim, d_rel, rel_extent, window, ring_cap;
  uint32_t n_experts, top_k, inter_size, attn_res_block;
  uint32_t core_start, core_end, num_passes, gate_rank;
  uint32_t log_floor;
  float eps, qk_clip, rel_clip, route_scale, logit_cap;
  uint8_t layer_is_sliding[INK_MAX_LAYERS];
  uint8_t layer_is_loop[INK_MAX_LAYERS];
  uint8_t layer_is_boundary[INK_MAX_LAYERS];
  uint32_t num_visits;
  uint32_t visit_phys[INK_MAX_VISITS];
  uint32_t visit_pass[INK_MAX_VISITS];
} ink_config;

// Load <directory>/config.json and populate c (including ring_cap sized for
// chunk and the unrolled visit schedule). Returns 0 on success, -1 on error.
int ink_config_load(ink_config *c, const char *directory, uint32_t chunk,
                    char *error, size_t error_size);

#endif
