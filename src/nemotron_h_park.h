// Nemotron-H host-RAM prompt snapshots and bounded conversation parking.
// Pure C23 with zero Metal dependency; device buffers are accessed via data_fn.
#ifndef QUENCH_NEMOTRON_H_PARK_H
#define QUENCH_NEMOTRON_H_PARK_H

#include "engine.h"
#include "nemotron_h.h"

#include <stddef.h>
#include <stdint.h>

enum { NH_PARK_MAX = 16 };

typedef void *(*nh_stage_data_fn)(unsigned index);

typedef struct {
  uint32_t conv_state, ssm_state; // Mamba2 layers ('M')
  uint32_t k_cache, v_cache;      // Attention layers ('*')
} nh_park_layer;

typedef struct {
  uint32_t logits, token;
  nh_park_layer layers[NH_MAX_LAYERS];
} nh_park_handles;

typedef struct {
  uint32_t *ids, length, prompt;
  unsigned char *mark, *packed;
  size_t bytes;
} nh_history;

typedef struct {
  nh_config cfg;
  nh_park_handles handles;
  uint32_t capacity;
  uint32_t kv_row_bytes;
  uint32_t park_count;
  uint64_t park_bytes;
  uint64_t conv_bytes, ssm_bytes;
  size_t rolling_bytes, kv_bytes_per_row, parked_bytes;
  uint32_t parked_count;
  nh_history live, parked[NH_PARK_MAX];
} nh_park_store;

void nh_park_init(nh_park_store *st, const nh_config *cfg,
                  const nh_park_handles *handles, uint32_t capacity,
                  uint32_t kv_row_bytes, uint32_t park_count,
                  uint64_t park_bytes);
void nh_park_free(nh_park_store *st);
void nh_park_reset_state(const nh_park_store *st, nh_stage_data_fn data_fn);
void nh_park_clear_live(nh_park_store *st);
int nh_park_resume(nh_park_store *st, nh_stage_data_fn data_fn,
                   const uint32_t *ids, uint32_t count, qd_engine_result *r);
void nh_park_save_prompt(nh_park_store *st, nh_stage_data_fn data_fn,
                         const uint32_t *ids, uint32_t count, uint32_t reused);
void nh_park_push_live(nh_park_store *st, uint32_t id);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t nh_park_shed(nh_park_store *st, int level, uint64_t *freed);

#endif
