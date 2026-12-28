// Nemotron-H host-RAM prompt snapshots and bounded conversation parking.
// Pure C23 with zero Metal dependency; device buffers are accessed via data_fn.
#ifndef QUENCH_NEMOTRON_H_PARK_H
#define QUENCH_NEMOTRON_H_PARK_H

#include "engine.h"
#include "nemotron_h.h"
#include "park_store.h"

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
  uint32_t kv_v_row_bytes;
  uint32_t park_count;
  uint64_t park_bytes;
  uint64_t conv_bytes, ssm_bytes;
  size_t rolling_bytes, kv_bytes_per_row, parked_bytes;
  uint32_t parked_count;
  nh_history live, parked[NH_PARK_MAX];
  qp_private_store disk;
  uint8_t disk_key[32];
} nh_park_store;

void nh_park_init_kv(nh_park_store *st, const nh_config *cfg,
                     const nh_park_handles *handles, uint32_t capacity,
                     uint32_t k_row_bytes, uint32_t v_row_bytes,
                     uint32_t park_count, uint64_t park_bytes);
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
// Start tracking a resumed turn: ids[0..count) are its prompt and reply so far,
// the last of them queued for the next step. Its mark went with the pause.
void nh_park_adopt(nh_park_store *st, const uint32_t *ids, uint32_t count);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t nh_park_shed(nh_park_store *st, int level, uint64_t *freed);

// Optional persistent SSD store for aligned cold prompt prefixes (src/park_store.h).
int nh_park_disk_key(const char *model_dir, const char *library_path,
                     int kv_cache_q4, uint32_t capacity, uint32_t chunk,
                     uint8_t key[32]);
int nh_park_disk_open(nh_park_store *st, const char *root, uint64_t budget,
                      const uint8_t key[32], char *err, size_t err_size);
void nh_park_disk_close(nh_park_store *st);
// Persist aligned cold prompt prefix [0, len) (conv/ssm + attention KV only;
// logits and token IDs are never written).
void nh_park_disk_save(nh_park_store *st, nh_stage_data_fn data_fn,
                       const uint32_t *ids, uint32_t len, uint32_t chunk);
// Restore the longest chunk-aligned stored prefix <= limit into live buffers.
// Returns restored prefix length (0 on miss or validation failure).
uint32_t nh_park_disk_resume(nh_park_store *st, nh_stage_data_fn data_fn,
                             const uint32_t *ids, uint32_t limit,
                             uint32_t chunk);

// Exact rolling + attention KV snapshot for deterministic turn preemption
// (excludes logits and token IDs).
size_t nh_park_turn_bytes(const nh_park_store *st, uint32_t rows);
void nh_park_turn_transfer(const nh_park_store *st, nh_stage_data_fn data_fn,
                           unsigned char *buf, uint32_t rows, int restore);

#endif
