// Inkling-2-Loop host-RAM snapshots and bounded conversation parking.
// Pure C23 with zero Metal dependency; device buffers are accessed via data_fn.
#ifndef QUENCH_INKLING2_PARK_H
#define QUENCH_INKLING2_PARK_H

#include "engine.h"
#include "inkling2_config.h"
#include "park_store.h"

#include <stddef.h>
#include <stdint.h>

enum {
  INK_SNAPSHOTS = 4,
  INK_MAX_PARKED = 16,
  INK_PARK_MIN = 1024,
};

typedef struct {
  uint32_t k_cache, v_cache; // sliding: [n_kv, ring_cap, row_bytes]; global: [n_kv, capacity, row_bytes]
  uint32_t conv_k, conv_v, conv_attn, conv_mlp; // FP32 [3, C]
  uint32_t snap_k, snap_v, snap_attn, snap_mlp; // FP32 [8, 3, C] (when batch)
} ink_visit_state;

typedef void *(*ink_stage_data_fn)(unsigned index);

// Optional hooks for DSpark sidecar state (NULL when DSpark is absent).
typedef struct {
  void *ctx;
  uint64_t local_bytes;
  uint64_t (*global_bytes)(void *ctx, uint32_t len);
  void (*copy_local)(void *ctx, uint8_t *buf, int save);
  void (*copy_global)(void *ctx, uint8_t *buf, uint32_t len, int save);
  void (*reset)(void *ctx);
} ink_dspark_hooks;

typedef struct {
  uint32_t *ids, len, first;
  uint8_t *conv_data;    // all visits' 4 conv states
  uint8_t *sliding_data; // all sliding visits' KV ring buffers
  uint8_t *dspark_local; // optional DSpark local ring KV + last_taps
  uint16_t *logits;      // last row logits (unpadded_vocab * 2 B)
  int has_logits, valid;
  uint64_t tick;
} ink_snapshot;

// A parked conversation: everything the device held at len, plus the
// prompt snapshot taken at the end of its last prefill (mark, when it was
// still valid). The mark lets a request that repeats the prompt, or that
// re-renders the reply differently (chat templates drop reasoning from
// history), resume at the prompt boundary instead of starting cold. Global
// KV rows past the mark are restored too and are overwritten by the next
// prefill before anything reads them.
typedef struct {
  uint32_t *ids, len;
  uint8_t *conv_data;
  uint8_t *sliding_data;
  uint8_t *global_data;   // global visits' K+V for [0..len)
  uint8_t *dspark_local;  // optional DSpark local ring KV + last_taps
  uint8_t *dspark_global; // optional DSpark global KV for [0..len)
  ink_snapshot mark;      // valid when the prompt snapshot came along
  uint64_t bytes, tick;
  int valid;
} ink_parked;

typedef struct {
  ink_config cfg;
  uint32_t capacity;
  uint32_t kv_row_bytes;
  uint32_t park_count;
  uint64_t park_bytes;
  uint32_t min_park_len; // defaults to INK_PARK_MIN if 0
  uint64_t conv_bytes, sliding_bytes;
  uint32_t *live, live_len;
  ink_snapshot snaps[INK_SNAPSHOTS];
  ink_parked parks[INK_MAX_PARKED];
  uint64_t reuse_tick;
  qp_private_store disk;
  uint8_t disk_key[32];
} ink_park_store;

// Result of attempting to resume a prompt from live, snapshot, or parked state.
typedef struct {
  uint32_t from;
  uint32_t reuse_source; // QD_REUSE_*
  int have_first;
  uint32_t first;
  const uint16_t *exact_logits; // non-NULL when exact snapshot has logits
  double park_s;
} ink_resume_info;

// Initialize store geometry and allocate live token buffer. Returns 0 or -1.
int ink_park_init(ink_park_store *st, const ink_config *cfg, uint32_t capacity,
                  uint32_t kv_row_bytes, uint32_t park_count,
                  uint64_t park_bytes, uint32_t min_park_len);
void ink_park_free(ink_park_store *st);
void ink_park_forget(ink_park_store *st);
void ink_park_release_snapshot(void *p);
void ink_park_reset_conv(const ink_park_store *st, const ink_visit_state *vs,
                         ink_stage_data_fn data_fn, const ink_dspark_hooks *ds);
uint64_t ink_park_total(const ink_park_store *st, uint32_t *count);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t ink_park_shed(ink_park_store *st, int level, uint64_t *freed);

void ink_park_take_snapshot(ink_park_store *st, const ink_visit_state *vs,
                            ink_stage_data_fn data_fn,
                            const ink_dspark_hooks *ds, const uint32_t *ids,
                            uint32_t len, uint32_t first,
                            const uint16_t *logits);
// Parks the live conversation when it is long enough, and forgets the live state, for a
// request that can't resume from anything.
void ink_park_store_live(ink_park_store *st, const ink_visit_state *vs,
                         ink_stage_data_fn data_fn, const ink_dspark_hooks *ds);
void ink_park_prune_snapshots(ink_park_store *st, uint32_t from);
void ink_park_resume(ink_park_store *st, const ink_visit_state *vs,
                     ink_stage_data_fn data_fn, const ink_dspark_hooks *ds,
                     const uint32_t *ids, uint32_t count,
                     ink_resume_info *out);
void ink_park_record_live(ink_park_store *st, const uint32_t *prompt_ids,
                          uint32_t prompt_count, const uint32_t *gen_ids,
                          uint32_t gen_count, uint32_t pos);

// Optional persistent SSD store for aligned cold prompt prefixes (src/park_store.h).
int ink_park_disk_key(const char *model_dir, const char *library_path,
                      int kv_cache_q4, int has_dspark, const char *companions, uint32_t capacity,
                      uint32_t chunk, uint8_t key[32]);
int ink_park_disk_open(ink_park_store *st, const char *root, uint64_t budget,
                       const uint8_t key[32], char *err, size_t err_size);
void ink_park_disk_close(ink_park_store *st);
void ink_park_disk_save(ink_park_store *st, const ink_visit_state *vs,
                        ink_stage_data_fn data_fn, const ink_dspark_hooks *ds,
                        const uint32_t *ids, uint32_t len, uint32_t chunk);
uint32_t ink_park_disk_resume(ink_park_store *st, const ink_visit_state *vs,
                              ink_stage_data_fn data_fn,
                              const ink_dspark_hooks *ds, const uint32_t *ids,
                              uint32_t limit, uint32_t chunk);

// Deterministic turn-state device snapshot helpers (src/turn_state.h).
uint64_t ink_park_turn_bytes(const ink_park_store *st,
                             const ink_dspark_hooks *ds, uint32_t len);
void ink_park_turn_transfer(const ink_park_store *st, const ink_visit_state *vs,
                            ink_stage_data_fn data_fn,
                            const ink_dspark_hooks *ds, uint8_t *buf,
                            uint32_t len, int save);

#endif
