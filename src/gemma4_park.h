// Modular host-RAM conversation parking for Gemma 4 (12B Unified, 26B-A4B MoE,
// 31B Dense). Pure C23 (no Metal dependency): snapshots live global KV rows
// plus the active sliding-window range (including thought-stripped prompt
// anchor) into bounded LRU host slots so parallel conversations switch in
// milliseconds instead of cold-prefilling.
#ifndef QUENCH_GEMMA4_PARK_H
#define QUENCH_GEMMA4_PARK_H

#include "gemma4_config.h"
#include "park_store.h"

#include <stddef.h>
#include <stdint.h>

typedef struct gemma4_park gemma4_park;

// Create a parking store bounded by max_slots (0 disables) and max_bytes.
// Returns NULL when parking is disabled or allocation fails.
gemma4_park *gemma4_park_open(uint32_t max_slots, uint64_t max_bytes);
void gemma4_park_close(gemma4_park *p);

uint32_t gemma4_park_count(const gemma4_park *p);
uint64_t gemma4_park_bytes(const gemma4_park *p);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t gemma4_park_shed(gemma4_park *p, int level, uint64_t *freed);

// Optional persistent SSD store for aligned cold prompt prefixes (src/park_store.h).
int gemma4_park_disk_key(const char *model_dir, const char *library_path,
                         uint32_t capacity, uint32_t chunk, uint8_t key[32]);
int gemma4_park_disk_key_mode(const char *model_dir, const char *library_path,
                              int int8_prefill, uint32_t capacity,
                              uint32_t chunk, uint8_t key[32]);
int gemma4_park_disk_open(gemma4_park *p, const char *root, uint64_t budget,
                          const uint8_t key[32], char *err, size_t err_size);
void gemma4_park_disk_close(gemma4_park *p);
int gemma4_park_disk_enabled(const gemma4_park *p);
void gemma4_park_disk_save(gemma4_park *p, const gemma4_config *cfg,
                           const gemma4_roles *roles,
                           void *(*data_fn)(unsigned), const uint32_t *ids,
                           uint32_t len, uint32_t chunk);
uint32_t gemma4_park_disk_resume(gemma4_park *p, const gemma4_config *cfg,
                                 const gemma4_roles *roles,
                                 void *(*data_fn)(unsigned),
                                 const uint32_t *ids, uint32_t limit,
                                 uint32_t chunk, uint32_t *out_slide_start);

// Save live KV state (accessed via data_fn(handle)) into a parked LRU slot.
// Skips silently when valid < min_tokens or entry exceeds max_bytes.
// Returns 1 if parked, 0 if skipped, -1 on OOM.
int gemma4_park_save(gemma4_park *p, const gemma4_config *cfg,
                     const gemma4_roles *roles, void *(*data_fn)(unsigned),
                     const uint32_t *history, uint32_t valid, uint32_t written,
                     uint32_t saved_count, uint32_t saved_token,
                     const uint16_t *saved_logits, uint32_t min_tokens);

// Find the parked entry yielding the longest reusable prefix for ids[0..count-1].
// Returns the reusable length (0 if none), writing slot index and exact flag.
uint32_t gemma4_park_match(const gemma4_park *p, const gemma4_config *cfg,
                           const uint32_t *ids, uint32_t count,
                           uint32_t *best_idx, int *best_exact);

// Restore parked slot `idx` into live GPU KV buffers (unwrapping sliding rows
// to their exact `% slots` positions), history, and optional saved logits.
// Removes the entry from the park store (it is now live). Returns restored
// valid length (0 on invalid idx).
uint32_t gemma4_park_restore(gemma4_park *p, const gemma4_config *cfg,
                             const gemma4_roles *roles,
                             void *(*data_fn)(unsigned), uint32_t idx,
                             uint32_t *history, uint32_t *saved_count,
                             uint32_t *saved_token, uint16_t *saved_logits);

// Atomically swap parked slot `idx` into live GPU KV buffers while parking the
// outgoing live conversation (when live_valid >= min_tokens) so a full store
// (even max_slots == 1) can never evict the target slot being restored.
// Returns restored valid length (0 on invalid idx).
uint32_t gemma4_park_swap(gemma4_park *p, const gemma4_config *cfg,
                          const gemma4_roles *roles,
                          void *(*data_fn)(unsigned), uint32_t idx,
                          uint32_t *history, uint32_t live_valid,
                          uint32_t live_written, uint32_t *saved_count,
                          uint32_t *saved_token, uint16_t *saved_logits,
                          uint32_t min_tokens, uint32_t *out_slide_start);

// Deterministic turn-state device snapshot helpers (src/turn_state.h).
uint64_t gemma4_park_turn_bytes(const gemma4_config *cfg, uint32_t valid,
                                uint32_t slide_start);
void gemma4_park_turn_transfer(const gemma4_config *cfg,
                               const gemma4_roles *roles,
                               void *(*data_fn)(unsigned), uint8_t *buf,
                               uint32_t valid, uint32_t slide_start,
                               int save);

#endif
