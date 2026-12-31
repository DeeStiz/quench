// Qwen4 host-RAM snapshots, save points and shared-page conversation parking.
// Pure C23 + Grand Central Dispatch; zero Metal or checkpoint dependencies.
// Device buffers are accessed through stage_data and, for the caches that grow
// with the conversation (growing_kv.h), stage_span.
#ifndef QUENCH_QWEN4_PARK_H
#define QUENCH_QWEN4_PARK_H

#include "dflash.h"
#include "engine.h"
#include "park_store.h"
#include "qwen4_config.h"
#include "turn_state.h"

#include <stddef.h>
#include <stdint.h>

// The per-layer tables hold the largest model the config check accepts
// (Q4_MAX_LAYERS); the engine fills them for the checkpoint's own layers.
enum {
  Q4_SNAPSHOTS = 4,
  Q4_MAX_PARKED = 16,
  Q4_PARK_SLOTS = Q4_MAX_PARKED + 1,
  Q4_STATE_PARTS = 2 * Q4_MAX_LAYERS + 1 + 2 * QD_DFLASH_LAYERS,
  Q4_MARK_EVERY = QD_QWEN4_MARK,
  Q4_FORK_MARKS = 4,
  Q4_FORK_MIN = 1024,
  // Past QD_BASE_POSITIONS the oldest save points make room, as each holds a
  // whole rolling state in host memory.
  Q4_MARKS = QD_BASE_POSITIONS / Q4_MARK_EVERY + Q4_FORK_MARKS,
  Q4_CACHE_PARTS = 7 * (Q4_MAX_LAYERS + 1),
  Q4_PARK_MIN = 1024,
  Q4_PAGE_IDS = 2048,
  Q4_PARK_PAGES = QD_ENGINE_MAX_CAPACITY / Q4_PAGE_IDS,
};

// A buffer indexed by position: heads blocks of stride bytes, each holding
// unit bytes for every per positions.
typedef struct {
  uint32_t handle, heads, per;
  uint64_t stride, unit;
} q4_cache_part;

// The rolling state after a prompt's prefill, with what continues from it:
// the greedy first ID and the last row's residual.
typedef struct {
  uint32_t *ids, len, bank, first;
  uint8_t *data;
  uint8_t *tail;    // trailing <= 4 rows of index & positions for unpark_to
  uint16_t *logits; // the last row's, for sampling an exact repeat
  int has_logits;
  int regular; // Whole prefix was prefilled on the engine's regular chunk grid.
  uint16_t hidden[Q4_STREAMS];
  uint64_t tick;
  int valid;
} q4_snapshot;

// Only complete pages can be shared. The page boundary must align with
// pooled index rows (four positions). References change on the engine thread.
typedef struct {
  uint32_t refs;
  uint8_t data[];
} q4_cache_page;

// Rolling state and the last incomplete page stay private. A saved page
// contains all heads of every position-indexed part, including the MTP head.
typedef struct {
  uint32_t *ids, len, bank;
  uint8_t *data;
  uint8_t *tail;
  q4_cache_page *pages[Q4_PARK_PAGES];
  uint32_t host_pages;  // complete pages copied or shared, starting at zero
  uint64_t bytes, tick; // logical size before sharing
  uint16_t carry[Q4_STREAMS];
  int valid;
  q4_snapshot prompt;     // optional exact retry, charged to bytes and discarded first
  uint32_t greedy_budget; // zero unless this prompt generated the parked suffix
  q4_snapshot marks[Q4_MARKS]; // save points inside it (no IDs: a prefix of ids)
} q4_parked;

// The deepest state the device holds: the live sequence or a snapshot.
typedef struct {
  const uint32_t *ids;
  uint32_t len, bank;
  const uint8_t *rolling; // NULL: the device's bank
  const uint16_t *carry;
} q4_point;

typedef struct {
  uint32_t park_count;
  uint64_t park_bytes;
  // Rolling state buffers per bank.
  uint32_t state_count;
  uint32_t state_handles[2][Q4_STATE_PARTS];
  uint64_t state_sizes[Q4_STATE_PARTS], state_bytes;
  // Live resident sequence & snapshots / save points.
  uint32_t *live;
  uint32_t live_len;
  uint32_t greedy_prompt, greedy_budget;
  int live_ok;
  uint16_t live_carry[Q4_STREAMS];
  q4_snapshot snapshots[Q4_SNAPSHOTS];
  q4_snapshot marks[Q4_MARKS];
  uint64_t tick;
  uint32_t live_bank;
  // Position-indexed cache parts & trailing <= 3 rows.
  q4_cache_part parts[Q4_CACHE_PARTS];
  uint32_t part_count;
  q4_cache_part tail_parts[2 * (Q4_MAX_LAYERS + 1)];
  uint32_t tail_part_count;
  uint64_t tail_bytes;
  // Called before positions below end are restored, so that the caches have
  // memory there. NULL when they always do.
  int (*reserve)(void *ctx, uint32_t end);
  void *reserve_ctx;
  // One temporary slot while exchanging a parked and live conversation.
  q4_parked parks[Q4_PARK_SLOTS];
  qp_private_store disk;
  uint32_t disk_tokens; // Nonzero selects incremental checkpoints.
  uint8_t disk_key[32];
  char error[512];
} qwen4_park_state;

enum q4_cache_action { Q4_COMPARE, Q4_SAVE_TAIL, Q4_SAVE_PAGES, Q4_RESTORE };

// External device buffer lookup (stage_device.m or host test double).
void *stage_data(uint32_t handle);
void *stage_span(uint32_t handle, size_t offset, size_t *bytes);

void q4_park_forget(qwen4_park_state *e);
void q4_park_free(qwen4_park_state *e);
int q4_state_copy(qwen4_park_state *e, uint32_t bank, uint8_t *data, int save);
void q4_take_into(qwen4_park_state *e, q4_snapshot *pool, uint32_t n,
                  const uint32_t *ids, uint32_t len, uint32_t bank,
                  uint32_t first, const uint16_t *hidden, uint8_t **rolling,
                  int move, int regular);

// An exact prompt can have a partial final chunk. Extending that partial
// chunk changes the row grouping relative to an uninterrupted prefill.
static inline int q4_schedule_matches(const q4_snapshot *s, uint32_t count,
                                      uint32_t grid) {
  return !grid || (s->regular && (s->len == count || s->len % grid == 0));
}
// Only a prompt snapshot (never generated rows) can finish a full
// chunk this way. The prefix must already have taken the full-K Q8
// path: >=256 rows rounded up to an even number of 32-row tiles.
// Stay in long sparse attention and leave another large projection.
static inline int q4_can_finish_chunk(const q4_snapshot *s, uint32_t count,
                                      uint32_t grid, uint32_t narrow_below) {
  if (!s->regular || grid != 2048 || s->len < 4096 || count <= s->len)
    return 0;
  uint32_t prefix = s->len % grid, left = grid - prefix;
  return prefix >= 256 && prefix >= narrow_below && (prefix + 31) / 32 % 2 == 0 &&
         left >= 256 && left <= count - s->len;
}
int q4_prefix_of(const uint32_t *a, uint32_t len, const uint32_t *ids,
                 uint32_t count);
int q4_reusable_prompt(const q4_snapshot *s, const uint32_t *ids,
                       uint32_t count, int sampling);
uint64_t q4_cache_bytes(const qwen4_park_state *e, uint32_t len);
int q4_cache_transfer(qwen4_park_state *e, q4_parked *q, uint32_t len,
                      enum q4_cache_action action, uint32_t *matched);
// Protect parked pages before writing [begin, end) in the resident cache.
// Restoring a different conversation can write the prefix, so use begin = 0.
int q4_preserve_range(qwen4_park_state *e, uint32_t begin, uint32_t end,
                      const q4_parked *consuming);
int q4_preserve_pages(qwen4_park_state *e, uint32_t end,
                      const q4_parked *consuming);
// The positions whose device copy a parked conversation still needs.
uint32_t q4_park_needs(const qwen4_park_state *e);
int q4_tail_copy(qwen4_park_state *e, uint32_t len, uint8_t *tail, int save);
void q4_release_snapshot(q4_snapshot *s);
void q4_drop_parked(q4_parked *p);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t q4_park_shed(qwen4_park_state *e, int level, uint64_t *freed);
int q4_mark_in(const q4_snapshot *s, const uint32_t *ids, uint32_t len);
void q4_adopt_marks(qwen4_park_state *e, q4_parked *q, uint32_t len,
                    int consuming);
uint64_t q4_parked_total(const qwen4_park_state *e, const q4_parked *skip,
                         const q4_parked *incoming, uint32_t *count);
q4_point q4_resident(const qwen4_park_state *e);
uint64_t q4_prompt_bytes(const qwen4_park_state *e, const q4_snapshot *s);
int q4_park(qwen4_park_state *e, const q4_point *p, const q4_parked *keep,
            int consuming, uint32_t retained);
// Restore rolling state, caches, tails and marks of a parked entry into live
// buffers; caller must still call qd_decoder_start and then q4_drop_parked(q)
// (or use q4_unpark_finish below).
int q4_unpark_copy(qwen4_park_state *e, q4_parked *q);
void q4_unpark_commit(qwen4_park_state *e, q4_parked *q);
int q4_unpark_to(qwen4_park_state *e, q4_parked *q, uint32_t len, int consuming);
int q4_unpark_prompt(qwen4_park_state *e, q4_parked *q, int consuming);

// Optional persistent SSD store for aligned cold prompt prefixes (src/park_store.h).
int q4_park_disk_key(const char *model_dir, const char *dflash_dir,
                     const char *library_path, int kv_cache_q4, uint32_t depth,
                     int batch_verify, uint32_t vocab_limit,
                     int masked_attention, int prime_parts,
                     uint32_t short_chunk, uint32_t capacity, uint32_t chunk,
                     const char *verifier, int int8_prefill, uint8_t key[32]);
int q4_park_disk_open(qwen4_park_state *e, const char *root, uint64_t budget,
                      const uint8_t key[32], char *err, size_t err_size);
void q4_park_disk_close(qwen4_park_state *e);
// Stop saving this request after the first skipped increment (returns 0).
int q4_park_disk_save(qwen4_park_state *e, const uint32_t *ids, uint32_t len,
                      uint32_t bank, const uint16_t hidden[Q4_STREAMS],
                      uint32_t chunk);
uint32_t q4_park_disk_resume(qwen4_park_state *e, const uint32_t *ids,
                             uint32_t limit, uint32_t chunk, uint32_t *out_bank,
                             uint16_t out_hidden[Q4_STREAMS]);

// Deterministic turn-state device snapshot helpers (src/turn_state.h).
void q4_pause_prompt(qwen4_park_state *e, qd_turn_state *ts, uint64_t limit);
int q4_resume_prompt(qwen4_park_state *e, qd_turn_state *ts);
uint64_t q4_park_turn_bytes(const qwen4_park_state *e, uint32_t len);
int q4_park_turn_transfer(qwen4_park_state *e, uint32_t len, uint32_t bank,
                          uint8_t *buf, int save);
// Replace the live conversation with a saved turn whose reply may write
// positions up to end. Park a finished intervening reply when reusing,
// then copy the parked pages below end first.
int q4_park_turn_restore(qwen4_park_state *e, uint32_t len, uint32_t end,
                         uint32_t bank, uint8_t *buf, int reuse);

#endif
