// Pure-C23 deterministic turn-state snapshot for verification-block preemption.
// Captures every host-side cursor, sampler RNG state, copy/draft state, and
// an owned copy of the adapter's device KV/rolling/draft state at a completed
// verification-block boundary so a paused generation resumes ID-for-ID
// identically (both greedy and seeded), even if unrelated requests run between
// pause and resume. Zero Metal dependency.
#ifndef QUENCH_TURN_STATE_H
#define QUENCH_TURN_STATE_H

#include "engine.h"

#include <stddef.h>
#include <stdint.h>

enum {
  QD_TURN_STATE_VERSION = 2u,
  QD_TURN_MAX_STOPS = 16u,
};

typedef struct {
  uint8_t *data;
  size_t bytes;
  uint32_t length; // prefix of the turn's own prompt IDs
  uint32_t descriptor_size; // zero for a single flat buffer
} qd_turn_mark;

typedef struct qd_turn_state {
  uint32_t arch;
  uint32_t version;
  uint32_t capacity;
  uint32_t pos;              // trunk KV/recurrent rows already committed
  uint32_t bank;             // rolling state bank (Qwen4)
  uint32_t pending_id;       // last emitted (or replaced) ID, not yet fed
  uint32_t max_tokens;       // original request max_tokens
  uint32_t prompt_count;
  uint32_t generated;        // emitted tokens so far (includes pending_id)
  uint32_t stop_count;
  uint32_t stops[QD_TURN_MAX_STOPS];
  int has_sampling;
  qd_engine_sampling sampling;
  uint64_t sampler_rng;      // qs_sampler RNG cursor
  uint32_t sample_cursor;    // stateless RNG cursor (Qwen4 / Inkling-2)
  uint32_t copy_misses;
  uint32_t copy_pause;
  // Draft/adapter-specific scalar state.
  uint32_t draft_head_offset;
  uint32_t draft_last_rows;
  uint32_t draft_shortlist;
  uint64_t draft_shortlist_misses;
  uint32_t draft_feedback[4]; // Inkling-2 qd_dspark_feedback
  uint32_t extra_written;     // Gemma 4 / Glimmer sliding ring high-water mark
  uint32_t extra_history[2];  // Qwen4 PLE history[0..1]
  uint32_t reuse;
  uint32_t stats_mtp[4];
  uint32_t stats_copy[3];
  double first_id_s;
  double decode_gpu_s;
  // Owned buffers.
  uint32_t *ids;              // [prompt_count + generated]
  uint8_t *carry;             // optional residual carry (Qwen4)
  size_t carry_bytes;
  uint8_t *aux;               // optional aux buffer (Glimmer shortlist map)
  size_t aux_bytes;
  uint8_t *device_state;      // exact device KV/rolling/draft bytes at `pos`
  size_t device_bytes;
  // Optional reuse after this reply. Never needed to continue decoding.
  qd_turn_mark prompt, header;
  uint32_t prompt_token;
  void (*release_prompt)(void *); // nested buffers in a moved adapter snapshot
} qd_turn_state;

// Borrowed inputs at the pause boundary. Use the original turn's limits,
// stops and sampling settings even if this is a second pause after resume.
typedef struct {
  uint32_t arch, capacity, pos, max_tokens;
  const uint32_t *prompt, *generated, *stops;
  uint32_t prompt_count, gen_count, stop_count;
  const qd_engine_sampling *sampling; // NULL for greedy
  uint64_t sampler_rng;
  uint32_t copy_misses, copy_pause, reuse;
  const uint32_t *mtp, *copy; // four and three counters respectively, or NULL
  double first_id_s, decode_gpu_s;
} qd_turn_source;

// Mandatory bytes only. Extra covers e.g. a residual carry or shortlist map.
int qd_turn_fits(uint64_t limit, uint32_t prompt, uint32_t generated,
                 uint64_t device, uint64_t extra);
// Own the IDs and reserve device_state. The adapter fills that buffer and
// adds family-specific state before publishing the turn. Free on any failure.
qd_turn_state *qd_turn_capture(const qd_turn_source *src, size_t device_bytes);

qd_turn_state *qd_turn_state_new(void);
void qd_turn_state_free(qd_turn_state *ts);
uint64_t qd_turn_state_bytes(const qd_turn_state *ts);
// Call after all mandatory buffers are installed. At the prompt boundary (or
// earlier, for the assistant header), take ownership of *move or, when move
// is NULL, allocate a buffer to fill. A miss leaves both owners unchanged.
uint8_t *qd_turn_state_mark(qd_turn_state *ts, uint64_t limit, uint32_t length,
                            size_t bytes, uint8_t **move);
// Move a matching flat buffer back into the live cache, returning its prefix
// length. The caller still owns the turn and can free it after resume.
uint32_t qd_turn_mark_restore(qd_turn_mark *mark, uint8_t **dst, size_t bytes);
// Move a multi-buffer snapshot between the adapter and the paused request.
// Only the descriptor is copied. release frees its nested allocations when
// the client disconnects or a slot is replaced. Restore consumes this optional
// cache entry, leaving the deterministic decode state untouched.
void qd_turn_move_prompt(qd_turn_state *ts, uint64_t limit, void *slot, size_t size,
                         uint64_t buffers, void (*release)(void *));
int qd_turn_install_prompt(qd_turn_state *ts, void *slot, size_t size,
                           void (*release)(void *));
// Sliding caches need only the last prompt scores for an exact retry. The
// adapter still decides whether the corresponding ring rows are available.
void qd_turn_save_logits(qd_turn_state *ts, uint64_t limit, uint32_t length,
                         uint32_t token, const uint16_t *logits, uint32_t vocab);
uint32_t qd_turn_restore_logits(const qd_turn_state *ts, uint32_t *token,
                                uint16_t *logits, uint32_t vocab);
int qd_turn_state_set_ids(qd_turn_state *ts, const uint32_t *prompt,
                          uint32_t prompt_count, const uint32_t *gen,
                          uint32_t gen_count);
int qd_turn_state_set_bytes(uint8_t **dst, size_t *dst_len, const void *src,
                            size_t len);
int qd_turn_state_validate(const qd_turn_state *ts, uint32_t arch,
                           uint32_t capacity, uint32_t vocab);

#endif
