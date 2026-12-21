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
  QD_TURN_STATE_VERSION = 1u,
  QD_TURN_MAX_STOPS = 16u,
};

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
} qd_turn_state;

qd_turn_state *qd_turn_state_new(void);
void qd_turn_state_free(qd_turn_state *ts);
uint64_t qd_turn_state_bytes(const qd_turn_state *ts);
int qd_turn_state_set_ids(qd_turn_state *ts, const uint32_t *prompt,
                          uint32_t prompt_count, const uint32_t *gen,
                          uint32_t gen_count);
int qd_turn_state_set_bytes(uint8_t **dst, size_t *dst_len, const void *src,
                            size_t len);
int qd_turn_state_validate(const qd_turn_state *ts, uint32_t arch,
                           uint32_t capacity, uint32_t vocab);

#endif
