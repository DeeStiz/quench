// Qwen3.5 live conversation reuse, prompt snapshots and bounded host-RAM
// parking. Pure C23 with no Metal dependency; device buffers are reached
// through data_fn, so the store's unit test runs on plain host memory.
//
// The live conversation is what the device holds: the prompt and every
// output ID fed back (not the last one returned). Its mark is the rolling
// state (each GatedDeltaNet visit's conv window and recurrent state, the
// logits and the top ID) at the end of the last prompt. Attention caches are
// position indexed, so resuming at the prompt only restores the mark: rows
// past it are overwritten before anything reads them. GatedDeltaNet state
// has no random access, so a prompt that leaves the live IDs inside the
// generated reply resumes at the mark, and one that leaves them inside the
// prompt starts cold.
//
// With park_count, a request that would overwrite the live conversation
// first copies it (rolling state plus the attention rows it filled) into
// host memory, oldest dropped first within park_count and park_bytes.
#ifndef QUENCH_QWEN35_PARK_H
#define QUENCH_QWEN35_PARK_H

#include "engine.h"
#include "qwen35.h"

#include <stddef.h>
#include <stdint.h>

enum { Q35_PARK_MAX = 16 };

typedef void *(*q35_stage_data_fn)(unsigned index);

// One logical layer's device state. kind 'L': a = conv window, b =
// recurrent state. kind 'A': a = K cache, b = V cache, each
// [kv_heads, capacity, kv_row_bytes].
typedef struct {
  char kind;
  uint32_t a, b;
} q35_park_state;

typedef struct {
  uint32_t visits;
  q35_park_state state[Q35_MAX_VISITS];
  uint32_t logits, token;
  uint32_t vocab, kv_heads, kv_row_bytes, capacity;
  uint64_t conv_bytes, rec_bytes;
} q35_park_layout;

// turn: where the last prompt's final assistant header starts
// (qd_engine_request.turn_mark), with turn_mark its rolling state; a later
// request that re-renders that turn resumes there.
typedef struct {
  uint32_t *ids, length, prompt, turn;
  unsigned char *mark, *turn_mark, *packed;
  size_t bytes;
} q35_history;

typedef struct {
  q35_park_layout l;
  uint32_t park_count;
  uint64_t park_bytes;
  size_t rolling_bytes, kv_bytes_per_row, parked_bytes;
  uint32_t parked_count;
  q35_history live, parked[Q35_PARK_MAX]; // parked: oldest first
} q35_park_store;

void q35_park_init(q35_park_store *st, const q35_park_layout *layout,
                   uint32_t park_count, uint64_t park_bytes);
void q35_park_free(q35_park_store *st);
// Forget the live conversation (its device state is about to change
// without being tracked). Parked conversations are independent copies.
void q35_park_clear_live(q35_park_store *st);
// Called after validating the request. Picks the deepest reusable state for
// ids[0..count): the live conversation, its mark or turn mark, a parked
// conversation or one of its marks, restoring what it needs. r->reused gets the positions to skip
// (0: the caller zeros the rolling state), with reuse_source, shared,
// parked, parked_bytes and park_s. Returns -1 when host memory runs out.
int q35_park_resume(q35_park_store *st, q35_stage_data_fn data_fn,
                    const uint32_t *ids, uint32_t count, qd_engine_result *r);
// After prefill of ids[0..count): record the prompt and take its mark
// (skipped when the mark already holds exactly this prompt).
void q35_park_save_prompt(q35_park_store *st, q35_stage_data_fn data_fn,
                          const uint32_t *ids, uint32_t count, uint32_t reused);
// During prefill, after the chunk that ends at pos (the request's turn_mark,
// above the resume point): checkpoint the rolling state there.
void q35_park_save_turn(q35_park_store *st, q35_stage_data_fn data_fn, uint32_t pos);
// Record a decoded input after it is queued for the forward step.
void q35_park_push_live(q35_park_store *st, uint32_t id);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t q35_park_shed(q35_park_store *st, int level, uint64_t *freed);

#endif
