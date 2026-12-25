// Host snapshots for Glimmer's global BF16 KV and sliding rings.
#ifndef QUENCH_MUSE_GLIMMER_PARK_H
#define QUENCH_MUSE_GLIMMER_PARK_H

#include "muse_glimmer_graph.h"
#include "muse_glimmer_prefix.h"

typedef struct mg15_park mg15_park;

typedef struct {
  uint32_t valid, written;
  uint32_t saved_count, saved_token;
  uint32_t *history;
  uint16_t *saved_logits;
} mg15_state;

typedef struct {
  uint32_t shared, reused;
  int exact, parked;
} mg15_match;

// Copies the first bytes of a device buffer to the host or back (stage_transfer).
typedef int (*mg15_copy)(unsigned buffer, void *host, size_t bytes, int to_buffer);

mg15_park *mg15_park_open(const mg15_graph *g, mg15_copy copy, uint32_t count,
                          uint64_t bytes);
void mg15_park_close(mg15_park *p);
// Under memory pressure discard inactive sessions and suspend new snapshots.
// This never touches the current session's KV, history or retry logits.
void mg15_park_pressure(mg15_park *p, int elevated);
// A server pressure event (park_shed.h): a critical level is
// mg15_park_pressure(p, 1); a warning drops the least recent snapshots without
// suspending new ones. Returns how many; *freed gets the bytes released.
uint32_t mg15_park_shed(mg15_park *p, int level, uint64_t *freed);
uint32_t mg15_park_count(const mg15_park *p);
uint64_t mg15_park_bytes(const mg15_park *p);
// Snapshot a completed prefill chunk. No hidden state beyond the committed prefix.
// A shallow checkpoint yields its space to ordinary checkpoints and chats.
void mg15_park_mark(mg15_park *p, const mg15_state *state, int shallow,
                    const mg15_prefix *disk);
// Called only on a cold request with the standard prefill schedule. Return
// the length restored, or zero to prefill normally on any cache miss.
uint32_t mg15_park_resume(mg15_park *p, const mg15_prefix *disk, mg15_state *live,
                          const uint32_t *ids, uint32_t limit, uint32_t chunk);
// Choose the longest ring-safe prefix. Park a displaced conversation, and
// restore a deeper parked match before the caller truncates the live history.
mg15_match mg15_park_select(mg15_park *p, const mg15_graph *g, mg15_state *state,
                            const uint32_t *ids, uint32_t count);

// Deterministic turn-state device snapshot helpers (src/turn_state.h).
uint64_t mg15_park_turn_bytes(const mg15_graph *g, uint32_t valid);
int mg15_park_turn_transfer(const mg15_graph *g, mg15_copy copy, uint8_t *buf,
                            uint32_t valid, int save);

#endif
