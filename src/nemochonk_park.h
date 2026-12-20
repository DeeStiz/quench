// Host-RAM parking for the converted Mistral 5 NemoChonk engine. The live
// conversation (nemochonk_prefix.h: its IDs and the GDP state at the end of
// its prompt) stays on the device; a request that would overwrite it first
// copies it to host memory, with every GDP block's state, the logits, the top
// ID and the attention rows it filled (K, V, indexer key and scale). A later
// request that reuses more of a parked conversation than of the live one
// restores it and resumes as nk_prefix_resume would: the whole history, or
// the prompt snapshot when the new IDs leave the reply. Bounded by
// park_count and park_bytes, oldest dropped first. No Metal dependency.
#ifndef QUENCH_NEMOCHONK_PARK_H
#define QUENCH_NEMOCHONK_PARK_H

#include "nemochonk_prefix.h"

enum { NK_PARK_MAX = 16 };

typedef struct {
  nk_prefix p;           // its IDs (exactly length of them) and prompt snapshot
  unsigned char *packed; // device state at p.length
  size_t bytes;          // host bytes held, counted against park_bytes
} nk_parked;

typedef struct {
  uint32_t park_count;
  uint64_t park_bytes, bytes;
  uint32_t count;
  nk_parked list[NK_PARK_MAX]; // oldest first
} nk_park_store;

void nk_park_init(nk_park_store *s, uint32_t park_count, uint64_t park_bytes);
void nk_park_free(nk_park_store *s);
// Host bytes of the device state at length positions (without the IDs and
// the prompt snapshot).
size_t nk_park_state_bytes(const nk_forward *f, uint32_t length);
// Call before nk_prefix_resume, after validating the request. When a parked
// conversation reuses more of ids than live does, parks live and moves the
// parked one onto the device and into live; when nothing reuses any of ids,
// parks live. Sets r->parked, parked_bytes and park_s. Returns 1 when it
// restored a parked conversation (the caller then reports QD_REUSE_PARKED),
// 0 when not, -1 when host memory ran out (live is then empty).
int nk_park_select(nk_park_store *s, nk_prefix *live, const nk_forward *f, nk_data_fn data,
                   const uint32_t *ids, uint32_t count, qd_engine_result *r);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t nk_park_shed(nk_park_store *s, int level, uint64_t *freed);

#endif
