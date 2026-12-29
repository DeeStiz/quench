// Host-RAM parking for the converted Mistral 5 NemoChonk engine. The live
// conversation (nemochonk_prefix.h: its IDs and the GDP state at the end of
// its prompt) stays on the device; a request that would overwrite it first
// copies it to host memory: its IDs, its prompt snapshot and the attention
// rows below the prompt (K, V, indexer key and scale), the MTP head's too. Rows and state the
// reply's decode steps wrote are not kept, since a resume never uses them. A
// later request that reuses more of a parked conversation than of the live
// one (both counted at their prompts) restores it at the end of its prompt
// and replays the rest, as nk_prefix_resume does. Bounded by park_count and
// park_bytes, oldest dropped first. No Metal dependency.
#ifndef QUENCH_NEMOCHONK_PARK_H
#define QUENCH_NEMOCHONK_PARK_H

#include "nemochonk_prefix.h"
#include "park_store.h"

enum { NK_PARK_MAX = 16 };

typedef struct {
  nk_prefix p;           // its IDs (exactly length of them) and prompt snapshot
  unsigned char *packed; // attention rows [0, p.prompt)
  size_t bytes;          // host bytes held, counted against park_bytes
} nk_parked;

typedef struct {
  uint32_t park_count;
  uint64_t park_bytes, bytes;
  uint32_t count;
  nk_parked list[NK_PARK_MAX]; // oldest first
  qp_private_store disk;
  uint8_t disk_key[32];
} nk_park_store;

void nk_park_init(nk_park_store *s, uint32_t park_count, uint64_t park_bytes);
void nk_park_free(nk_park_store *s);
// Host bytes of the attention rows of length positions plus one copy of the
// rolling state (GDP, the head's last row, logits, greedy ID): a parked conversation holds this
// at its prompt, besides its IDs.
size_t nk_park_state_bytes(const nk_forward *f, uint32_t length);
// Call before nk_prefix_resume, after validating the request. When a parked
// conversation reuses more of ids than live does (nk_prefix_match: each at
// most its prompt), parks live and moves the parked one onto the device and
// into live, rewound to its prompt; when nothing reuses any of ids, parks
// live. Sets r->parked, parked_bytes and park_s. Returns 1 when it
// restored a parked conversation (the caller then reports QD_REUSE_PARKED),
// 0 when not, -1 on a missing cache span or a failed restore (live is then empty).
int nk_park_select(nk_park_store *s, nk_prefix *live, const nk_forward *f, nk_data_fn data,
                   const uint32_t *ids, uint32_t count, qd_engine_result *r);
// Memory pressure (park_shed.h): drop least recent parked conversations,
// never the live one. Returns how many; *freed gets the host bytes released.
uint32_t nk_park_shed(nk_park_store *s, int level, uint64_t *freed);

// Optional persistent SSD store for aligned cold prompt prefixes (src/park_store.h).
// head_dir holds the MTP head's file, NULL without MTP.
int nk_park_disk_key(const char *model_dir, const char *head_dir, const char *library_path,
                     uint32_t capacity, uint32_t chunk, uint8_t key[32]);
int nk_park_disk_open(nk_park_store *s, const char *root, uint64_t budget,
                      const uint8_t key[32], char *err, size_t err_size);
void nk_park_disk_close(nk_park_store *s);
// Persist aligned cold prompt prefix [0, len) (GDP state/conv + attention rows
// only; logits and token IDs are never written).
void nk_park_disk_save(nk_park_store *s, const nk_forward *f, nk_data_fn data,
                       const uint32_t *ids, uint32_t len, uint32_t chunk);
// Restore the longest chunk-aligned stored prefix <= limit into live buffers.
// Returns restored prefix length (0 on miss or validation failure).
uint32_t nk_park_disk_resume(nk_park_store *s, const nk_forward *f,
                             nk_data_fn data, const uint32_t *ids,
                             uint32_t limit, uint32_t chunk);

// Exact GDP + attention (+ MTP head) snapshot for deterministic turn preemption (no logits/token).
size_t nk_park_turn_bytes(const nk_forward *f, uint32_t rows);
// The caller must back all rows first. Returns 0, or -1 on a missing span.
int nk_park_turn_transfer(const nk_forward *f, nk_data_fn data,
                          unsigned char *buf, uint32_t rows, int restore);

#endif
