// Experts of a model that is larger than memory: some stay in Metal buffers, and
// the others are read from the SSD when a layer's router picks them
// (docs/ssd-experts.md). Knows no model family and calls no Metal itself.
//
// Memory is a few pools of slots, each shared by several layers. A slot holds
// one expert of its size. When a pool is full, the expert that was used longest
// ago makes room. A long prompt uses nearly every expert once, which would push
// out the ones that replies use, so what a prompt brings in is replaced first.
#ifndef QUENCH_EXPERT_STORE_H
#define QUENCH_EXPERT_STORE_H

#include <stddef.h>
#include <stdint.h>

enum { QD_STORE_PARTS = 4, QD_STORE_SIZES = 4 };
// The largest buffer it asks for: under Metal's limit on a 16 GB Mac.
#define QD_STORE_BUFFER (8ull << 30)

// Where the experts are on the SSD. An expert is one or more parts (its codes,
// its scales), and each part has a buffer of its own. Experts of one size
// class have parts of the same length. open copies what it needs.
typedef struct {
  uint32_t layers, experts, parts, sizes;
  uint64_t bytes[QD_STORE_SIZES][QD_STORE_PARTS];
  int directory;           // open folder that the paths start from
  const char *const *path; // [layers][parts] files
  const uint64_t *offset;  // [layers][experts][parts] in them
  const uint8_t *size;     // [layers][experts] size class
  // Optional [layers][parts] bytes to read per expert when a layer uses
  // less than a full slot. The slot stride remains bytes[0][part] (one class).
  const uint64_t *layer_bytes;
} qd_expert_files;

typedef struct {
  void *context;
  // A buffer the GPU can read: its handle and address. -1 on failure.
  int (*buffer)(void *context, uint64_t bytes, uint32_t *handle, void **data);
  // An expert has got a place, at[part] bytes into its layer's buffers, or lost
  // it (at is NULL). May be NULL.
  void (*placed)(void *context, uint32_t layer, uint32_t expert, const uint64_t *at);
} qd_expert_host;

// What loads have asked for.
typedef struct {
  uint64_t used, read; // experts, and those that were not in memory
  uint64_t read_bytes;
  double wait_s; // time that qd_expert_store_wait held the caller up
} qd_expert_use;
typedef struct {
  uint64_t bytes;          // of all pools
  uint64_t slots, experts; // experts that fit, and all there are
  qd_expert_use use[2];    // replies, then prompts
} qd_expert_stats;

typedef struct qd_expert_store qd_expert_store;

// The least memory that can hold what one chunk of any length needs, and what
// all experts take without slot padding. The planner uses the same numbers.
uint64_t qd_expert_store_least(const qd_expert_files *f);
uint64_t qd_expert_store_all(const qd_expert_files *f);

// Pools of at most budget bytes together. NULL with a message.
qd_expert_store *qd_expert_store_open(const qd_expert_files *f, uint64_t budget,
                                      const qd_expert_host *host, char *error, size_t size);
void qd_expert_store_close(qd_expert_store *s);
// The buffer that holds a part of a layer's experts.
uint32_t qd_expert_store_buffer(const qd_expert_store *s, uint32_t layer, uint32_t part);
// Bytes into that buffer, for an expert in memory.
uint64_t qd_expert_store_at(const qd_expert_store *s, uint32_t layer, uint32_t expert,
                            uint32_t part);

// Make room for these experts of a layer (repeats are fine) and start reading
// the missing ones. The GPU must be done with the experts of every other load.
// prompt says that this is a chunk of a prompt. -1 with errno, EINVAL for an ID
// that is not an expert.
int qd_expert_store_load(qd_expert_store *s, uint32_t layer, const uint32_t *ids, uint32_t count,
                         int prompt);
// Before a long prompt chunk routes a layer: start reading what the layer's last
// long chunk used (at first, everything), as far as there is room beside the
// last load, whose experts the GPU may still be using. The layer's own load comes next.
int qd_expert_store_ahead(qd_expert_store *s, uint32_t layer);
// Wait until they are in memory. -1 with errno when a read failed. What was
// being read then counts as missing, so the next load tries again.
int qd_expert_store_wait(qd_expert_store *s);
void qd_expert_store_stats(const qd_expert_store *s, qd_expert_stats *out);

#endif
