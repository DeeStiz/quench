// Experimental Qwen4 per-request K/V backing for shared BF16 stage buffers.
#ifndef QUENCH_Q4_KV_STORE_H
#define QUENCH_Q4_KV_STORE_H

#include <stdint.h>

typedef struct q4_kv_store q4_kv_store;
typedef struct {
  uint64_t read_bytes, write_bytes; // packed payload transferred to/from backing
  uint64_t hits, misses;            // unique requested old blocks, per step
  uint64_t resident_bytes;          // allocated host bytes, excludes caller buffers
} q4_kv_stats;

// Only for quench-generate. One instance per request, including its counters.
typedef struct q4_kv_options {
  int int8, disk;
  uint32_t cache_blocks;
  q4_kv_stats stats;
} q4_kv_options;

// Host storage only. The engine, planner and generator retain their own
// lower limits on model positions.
enum { Q4_KV_STORAGE_LIMIT = 1048576 };

// cache_blocks is per layer. Backing is an anonymous file or process memory.
q4_kv_store *q4_kv_open(uint32_t layers, uint32_t capacity, int int8, int disk,
                        uint32_t cache_blocks);
void q4_kv_close(q4_kv_store *s);
q4_kv_stats q4_kv_get_stats(const q4_kv_store *s);

// After append and selection, before attention. k and v are each BF16
// [2][capacity][256]. Persist [start,start+rows), truncating any rejected
// suffix. Restore the selected history in place, including the partial tail.
// picks is NULL for dense, otherwise [rows][512] sorted as in sparse.metal.
// Return 0 on success, -1 on error. Discard the request on failure.
int q4_kv_step(q4_kv_store *s, uint32_t layer, uint32_t start, uint32_t rows,
               const uint32_t *picks, uint16_t *k, uint16_t *v);

// Last prefill layer when there is no attention output to consume.
int q4_kv_append(q4_kv_store *s, uint32_t layer, uint32_t start, uint32_t rows,
                 uint16_t *k, uint16_t *v);

#endif
