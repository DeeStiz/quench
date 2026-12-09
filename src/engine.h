// A greedy Qwen4 request from token IDs to token IDs, in C (src/engine.c).
// The engine binds the checkpoint, owns the decode state and runs the native
// prefill, decode and MTP loops; tools/native_generate.py's C paths, without
// Python.
#ifndef QUENCH_ENGINE_H
#define QUENCH_ENGINE_H

#include <stddef.h>
#include <stdint.h>

// The PLE n-gram reader's description, read from config.json and the
// checkpoint as NGramRows does: hash constants and, per table partition, the
// code, scales and biases pieces (open file, payload offset, row stride).
typedef struct {
  uint64_t eos, vocab;
  uint64_t multipliers[3], sizes[16], offsets[16];
  uint32_t shards;
  int32_t *fds;      // 3 per shard; owned
  uint64_t *starts;  // 3 per shard
  uint32_t *strides; // 3 per shard
  uint64_t *rows;    // 1 per shard
  int32_t *open_fds; // distinct shard files, closed by qd_ple_free
  uint32_t open_count;
} qd_ple_tables;
int qd_ple_tables_read(const char *directory, qd_ple_tables *t, char *error,
                       size_t error_size);
void qd_ple_tables_free(qd_ple_tables *t);

typedef struct {
  uint32_t capacity;    // positions the caches hold: prompt + tokens - 1
  uint32_t depth;       // MTP draft depth, 0 for plain decoding
  uint32_t vocab_limit; // draft vocabulary; 0 for the full vocabulary
  uint32_t chunk;       // prefill rows per chunk, 1 to 2,048
  int batch_verify;     // batched verification (with depth)
  int reserve_last;     // prefill the last prompt ID alone (oMLX schedule)
  int prewarm;          // encode the replayed graphs at setup
  int overlap;          // encode batched verification during the drafts
  uint32_t variant_limit; // saved graph variants (8-256); 0 for 256. Tests
                          // lower it to exercise eviction.
  uint64_t scratch_limit; // graph scratch bytes allowed; 0 for
                          // QD_ENGINE_SCRATCH_LIMIT. A graph that would pass
                          // it fails to build before anything is submitted.
  uint32_t copy_gram;     // draft from repeated context once this many IDs
                          // repeat (with depth and batch_verify); 0 for off
  uint32_t copy_limit;    // copied drafts per block, 1-7; 0 for
                          // QD_ENGINE_COPY_LIMIT
  int prime_parts;        // prime the draft head in eight-row folds
} qd_engine_options;

#define QD_ENGINE_SCRATCH_LIMIT (6ull << 30)
#define QD_ENGINE_COPY_LIMIT 7

typedef struct {
  double bind_s, prewarm_s, reset_s, first_id_s, decode_wall_s, decode_gpu_s;
  uint32_t chunks, prewarm_variants, variants, overlapped, evictions;
  uint32_t mtp[4]; // proposed, accepted, target calls, verification blocks
  uint32_t copy[3]; // copy blocks, copied drafts, accepted copied drafts
  uint64_t scratch_bytes;      // graph scratch created so far
  const double *chunk_seconds; // each prefill chunk's wall time (chunks);
                               // valid until the next request
} qd_engine_result;

typedef struct qd_engine qd_engine;
qd_engine *qd_engine_open(const char *directory, const char *metallib,
                          const qd_engine_options *options, char *error,
                          size_t error_size);
// tokens IDs into out, the first from prefill. The prompt and output must
// stay within QD_POSITION_LIMIT positions (65,536) and the capacity. Each request after the
// first zeroes the state (reset_s); after a failed request the engine refuses
// more.
int qd_engine_generate(qd_engine *e, const uint32_t *ids, uint32_t count,
                       uint32_t tokens, uint32_t *out, qd_engine_result *r);
const char *qd_engine_error(const qd_engine *e);
void qd_engine_close(qd_engine *e);

#endif
