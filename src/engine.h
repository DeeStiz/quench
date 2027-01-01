// Multi-architecture token generation facade in C (src/adapter.c): dispatches
// greedy and sampled prefill, decode, speculative drafting, prefix reuse, and
// conversation parking across all registered model families (src/model_family.h).
#ifndef QUENCH_ENGINE_H
#define QUENCH_ENGINE_H

#include "kv_cache.h"

#include <stddef.h>
#include <stdint.h>

// The PLE n-gram reader's description, read from config.json and the
// checkpoint as NGramRows does: hash constants and, per table partition, the
// code, scales and biases pieces (open file, payload offset, row stride). A
// table from GGUF has whole rows as its first piece, and strides of 0 after it.
typedef struct {
  uint64_t eos, vocab;
  uint64_t multipliers[3], sizes[16], offsets[16];
  uint32_t shards;
  uint32_t row;      // bytes of a packed row (QD_PLE_ROW_*)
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
  uint32_t short_chunk; // optional calibrated chunk for short Qwen4 prompts
  uint32_t narrow_below; // Qwen4 reads fewer prompt rows than this four at a time; 0 for off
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
  int masked_attention;   // sparse rows take MLX's masked plan and the
                          // 256-thread block selection (the reference's
                          // graphs), not qd_model_long_attention
  // qd_engine_stream: conversations kept in host memory when another
  // request takes the caches over (0 for none), and the bytes they may use.
  uint32_t park_count;
  uint64_t park_bytes;
  int kv_cache_q4;       // qd_kv_mode (src/kv_cache.h): 0 BF16, 1 NVFP4, 2 Q8, 3 K8V4
  int prefill;           // qd_prefill: precision of prompt projections (src/int8_prefill.h)
  const char *dflash_dir; // DFlash2 draft checkpoint directory (mutually exclusive with depth)
  int no_dspark;          // Inkling copy-only benchmark, ignore the optional sidecar
  uint32_t dflash_max_rows; // Qwen4 3-8, Qwen3.5 2-8, Glimmer and LFM3 2-16, including the pending ID. 0: the most.
  int mtp_optional;       // depth is a default: decode plainly when the
                          // checkpoint has no MTP head (an explicit depth errors)
  // Optional content-addressed SSD cache of aligned prompt prefix checkpoints
  // (src/park_store.c). glimmer_prefix_* aliases preserve existing callers.
  union {
    const char *prefix_dir;
    const char *glimmer_prefix_dir;
  };
  union {
    uint64_t prefix_bytes;
    uint64_t glimmer_prefix_bytes;
  };
  // Glimmer: also save whole conversations in prefix_dir, unencrypted, when
  // they would be dropped or the engine closes (mg15_park_save_chats).
  int save_chats;
  // NemoChonk: Metal memory for the experts, in bytes, when they do not all fit.
  // The others are read from the SSD (src/expert_store.h). 0 loads them all.
  uint64_t expert_bytes;
  // Optional architecture-specific extension struct (matched against ext_arch).
  uint32_t ext_arch;
  const void *arch_ext;
} qd_engine_options;

// arch_ext with ext_arch QD_ARCH_QWEN4, read while the engine opens.
typedef struct {
  int bulk_copy; // with DFlash2 and copied drafts: long copied runs in prefill chunks
  uint32_t park_tokens; // Save disk prefixes in QD_QWEN4_MARK increments, 0 for one up to 12,288
  int calibrated_verifier; // Selected from measured, compatible plans at open.
  int nonauto, explain; // Optimization objective and diagnostics at open.
  struct q4_kv_options *kv_backing; // caller keeps this alive through generation for stats
} qd_qwen4_options;

#define QD_ENGINE_SCRATCH_LIMIT (6ull << 30)
// The most positions of any model. Each runs up to its own maximum
// (qd_config_positions in model_family.h), or to QD_BASE_POSITIONS if its
// configuration names none.
#define QD_ENGINE_MAX_CAPACITY 1048576u
#define QD_BASE_POSITIONS 131200u
#define QD_QWEN4_MARK 8192u
#define QD_ENGINE_COPY_LIMIT 7

// Use a wider sum before comparing positions. A zero-length range is
// useful for a cursor immediately after the last position in the cache.
static inline int qd_positions_fit(uint32_t capacity, uint32_t start,
                                   uint32_t rows) {
  uint64_t end = (uint64_t)start + rows;
  return end <= capacity && end <= QD_ENGINE_MAX_CAPACITY;
}

// Prefill produces the first output. The final output is never fed back.
static inline int qd_request_fits(uint32_t capacity, uint32_t count,
                                 uint32_t tokens) {
  return count && tokens && qd_positions_fit(capacity, count, tokens - 1);
}

typedef struct {
  double bind_s, prewarm_s, reset_s, first_id_s, decode_wall_s, decode_gpu_s;
  uint32_t chunks, prewarm_variants, variants, overlapped, evictions;
  uint32_t mtp[4]; // proposed, accepted, target calls, verification blocks
  uint32_t copy[3]; // copy blocks, copied drafts, accepted copied drafts
  uint64_t scratch_bytes;      // graph scratch created so far
  const double *chunk_seconds; // each prefill chunk's wall time (chunks);
                               // valid until the next request
  // qd_engine_stream: prompt positions taken from earlier state, where they
  // came from (QD_REUSE_*) and IDs generated.
  uint32_t reused, reuse_source, generated;
  // Conversations parked in host memory after the request, their bytes, and
  // the seconds spent parking and restoring for it. Qwen4 counts shared
  // prefix pages once and includes reserved space for pages still on
  // the device. Process footprint can differ from this payload size.
  uint32_t parked;
  uint64_t parked_bytes;
  double park_s;
  uint32_t shared; // prompt IDs shared with the resident or a parked
                   // conversation (with parking), reusable or not
  uint32_t fork;   // a save point taken where the prompt leaves a held
                   // conversation (0 for none)
  // With expert_bytes: the experts that the prompt and the reply used, those read
  // from the SSD, and the seconds spent waiting for them.
  struct {
    uint64_t used, read;
    double wait_s;
  } prompt_experts, reply_experts;
} qd_engine_result;

enum { QD_REUSE_NONE, QD_REUSE_SNAPSHOT, QD_REUSE_LIVE, QD_REUSE_EXACT,
       QD_REUSE_PARKED, QD_REUSE_PREFIX_DISK };

typedef struct qd_engine qd_engine;
// Clears the default MTP settings (mtp_optional) when the Qwen4 checkpoint
// has no MTP head, as qd_engine_open does; callers that report the options
// resolve them first.
void qd_engine_resolve_mtp(const char *directory, qd_engine_options *o);
qd_engine *qd_engine_open(const char *directory, const char *metallib,
                          const qd_engine_options *options, char *error,
                          size_t error_size);
// tokens IDs into out, the first from prefill. The prompt and output must
// stay within the family's positions and the capacity. Each request after the
// first starts with an empty prefix (reset_s). A failed generation can make
// the engine refuse further requests.
int qd_engine_generate(qd_engine *e, const uint32_t *ids, uint32_t count,
                       uint32_t tokens, uint32_t *out, qd_engine_result *r);
// A streamed request. See qd_capabilities for adapter-specific options. emit receives each verification
// block's new IDs and returns nonzero to stop; a stop ID ends the request
// and is its last ID. With reuse, the engine starts from the deepest state
// it holds whose IDs are a prefix of the prompt: the state the last request
// left (prompt and output but its last ID), or a snapshot taken at the end
// of a recent prompt's prefill. Without reuse every request starts with an
// empty prefix as qd_engine_generate does. splits (tests) force prefill chunk
// boundaries at those positions.
//
// With park_count, a request that would overwrite another conversation
// saves its deepest state. Resuming it restores that state (QD_REUSE_PARKED).
// Glimmer preserves BF16 rings with their write positions and prompt logits.
// Qwen4 reserves host space for the full cache and copies complete pages
// only when an incoming request could overwrite them.
// Qwen4 can also restore a parked prompt exactly when the byte budget
// admits its state and scores. The engine still generates the reply.
//
// sampling (NULL or temperature 0 for greedy) draws each output ID; see
// qd_sampling in decode_graph.h. emit may replace the last ID of the IDs it
// receives, and generation continues from the replacement.
typedef struct {
  float temperature, top_p, min_p, presence;
  // At least 1; 0 or 1 for none. Scales down IDs in the prompt or the reply so
  // far. Only families with QD_CAP_REPETITION apply it.
  float repetition;
  uint32_t top_k;
  uint64_t seed;
} qd_engine_sampling;
// What a reply may consist of (src/chat_guard.c). An adapter passes every ID
// it picks to accept, in the order of the reply and before emit sees it. An ID
// that accept refuses is replaced by another pick from the same logits, among
// the IDs in mask (qs_hold in logit_sampler.h).
typedef struct {
  void *context;
  int (*accept)(void *context, uint32_t id);
  // One bit per ID of a row of vocab logits. NULL fails the request.
  const uint32_t *(*mask)(void *context, uint32_t vocab);
} qd_constraint;
typedef struct {
  const uint32_t *ids;
  uint32_t count, max_tokens;
  const uint32_t *stops;
  uint32_t stop_count;
  int (*emit)(void *context, uint32_t *ids, uint32_t count);
  void *context;
  int reuse;
  int early_mark; // optional checkpoint at a complete prompt chunk
  // With reuse, where the final assistant turn's header starts (0: unknown).
  // A later request re-renders that turn differently (templates drop
  // reasoning and the empty thinking block from history), so an adapter
  // whose state has no random access (Qwen3.5) checkpoints there.
  uint32_t turn_mark;
  const uint32_t *splits;
  uint32_t split_count;
  const qd_engine_sampling *sampling;
  const qd_constraint *constraint; // NULL: any ID
  const struct qv_prompt *vision; // Projected media. Incompatible with ID-only reuse.
  // Adapters call this between prefill chunks. Return nonzero to cancel
  // before generation and discard the incomplete live state. Independent
  // checkpoints of completed chunks can survive in the host cache.
  int (*prefill_progress)(void *context, uint32_t done, uint32_t total);
  // Deterministic verification-block preemption (src/turn_state.h).
  // preempt_check runs only between completed verification blocks (never
  // mid-block). When nonzero and the snapshot fits turn_max_bytes (0: no cap),
  // the adapter flushes pending draft/rollback state, writes the exact turn
  // state to *turn_out, and returns 0. Pass resume_turn to continue from that
  // exact boundary with identical greedy and seeded output IDs.
  int (*preempt_check)(void *context, uint32_t generated);
  uint64_t turn_max_bytes;
  struct qd_turn_state *resume_turn;
  struct qd_turn_state **turn_out;
} qd_engine_request;
int qd_engine_stream(qd_engine *e, const qd_engine_request *q,
                     qd_engine_result *r);
uint32_t qd_engine_capacity(const qd_engine *e);

const char *qd_engine_error(const qd_engine *e);
const char *qd_engine_arch(const qd_engine *e);
const char *qd_engine_draft_mode(const qd_engine *e);
// Precision of the prompt projections' inputs: "int8" or "bf16".
const char *qd_engine_prefill(const qd_engine *e);
// One small GPU submission, so the GPU does not idle between requests;
// returns its seconds, or -1 (also while a request runs).
double qd_engine_warm(qd_engine *e);
// Memory pressure: level QD_SHED_WARN (1) drops the least recent host-parked
// conversations until at most half of their bytes remain, QD_SHED_CRITICAL
// (2) drops them all (park_shed.h). The live conversation is kept. Call only
// between requests, from the thread that owns the engine. Returns how many
// were dropped (0 for families without parking) and the bytes in *freed.
uint32_t qd_engine_shed_parked(qd_engine *e, int level, uint64_t *freed);
void qd_engine_close(qd_engine *e);

#endif
