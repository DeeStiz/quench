// Internal decoder state and helpers shared by decode_loop.c and
// decode_loop_speculate.c.
#ifndef QUENCH_DECODE_LOOP_INTERNAL_H
#define QUENCH_DECODE_LOOP_INTERNAL_H

#include "decode_graph.h"
#include "q4_kv_store.h"
#include "ple_layout.h"
#include "qwen4_config.h"
#include "dflash.h"
#include "stage_device.h"
#include "tuning.h"
#include "verify_width.h"
#include "target_sampling.h"
#include "logit_sampler.h"
#include "vision.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <stdio.h>
#include <string.h>

enum {
  MAX_OPS = QD_MAX_OPS, // trellis rotations and routed expert stages
  VARIANTS = 256, // decode, MTP and prefill chunk shapes
  SEGMENTS = 6, // rollback, delta flush, fold and up to three drafts
  MAX_DEPTH = 3, // chained head drafts
  BULK_ROWS = 128,  // most rows of a bulk copy block, a multiple of 64
  BULK_AFTER = 3,   // full copy blocks in a row before a bulk one
  MAX_COPY = QD_VERIFY_ROWS - 1, // copied drafts in one verification
  HEADS = QD_PLE_HEADS,   // n-gram heads; the first PLE_PAIRS hash token pairs
  PLE_PAIRS = 8,
  MAX_SHARDS = QD_PLE_MAX_SHARDS,
  VOCAB = Q4_VOCAB_IDS,
  STREAMS = Q4_STREAMS, // one residual row
  COPY_TABLE = 1 << 18, // copy-draft n-gram slots (a power of two)
  COPY_MISSES = 2,      // copy blocks rejected at once before a pause
  COPY_PAUSE = 8,       // blocks without copying after COPY_MISSES
};

// Drafts copied from the context: the prompt and generated IDs so far, and
// for each hashed n-gram the end of its latest occurrence that has a
// continuation. When the last gram IDs occurred before, the IDs that followed
// that occurrence are the drafts.
typedef struct {
  uint32_t gram; // 0 when off
  uint32_t *ids, count, capacity;
  int32_t *latest; // COPY_TABLE slots, -1 for empty
  uint32_t limit; // most copied drafts in one block, 1 to MAX_COPY
  uint32_t misses, pause;
  uint32_t blocks, proposed, accepted;
} copier;

typedef struct {
  uint64_t key; // structure hash
  int saved;    // stage_save_range index, or -1
  int reuse;    // an evicted variant's saved index to encode into, or -1
  uint64_t used; // decoder tick of the last use, for eviction
  uint32_t count;
  qd_op *ops; // params as last patched
  uint8_t *plan;
} variant;

struct qd_decoder {
  qd_model *model;
  q4_kv_store *kv_store;
  qd_kv_schedule kv_schedule;
  qd_kv_split kv_splits[Q4_MAX_LAYERS];
  uint32_t ids, positions, token, packed, packed_alt;
  int has_packed_alt;
  uint32_t position, bank, history[2];
  // PLE n-gram tables.
  uint64_t eos, multipliers[3], sizes[HEADS], offsets[HEADS];
  uint32_t shards;
  int32_t fds[MAX_SHARDS][3];
  uint64_t starts[MAX_SHARDS][3], stops[MAX_SHARDS];
  uint32_t strides[MAX_SHARDS][3];
  const char *shard_base[MAX_SHARDS][3];
  uint64_t shard_limit[MAX_SHARDS][3];
  int ple_ready, ple_mapped;
  uint32_t ple_fields; // pieces of a row
  int ple_spread; // tables hold one scale and bias per 64 values (mlx-lm)
  const qv_prompt *vision;
  // This step's row reads, for up to the model's largest chunk.
  uint32_t max_rows;
  int32_t *piece_fds;
  const char **piece_srcs;
  uint64_t *piece_offsets, *piece_targets;
  uint32_t *piece_sizes, pieces;
#ifdef __APPLE__
  dispatch_group_t group;
#endif
  int reading;
  volatile int read_status;
  // qd_decoder_prefill_ahead and _drop: the chunk after the next call's last one, and
  // the one that is being read into a row buffer for the call after it.
  const uint32_t *ahead_ids, *primed_ids;
  uint32_t ahead_rows, primed_rows, primed_at, primed_slot, prompt_end;
  int broken; // a submission failed; GPU state may be partial
  qd_op *ops;
  uint8_t plan[MAX_OPS];
  variant variants[VARIANTS];
  uint64_t tick;
  uint32_t evictions, variant_limit;
  // MTP draft head.
  int mtp;
  uint32_t depth, vocab_limit, head_offset;
  uint32_t head_ids, head_hidden, head_positions, row_token, residual[2];
  // DFlash2 block-diffusion draft model.
  const qd_dflash *dflash;
  uint32_t dflash_ids, dflash_proj_h, dflash_topk_vals, dflash_topk_ids,
      dflash_topk_meta;
  int bulk_copy; // verify long copied runs with the prefill kernels
  int dflash_shortlist; // the draft in flight scored the shortlist
  float dflash_q_probs[QD_DFLASH_SLOTS * QD_DFLASH_TOPK];
  uint32_t dflash_cand_ids[QD_DFLASH_SLOTS * QD_DFLASH_TOPK];
  // Batched verification.
  int batch;
  uint32_t pending_delta; // accepted DeltaNet rows owed from the prior rejected block
  int no_overlap; // encode each verification only after its drafts
  uint32_t overlapped; // verifications encoded during their drafts
  variant *in_flight[SEGMENTS]; // the pending head submission's segments
  uint32_t in_flight_count;
  int prime_parts; // prime the head eight rows at a time, as Python does
  uint32_t row_tokens[QD_VERIFY_ROWS], conv_state;
  // Chained draft inputs and outputs (qd_build_block).
  uint32_t draft_ids, draft_hidden, draft_positions[MAX_DEPTH],
      draft_token[MAX_DEPTH];
  uint16_t ple_checkpoint[Q4_PLE_CONV_STATE];
  uint16_t verified_hidden[MAX_COPY + 1][STREAMS], draft_hidden_host[STREAMS];
  copier copy;
  uint16_t copy_fold[MAX_COPY + 1][STREAMS]; // a copy block's head fold rows
  // Streaming: emit receives each block's new IDs; a stop ID ends the run
  // and is never fed to the trunk.
  int (*emit)(void *, uint32_t *, uint32_t);
  void *emit_context;
  // qd_decoder_prefill_progress: polled after each completed prefill chunk
  // but the last; nonzero stops qd_decoder_prefill there (cancelled).
  int (*progress)(void *, uint32_t, uint32_t);
  void *progress_context;
  int cancelled;
  // Verification logits and prompt and reply histories for the penalties.
  int sampling, gpu_topk, has_topk_meta;
  qd_sampling sample;
  uint32_t scores, batch_scores[QD_VERIFY_ROWS + 1];
  uint32_t seen_buf, topk_vals, topk_ids, topk_meta;
  uint32_t draft_dist_ids[MAX_DEPTH], draft_dist_probs[MAX_DEPTH],
      draft_dist_n[MAX_DEPTH];
  uint32_t sample_cursor;
  const qd_constraint *constraint; // qd_decoder_constrain
  uint8_t *seen; // reply, then space for a prompt bitset
  const uint8_t *prompt_seen;
  qd_candidate *candidates;
  double *probs;
  uint32_t stop_ids[QD_STOP_IDS], stop_count, generated;
  // Deterministic verification-block preemption hooks (src/turn_state.h).
  int (*preempt_check)(void *context, uint32_t generated);
  void *preempt_context;
  int paused;
  uint32_t resume_generated, resume_last_df_rows, saved_last_df_rows;
  uint32_t resume_copy[5], resume_mtp[4];
  // A residual row to fold into the head with the next prefill's first ID.
  int carry;
  uint16_t carry_hidden[STREAMS];
  double gpu_seconds;
  double last_wait_s;
  // Host seconds by phase; see QD_PHASES.
  double phases[QD_PHASES];
  char error[256];
};


static inline double qd_dl_now(void) {
#ifdef __APPLE__
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

// decode_loop.c
int qd_dl_fail(qd_decoder *d, const char *message);
void qd_dl_advance_history(qd_decoder *d, uint32_t history[2],
                           const uint32_t *tokens, uint32_t rows);
int qd_dl_ple_plan(qd_decoder *d, const uint32_t *tokens, uint32_t rows);
int qd_dl_ple_start(qd_decoder *d);
int qd_dl_ple_finish(void *context);
variant *qd_dl_find_variant(qd_decoder *d, const qd_op *ops, uint32_t count,
                            variant *const *busy, uint32_t busy_count,
                            int *would_wait);
int qd_dl_replay_segments(qd_decoder *d, const uint32_t *starts,
                          uint32_t segments, uint32_t count, variant **used,
                          int skip_first_barrier);
int qd_dl_encode(qd_decoder *d, uint32_t slot, variant *const *used,
                 uint32_t segments);
int qd_dl_submit_segments(qd_decoder *d, const uint32_t *starts,
                          uint32_t segments, uint32_t count,
                          int (*ready)(void *), double start,
                          int skip_first_barrier);
int qd_dl_chunk_rows(qd_decoder *d, const uint32_t *tokens, uint32_t rows);
int qd_dl_row_picks(qd_decoder *d, uint32_t row);
int qd_dl_trunk_rows(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                     int verify, uint32_t *next);
int qd_dl_trunk_advance(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                        int verify, uint32_t *next);
int qd_dl_trunk_step(qd_decoder *d, uint32_t token, int verify, uint32_t *next);
int qd_dl_run_serial(qd_decoder *d, uint32_t token, uint32_t count,
                     uint32_t *out, double *seconds);
int qd_dl_visual_rows(qd_decoder *d, uint32_t *ids, uint32_t rows);

// decode_loop_speculate.c
int qd_dl_finish_slot(qd_decoder *d, uint32_t slot);

#endif
