// Native one-row decode and MTP loops: PLE rows, graph replay and greedy
// argmax in C.
//
// Encoding a Metal op (argument table and parameter buffer) is the costly
// part of a submission. Each graph variant (same kernels, buffers and
// threadgroups) is encoded once and saved. Later submissions rebuild the
// cheap qd_op list, find the saved variant with the same structure, patch the
// parameters that differ, and replay it.
#include "decode_graph.h"
#include "dflash.h"
#include "tuning.h"
#include "verify_width.h"
#include "vision.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <stdio.h>
#include <string.h>

void *stage_data(unsigned index);
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params, uint32_t gx,
                            uint32_t gy, uint32_t gz, uint32_t width,
                            uint32_t readMask);
double stage_run_mask_then(uint32_t begin, uint32_t end, const uint8_t *barrier,
                           int (*ready)(void *), void *context);
double stage_gpu_seconds(void);
double stage_phase_seconds(uint32_t i);
void stage_truncate_ops(uint32_t count);
uint32_t stage_op_count(void);
int stage_save_range(uint32_t begin, uint32_t end);
int stage_resave_range(uint32_t index, uint32_t begin, uint32_t end);
int stage_slots_busy(void);
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot,
                          uint32_t value);
int stage_replay_saved(uint32_t index);
int stage_encode_slot(uint32_t slot, uint32_t begin, uint32_t end,
                      const uint8_t *barrier);
void stage_discard_slot(uint32_t slot);
int stage_commit_slot(uint32_t slot);
double stage_wait_slot(uint32_t slot);
int stage_profiling(void);
uint32_t stage_stamp_count(void);
uint32_t stage_stamp_op(uint32_t k);
double stage_stamp_seconds(uint32_t k);
const char *stage_stamp_kernel(uint32_t k);
int stage_compile_pipelines(const char *const *kernels, uint32_t count);
double stage_warm_residency(void);
int stage_pread_gather(const int32_t *fds, const uint64_t *offsets,
                       const uint32_t *sizes, const uint64_t *targets,
                       uint32_t count, void *dst);
const char *stage_map_ple_fd(int32_t fd, uint64_t *size);
int stage_ple_gather_mapped(const char *const *srcs, const uint32_t *sizes,
                            const uint64_t *targets, uint32_t count, void *dst);

enum {
  MAX_OPS = 2048,
  VARIANTS = 256, // decode, MTP and prefill chunk shapes
  SEGMENTS = 6, // rollback, delta flush, fold and up to three drafts
  MAX_DEPTH = 3, // chained head drafts
  MAX_COPY = QD_VERIFY_ROWS - 1, // copied drafts in one verification
  HEADS = 16,   // n-gram heads; the first PLE_PAIRS hash token pairs
  PLE_PAIRS = 8,
  ROW = 80,     // packed PLE row: 64 code bytes, 8 scale bytes, 8 bias bytes
  MAX_SHARDS = 256,
  VOCAB = 248320,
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
  const qv_prompt *vision;
  // This step's row reads, for up to the model's largest chunk.
  uint32_t max_rows;
  int32_t *piece_fds;
  const char **piece_srcs;
  uint64_t *piece_offsets, *piece_targets;
  uint32_t *piece_sizes, pieces;
  dispatch_group_t group;
  int reading;
  volatile int read_status;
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
  uint16_t ple_checkpoint[9 * 8192];
  uint16_t verified_hidden[MAX_COPY + 1][8192], draft_hidden_host[8192];
  copier copy;
  uint16_t copy_fold[MAX_COPY + 1][8192]; // a copy block's head fold rows
  // Streaming: emit receives each block's new IDs; a stop ID ends the run
  // and is never fed to the trunk.
  int (*emit)(void *, uint32_t *, uint32_t);
  void *emit_context;
  // Sampling (qd_decoder_sampling): the verification logits and the IDs
  // output so far for the presence penalty.
  int sampling, gpu_topk, has_topk_meta;
  qd_sampling sample;
  uint32_t scores, batch_scores[QD_VERIFY_ROWS + 1];
  uint32_t seen_buf, topk_vals, topk_ids, topk_meta;
  uint32_t draft_dist_ids[MAX_DEPTH], draft_dist_probs[MAX_DEPTH],
      draft_dist_n[MAX_DEPTH];
  uint32_t sample_cursor;
  uint8_t *seen; // VOCAB bits
  struct candidate { float logit; uint32_t id; } *candidates;
  double *probs;
  uint32_t stop_ids[QD_STOP_IDS], stop_count, generated;
  // A residual row to fold into the head with the next prefill's first ID.
  int carry;
  uint16_t carry_hidden[8192];
  double gpu_seconds;
  // Host seconds by phase; see QD_PHASES.
  double phases[QD_PHASES];
  char error[256];
};

static int fail(qd_decoder *d, const char *message) {
  strncpy(d->error, message, sizeof d->error - 1);
  return -1;
}

const char *qd_decoder_error(const qd_decoder *d) { return d->error; }

qd_decoder *qd_decoder_new(qd_model *m) {
  qd_decoder *d = calloc(1, sizeof *d);
  if (!d)
    return NULL;
  d->model = m;
  d->ops = calloc(MAX_OPS, sizeof *d->ops);
  d->group = dispatch_group_create();
  for (uint32_t i = 0; i < VARIANTS; ++i)
    d->variants[i].saved = d->variants[i].reuse = -1;
  d->variant_limit = VARIANTS;
  d->max_rows = qd_model_rows(m);
  size_t pieces = (size_t)d->max_rows * 3 * HEADS;
  d->piece_fds = malloc(pieces * sizeof *d->piece_fds);
  d->piece_srcs = malloc(pieces * sizeof *d->piece_srcs);
  d->piece_offsets = malloc(pieces * sizeof *d->piece_offsets);
  d->piece_targets = malloc(pieces * sizeof *d->piece_targets);
  d->piece_sizes = malloc(pieces * sizeof *d->piece_sizes);
  if (!d->ops || !d->group || !d->piece_fds || !d->piece_srcs ||
      !d->piece_offsets || !d->piece_targets || !d->piece_sizes ||
      qd_binding(m, "io.ids", &d->ids) ||
      qd_binding(m, "io.positions", &d->positions) ||
      qd_binding(m, "vocab.token", &d->token) ||
      qd_binding(m, "ple.packed", &d->packed) ||
      qd_binding(m, "io.residual.0", &d->residual[0]) ||
      qd_binding(m, "io.residual.1", &d->residual[1])) {
    qd_decoder_free(d);
    return NULL;
  }
  d->has_packed_alt = !qd_binding(m, "ple.packed.1", &d->packed_alt);
  return d;
}

void qd_decoder_free(qd_decoder *d) {
  if (!d)
    return;
  for (uint32_t i = 0; i < VARIANTS; ++i) {
    free(d->variants[i].ops);
    free(d->variants[i].plan);
  }
  free(d->ops);
  free(d->piece_fds);
  free(d->piece_srcs);
  free(d->piece_offsets);
  free(d->piece_targets);
  free(d->piece_sizes);
  free(d->copy.ids);
  free(d->copy.latest);
  free(d->seen);
  free(d->candidates);
  free(d->probs);
  if (d->group)
    dispatch_release(d->group);
  free(d);
}

int qd_decoder_ple(qd_decoder *d, uint64_t eos, const uint64_t *multipliers,
                   const uint64_t *sizes, const uint64_t *offsets,
                   uint32_t shards, const int32_t *fds, const uint64_t *starts,
                   const uint32_t *strides, const uint64_t *rows) {
  if (!shards || shards > MAX_SHARDS)
    return fail(d, "invalid PLE shard count");
  d->eos = eos;
  memcpy(d->multipliers, multipliers, sizeof d->multipliers);
  memcpy(d->sizes, sizes, sizeof d->sizes);
  memcpy(d->offsets, offsets, sizeof d->offsets);
  uint64_t stop = 0;
  for (uint32_t h = 0; h < HEADS; ++h)
    if (!sizes[h] || offsets[h] != (h ? offsets[h - 1] + sizes[h - 1] : 0))
      return fail(d, "invalid PLE head ranges");
  d->shards = shards;
  d->ple_mapped = 1;
  for (uint32_t s = 0; s < shards; ++s) {
    uint32_t width = 0;
    for (uint32_t j = 0; j < 3; ++j) {
      d->fds[s][j] = fds[3 * s + j];
      d->starts[s][j] = starts[3 * s + j];
      d->strides[s][j] = strides[3 * s + j];
      width += strides[3 * s + j];
      d->shard_base[s][j] = stage_map_ple_fd(d->fds[s][j], &d->shard_limit[s][j]);
      uint64_t end = d->starts[s][j] + rows[s] * d->strides[s][j];
      if (!d->shard_base[s][j] || end > d->shard_limit[s][j])
        d->ple_mapped = 0;
    }
    if (width != ROW)
      return fail(d, "invalid PLE row width");
    stop += rows[s];
    d->stops[s] = stop;
  }
  if (stop < offsets[HEADS - 1] + sizes[HEADS - 1])
    return fail(d, "PLE tables do not cover the head ranges");
  d->ple_ready = 1;
  return 0;
}

int qd_decoder_start(qd_decoder *d, uint32_t position, uint32_t bank,
                     uint32_t older, uint32_t last) {
  if (bank > 1)
    return fail(d, "invalid bank");
  d->position = position;
  d->bank = bank;
  d->pending_delta = 0;
  d->history[0] = older;
  d->history[1] = last;
  return 0;
}

void qd_decoder_vision(qd_decoder *d, const qv_prompt *v) {
  d->vision = v;
}

// Stage merged patches directly in all four hyper-connection streams.
// Only the GPU embedding lookup sees the sentinel. PLE and token history
// retain real pad IDs. The preceding chunk is complete at this point.
static int visual_rows(qd_decoder *d, uint32_t *ids, uint32_t rows) {
  uint32_t handle;
  if (qd_binding(d->model, "io.embedded", &handle))
    return -1;
  uint16_t *out = stage_data(handle);
  if (!out) return -1;
  qv_overlay(d->vision, d->position, rows, ids, out, 4);
  return 0;
}

void qd_decoder_state(const qd_decoder *d, uint32_t *position, uint32_t *bank,
                      uint32_t *older, uint32_t *last) {
  *position = d->position;
  *bank = d->bank;
  *older = d->history[0];
  *last = d->history[1];
}

double qd_decoder_gpu_seconds(const qd_decoder *d) { return d->gpu_seconds; }

double qd_decoder_phase_seconds(const qd_decoder *d, uint32_t i) {
  return i < QD_PHASES ? d->phases[i] : -1;
}

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static void advance_history(qd_decoder *d, uint32_t history[2],
                            const uint32_t *tokens, uint32_t rows) {
  (void)d;
  for (uint32_t r = 0; r < rows; ++r) {
    history[0] = history[1];
    history[1] = tokens[r];
  }
}

// NGramRows.indices for rows tokens after history: the file pieces of
// each token's 16 rows, packed row after row.
static int ple_plan_from(qd_decoder *d, const uint32_t history[2],
                         const uint32_t *tokens, uint32_t rows) {
  if (rows > d->max_rows)
    return fail(d, "more PLE rows than the largest chunk");
  uint64_t older = history[0], last = history[1];
  d->pieces = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    uint64_t token = tokens[r];
    // An EOS belongs to its preceding segment.
    if (last == d->eos)
      older = d->eos;
    uint64_t mixed = (token * d->multipliers[0]) ^ (last * d->multipliers[1]);
    uint64_t triple = mixed ^ (older * d->multipliers[2]);
    for (uint32_t h = 0; h < HEADS; ++h) {
      // A row repeated across heads is read once per head.
      uint64_t index = d->offsets[h] + (h < PLE_PAIRS ? mixed : triple) % d->sizes[h];
      uint32_t shard = 0;
      while (shard < d->shards && index >= d->stops[shard])
        ++shard;
      if (shard == d->shards)
        return fail(d, "invalid global PLE row");
      uint64_t row = index - (shard ? d->stops[shard - 1] : 0);
      uint64_t at = (uint64_t)(r * HEADS + h) * ROW;
      for (uint32_t j = 0; j < 3; ++j) {
        uint32_t k = d->pieces++;
        uint64_t off = d->starts[shard][j] + row * d->strides[shard][j];
        d->piece_fds[k] = d->fds[shard][j];
        d->piece_offsets[k] = off;
        if (d->ple_mapped)
          d->piece_srcs[k] = d->shard_base[shard][j] + off;
        d->piece_sizes[k] = d->strides[shard][j];
        d->piece_targets[k] = at;
        at += d->strides[shard][j];
      }
    }
    older = last;
    last = token;
  }
  return 0;
}

static int ple_plan(qd_decoder *d, const uint32_t *tokens, uint32_t rows) {
  return ple_plan_from(d, d->history, tokens, rows);
}

// Read the planned rows into `packed_handle` on a background queue.
static int ple_start_into(qd_decoder *d, uint32_t packed_handle) {
  uint8_t *packed = stage_data(packed_handle);
  if (!packed)
    return fail(d, "unmapped PLE row buffer");
  d->reading = 1;
  d->read_status = 0;
  dispatch_group_async(d->group,
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                         d->read_status =
                             d->ple_mapped
                                 ? stage_ple_gather_mapped(
                                       d->piece_srcs, d->piece_sizes,
                                       d->piece_targets, d->pieces, packed)
                                 : stage_pread_gather(
                                       d->piece_fds, d->piece_offsets,
                                       d->piece_sizes, d->piece_targets,
                                       d->pieces, packed);
                       });
  return 0;
}

// Read the planned rows on a background queue while the graph is encoded.
static int ple_start(qd_decoder *d) { return ple_start_into(d, d->packed); }

// Wait for the rows. Returns nonzero on a short read.
static int ple_finish(void *context) {
  qd_decoder *d = context;
  if (!d->reading)
    return 0;
  double t = now();
  dispatch_group_wait(d->group, DISPATCH_TIME_FOREVER);
  d->reading = 0;
  d->phases[QD_PHASES - 1] += now() - t;
  if (d->read_status)
    return fail(d, "incomplete PLE checkpoint row");
  return 0;
}

static int same_shape(const qd_op *a, const qd_op *b) {
  return a->kernel == b->kernel && a->count == b->count &&
         a->width == b->width &&
         !memcmp(a->groups, b->groups, sizeof a->groups) &&
         !memcmp(a->buffers, b->buffers, a->count * sizeof *a->buffers);
}

static uint64_t shape_key(const qd_op *ops, uint32_t count) {
  uint64_t h = 1469598103934665603ull ^ count;
#define MIX(v) (h = (h ^ (uint64_t)(v)) * 1099511628211ull)
  for (uint32_t i = 0; i < count; ++i) {
    MIX((uintptr_t)ops[i].kernel);
    MIX(ops[i].count);
    MIX(ops[i].width);
    for (uint32_t j = 0; j < 3; ++j)
      MIX(ops[i].groups[j]);
    for (uint32_t j = 0; j < ops[i].count; ++j)
      MIX(ops[i].buffers[j]);
  }
#undef MIX
  return h;
}

// Encode ops once into a saved range, or patch the saved range to match ops.
static int prepare_variant(qd_decoder *d, variant *v, const qd_op *ops,
                           uint32_t count) {
  if (v->saved < 0) {
    if (stage_op_count())
      return fail(d, "the device has pending ops");
    free(v->ops);
    free(v->plan);
    v->ops = malloc(count * sizeof *ops);
    v->plan = malloc(count);
    if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan))
      return fail(d, "cannot plan the decode graph");
    if (qd_check_ops(d->model, ops, count))
      return fail(d, qd_error(d->model));
    for (uint32_t i = 0; i < count; ++i) {
      const qd_signature *sig = qd_lookup(ops[i].kernel);
      if (!sig || sig->count != ops[i].count)
        return fail(d, "unknown kernel in the decode graph");
      uint32_t reads = ((1u << ops[i].count) - 1) & ~(uint32_t)sig->writes;
      if (stage_op_with_read_mask(ops[i].kernel, ops[i].buffers, ops[i].count,
                                  ops[i].params, ops[i].groups[0],
                                  ops[i].groups[1], ops[i].groups[2],
                                  ops[i].width, reads)) {
        stage_truncate_ops(0);
        return fail(d, "cannot encode the decode graph");
      }
    }
    if (v->reuse >= 0 && !stage_resave_range((uint32_t)v->reuse, 0, count))
      v->saved = v->reuse;
    else
      v->saved = v->reuse >= 0 ? -1 : stage_save_range(0, count);
    stage_truncate_ops(0);
    if (v->saved < 0)
      return fail(d, "cannot save the decode graph");
    memcpy(v->ops, ops, count * sizeof *ops);
    v->count = count;
    return 0;
  }
  if (v->count != count)
    return fail(d, "decode graph changed shape");
  for (uint32_t i = 0; i < count; ++i) {
    if (!same_shape(&v->ops[i], &ops[i]))
      return fail(d, "decode graph changed shape");
    for (uint32_t s = 0; s < 8; ++s)
      if (v->ops[i].params[s] != ops[i].params[s]) {
        if (stage_patch_saved_u32((uint32_t)v->saved, i, s, ops[i].params[s]))
          return fail(d, "cannot patch the decode graph");
        v->ops[i].params[s] = ops[i].params[s];
      }
  }
  return 0;
}

// The variant for ops, or a free or evicted one keyed to them. When every
// slot holds a saved graph, the least recently used one outside keep (this
// submission's earlier segments) and the pending head submission is evicted;
// its saved index is reused when the new graph is encoded. Eviction releases
// argument tables, so it never happens while a command buffer is encoded or
// pending: with the head submission pending *wait is set and NULL returned,
// otherwise it fails.
static variant *find_variant(qd_decoder *d, const qd_op *ops, uint32_t count,
                             variant *const *keep, uint32_t kept, int *wait) {
  uint64_t key = shape_key(ops, count);
  variant *oldest = NULL;
  ++d->tick;
  for (uint32_t i = 0; i < d->variant_limit; ++i) {
    variant *v = &d->variants[i];
    if (v->saved < 0) {
      v->key = key;
      v->used = d->tick;
      return v;
    }
    if (v->key == key) {
      v->used = d->tick;
      return v; // prepare_variant checks the structure op by op
    }
    int busy = 0;
    for (uint32_t t = 0; t < kept; ++t)
      busy |= keep[t] == v;
    for (uint32_t t = 0; t < d->in_flight_count; ++t)
      busy |= d->in_flight[t] == v;
    if (!busy && (!oldest || v->used < oldest->used))
      oldest = v;
  }
  if (d->in_flight_count) {
    *wait = 1;
    return NULL;
  }
  if (stage_slots_busy()) {
    fail(d, "cannot evict a graph variant while a submission is pending");
    return NULL;
  }
  if (!oldest) {
    fail(d, "too many decode graph variants");
    return NULL;
  }
  oldest->reuse = oldest->saved;
  oldest->saved = -1;
  oldest->key = key;
  oldest->used = d->tick;
  ++d->evictions;
  return oldest;
}

// Replay d->ops as one submission of separately saved segments, each
// starting at starts[i], with a barrier between segments. ready(d) runs
// between encoding and commit. A failed run ends the session.
// Patch the saved variants of d->ops' segments and replay them onto the
// device's op list, with d->plan as the combined barrier plan. Unless
// d->in_flight_count is zero, only saved variants that the pending head
// submission does not use may be patched; otherwise return 1 and change
// nothing that the GPU reads.
static int replay_segments(qd_decoder *d, const uint32_t *starts,
                           uint32_t segments, uint32_t count, variant **used,
                           int skip_first_barrier) {
  if (!segments || segments > SEGMENTS)
    return fail(d, "invalid graph segments");
  for (uint32_t s = 0; s < segments; ++s) {
    uint32_t begin = starts[s], end = s + 1 < segments ? starts[s + 1] : count;
    int wait = 0;
    variant *v = find_variant(d, d->ops + begin, end - begin, used, s, &wait);
    if (!v)
      return wait ? 1 : -1;
    if (d->in_flight_count) {
      // Encoding a new variant or patching one the GPU is reading must wait.
      if (v->saved < 0)
        return 1;
      for (uint32_t t = 0; t < d->in_flight_count; ++t)
        if (d->in_flight[t] == v)
          return 1;
    }
    // Saved parameters are patched in place, so a variant runs once per
    // submission.
    for (uint32_t t = 0; t < s; ++t)
      if (used[t] == v)
        return fail(d, "repeated graph segment in one submission");
    // A new variant is saved before the next segment looks for its own.
    if (prepare_variant(d, v, d->ops + begin, end - begin))
      return -1;
    used[s] = v;
  }
  for (uint32_t s = 0; s < segments; ++s) {
    if (stage_replay_saved((uint32_t)used[s]->saved)) {
      stage_truncate_ops(0);
      return fail(d, "cannot replay the decode graph");
    }
    memcpy(d->plan + starts[s], used[s]->plan, used[s]->count);
    if (s && !(s == 1 && skip_first_barrier))
      d->plan[starts[s]] = 1;
  }
  return 0;
}

static int submit_segments(qd_decoder *d, const uint32_t *starts,
                           uint32_t segments, uint32_t count,
                           int (*ready)(void *), double built,
                           int skip_first_barrier) {
  variant *used[SEGMENTS];
  if (replay_segments(d, starts, segments, count, used, skip_first_barrier))
    return -1;
  double patched = now();
  double seconds = stage_run_mask_then(0, count, d->plan, ready, d);
  stage_truncate_ops(0);
  if (!(seconds > 0)) {
    // A short row read abandons the encoded command buffer uncommitted; that
    // path is untested, so any failed submission ends the session.
    if (ready)
      ready(d);
    d->broken = 1;
    if (!d->error[0])
      fail(d, "Metal dispatch failed");
    return -2;
  }
  d->gpu_seconds += stage_gpu_seconds();
  d->phases[1] += patched - built;
  for (uint32_t i = 0; i < 5; ++i)
    d->phases[2 + i] += stage_phase_seconds(i);
  return 0;
}

static int submit(qd_decoder *d, uint32_t count, int (*ready)(void *),
                  double built) {
  const uint32_t start = 0;
  return submit_segments(d, &start, 1, count, ready, built, 0);
}

static int trunk_advance(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                         int verify, uint32_t *next);
static int finish_slot(qd_decoder *d, uint32_t slot);

// Append rows (1-4) trunk tokens. verify writes row r's greedy ID to
// vocab.row_token.<r> (NativeTarget.verify) and, for more than one row, keeps
// each row's state for restore_prefix. The PLE history advances by all rows.
static int trunk_rows(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                      int verify, uint32_t *next) {
  d->error[0] = 0;
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  if (!d->ple_ready)
    return fail(d, "PLE tables are not set");
  for (uint32_t r = 0; r < rows; ++r)
    if (tokens[r] >= VOCAB)
      return fail(d, "token outside the vocabulary");
  double t0 = now();
  // The rows depend only on the tokens and their history; read them while
  // the graph is built and encoded, and wait just before the commit.
  if (ple_plan(d, tokens, rows) || ple_start(d))
    return -1;
  uint32_t count;
  if (verify)
    qd_model_pending_delta(d->model, d->pending_delta);
  int status = verify ? qd_build_verify_rows(d->model, d->position, d->bank,
                                             rows, d->ops, MAX_OPS, &count)
                      : qd_build(d->model, d->position, d->bank, d->ops,
                                 MAX_OPS, &count);
  uint32_t *ids = stage_data(d->ids);
  int32_t *positions = stage_data(d->positions);
  if (status || !ids || !positions) {
    fail(d, status ? qd_error(d->model) : "unmapped input buffer");
    ple_finish(d);
    return -1;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    ids[r] = tokens[r];
    positions[r] = (int32_t)qv_position(d->vision, d->position + r);
  }
  double t1 = now();
  d->phases[0] += t1 - t0;
  status = submit(d, count, ple_finish, t1);
  if (status) {
    if (status == -1)
      ple_finish(d);
    return -1;
  }
  return trunk_advance(d, tokens, rows, verify, next);
}

// After a trunk submission of rows tokens: advance the history, position and
// bank, and read each row's greedy ID.
static int trunk_advance(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                         int verify, uint32_t *next) {
  advance_history(d, d->history, tokens, rows);
  d->position += rows;
  d->bank = 1 - d->bank;
  if (verify)
    d->pending_delta = 0;
  // The argmax reports the vocabulary size for nonfinite logits; the state
  // has advanced, so the session cannot continue.
  if (verify && (rows == 1 || rows >= 3) && qd_model_has_fast_decode(d->model) &&
      d->has_topk_meta) {
    const uint32_t *meta = stage_data(d->topk_meta);
    if (!meta) {
      d->broken = 1;
      return fail(d, "unmapped top-k metadata");
    }
    for (uint32_t r = 0; r < rows; ++r) {
      next[r] = meta[r];
      if (next[r] >= VOCAB) {
        d->broken = 1;
        return fail(d, "nonfinite vocabulary logits");
      }
    }
    return 0;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    uint32_t out = !verify ? d->token : r ? d->row_tokens[r] : d->row_token;
    next[r] = *(const uint32_t *)stage_data(out);
    if (next[r] >= VOCAB) {
      d->broken = 1;
      return fail(d, "nonfinite vocabulary logits");
    }
  }
  return 0;
}

static int trunk_step(qd_decoder *d, uint32_t token, int verify,
                      uint32_t *next) {
  return trunk_rows(d, &token, 1, verify, next);
}

int qd_decoder_step(qd_decoder *d, uint32_t token, uint32_t *next) {
  return trunk_step(d, token, 0, next);
}

// qd_decoder_run one step after another (with dispatch timestamps on).
static int run_serial(qd_decoder *d, uint32_t token, uint32_t count,
                      uint32_t *out, double *seconds) {
  for (uint32_t i = 0; i < count; ++i) {
    double start = now();
    if (qd_decoder_step(d, token, &out[i]))
      return -1;
    token = out[i];
    if (seconds)
      seconds[i] = now() - start;
  }
  return 0;
}

// MTP: the checkpoint draft head with single-row verification
// (native_mtp.speculative_greedy without batch_verify).

int qd_decoder_mtp(qd_decoder *d, uint32_t depth, uint32_t vocab_limit,
                   uint32_t head_offset, int batch) {
  if (!depth || depth > MAX_DEPTH || !vocab_limit || vocab_limit > VOCAB)
    return fail(d, "unsupported draft depth or vocabulary");
  qd_model *m = d->model;
  if (qd_binding(m, "mtp.ids", &d->head_ids) ||
      qd_binding(m, "mtp.hidden", &d->head_hidden) ||
      qd_binding(m, "mtp.positions", &d->head_positions) ||
      qd_binding(m, "vocab.row_token.0", &d->row_token))
    return fail(d, qd_error(m));
  if (batch) {
    char name[32];
    for (uint32_t j = 0; j < QD_VERIFY_ROWS; ++j) {
      snprintf(name, sizeof name, "vocab.row_token.%u", j);
      if (qd_binding(m, name, &d->row_tokens[j]))
        return fail(d, qd_error(m));
    }
    if (qd_binding(m, "ple.conv_state", &d->conv_state))
      return fail(d, qd_error(m));
    d->has_topk_meta = !qd_binding(m, "vocab.topk_meta", &d->topk_meta);
  }
  char name[40];
  for (uint32_t i = 0; i < MAX_DEPTH; ++i) {
    snprintf(name, sizeof name, "mtp.draft.positions.%u", i);
    if (qd_binding(m, name, &d->draft_positions[i]))
      return fail(d, qd_error(m));
    snprintf(name, sizeof name, "mtp.draft.token.%u", i);
    if (qd_binding(m, name, &d->draft_token[i]))
      return fail(d, qd_error(m));
  }
  if (qd_binding(m, "mtp.draft.ids.0", &d->draft_ids) ||
      qd_binding(m, "mtp.draft.hidden.0", &d->draft_hidden))
    return fail(d, qd_error(m));
  d->batch = batch;
  d->mtp = 1;
  d->depth = depth;
  d->vocab_limit = vocab_limit;
  d->head_offset = head_offset;
  return 0;
}

int qd_decoder_dflash(qd_decoder *d, const qd_dflash *df, uint32_t max_rows) {
  if (max_rows && (max_rows < 3 || max_rows > QD_DFLASH_BLOCK))
    return fail(d, "DFlash2 verification needs 3-8 rows");
  if (!df)
    return fail(d, "missing DFlash2 model");
  qd_model *m = d->model;
  if (!qd_model_has_dflash(m))
    return fail(d, "model is not prepared for DFlash2");
  char name[32];
  for (uint32_t j = 0; j < QD_VERIFY_ROWS; ++j) {
    snprintf(name, sizeof name, "vocab.row_token.%u", j);
    if (qd_binding(m, name, &d->row_tokens[j]))
      return fail(d, qd_error(m));
  }
  d->row_token = d->row_tokens[0];
  if (qd_binding(m, "ple.conv_state", &d->conv_state) ||
      qd_binding(m, "dflash.ids", &d->dflash_ids) ||
      qd_binding(m, "dflash.proj_h", &d->dflash_proj_h) ||
      qd_binding(m, "dflash.topk_vals", &d->dflash_topk_vals) ||
      qd_binding(m, "dflash.topk_ids", &d->dflash_topk_ids) ||
      qd_binding(m, "dflash.topk_meta", &d->dflash_topk_meta))
    return fail(d, qd_error(m));
  d->has_topk_meta = !qd_binding(m, "vocab.topk_meta", &d->topk_meta);
  d->dflash = df;
  d->mtp = 0;
  d->batch = 1;
  // The diffusion pass still predicts all seven slots. Only the target
  // verification is bounded. Copy proposals retain their independent limit.
  d->depth = max_rows ? max_rows - 1 : QD_DFLASH_SLOTS;
  d->vocab_limit = VOCAB;
  return 0;
}

static int dflash_commit_chunk(qd_decoder *d, uint32_t position, uint32_t rows) {
  double t0 = now();
  uint32_t count;
  if (qd_build_dflash_commit(d->model, position, rows, d->ops, MAX_OPS, &count))
    return fail(d, qd_error(d->model));
  double t1 = now();
  d->phases[0] += t1 - t0;
  return submit(d, count, NULL, t1);
}

uint32_t qd_decoder_head_offset(const qd_decoder *d) { return d->head_offset; }

// NativeMTP.prime: fold rows confirmed prompt pairs (the trunk residual of
// each chunk row and the prompt ID after it) into the head's cache.
static int prime_head(qd_decoder *d, const uint16_t *hidden,
                      const uint32_t *tokens, uint32_t rows) {
  double t0 = now();
  uint32_t count;
  if (qd_build_head(d->model, d->head_offset, rows, 0, d->vocab_limit, d->ops,
                    MAX_OPS, &count, NULL))
    return fail(d, qd_error(d->model));
  uint32_t *ids = stage_data(d->head_ids);
  int32_t *positions = stage_data(d->head_positions);
  uint16_t *x = stage_data(d->head_hidden);
  if (!ids || !positions || !x)
    return fail(d, "unmapped head input buffer");
  for (uint32_t i = 0; i < rows; ++i) {
    ids[i] = tokens[i];
    positions[i] = (int32_t)(d->head_offset + i);
  }
  memcpy(x, hidden, (size_t)rows * 8192 * 2);
  double t1 = now();
  d->phases[0] += t1 - t0;
  if (submit(d, count, NULL, t1))
    return -1;
  d->head_offset += rows;
  return 0;
}

// Prime the head with a whole chunk's rows at once: the residual rows are
// read in place from bank.
static int prime_chunk(qd_decoder *d, uint32_t bank, const uint32_t *tokens,
                       uint32_t rows) {
  double t0 = now();
  uint32_t count;
  if (qd_build_prime(d->model, d->head_offset, rows, bank, d->ops, MAX_OPS,
                     &count))
    return fail(d, qd_error(d->model));
  uint32_t *ids = stage_data(d->head_ids);
  int32_t *positions = stage_data(d->head_positions);
  if (!ids || !positions)
    return fail(d, "unmapped head input buffer");
  for (uint32_t i = 0; i < rows; ++i) {
    ids[i] = tokens[i];
    positions[i] = (int32_t)(d->head_offset + i);
  }
  double t1 = now();
  d->phases[0] += t1 - t0;
  if (submit(d, count, NULL, t1))
    return -1;
  d->head_offset += rows;
  return 0;
}

int qd_decoder_prefill(qd_decoder *d, const uint32_t *ids, uint32_t count,
                       const uint32_t *chunks, uint32_t chunk_count,
                       uint32_t *next, uint16_t *hidden, double *seconds) {
  d->error[0] = 0;
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  if (!d->ple_ready)
    return fail(d, "PLE tables are not set");
  uint32_t total = 0;
  for (uint32_t c = 0; c < chunk_count; ++c) {
    if (!chunks[c] || chunks[c] > d->max_rows)
      return fail(d, "a prefill chunk is empty or above the model's largest");
    total += chunks[c];
  }
  if (!count || total != count)
    return fail(d, "the chunks do not cover the prompt");
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= VOCAB)
      return fail(d, "token outside the vocabulary");
  // Continuing a sequence: the head learns the last row before this prompt
  // with the prompt's first ID, as the chunk loop pairs every other row.
  if (d->carry && d->mtp && prime_head(d, d->carry_hidden, ids, 1))
    return -1;
  d->carry = 0;
  int overlap_ple = d->has_packed_alt && chunk_count > 1 && !stage_profiling() &&
                    !d->in_flight_count && !stage_slots_busy();
  uint32_t done = 0, rows = 0;
  if (overlap_ple && (ple_plan(d, ids, chunks[0]) || ple_start_into(d, d->packed)))
    return -1;
  for (uint32_t c = 0; c < chunk_count; ++c, done += rows) {
    rows = chunks[c];
    const uint32_t *tokens = ids + done;
    int last = c + 1 == chunk_count;
    double t0 = now();
    uint32_t pbuf = overlap_ple ? (c & 1u) : 0u;
    qd_model_ple_slot(d->model, pbuf);
    if (!overlap_ple && (ple_plan(d, tokens, rows) || ple_start(d))) {
      qd_model_ple_slot(d->model, 0);
      return -1;
    }
    uint32_t n;
    uint32_t remaining = count - done - rows;
    int status = qd_build_prefill_chunk(d->model, d->position, d->bank, rows,
                                        remaining, d->ops, MAX_OPS, &n);
    uint32_t *in = stage_data(d->ids);
    int32_t *positions = stage_data(d->positions);
    if (status || !in || !positions) {
      fail(d, status ? qd_error(d->model) : "unmapped input buffer");
      ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return -1;
    }
    for (uint32_t r = 0; r < rows; ++r) {
      in[r] = tokens[r];
      positions[r] = (int32_t)qv_position(d->vision, d->position + r);
    }
    if (d->vision && visual_rows(d, in, rows)) {
      ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return fail(d, "unmapped image embedding buffer");
    }
    double t1 = now();
    d->phases[0] += t1 - t0;
    if (overlap_ple) {
      const uint32_t start = 0;
      variant *used[1];
      if (replay_segments(d, &start, 1, n, used, 0)) {
        ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
      d->phases[1] += now() - t1;
      int encoded = stage_encode_slot(0, 0, n, d->plan);
      stage_truncate_ops(0);
      if (encoded || ple_finish(d) || stage_commit_slot(0)) {
        d->broken = 1;
        qd_model_ple_slot(d->model, 0);
        if (!d->error[0])
          fail(d, "cannot submit prefill chunk");
        return -1;
      }
      // Overlap chunk c+1's PLE gather with chunk c executing on the GPU.
      if (!last) {
        uint32_t next_hist[2] = {d->history[0], d->history[1]};
        advance_history(d, next_hist, tokens, rows);
        uint32_t next_buf = (1u - pbuf) ? d->packed_alt : d->packed;
        if (ple_plan_from(d, next_hist, ids + done + rows, chunks[c + 1]) ||
            ple_start_into(d, next_buf)) {
          stage_wait_slot(0);
          qd_model_ple_slot(d->model, 0);
          return -1;
        }
      }
      if (finish_slot(d, 0)) {
        ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
    } else {
      status = submit(d, n, ple_finish, t1);
      if (status) {
        if (status == -1)
          ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
    }
    // A later submission (including DFlash commit) replaces the stamp buffer.
    if (stage_profiling() && getenv("QUENCH_TRACE_PREFILL")) {
      uint32_t stamps = stage_stamp_count();
      for (uint32_t k = 0; k + 1 < stamps; ++k) {
        uint32_t op = stage_stamp_op(k);
        fprintf(stderr, "prefill\t%u\t%u\t%d\t%u\t%s\t%.9f\n", d->position, rows,
                qd_prefill_layer(d->model, op), op, stage_stamp_kernel(k),
                stage_stamp_seconds(k + 1) - stage_stamp_seconds(k));
      }
    }
    advance_history(d, d->history, tokens, rows);
    d->position += rows;
    d->bank = 1 - d->bank;
    const uint16_t *residual = stage_data(d->residual[d->bank]);
    if (!residual) {
      d->broken = 1;
      ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return fail(d, "unmapped residual buffer");
    }
    // The head learns each row's residual with the prompt ID that follows.
    uint32_t following = count - done - 1 < rows ? count - done - 1 : rows;
    // The head folds more than eight rows in one prime, otherwise as
    // NativeMTP.prime does.
    if (d->mtp && following > 8 && !d->prime_parts) {
      if (prime_chunk(d, d->bank, tokens + 1, following)) {
        ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
      following = 0;
    }
    for (uint32_t at = 0; d->mtp && at < following; at += 8) {
      uint32_t part = following - at < 8 ? following - at : 8;
      if (prime_head(d, residual + (size_t)at * 8192, tokens + 1 + at, part)) {
        ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
    }
    // The caller ends each segment at a snapshot or the prompt end.
    // Earlier whole chunks will be fully overwritten before any draft reads.
    if (d->dflash && remaining < QD_DFLASH_WINDOW &&
        dflash_commit_chunk(d, d->position - rows, rows)) {
      ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return -1;
    }
    if (last) {
      *next = *(const uint32_t *)stage_data(d->token);
      if (*next >= VOCAB) {
        d->broken = 1;
        qd_model_ple_slot(d->model, 0);
        return fail(d, "nonfinite vocabulary logits");
      }
      if (hidden)
        memcpy(hidden, residual + (size_t)(rows - 1) * 8192, 8192 * 2);
    }
    if (seconds)
      seconds[c] = now() - t0;
  }
  qd_model_ple_slot(d->model, 0);
  return 0;
}

void qd_decoder_overlap(qd_decoder *d, int on) { d->no_overlap = !on; }
void qd_decoder_prime_parts(qd_decoder *d, int on) { d->prime_parts = on; }
uint32_t qd_decoder_overlapped(const qd_decoder *d) { return d->overlapped; }

// Encode and save the graph segments of d->ops without running them.
static int warm(qd_decoder *d, const uint32_t *starts, uint32_t segments,
                uint32_t count) {
  for (uint32_t s = 0; s < segments; ++s) {
    uint32_t begin = starts[s], end = s + 1 < segments ? starts[s + 1] : count;
    int wait = 0;
    variant *v = find_variant(d, d->ops + begin, end - begin, NULL, 0, &wait);
    if (!v || prepare_variant(d, v, d->ops + begin, end - begin))
      return -1;
  }
  return 0;
}

uint32_t qd_decoder_evictions(const qd_decoder *d) { return d->evictions; }

int qd_decoder_variant_limit(qd_decoder *d, uint32_t limit) {
  if (limit < 8 || limit > VARIANTS || qd_decoder_variants(d) > limit)
    return fail(d, "variant limit outside 8-256 or below the saved count");
  d->variant_limit = limit;
  return 0;
}

uint32_t qd_decoder_variants(const qd_decoder *d) {
  uint32_t n = 0;
  while (n < d->variant_limit && d->variants[n].saved >= 0)
    ++n;
  return n;
}

int qd_decoder_prewarm(qd_decoder *d, uint32_t depth, uint32_t vocab_limit,
                       int batch) {
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  if (!d->dflash &&
      (depth > MAX_DEPTH || (depth && (!vocab_limit || vocab_limit > VOCAB))))
    return fail(d, "unsupported draft depth or vocabulary");
  qd_model *m = d->model;
  // Every kernel the C graphs can use, prefill included, so no request
  // compiles a pipeline.
  const char *kernels[512];
  uint32_t kinds = 0;
  for (const qd_signature *s; kinds < 512 && (s = qd_signature_at(kinds));)
    kernels[kinds++] = s->name;
  if (stage_compile_pipelines(kernels, kinds))
    return fail(d, "cannot compile the graph pipelines");
  // The first submission waits while the mapped model becomes resident.
  if (stage_warm_residency() < 0)
    return fail(d, "cannot make the model resident");
  const uint32_t zero = 0;
  uint32_t count, starts[SEGMENTS], segments;
  // Graph structure depends on the bank, the row count and whether the rows
  // complete an index block; positions only change patched parameters.
  // Position 0 completes no block for up to three rows, position 3 does.
  // From 1,025 keys attention takes the masked plan, so 1,028 and 1,031
  // repeat them there. (Exactly 1,024 keys, a single step, is left to the
  // loop.) A shape the request's capacity cannot hold fails to build and is
  // skipped.
  static const uint32_t positions[4] = {0, 3, 1028, 1031};
  if (d->dflash) {
    qd_model_pending_delta(m, 0);
    for (uint32_t bank = 0; bank < 2; ++bank)
      for (uint32_t p = 0; p < 4; ++p)
        for (uint32_t rows = 1; rows <= QD_VERIFY_ROWS; ++rows) {
          if (!qd_build_verify_rows(m, positions[p], bank, rows, d->ops,
                                    MAX_OPS, &count) &&
              warm(d, &zero, 1, count))
            return -1;
        }
    qd_dflash_block b = {0};
    for (uint32_t bank = 0; bank < 2; ++bank)
      for (uint32_t keep = 1; keep < QD_VERIFY_ROWS; ++keep) {
        b.restore_count = keep, b.restore_bank = bank;
        if (!qd_build_dflash_block(m, &b, d->ops, MAX_OPS, &count, starts,
                                   &segments) &&
            warm(d, starts, segments, count))
          return -1;
      }
    b.restore_count = 0;
    if (qd_model_has_deferred_delta(m)) {
      for (uint32_t bank = 0; bank < 2; ++bank) {
        b.flush_delta = 1, b.flush_bank = bank;
        if (!qd_build_dflash_block(m, &b, d->ops, MAX_OPS, &count, starts,
                                   &segments) &&
            warm(d, starts, segments, count))
          return -1;
      }
      b.flush_delta = 0;
    }
    b.commit_rows = 1, b.commit_position = 0;
    if (!qd_build_dflash_block(m, &b, d->ops, MAX_OPS, &count, starts,
                               &segments) &&
        warm(d, starts, segments, count))
      return -1;
    b.commit_rows = 0;
    b.do_draft = 1, b.draft_prefix = 0;
    if (!qd_build_dflash_block(m, &b, d->ops, MAX_OPS, &count, starts,
                               &segments) &&
        warm(d, starts, segments, count))
      return -1;
    return 0;
  }
  // Copied drafts verify up to limit + 1 rows and fold the pending row too.
  uint32_t copies = d->copy.gram && batch ? d->copy.limit : 0;
  uint32_t most = copies > depth ? copies : depth;
  uint32_t verify_rows = depth && batch ? most + 1 : 1;
  qd_model_pending_delta(m, 0);
  for (uint32_t bank = 0; bank < 2; ++bank)
    for (uint32_t p = 0; p < 4; ++p)
      for (uint32_t rows = 1; rows <= verify_rows; ++rows) {
        int status = depth ? qd_build_verify_rows(m, positions[p], bank, rows,
                                                  d->ops, MAX_OPS, &count)
                           : qd_build(m, positions[p], bank, d->ops, MAX_OPS,
                                      &count);
        if (!status && warm(d, &zero, 1, count))
          return -1;
      }
  if (!depth)
    return 0;
  qd_block b = {0};
  b.vocab_limit = vocab_limit;
  uint32_t kept = most, folds = copies ? copies + 1 : depth;
  for (uint32_t bank = 0; batch && bank < 2; ++bank)
    for (uint32_t keep = 1; keep <= kept; ++keep) {
      b.restore_count = keep, b.restore_bank = bank;
      if (!qd_build_block(m, &b, d->ops, MAX_OPS, &count, starts, &segments) &&
          warm(d, starts, segments, count))
        return -1;
    }
  b.restore_count = 0;
  for (uint32_t p = 0; p < 4; ++p)
    for (uint32_t rows = 1; rows <= folds; ++rows) {
      b.fold_rows = rows, b.fold_offset = positions[p];
      if (!qd_build_block(m, &b, d->ops, MAX_OPS, &count, starts, &segments) &&
          warm(d, starts, segments, count))
        return -1;
    }
  b.fold_rows = 0;
  // Each chained draft, with or without the copy for a following draft,
  // completing an index block or not.
  for (uint32_t offset = 0; offset < 8; ++offset)
    for (uint32_t n = 1; n <= depth; ++n) {
      b.predicts = n, b.predict_offset = offset < 4 ? offset : 1024 + offset;
      if (!qd_build_block(m, &b, d->ops, MAX_OPS, &count, starts, &segments) &&
          warm(d, starts, segments, count))
        return -1;
    }
  return 0;
}

// Head and rollback work owed before the next verification. The inputs it
// reads (fold rows, the PLE convolution window) are written to the device
// when the work is decided, while the GPU is idle.
typedef struct {
  qd_block block;
} owed;

// Wait for a slot committed by head_begin or verify_encode and account it.
static int finish_slot(qd_decoder *d, uint32_t slot) {
  double seconds = stage_wait_slot(slot);
  if (!slot)
    d->in_flight_count = 0;
  if (!(seconds > 0)) {
    d->broken = 1;
    if (!d->error[0])
      fail(d, "Metal dispatch failed");
    return -2;
  }
  d->gpu_seconds += stage_gpu_seconds();
  for (uint32_t i = 0; i < 5; ++i)
    d->phases[2 + i] += stage_phase_seconds(i);
  return 0;
}

// Submit the owed rollback and fold with `predicts` chained drafts after
// pending (hidden row `hidden`), and read the drafts. With async, commit the
// head work in slot 0 and return with *pending_head set; head_end waits for
// it and reads the drafts.
static int head_begin(qd_decoder *d, owed *o, uint32_t predicts,
                      uint32_t pending, const uint16_t *hidden, int async,
                      int *pending_head);
static int head_end(qd_decoder *d, owed *o, uint32_t predicts, int submitted,
                    uint32_t *drafts);

static int head_submission(qd_decoder *d, owed *o, uint32_t predicts,
                           uint32_t pending, const uint16_t *hidden,
                           uint32_t *drafts) {
  int submitted;
  if (head_begin(d, o, predicts, pending, hidden, 0, &submitted))
    return -1;
  return head_end(d, o, predicts, submitted, drafts);
}

static int head_begin(qd_decoder *d, owed *o, uint32_t predicts,
                      uint32_t pending, const uint16_t *hidden, int async,
                      int *pending_head) {
  *pending_head = 0;
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  qd_block *b = &o->block;
  b->predicts = predicts;
  b->predict_offset = d->head_offset;
  b->vocab_limit = d->vocab_limit;
  if (d->sampling && d->gpu_topk && predicts) {
    for (uint32_t i = 0; i < predicts; ++i) {
      uint64_t z = d->sample.seed ^
                   ((((uint64_t)(d->sample_cursor + i) << 3) | 3ull) *
                    0x9E3779B97F4A7C15ull);
      z += 0x9E3779B97F4A7C15ull;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      z ^= z >> 31;
      float uf = (float)((double)(z >> 11) * 0x1.0p-53);
      if (uf >= 1.0f)
        uf = 0x1.fffffep-1f;
      memcpy(&b->draft_rng_u[i], &uf, sizeof uf);
    }
  }
  if (!b->restore_count && !b->flush_delta && !b->fold_rows && !predicts)
    return 0;
  *pending_head = 1;
  double t0 = now();
  uint32_t count, starts[SEGMENTS], segments;
  if (qd_build_block(d->model, b, d->ops, MAX_OPS, &count, starts, &segments)) {
    d->broken = 1;
    return fail(d, qd_error(d->model));
  }
  if (predicts) {
    uint32_t *ids = stage_data(d->draft_ids);
    uint16_t *x = stage_data(d->draft_hidden);
    if (!ids || !x)
      return fail(d, "unmapped draft input buffer");
    ids[0] = pending;
    memcpy(x, hidden, 8192 * 2);
    for (uint32_t i = 0; i < predicts; ++i) {
      int32_t *position = stage_data(d->draft_positions[i]);
      if (!position)
        return fail(d, "unmapped draft input buffer");
      position[0] = (int32_t)(d->head_offset + i);
    }
  }
  double t1 = now();
  d->phases[0] += t1 - t0;
  int skip_first_barrier = b->restore_count && !b->flush_delta;
  if (!async) {
    *pending_head = 0;
    return submit_segments(d, starts, segments, count, NULL, t1,
                           skip_first_barrier);
  }
  variant *used[SEGMENTS];
  if (replay_segments(d, starts, segments, count, used, skip_first_barrier))
    return -1;
  d->phases[1] += now() - t1;
  int encoded = stage_encode_slot(0, 0, count, d->plan);
  stage_truncate_ops(0);
  if (encoded || stage_commit_slot(0)) {
    d->broken = 1;
    return fail(d, "cannot submit the draft head");
  }
  memcpy(d->in_flight, used, segments * sizeof *used);
  d->in_flight_count = segments;
  return 0;
}

static int head_end(qd_decoder *d, owed *o, uint32_t predicts, int submitted,
                    uint32_t *drafts) {
  qd_block *b = &o->block;
  if (!b->restore_count && !b->flush_delta && !b->fold_rows && !predicts)
    return 0;
  if (submitted && finish_slot(d, 0))
    return -1;
  memset(b, 0, sizeof *b);
  d->head_offset += predicts;
  for (uint32_t i = 0; i < predicts; ++i) {
    drafts[i] = *(const uint32_t *)stage_data(d->draft_token[i]);
    // A nonfinite draft reports the limit; later chained drafts are garbage.
    if (drafts[i] >= d->vocab_limit) {
      d->broken = 1;
      return fail(d, "nonfinite draft logits");
    }
  }
  return 0;
}

// While the head submission runs, build a batched verification of rows
// tokens at the current position and encode it into slot 1. Returns 1 when it
// must wait for the head instead: its variant is not encoded yet, or
// dispatch timestamps are on.
static int verify_encode(qd_decoder *d, uint32_t rows) {
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  if (stage_profiling())
    return 1;
  double t0 = now();
  uint32_t count;
  qd_model_pending_delta(d->model, d->pending_delta);
  if (qd_build_verify_rows(d->model, d->position, d->bank, rows, d->ops,
                           MAX_OPS, &count))
    return fail(d, qd_error(d->model));
  double t1 = now();
  d->phases[0] += t1 - t0;
  const uint32_t start = 0;
  variant *used[1];
  int status = replay_segments(d, &start, 1, count, used, 0);
  if (status)
    return status;
  d->phases[1] += now() - t1;
  status = stage_encode_slot(1, 0, count, d->plan);
  stage_truncate_ops(0);
  if (status) {
    d->broken = 1;
    return fail(d, "cannot encode the verification");
  }
  return 0;
}

// Write the inputs of the verification encoded by verify_encode, read its PLE
// rows, and run it; then as trunk_rows.
static int verify_commit(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                         uint32_t *next) {
  d->error[0] = 0;
  for (uint32_t r = 0; r < rows; ++r)
    if (tokens[r] >= VOCAB) {
      d->broken = 1; // slot 1 stays encoded and uncommitted
      return fail(d, "token outside the vocabulary");
    }
  double t0 = now();
  uint32_t *ids = stage_data(d->ids);
  int32_t *positions = stage_data(d->positions);
  if (!ids || !positions ||
      (!d->reading && (ple_plan(d, tokens, rows) || ple_start(d)))) {
    d->broken = 1;
    return ids && positions ? -1 : fail(d, "unmapped input buffer");
  }
  for (uint32_t r = 0; r < rows; ++r) {
    ids[r] = tokens[r];
    positions[r] = (int32_t)qv_position(d->vision, d->position + r);
  }
  d->phases[0] += now() - t0;
  if (ple_finish(d) || stage_commit_slot(1)) {
    d->broken = 1;
    if (!d->error[0])
      fail(d, "cannot commit the verification");
    return -1;
  }
  if (finish_slot(d, 1))
    return -1;
  return trunk_advance(d, tokens, rows, 1, next);
}

// Build the plain step at the current position and bank and encode it into
// slot while the other slot's step runs. Returns 1 when it must wait for that
// step instead: its variant is not encoded yet, the step uses it, or eviction
// is needed.
static int step_encode(qd_decoder *d, uint32_t slot, variant **used) {
  double t0 = now();
  uint32_t count;
  if (qd_build(d->model, d->position, d->bank, d->ops, MAX_OPS, &count))
    return fail(d, qd_error(d->model));
  double t1 = now();
  d->phases[0] += t1 - t0;
  const uint32_t start = 0;
  int status = replay_segments(d, &start, 1, count, used, 0);
  if (status)
    return status;
  d->phases[1] += now() - t1;
  status = stage_encode_slot(slot, 0, count, d->plan);
  stage_truncate_ops(0);
  if (status)
    return fail(d, "cannot encode the decode step");
  return 0;
}

// Write the encoded step's input, read its PLE rows and commit it; advance
// the history, position and bank as trunk_advance does.
static int step_commit(qd_decoder *d, uint32_t slot, uint32_t token) {
  if (token >= VOCAB)
    return fail(d, "token outside the vocabulary");
  double t0 = now();
  uint32_t *ids = stage_data(d->ids);
  int32_t *positions = stage_data(d->positions);
  if (!ids || !positions)
    return fail(d, "unmapped input buffer");
  if (ple_plan(d, &token, 1) || ple_start(d))
    return -1;
  ids[0] = token;
  positions[0] = (int32_t)qv_position(d->vision, d->position);
  d->phases[0] += now() - t0;
  if (ple_finish(d) || stage_commit_slot(slot))
    return d->error[0] ? -1 : fail(d, "cannot commit the decode step");
  advance_history(d, d->history, &token, 1);
  d->position += 1;
  d->bank = 1 - d->bank;
  return 0;
}

// Greedy decode steps, each encoded while the previous one runs: after a step
// completes only its ID, the next step's PLE rows and the commit remain.
int qd_decoder_run(qd_decoder *d, uint32_t token, uint32_t count,
                   uint32_t *out, double *seconds) {
  d->error[0] = 0;
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  if (!d->ple_ready)
    return fail(d, "PLE tables are not set");
  if (stage_profiling() || d->in_flight_count || stage_slots_busy())
    return run_serial(d, token, count, out, seconds);
  uint32_t slot = 0;
  int encoded = 0; // the step for out[i] is encoded in slot
  variant *used = NULL;
  for (uint32_t i = 0; i < count; ++i) {
    double start = now();
    if (!encoded && step_encode(d, slot, &used))
      goto broken;
    if (step_commit(d, slot, token))
      goto broken; // an encoded, uncommitted slot ends the session
    // The next step, unless it needs the running step's variant or an
    // eviction; then it is encoded after the wait.
    encoded = 0;
    if (i + 1 < count) {
      d->in_flight[0] = used;
      d->in_flight_count = 1;
      variant *next = NULL;
      int status = step_encode(d, 1 - slot, &next);
      d->in_flight_count = 0;
      if (status < 0) {
        stage_wait_slot(slot);
        goto broken;
      }
      if (!status)
        encoded = 1, used = next;
    }
    if (finish_slot(d, slot))
      return -1;
    out[i] = *(const uint32_t *)stage_data(d->token);
    if (out[i] >= VOCAB) {
      fail(d, "nonfinite vocabulary logits");
      if (encoded)
        goto broken;
      d->broken = 1;
      return -1;
    }
    token = out[i];
    slot = 1 - slot;
    if (seconds)
      seconds[i] = now() - start;
  }
  return 0;
broken:
  d->broken = 1;
  if (!d->error[0])
    fail(d, "Metal dispatch failed");
  return -1;
}

// Owe a head fold of rows (hidden, token) pairs at the head offset.
static int owe_fold(qd_decoder *d, owed *o, uint32_t rows,
                    const uint16_t *hidden, const uint32_t *tokens) {
  uint32_t *ids = stage_data(d->head_ids);
  int32_t *positions = stage_data(d->head_positions);
  uint16_t *x = stage_data(d->head_hidden);
  if (!ids || !positions || !x)
    return fail(d, "unmapped head input buffer");
  for (uint32_t i = 0; i < rows; ++i) {
    ids[i] = tokens[i];
    positions[i] = (int32_t)(d->head_offset + i);
  }
  memcpy(x, hidden, (size_t)rows * 8192 * 2);
  o->block.fold_rows = rows;
  o->block.fold_offset = d->head_offset;
  d->head_offset += rows;
  return 0;
}

// Owe NativeForward.restore_prefix after a batched verify from start: keep
// the first count rows. The PLE convolution window returns to its host
// checkpoint now; the owed graph replays the kept rows into it.
static int owe_restore(qd_decoder *d, owed *o, uint32_t start,
                       const uint32_t history[2], const uint32_t *tokens,
                       uint32_t count) {
  uint16_t *conv = stage_data(d->conv_state);
  if (!conv)
    return fail(d, "unmapped PLE convolution state");
  memcpy(conv, d->ple_checkpoint, sizeof d->ple_checkpoint);
  o->block.restore_count = count;
  o->block.restore_position = start;
  o->block.restore_bank = d->bank;
  if (qd_model_has_deferred_delta(d->model))
    d->pending_delta = count;
  d->position = start + count;
  d->history[0] = history[0];
  d->history[1] = history[1];
  advance_history(d, d->history, tokens, count);
  return 0;
}

static uint32_t copy_slot(const copier *c, uint32_t end) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = end + 1 - c->gram; i <= end; ++i)
    h = (h ^ c->ids[i]) * 1099511628211ull;
  return (uint32_t)(h ^ h >> 32) & (COPY_TABLE - 1);
}

// Append an ID; the gram ending just before it now has a continuation.
static void copy_add(copier *c, uint32_t id) {
  if (c->count == c->capacity)
    return; // full: stop indexing, proposals stay valid
  c->ids[c->count++] = id;
  if (c->count > c->gram) {
    uint32_t end = c->count - 2;
    c->latest[copy_slot(c, end)] = (int32_t)end;
  }
}

// Up to limit IDs that followed the latest earlier occurrence of the last
// gram IDs, or 0.
static uint32_t copy_propose(const copier *c, uint32_t *out, uint32_t limit) {
  if (c->count <= c->gram || !limit)
    return 0;
  uint32_t end = c->count - 1;
  int32_t found = c->latest[copy_slot(c, end)];
  if (found < 0 || (uint32_t)found + 1 < c->gram)
    return 0;
  uint32_t j = (uint32_t)found;
  if (memcmp(c->ids + j + 1 - c->gram, c->ids + end + 1 - c->gram,
             c->gram * sizeof *c->ids))
    return 0; // a hash collision
  uint32_t n = 0;
  while (n < limit && j + 1 + n <= end)
    out[n] = c->ids[j + 1 + n], ++n;
  return n;
}

int qd_decoder_copy(qd_decoder *d, uint32_t gram, uint32_t limit,
                    const uint32_t *ids, uint32_t count, uint32_t capacity) {
  copier *c = &d->copy;
  c->gram = 0;
  if (gram && (!limit || limit > MAX_COPY))
    return fail(d, "unsupported copied drafts per block");
  c->limit = limit;
  c->count = c->misses = c->pause = 0;
  c->blocks = c->proposed = c->accepted = 0;
  if (!gram)
    return 0;
  if (gram > 64 || count > capacity)
    return fail(d, "unsupported copy gram or history");
  if (capacity > c->capacity) {
    uint32_t *grown = realloc(c->ids, (size_t)capacity * sizeof *grown);
    if (!grown)
      return fail(d, "cannot allocate the copy history");
    c->ids = grown;
    c->capacity = capacity;
  }
  if (!c->latest && !(c->latest = malloc(COPY_TABLE * sizeof *c->latest)))
    return fail(d, "cannot allocate the copy table");
  memset(c->latest, 0xff, COPY_TABLE * sizeof *c->latest);
  c->gram = gram;
  for (uint32_t i = 0; i < count; ++i)
    copy_add(c, ids[i]);
  return 0;
}

void qd_decoder_copy_stats(const qd_decoder *d, uint32_t *stats) {
  stats[0] = d->copy.blocks;
  stats[1] = d->copy.proposed;
  stats[2] = d->copy.accepted;
}

static int is_stop(const qd_decoder *d, uint32_t id) {
  for (uint32_t i = 0; i < d->stop_count; ++i)
    if (d->stop_ids[i] == id)
      return 1;
  return 0;
}

static inline void mark_seen(qd_decoder *d, uint32_t id) {
  if (id >= VOCAB)
    return;
  if (d->seen)
    d->seen[id >> 3] |= (uint8_t)(1u << (id & 7));
  if (d->gpu_topk) {
    uint32_t *g = stage_data(d->seen_buf);
    if (g)
      g[id >> 5] |= 1u << (id & 31);
  }
}

// Pass new IDs on (the receiver may replace the last); 1 when the run should
// end (a stop ID or the receiver).
static int emit_new(qd_decoder *d, uint32_t *ids, uint32_t count) {
  int stop = d->emit && d->emit(d->emit_context, ids, count);
  for (uint32_t i = 0; i < count; ++i) {
    stop |= is_stop(d, ids[i]);
    mark_seen(d, ids[i]);
  }
  return stop;
}

// ---- Sampling ---------------------------------------------------------------

enum { CANDIDATES = 8192 };

void qd_decoder_seen(qd_decoder *d, uint32_t id) { mark_seen(d, id); }

int qd_decoder_sampling(qd_decoder *d, const qd_sampling *s) {
  d->sampling = s && s->temperature > 0;
  d->gpu_topk = 0;
  if (!d->sampling) {
    qd_model_sampling_mode(d->model, 0, NULL);
    return 0;
  }
  if (!d->batch)
    return fail(d, "sampling needs batched verification");
  d->sample = *s;
  if (!d->seen && !(d->seen = malloc(VOCAB / 8 + 1)))
    return fail(d, "out of memory");
  if (!d->candidates && !(d->candidates = malloc(CANDIDATES * sizeof *d->candidates)))
    return fail(d, "out of memory");
  if (!d->probs && !(d->probs = malloc(CANDIDATES * sizeof *d->probs)))
    return fail(d, "out of memory");
  memset(d->seen, 0, VOCAB / 8 + 1);
  qd_model *m = d->model;
  if (qd_binding(m, "vocab.scores", &d->scores))
    return fail(d, "no vocabulary scores");
  for (uint32_t r = 3; r <= QD_VERIFY_ROWS; ++r) {
    char name[48];
    snprintf(name, sizeof name, "vocab.batch_scores.%u", r);
    if (qd_binding(m, name, &d->batch_scores[r]))
      return fail(d, "no batched vocabulary scores");
  }
  int has_gpu = qd_model_has_fast_decode(m) &&
                !qd_binding(m, "vocab.seen", &d->seen_buf) &&
                !qd_binding(m, "vocab.topk_vals", &d->topk_vals) &&
                !qd_binding(m, "vocab.topk_ids", &d->topk_ids) &&
                !qd_binding(m, "vocab.topk_meta", &d->topk_meta);
  for (uint32_t i = 0; has_gpu && !d->dflash && i < MAX_DEPTH; ++i) {
    char name[48];
    snprintf(name, sizeof name, "mtp.draft.dist_ids.%u", i);
    has_gpu &= !qd_binding(m, name, &d->draft_dist_ids[i]);
    snprintf(name, sizeof name, "mtp.draft.dist_probs.%u", i);
    has_gpu &= !qd_binding(m, name, &d->draft_dist_probs[i]);
    snprintf(name, sizeof name, "mtp.draft.dist_n.%u", i);
    has_gpu &= !qd_binding(m, name, &d->draft_dist_n[i]);
  }
  d->gpu_topk = has_gpu;
  qd_model_sampling_mode(m, has_gpu, s);
  if (has_gpu) {
    void *gseen = stage_data(d->seen_buf);
    if (gseen)
      memset(gseen, 0, ((size_t)VOCAB / 32 + 1) * 4);
  }
  return 0;
}

const uint16_t *qd_decoder_prefill_logits(const qd_decoder *d) {
  uint32_t scores;
  if (qd_binding(d->model, "vocab.scores", &scores))
    return NULL;
  return stage_data(scores);
}

static inline float bf16(uint16_t v) {
  union { uint32_t u; float f; } x = {(uint32_t)v << 16};
  return x.f;
}

static uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// Largest logit first; ties go to the lower ID, as vocab_argmax breaks them.
static int by_logit(const void *a, const void *b) {
  const struct candidate *x = a, *y = b;
  if (x->logit != y->logit)
    return x->logit < y->logit ? 1 : -1;
  return x->id < y->id ? -1 : x->id > y->id;
}

uint32_t qd_decoder_draw(qd_decoder *d, const uint16_t *logits, uint32_t index) {
  uint32_t best = 0;
  float top = -INFINITY;
  for (uint32_t i = 0; i < VOCAB; ++i) {
    float v = bf16(logits[i]);
    if (v > top)
      top = v, best = i;
  }
  if (!d->sampling || !isfinite(top))
    return best;
  const qd_sampling *s = &d->sample;
  float t = s->temperature, presence = s->presence > 0 ? s->presence : 0;
  // IDs more than margin/t below the best are below e^-margin of it: none
  // of them can matter. Narrow the margin if too many are left.
  uint32_t n = 0;
  for (float margin = 24.0f; margin >= 3.0f; margin *= 0.5f) {
    float floor = top - presence - margin * t;
    n = 0;
    for (uint32_t i = 0; i < VOCAB && n <= CANDIDATES; ++i) {
      float v = bf16(logits[i]);
      if (v >= floor) {
        if (n == CANDIDATES) {
          ++n;
          break;
        }
        d->candidates[n++] = (struct candidate){v, i};
      }
    }
    if (n <= CANDIDATES)
      break;
  }
  if (n > CANDIDATES)
    n = CANDIDATES;
  struct candidate *c = d->candidates;
  if (presence > 0)
    for (uint32_t i = 0; i < n; ++i)
      if (d->seen[c[i].id >> 3] & (1u << (c[i].id & 7)))
        c[i].logit -= presence;
  qsort(c, n, sizeof *c, by_logit);
  if (s->top_k && n > s->top_k)
    n = s->top_k;
  double total = 0, weights[CANDIDATES];
  for (uint32_t i = 0; i < n; ++i)
    total += weights[i] = exp((double)(c[i].logit - c[0].logit) / t);
  if (s->top_p > 0 && s->top_p < 1) {
    double run = 0;
    for (uint32_t i = 0; i < n; ++i)
      if ((run += weights[i]) >= s->top_p * total) {
        n = i + 1, total = run;
        break;
      }
  }
  if (s->min_p > 0) {
    uint32_t k = 1;
    while (k < n && weights[k] >= s->min_p * weights[0])
      ++k;
    for (uint32_t i = k; i < n; ++i)
      total -= weights[i];
    n = k;
  }
  double u = (double)(mix64(s->seed ^ mix64(index)) >> 11) * 0x1.0p-53 * total;
  for (uint32_t i = 0; i < n; ++i)
    if ((u -= weights[i]) < 0)
      return c[i].id;
  return c[n - 1].id;
}

static inline double sample_uniform(uint64_t seed, uint32_t index, uint32_t tag) {
  return (double)(mix64(seed ^ mix64(((uint64_t)index << 3) | tag)) >> 11) *
         0x1.0p-53;
}

// Build exact normalized target distribution `probs[0..*out_n-1]` over
// `cand[0..*out_n-1]` for verify row `row` of `total_rows`. Uses the GPU's
// sorted top-64 candidates (applying `intra[0..intra_n-1]` presence penalties),
// falling back to a full logit scan only for flat distributions with top_k==0
// or top_k > 56.
static int build_target_dist(qd_decoder *d, uint32_t row, uint32_t total_rows,
                             const uint32_t *intra, uint32_t intra_n,
                             struct candidate *cand, double *probs,
                             uint32_t *out_n) {
  const qd_sampling *s = &d->sample;
  float t = s->temperature, presence = s->presence > 0 ? s->presence : 0.f;
  const float *gvals = (const float *)stage_data(d->topk_vals) + (size_t)row * 64;
  const uint32_t *gids = (const uint32_t *)stage_data(d->topk_ids) + (size_t)row * 64;
  if (!gvals || !gids)
    return fail(d, "unmapped top-k results");
  uint32_t m = 0;
  for (uint32_t i = 0; i < 64; ++i) {
    if (gids[i] >= VOCAB || !isfinite(gvals[i]))
      break;
    cand[m++] = (struct candidate){gvals[i], gids[i]};
  }
  if (!m)
    return fail(d, "empty top-k candidates");
  if (presence > 0.f && intra_n > 0) {
    int dirty = 0;
    for (uint32_t i = 0; i < m; ++i)
      for (uint32_t k = 0; k < intra_n; ++k)
        if (cand[i].id == intra[k]) {
          cand[i].logit -= presence;
          dirty = 1;
          break;
        }
    if (dirty) {
      for (uint32_t i = 1; i < m; ++i) {
        struct candidate key = cand[i];
        uint32_t j = i;
        while (j > 0 && (cand[j - 1].logit < key.logit ||
                         (cand[j - 1].logit == key.logit &&
                          cand[j - 1].id > key.id))) {
          cand[j] = cand[j - 1];
          --j;
        }
        cand[j] = key;
      }
    }
  }
  int need_full = 0;
  if ((s->top_k == 0 || s->top_k > 56) && m == 64) {
    double tail = exp((double)(cand[63].logit - cand[0].logit) / t);
    if (!(s->min_p > 0.f && tail < (double)s->min_p) &&
        (cand[0].logit - cand[63].logit) / t < 12.0f)
      need_full = 1;
  }
  uint32_t n = m;
  if (need_full) {
    const uint16_t *logits =
        total_rows >= 3 ? (const uint16_t *)stage_data(d->batch_scores[total_rows]) +
                              (size_t)row * VOCAB
                        : stage_data(d->scores);
    if (!logits)
      return fail(d, "unmapped vocabulary scores");
    float top = -INFINITY;
    for (uint32_t i = 0; i < VOCAB; ++i) {
      float v = bf16(logits[i]);
      if (v > top)
        top = v;
    }
    n = 0;
    for (float margin = 24.0f; margin >= 3.0f; margin *= 0.5f) {
      float floor = top - presence - margin * t;
      n = 0;
      for (uint32_t i = 0; i < VOCAB && n <= CANDIDATES; ++i) {
        float v = bf16(logits[i]);
        if (v >= floor) {
          if (n == CANDIDATES) {
            ++n;
            break;
          }
          cand[n++] = (struct candidate){v, i};
        }
      }
      if (n <= CANDIDATES)
        break;
    }
    if (n > CANDIDATES)
      n = CANDIDATES;
    if (presence > 0.f)
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t id = cand[i].id;
        int seen = (d->seen[id >> 3] & (1u << (id & 7))) != 0;
        for (uint32_t k = 0; !seen && k < intra_n; ++k)
          if (intra[k] == id)
            seen = 1;
        if (seen)
          cand[i].logit -= presence;
      }
    qsort(cand, n, sizeof *cand, by_logit);
  }
  if (s->top_k && n > s->top_k)
    n = s->top_k;
  double total = 0.0;
  for (uint32_t i = 0; i < n; ++i)
    total += probs[i] = exp((double)(cand[i].logit - cand[0].logit) / t);
  if (s->top_p > 0.f && s->top_p < 1.f) {
    double run = 0.0;
    for (uint32_t i = 0; i < n; ++i)
      if ((run += probs[i]) >= (double)s->top_p * total) {
        n = i + 1;
        total = run;
        break;
      }
  }
  if (s->min_p > 0.f) {
    uint32_t k = 1;
    while (k < n && probs[k] >= (double)s->min_p * probs[0])
      ++k;
    for (uint32_t i = k; i < n; ++i)
      total -= probs[i];
    n = k;
  }
  double inv = 1.0 / total;
  for (uint32_t i = 0; i < n; ++i)
    probs[i] *= inv;
  *out_n = n;
  return 0;
}

int qd_decoder_stream(qd_decoder *d,
                      int (*emit)(void *, uint32_t *, uint32_t),
                      void *context, const uint32_t *stops, uint32_t count) {
  if (count > QD_STOP_IDS)
    return fail(d, "too many stop IDs");
  d->emit = emit;
  d->emit_context = context;
  memcpy(d->stop_ids, stops, count * sizeof *stops);
  d->stop_count = count;
  return 0;
}

uint32_t qd_decoder_generated(const qd_decoder *d) { return d->generated; }

const uint16_t *qd_decoder_last_hidden(const qd_decoder *d) {
  return d->draft_hidden_host;
}

void qd_decoder_carry(qd_decoder *d, const uint16_t *hidden) {
  d->carry = hidden != NULL;
  if (hidden)
    memcpy(d->carry_hidden, hidden, sizeof d->carry_hidden);
}

static int dflash_begin(qd_decoder *d, qd_dflash_block *b, uint32_t anchor,
                        int do_draft, int async, int *pending) {
  *pending = 0;
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  b->do_draft = do_draft;
  b->draft_prefix = d->position;
  if (!b->restore_count && !b->flush_delta && !b->commit_rows && !do_draft)
    return 0;
  *pending = 1;
  double t0 = now();
  uint32_t count, starts[SEGMENTS], segments;
  if (qd_build_dflash_block(d->model, b, d->ops, MAX_OPS, &count, starts,
                            &segments)) {
    d->broken = 1;
    return fail(d, qd_error(d->model));
  }
  if (do_draft) {
    uint32_t *ids = stage_data(d->dflash_ids);
    if (!ids)
      return fail(d, "unmapped DFlash2 input buffer");
    ids[0] = anchor;
    uint32_t mask_id = qd_dflash_mask_token(d->dflash);
    for (uint32_t i = 1; i < QD_DFLASH_BLOCK; ++i)
      ids[i] = mask_id;
  }
  double t1 = now();
  d->phases[0] += t1 - t0;
  int skip_first_barrier = b->restore_count && !b->flush_delta;
  if (!async) {
    *pending = 0;
    return submit_segments(d, starts, segments, count, NULL, t1,
                           skip_first_barrier);
  }
  variant *used[SEGMENTS];
  if (replay_segments(d, starts, segments, count, used, skip_first_barrier))
    return -1;
  d->phases[1] += now() - t1;
  int encoded = stage_encode_slot(0, 0, count, d->plan);
  stage_truncate_ops(0);
  if (encoded || stage_commit_slot(0)) {
    d->broken = 1;
    return fail(d, "cannot submit DFlash2 draft block");
  }
  memcpy(d->in_flight, used, segments * sizeof *used);
  d->in_flight_count = segments;
  return 0;
}

static int dflash_end(qd_decoder *d, qd_dflash_block *b, uint32_t anchor,
                      int do_draft, int submitted, uint32_t *drafts,
                      float *slot_conf, double *selector_s) {
  if (!b->restore_count && !b->flush_delta && !b->commit_rows && !do_draft)
    return 0;
  if (submitted && finish_slot(d, 0))
    return -1;
  memset(b, 0, sizeof *b);
  if (!do_draft)
    return 0;
  double select_start = selector_s ? now() : 0;
  const uint32_t *meta = stage_data(d->dflash_topk_meta);
  const uint32_t *cids = stage_data(d->dflash_topk_ids);
  const float *unary = stage_data(d->dflash_topk_vals);
  const uint16_t *proj_h = stage_data(d->dflash_proj_h);
  if (!meta || !cids || !unary || !proj_h) {
    d->broken = 1;
    return fail(d, "unmapped DFlash2 output buffer");
  }
  for (uint32_t s = 0; s < QD_DFLASH_SLOTS; ++s) {
    if (meta[s] >= VOCAB) {
      d->broken = 1;
      return fail(d, "nonfinite DFlash2 draft logits");
    }
  }
  if (d->sampling)
    memcpy(d->dflash_cand_ids, cids, sizeof d->dflash_cand_ids);
  float uniforms[QD_DFLASH_SLOTS] = {0};
  if (d->sampling) {
    for (uint32_t s = 0; s < QD_DFLASH_SLOTS; ++s) {
      // Width hysteresis carries information about unused proposals.
      // Give each block a disjoint range even after early rejection.
      float u = (float)sample_uniform(d->sample.seed, d->sample_cursor * QD_DFLASH_SLOTS + s, 3);
      if (u >= 1.0f)
        u = 0x1.fffffep-1f;
      uniforms[s] = u;
    }
  }
  qd_dflash_select(d->dflash, anchor, cids, unary, QD_DFLASH_TOPK, proj_h, !d->sampling,
                   d->sampling ? d->sample.temperature : 1.0f, uniforms, drafts,
                   d->sampling ? d->dflash_q_probs : NULL, slot_conf);
  if (selector_s)
    *selector_s = now() - select_start;
  return 0;
}

int qd_decoder_speculate(qd_decoder *d, uint32_t first,
                         const uint16_t *first_hidden, uint32_t max_tokens,
                         uint32_t *tokens, uint32_t *drafts, uint32_t *stats) {
  if (!d->mtp && !d->dflash)
    return fail(d, "MTP or DFlash2 is not configured");
  uint16_t (*verified_hidden)[8192] = d->verified_hidden;
  uint16_t *hidden = d->draft_hidden_host;
  if (first_hidden)
    memcpy(hidden, first_hidden, 8192 * 2);
  owed o = {0};
  qd_dflash_block dfb = {0};
  uint32_t n = 0, drafted = 0, last_df_rows = QD_VERIFY_ROWS;
  const int profile = d->dflash && getenv("QUENCH_PROFILE_DRAFT");
  double phase_start[QD_PHASES], t_start = 0, gpu_start = 0;
  struct {
    uint32_t blocks, kept, reencoded;
    double draft_gpu, verify_gpu, select, elapsed;
  } timings[QD_VERIFY_ROWS + 1] = {0};
  if (profile) {
    memcpy(phase_start, d->phases, sizeof phase_start);
    t_start = now();
    gpu_start = d->gpu_seconds;
  }
  uint32_t proposed = 0, accepted = 0, calls = 0, blocks = 0;
  copier *c = &d->copy;
  int stopped = 0;
  d->generated = 0;
  if (max_tokens) {
    tokens[n++] = first;
    stopped = emit_new(d, tokens, 1);
    if (c->gram)
      copy_add(c, tokens[0]);
  }
  while (!stopped && n < max_tokens) {
    uint32_t remaining = max_tokens - n, pending = tokens[n - 1];
    uint32_t head_start = d->head_offset;
    uint32_t guesses[MAX_COPY], count;
    count = remaining - 1 < d->depth ? remaining - 1 : d->depth;
    // Sampling reads every row's logits; a two-row verification keeps only
    // the second's, so verify one row instead.
    if (d->sampling && count == 1)
      count = 0;
    // Drafts copied from the context replace the head's when the last IDs
    // repeat; they are verified like the head's, in one batch.
    uint32_t copied = 0;
    if (c->gram && d->batch) {
      if (c->pause) {
        --c->pause;
      } else {
        uint32_t room = remaining - 1 < c->limit ? remaining - 1 : c->limit;
        copied = copy_propose(c, guesses, room);
        if (copied < 2 && copied < room)
          copied = 0;
      }
    }
    if (copied)
      count = copied;
    // The previous block's rollback and fold (or DFlash2 commit), then this
    // block's drafts. A batched verification of pre_rows tokens is encoded
    // while they run; DFlash2 may then shrink the verified width from the
    // selector's per-slot confidences.
    d->sample_cursor = n;
    int head_pending, encoded = 0;
    double block_start_s = profile ? now() : 0;
    double before_gpu = d->gpu_seconds, selector_s = 0;
    int df_draft = d->dflash && !copied && count > 0;
    uint32_t pre_rows = count + 1;
    if (df_draft && count >= 2 && last_df_rows < pre_rows)
      pre_rows = last_df_rows;
    if (d->dflash) {
      if (dflash_begin(d, &dfb, pending, df_draft, !d->no_overlap,
                       &head_pending))
        return -1;
    } else if (head_begin(d, &o, copied ? 0 : count, pending, hidden,
                          d->batch && !d->no_overlap, &head_pending)) {
      return -1;
    }
    if (head_pending) {
      int status = verify_encode(d, pre_rows);
      if (status < 0) {
        finish_slot(d, 0); // leave no submission pending
        d->broken = 1;
        return -1;
      }
      encoded = !status;
      // On copy blocks all verify tokens are already known: overlap their PLE
      // gather with the in-flight restore + head fold on the GPU.
      if (copied && encoded) {
        uint32_t pre_inputs[MAX_COPY + 1] = {pending};
        memcpy(pre_inputs + 1, guesses, count * sizeof *guesses);
        if (ple_plan(d, pre_inputs, count + 1) || ple_start(d)) {
          stage_discard_slot(1);
          finish_slot(d, 0);
          d->broken = 1;
          return -1;
        }
      }
    }
    float df_conf[QD_DFLASH_SLOTS] = {0};
    if (d->dflash) {
      if (dflash_end(d, &dfb, pending, df_draft, head_pending, guesses,
                     df_conf, profile ? &selector_s : NULL)) {
        if (encoded)
          stage_discard_slot(1);
        ple_finish(d);
        return -1;
      }
      if (df_draft && count >= 2) {
        // Selected by local whole-request trials. Never let a sampled
        // continuation depend on timing or a greedy trial's fitted cost.
        uint32_t opt_rows = qd_plan.slope && !d->sampling
            ? qd_verify_width(df_conf, 3, count + 1, pre_rows, 0, 0.82,
                              qd_plan.slope, 0.020)
            : qd_dflash_choose_rows(df_conf, count + 1, pre_rows, d->sampling);
        last_df_rows = opt_rows;
        count = opt_rows - 1;
        if (encoded && opt_rows != pre_rows) {
          stage_discard_slot(1);
          encoded = 0;
        }
      }
    } else if (head_end(d, &o, copied ? 0 : count, head_pending, guesses)) {
      if (encoded)
        stage_discard_slot(1);
      ple_finish(d);
      return -1;
    }
    double verify_start_gpu = d->gpu_seconds;
    d->overlapped += encoded;
    if (copied)
      ; // only the head's drafts are reported
    else if (drafts)
      for (uint32_t i = 0; i < count; ++i)
        drafts[drafted++] = guesses[i];
    else
      drafted += count;
    uint32_t verified[MAX_COPY + 1], rows = 0, keep = 0;
    uint32_t block_start = d->position;
    if (d->batch) {
      // Verify the pending token and all guesses in one submission, then keep
      // the accepted prefix (speculative_greedy with batch_verify).
      uint32_t inputs[MAX_COPY + 1] = {pending};
      memcpy(inputs + 1, guesses, count * sizeof *guesses);
      uint32_t start = block_start, history[2] = {d->history[0], d->history[1]};
      if (count) {
        const uint16_t *conv = stage_data(d->conv_state);
        if (!conv)
          return fail(d, "unmapped PLE convolution state");
        memcpy(d->ple_checkpoint, conv, sizeof d->ple_checkpoint);
      }
      if (encoded ? verify_commit(d, inputs, count + 1, verified)
                  : trunk_rows(d, inputs, count + 1, 1, verified))
        return -1;
      const uint16_t *rows_out = stage_data(d->residual[d->bank]);
      memcpy(verified_hidden, rows_out, (size_t)(count + 1) * 8192 * 2);
      ++calls;
      if (d->sampling && d->gpu_topk) {
        // Exact Leviathan/Chen rejection sampling against draft q for head /
        // DFlash2 drafts, and direct GPU top-64 draws for bonus / copied rows.
        uint32_t intra[MAX_COPY], intra_n = 0;
        for (uint32_t r = 0; r <= count; ++r) {
          uint32_t np = 0;
          struct candidate *pc = d->candidates;
          double *pp = d->probs;
          if (build_target_dist(d, r, count + 1, intra, intra_n, pc, pp, &np))
            return -1;
          if (r < count && !copied) {
            uint32_t nq =
                d->dflash
                    ? QD_DFLASH_TOPK
                    : *(const uint32_t *)stage_data(d->draft_dist_n[r]);
            const uint32_t *qids =
                d->dflash ? d->dflash_cand_ids + (size_t)r * QD_DFLASH_TOPK
                          : stage_data(d->draft_dist_ids[r]);
            const float *qprobs_f =
                d->dflash ? d->dflash_q_probs + (size_t)r * QD_DFLASH_TOPK
                          : stage_data(d->draft_dist_probs[r]);
            if (nq > 64)
              nq = 64;
            double qprobs[64], qsum = 0.0;
            for (uint32_t j = 0; j < nq; ++j)
              qsum += qprobs[j] = (double)qprobs_f[j];
            if (qsum > 0.0) {
              double inv_q = 1.0 / qsum;
              for (uint32_t j = 0; j < nq; ++j)
                qprobs[j] *= inv_q;
            }
            uint32_t x = guesses[r];
            double qx = 0.0, px = 0.0;
            for (uint32_t j = 0; j < nq; ++j)
              if (qids[j] == x) {
                qx = qprobs[j];
                break;
              }
            for (uint32_t i = 0; i < np; ++i)
              if (pc[i].id == x) {
                px = pp[i];
                break;
              }
            double u_acc = sample_uniform(d->sample.seed, n + r, 1);
            if (qx > 0.0 && (px >= qx || u_acc * qx < px)) {
              verified[r] = x;
              if (is_stop(d, x))
                break;
              if (!(d->seen[x >> 3] & (1u << (x & 7)))) {
                int dup = 0;
                for (uint32_t k = 0; k < intra_n; ++k)
                  if (intra[k] == x)
                    dup = 1;
                if (!dup && intra_n < MAX_COPY)
                  intra[intra_n++] = x;
              }
              continue;
            }
            // Rejected: draw from residual norm(max(0, p - q)).
            double rtotal = 0.0;
            for (uint32_t i = 0; i < np; ++i) {
              double qi = 0.0;
              for (uint32_t j = 0; j < nq; ++j)
                if (qids[j] == pc[i].id) {
                  qi = qprobs[j];
                  break;
                }
              double diff = pp[i] - qi;
              pp[i] = diff > 0.0 ? diff : 0.0;
              rtotal += pp[i];
            }
            double u_res = sample_uniform(d->sample.seed, n + r, 2);
            if (rtotal > 0.0) {
              double u = u_res * rtotal;
              uint32_t pick = pc[np - 1].id;
              for (uint32_t i = 0; i < np; ++i)
                if (pp[i] > 0.0) {
                  pick = pc[i].id;
                  if ((u -= pp[i]) < 0.0)
                    break;
                }
              verified[r] = pick;
              break;
            }
            // Numerically p == q: accept x and continue to the next row.
            verified[r] = x;
            if (is_stop(d, x))
              break;
            if (!(d->seen[x >> 3] & (1u << (x & 7)))) {
              int dup = 0;
              for (uint32_t k = 0; k < intra_n; ++k)
                if (intra[k] == x)
                  dup = 1;
              if (!dup && intra_n < MAX_COPY)
                intra[intra_n++] = x;
            }
            continue;
          } else {
            double u = sample_uniform(d->sample.seed, n + r, 0);
            uint32_t pick = pc[np - 1].id;
            for (uint32_t i = 0; i < np; ++i)
              if ((u -= pp[i]) < 0.0) {
                pick = pc[i].id;
                break;
              }
            verified[r] = pick;
            if (r == count || verified[r] != guesses[r] || is_stop(d, guesses[r]))
              break;
            if (!(d->seen[pick >> 3] & (1u << (pick & 7)))) {
              int dup = 0;
              for (uint32_t k = 0; k < intra_n; ++k)
                if (intra[k] == pick)
                  dup = 1;
              if (!dup && intra_n < MAX_COPY)
                intra[intra_n++] = pick;
            }
          }
        }
      } else if (d->sampling) {
        // Fallback when GPU top-k buffers are unavailable.
        for (uint32_t r = 0; r <= count; ++r) {
          const uint16_t *logits =
              count + 1 >= 3 ? (const uint16_t *)stage_data(d->batch_scores[count + 1]) +
                                   (size_t)r * VOCAB
                             : stage_data(d->scores);
          if (!logits)
            return fail(d, "unmapped vocabulary scores");
          verified[r] = qd_decoder_draw(d, logits, n + r);
          if (r == count || verified[r] != guesses[r] || is_stop(d, guesses[r]))
            break;
          qd_decoder_seen(d, guesses[r]);
        }
      }
      while (keep < count && verified[keep] == guesses[keep] &&
             !is_stop(d, guesses[keep]))
        ++keep;
      if (keep < count && owe_restore(d, &o, start, history, inputs, keep + 1))
        return -1;
      if (d->dflash && o.block.restore_count) {
        dfb.restore_count = o.block.restore_count;
        dfb.restore_position = o.block.restore_position;
        dfb.restore_bank = o.block.restore_bank;
        o.block.restore_count = 0;
      }
      rows = keep + 1;
    }
    // A rejected token never reaches the trunk's KV, recurrent or PLE history.
    for (uint32_t i = 0; !d->batch && i <= count; ++i) {
      uint32_t input = i ? guesses[i - 1] : pending;
      if (trunk_step(d, input, 1, &verified[rows]))
        return -1;
      memcpy(verified_hidden[rows], stage_data(d->residual[d->bank]), 8192 * 2);
      ++rows;
      ++calls;
      if (i == count || verified[i] != guesses[i] || is_stop(d, guesses[i]))
        break;
      ++keep;
    }
    ++blocks;
    proposed += count;
    accepted += keep;
    if (profile && df_draft) {
      uint32_t w = count + 1;
      timings[w].blocks++;
      timings[w].kept += keep;
      timings[w].reencoded += (pre_rows != w);
      timings[w].draft_gpu += verify_start_gpu - before_gpu;
      timings[w].verify_gpu += d->gpu_seconds - verify_start_gpu;
      timings[w].select += selector_s;
      timings[w].elapsed += now() - block_start_s;
    }
    if (d->dflash) {
      if (copied) {
        ++c->blocks;
        c->proposed += copied;
        c->accepted += keep;
        c->misses = keep ? 0 : c->misses + 1;
        if (c->misses >= COPY_MISSES)
          c->misses = 0, c->pause = COPY_PAUSE;
      }
      dfb.commit_position = block_start;
      dfb.commit_rows = keep + 1;
    } else if (copied) {
      // The head drafted nothing, so fold the pending pair and the kept rows.
      ++c->blocks;
      c->proposed += copied;
      c->accepted += keep;
      c->misses = keep ? 0 : c->misses + 1;
      if (c->misses >= COPY_MISSES)
        c->misses = 0, c->pause = COPY_PAUSE;
      uint32_t fold_ids[MAX_COPY + 1] = {pending};
      memcpy(fold_ids + 1, guesses, keep * sizeof *guesses);
      memcpy(d->copy_fold[0], hidden, 8192 * 2);
      memcpy(d->copy_fold[1], verified_hidden[0], (size_t)keep * 8192 * 2);
      if (owe_fold(d, &o, keep + 1, d->copy_fold[0], fold_ids))
        return -1;
    } else if (count) {
      // The first draft append used the actual trunk residual; later ones
      // used the chained draft hidden and are folded again.
      d->head_offset = head_start + 1;
      if (keep && owe_fold(d, &o, keep, verified_hidden[0], guesses))
        return -1;
    } else if (owe_fold(d, &o, 1, hidden, &pending)) {
      return -1;
    }
    for (uint32_t i = 0; i < keep; ++i)
      tokens[n++] = guesses[i];
    tokens[n++] = verified[rows - 1];
    memcpy(hidden, verified_hidden[rows - 1], 8192 * 2);
    stopped = emit_new(d, tokens + n - rows, rows);
    if (c->gram)
      for (uint32_t i = n - rows; i < n; ++i)
        copy_add(c, tokens[i]);
  }
  d->generated = n;
  // Leave the trunk and head/DFlash2 caches synced through all fed rows.
  if (d->dflash) {
    if (d->pending_delta) {
      dfb.flush_delta = d->pending_delta;
      dfb.flush_bank = d->bank;
      d->pending_delta = 0;
    }
    int sub = 0;
    if (dflash_begin(d, &dfb, 0, 0, 0, &sub) ||
        dflash_end(d, &dfb, 0, 0, sub, NULL, NULL, NULL))
      return -1;
  } else {
    if (d->pending_delta) {
      o.block.flush_delta = d->pending_delta;
      o.block.flush_bank = d->bank;
      d->pending_delta = 0;
    }
    if (head_submission(d, &o, 0, 0, NULL, NULL))
      return -1;
  }
  if (profile) {
    fprintf(stderr, "dflash tokens=%u blocks=%u wall_ms=%.3f gpu_ms=%.3f "
                    "phase_ms=", n, blocks, (now() - t_start) * 1e3,
            (d->gpu_seconds - gpu_start) * 1e3);
    for (uint32_t i = 0; i < QD_PHASES; ++i)
      fprintf(stderr, "%s%.3f", i ? "," : "", (d->phases[i] - phase_start[i]) * 1e3);
    fputc('\n', stderr);
    for (uint32_t w = 1; w <= QD_VERIFY_ROWS; ++w) {
      if (!timings[w].blocks)
        continue;
      fprintf(stderr, "dflash rows=%u blocks=%u kept=%u changed=%u "
                      "draft_gpu_ms=%.3f verify_gpu_ms=%.3f selector_ms=%.3f block_ms=%.3f\n",
              w, timings[w].blocks, timings[w].kept, timings[w].reencoded,
              timings[w].draft_gpu * 1e3, timings[w].verify_gpu * 1e3,
              timings[w].select * 1e3, timings[w].elapsed * 1e3);
    }
  }
  stats[0] = proposed;
  stats[1] = accepted;
  stats[2] = calls;
  stats[3] = blocks;
  stats[4] = drafted;
  return 0;
}
