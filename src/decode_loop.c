// Native one-row decode loop: PLE rows, graph replay and greedy argmax in C.
//
// Encoding a Metal op (argument table and parameter buffer) is the costly
// part of a submission. Each graph variant, keyed by recurrent bank and
// block-index update, is encoded once and saved. Later tokens rebuild the
// cheap qd_op list, check that its structure matches the saved variant, patch
// the parameters that differ, and replay it.
#include "decode_graph.h"

#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <time.h>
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
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot,
                          uint32_t value);
int stage_replay_saved(uint32_t index);
int stage_pread_gather(const int32_t *fds, const uint64_t *offsets,
                       const uint32_t *sizes, const uint64_t *targets,
                       uint32_t count, void *dst);

enum {
  MAX_OPS = 2048,
  VARIANTS = 4,
  HEADS = 16,   // n-gram heads; the first PLE_PAIRS hash token pairs
  PLE_PAIRS = 8,
  ROW = 80,     // packed PLE row: 64 code bytes, 8 scale bytes, 8 bias bytes
  MAX_SHARDS = 256,
  VOCAB = 248320,
};

typedef struct {
  int saved; // stage_save_range index, or -1
  uint32_t count;
  qd_op *ops; // params as last patched
  uint8_t *plan;
} variant;

struct qd_decoder {
  qd_model *model;
  uint32_t ids, positions, token, packed;
  uint32_t position, bank, history[2];
  // PLE n-gram tables.
  uint64_t eos, multipliers[3], sizes[HEADS], offsets[HEADS];
  uint32_t shards;
  int32_t fds[MAX_SHARDS][3];
  uint64_t starts[MAX_SHARDS][3], stops[MAX_SHARDS];
  uint32_t strides[MAX_SHARDS][3];
  int ple_ready;
  // This step's row reads.
  int32_t piece_fds[3 * HEADS];
  uint64_t piece_offsets[3 * HEADS], piece_targets[3 * HEADS];
  uint32_t piece_sizes[3 * HEADS], pieces;
  int first[HEADS]; // first head that reads the same row
  dispatch_group_t group;
  int reading;
  volatile int read_status;
  int broken; // a submission failed; GPU state may be partial
  qd_op *ops;
  variant variants[VARIANTS];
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
    d->variants[i].saved = -1;
  if (!d->ops || !d->group || qd_binding(m, "io.ids", &d->ids) ||
      qd_binding(m, "io.positions", &d->positions) ||
      qd_binding(m, "vocab.token", &d->token) ||
      qd_binding(m, "ple.packed", &d->packed)) {
    qd_decoder_free(d);
    return NULL;
  }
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
  for (uint32_t s = 0; s < shards; ++s) {
    uint32_t width = 0;
    for (uint32_t j = 0; j < 3; ++j) {
      d->fds[s][j] = fds[3 * s + j];
      d->starts[s][j] = starts[3 * s + j];
      d->strides[s][j] = strides[3 * s + j];
      width += strides[3 * s + j];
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
  d->history[0] = older;
  d->history[1] = last;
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

// NGramRows.indices for one token: the file pieces of its unique rows.
static int ple_plan(qd_decoder *d, uint32_t token) {
  uint64_t older = d->history[0], last = d->history[1];
  // An EOS belongs to its preceding segment.
  if (last == d->eos)
    older = d->eos;
  uint64_t mixed = (token * d->multipliers[0]) ^ (last * d->multipliers[1]);
  uint64_t triple = mixed ^ (older * d->multipliers[2]);
  uint64_t rows[HEADS];
  d->pieces = 0;
  for (uint32_t h = 0; h < HEADS; ++h) {
    uint64_t index = d->offsets[h] + (h < PLE_PAIRS ? mixed : triple) % d->sizes[h];
    rows[h] = index;
    d->first[h] = (int)h;
    for (uint32_t g = 0; g < h; ++g)
      if (rows[g] == index) {
        d->first[h] = (int)g;
        break;
      }
    if (d->first[h] != (int)h)
      continue;
    uint32_t shard = 0;
    while (shard < d->shards && index >= d->stops[shard])
      ++shard;
    if (shard == d->shards)
      return fail(d, "invalid global PLE row");
    uint64_t row = index - (shard ? d->stops[shard - 1] : 0);
    uint64_t at = (uint64_t)h * ROW;
    for (uint32_t j = 0; j < 3; ++j) {
      uint32_t k = d->pieces++;
      d->piece_fds[k] = d->fds[shard][j];
      d->piece_offsets[k] = d->starts[shard][j] + row * d->strides[shard][j];
      d->piece_sizes[k] = d->strides[shard][j];
      d->piece_targets[k] = at;
      at += d->strides[shard][j];
    }
  }
  return 0;
}

// Read the planned rows on a background queue while the graph is encoded.
static int ple_start(qd_decoder *d) {
  uint8_t *packed = stage_data(d->packed);
  if (!packed)
    return fail(d, "unmapped PLE row buffer");
  d->reading = 1;
  d->read_status = 0;
  dispatch_group_async(d->group,
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                         d->read_status = stage_pread_gather(
                             d->piece_fds, d->piece_offsets, d->piece_sizes,
                             d->piece_targets, d->pieces, packed);
                       });
  return 0;
}

// Wait for the rows and fill repeated heads. Returns nonzero on a short read.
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
  uint8_t *packed = stage_data(d->packed);
  for (uint32_t h = 0; h < HEADS; ++h)
    if (d->first[h] != (int)h)
      memcpy(packed + h * ROW, packed + d->first[h] * ROW, ROW);
  return 0;
}

static int same_shape(const qd_op *a, const qd_op *b) {
  return a->kernel == b->kernel && a->count == b->count &&
         a->width == b->width &&
         !memcmp(a->groups, b->groups, sizeof a->groups) &&
         !memcmp(a->buffers, b->buffers, a->count * sizeof *a->buffers);
}

// Encode ops once into a saved range, or patch the saved range to match ops.
static int prepare_variant(qd_decoder *d, variant *v, const qd_op *ops,
                           uint32_t count) {
  if (v->saved < 0) {
    if (stage_op_count())
      return fail(d, "the device has pending ops");
    v->ops = malloc(count * sizeof *ops);
    v->plan = malloc(count);
    if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan))
      return fail(d, "cannot plan the decode graph");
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
    v->saved = stage_save_range(0, count);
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

int qd_decoder_step(qd_decoder *d, uint32_t token, uint32_t *next) {
  d->error[0] = 0;
  if (d->broken)
    return fail(d, "an earlier decode step failed");
  if (!d->ple_ready)
    return fail(d, "PLE tables are not set");
  if (token >= VOCAB)
    return fail(d, "token outside the vocabulary");
  double t0 = now();
  // The rows depend only on the token and its history; read them while the
  // graph is built and encoded, and wait just before the commit.
  if (ple_plan(d, token) || ple_start(d))
    return -1;
  uint32_t count;
  if (qd_build(d->model, d->position, d->bank, d->ops, MAX_OPS, &count)) {
    fail(d, qd_error(d->model));
    goto abandon;
  }
  uint32_t update = 0;
  for (uint32_t i = 0; i < count && !update; ++i)
    update = !strcmp(d->ops[i].kernel, "pool_index");
  variant *v = &d->variants[2 * d->bank + update];
  uint32_t *ids = stage_data(d->ids);
  int32_t *positions = stage_data(d->positions);
  if (!ids || !positions) {
    fail(d, "unmapped input buffer");
    goto abandon;
  }
  ids[0] = token;
  positions[0] = (int32_t)d->position;
  double t1 = now();
  if (prepare_variant(d, v, d->ops, count))
    goto abandon;
  double t2 = now();
  if (stage_replay_saved((uint32_t)v->saved)) {
    fail(d, "cannot replay the decode graph");
    goto abandon;
  }
  double seconds = stage_run_mask_then(0, count, v->plan, ple_finish, d);
  stage_truncate_ops(0);
  if (!(seconds > 0)) {
    if (d->reading || d->read_status) {
      // Nothing was committed.
      ple_finish(d);
      if (!d->error[0])
        fail(d, "cannot submit the decode graph");
      return -1;
    }
    d->broken = 1;
    return fail(d, "Metal dispatch failed");
  }
  d->gpu_seconds += stage_gpu_seconds();
  d->phases[0] += t1 - t0;
  d->phases[1] += t2 - t1;
  for (uint32_t i = 0; i < 5; ++i)
    d->phases[2 + i] += stage_phase_seconds(i);
  d->history[0] = d->history[1];
  d->history[1] = token;
  d->position += 1;
  d->bank = 1 - d->bank;
  uint32_t winner = *(const uint32_t *)stage_data(d->token);
  // The argmax reports the vocabulary size for nonfinite logits; the state
  // has advanced, so the session cannot continue.
  if (winner >= VOCAB) {
    d->broken = 1;
    return fail(d, "nonfinite vocabulary logits");
  }
  *next = winner;
  return 0;
abandon:
  ple_finish(d);
  return -1;
}

int qd_decoder_run(qd_decoder *d, uint32_t token, uint32_t count,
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
