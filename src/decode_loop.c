// Native one-row decode and MTP loops: PLE rows, graph replay and greedy
// argmax in C.
//
// Encoding a Metal op (argument table and parameter buffer) is the costly
// part of a submission. Each graph variant (same kernels, buffers and
// threadgroups) is encoded once and saved. Later submissions rebuild the
// cheap qd_op list, find the saved variant with the same structure, patch the
// parameters that differ, and replay it.
#include "decode_loop_internal.h"
#include "int8_direct.h"

int qd_dl_fail(qd_decoder *d, const char *message) {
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
#ifdef __APPLE__
  d->group = dispatch_group_create();
#endif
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
  if (!d->ops ||
#ifdef __APPLE__
      !d->group ||
#endif
      !d->piece_fds || !d->piece_srcs ||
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
#ifdef __APPLE__
  // Times every pass with precise timestamps, which slow it down.
  if (getenv("QUENCH_TRACE_VERIFY") && !stage_profiling())
    stage_profile_dispatches(1);
#endif
  return d;
}

void qd_decoder_free(qd_decoder *d) {
  if (!d)
    return;
#ifdef __APPLE__
  // A failed step may have left a row read running. It uses the arrays below
  // and the stage buffers, which the caller unmaps after this.
  if (d->group)
    dispatch_group_wait(d->group, DISPATCH_TIME_FOREVER);
#endif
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
#ifdef __APPLE__
  if (d->group)
    dispatch_release(d->group);
#endif
  free(d);
}

int qd_decoder_ple(qd_decoder *d, uint64_t eos, const uint64_t *multipliers,
                   const uint64_t *sizes, const uint64_t *offsets,
                   uint32_t shards, const int32_t *fds, const uint64_t *starts,
                   const uint32_t *strides, const uint64_t *rows) {
  if (!shards || shards > MAX_SHARDS)
    return qd_dl_fail(d, "invalid PLE shard count");
  if (eos >= VOCAB)
    return qd_dl_fail(d, "invalid PLE end token");
  if (!qd_ple_multipliers_valid(multipliers, VOCAB))
    return qd_dl_fail(d, "invalid PLE hash multipliers");
  uint64_t required = qd_ple_end(sizes, offsets);
  if (!required)
    return qd_dl_fail(d, "invalid PLE head ranges");
  // Validate the complete replacement before changing a working reader.
  uint64_t stop = 0;
  // Whole rows (GGUF), or codes with scales and biases of 8 bytes (per 32
  // values) or 4 (per 64), the same in every table.
  uint32_t side = strides[1], row = qd_model_ple_row(d->model);
  uint32_t codes = row == QD_PLE_ROW_Q4 ? 64 : row, fields = row == QD_PLE_ROW_Q4 ? 3 : 1;
  if (fields == 3 && side != 8 && side != 4)
    return qd_dl_fail(d, "invalid PLE piece extent");
  for (uint32_t s = 0; s < shards; ++s) {
    if (!rows[s] || ckd_add(&stop, stop, rows[s]))
      return qd_dl_fail(d, "invalid PLE row count");
    for (uint32_t j = 0; j < fields; ++j) {
      uint32_t i = 3 * s + j;
      uint64_t extent;
      if (strides[i] != (j ? side : codes) ||
          ckd_mul(&extent, rows[s], strides[i]) ||
          ckd_add(&extent, extent, starts[i]))
        return qd_dl_fail(d, "invalid PLE piece extent");
    }
  }
  if (stop < required)
    return qd_dl_fail(d, "PLE tables do not cover the head ranges");
  d->eos = eos;
  memcpy(d->multipliers, multipliers, sizeof d->multipliers);
  memcpy(d->sizes, sizes, sizeof d->sizes);
  memcpy(d->offsets, offsets, sizeof d->offsets);
  stop = 0;
  d->shards = shards;
  d->ple_fields = fields;
  d->ple_spread = fields == 3 && side == 4;
  d->ple_mapped = 1;
  for (uint32_t s = 0; s < shards; ++s) {
    for (uint32_t j = 0; j < fields; ++j) {
      d->fds[s][j] = fds[3 * s + j];
      d->starts[s][j] = starts[3 * s + j];
      d->strides[s][j] = strides[3 * s + j];
      d->shard_base[s][j] = stage_map_ple_fd(d->fds[s][j], &d->shard_limit[s][j]);
      uint64_t end = d->starts[s][j] + rows[s] * d->strides[s][j];
      if (!d->shard_base[s][j] || end > d->shard_limit[s][j])
        d->ple_mapped = 0;
    }
    stop += rows[s];
    d->stops[s] = stop;
  }
  d->ple_ready = 1;
  return 0;
}

int qd_decoder_start(qd_decoder *d, uint32_t position, uint32_t bank,
                     uint32_t older, uint32_t last) {
  if (bank > 1)
    return qd_dl_fail(d, "invalid bank");
  if (position > qd_model_capacity(d->model))
    return qd_dl_fail(d, "position beyond cache capacity");
  if (older >= VOCAB || last >= VOCAB)
    return qd_dl_fail(d, "invalid PLE token history");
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
int qd_dl_visual_rows(qd_decoder *d, uint32_t *ids, uint32_t rows) {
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

void qd_dl_advance_history(qd_decoder *d, uint32_t history[2],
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
    return qd_dl_fail(d, "more PLE rows than the largest chunk");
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
        return qd_dl_fail(d, "invalid global PLE row");
      uint64_t row = index - (shard ? d->stops[shard - 1] : 0);
      uint64_t at = (uint64_t)(r * HEADS + h) * qd_model_ple_row(d->model);
      static const uint32_t field[3] = {0, 64, 72}; // codes or the whole row, scales, biases
      for (uint32_t j = 0; j < d->ple_fields; ++j) {
        uint32_t k = d->pieces++;
        uint64_t off = d->starts[shard][j] + row * d->strides[shard][j];
        d->piece_fds[k] = d->fds[shard][j];
        d->piece_offsets[k] = off;
        if (d->ple_mapped)
          d->piece_srcs[k] = d->shard_base[shard][j] + off;
        d->piece_sizes[k] = d->strides[shard][j];
        d->piece_targets[k] = at + field[j];
      }
    }
    older = last;
    last = token;
  }
  return 0;
}

int qd_dl_ple_plan(qd_decoder *d, const uint32_t *tokens, uint32_t rows) {
  return ple_plan_from(d, d->history, tokens, rows);
}

// Read the planned rows into `packed_handle` on a background queue.
static int ple_start_into(qd_decoder *d, uint32_t packed_handle) {
  uint8_t *packed = stage_data(packed_handle);
  if (!packed)
    return qd_dl_fail(d, "unmapped PLE row buffer");
  d->reading = 1;
  d->read_status = 0;
#ifdef __APPLE__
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
                         if (!d->read_status && d->ple_spread)
                           qd_ple_spread(packed, d->pieces / 3);
                       });
#else
  d->read_status =
      d->ple_mapped
          ? stage_ple_gather_mapped(d->piece_srcs, d->piece_sizes,
                                    d->piece_targets, d->pieces, packed)
          : stage_pread_gather(d->piece_fds, d->piece_offsets, d->piece_sizes,
                               d->piece_targets, d->pieces, packed);
  if (!d->read_status && d->ple_spread)
    qd_ple_spread(packed, d->pieces / 3);
#endif
  return 0;
}

// Read the planned rows on a background queue while the graph is encoded.
int qd_dl_ple_start(qd_decoder *d) { return ple_start_into(d, d->packed); }

// Wait for the rows. Returns nonzero on a short read.
int qd_dl_ple_finish(void *context) {
  qd_decoder *d = context;
  if (!d->reading)
    return 0;
  double t = qd_dl_now();
#ifdef __APPLE__
  dispatch_group_wait(d->group, DISPATCH_TIME_FOREVER);
#endif
  d->reading = 0;
  d->phases[QD_PHASES - 1] += qd_dl_now() - t;
  if (d->read_status)
    return qd_dl_fail(d, "incomplete PLE checkpoint row");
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
      return qd_dl_fail(d, "the device has pending ops");
    free(v->ops);
    free(v->plan);
    v->ops = malloc(count * sizeof *ops);
    v->plan = malloc(count);
    if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan))
      return qd_dl_fail(d, "cannot plan the decode graph");
    if (qd_check_ops(d->model, ops, count))
      return qd_dl_fail(d, qd_error(d->model));
    for (uint32_t i = 0; i < count; ++i) {
      const qd_signature *sig = qd_lookup(ops[i].kernel);
      if (!sig || sig->count != ops[i].count)
        return qd_dl_fail(d, "unknown kernel in the decode graph");
      uint32_t reads = ((1u << ops[i].count) - 1) & ~(uint32_t)sig->writes;
      if (stage_op_with_read_mask(ops[i].kernel, ops[i].buffers, ops[i].count,
                                  ops[i].params, ops[i].groups[0],
                                  ops[i].groups[1], ops[i].groups[2],
                                  ops[i].width, reads)) {
        stage_truncate_ops(0);
        return qd_dl_fail(d, "cannot encode the decode graph");
      }
    }
    if (v->reuse >= 0 && !stage_resave_range((uint32_t)v->reuse, 0, count))
      v->saved = v->reuse;
    else
      v->saved = v->reuse >= 0 ? -1 : stage_save_range(0, count);
    stage_truncate_ops(0);
    if (v->saved < 0)
      return qd_dl_fail(d, "cannot save the decode graph");
    memcpy(v->ops, ops, count * sizeof *ops);
    v->count = count;
    return 0;
  }
  if (v->count != count)
    return qd_dl_fail(d, "decode graph changed shape");
  for (uint32_t i = 0; i < count; ++i) {
    if (!same_shape(&v->ops[i], &ops[i]))
      return qd_dl_fail(d, "decode graph changed shape");
    for (uint32_t s = 0; s < 8; ++s)
      if (v->ops[i].params[s] != ops[i].params[s]) {
        if (stage_patch_saved_u32((uint32_t)v->saved, i, s, ops[i].params[s]))
          return qd_dl_fail(d, "cannot patch the decode graph");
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
variant *qd_dl_find_variant(qd_decoder *d, const qd_op *ops, uint32_t count,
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
    qd_dl_fail(d, "cannot evict a graph variant while a submission is pending");
    return NULL;
  }
  if (!oldest) {
    qd_dl_fail(d, "too many decode graph variants");
    return NULL;
  }
  oldest->reuse = oldest->saved;
  oldest->saved = -1;
  oldest->key = key;
  oldest->used = d->tick;
  ++d->evictions;
  return oldest;
}

// Patch the saved variants of d->ops' segments, each starting at starts[i],
// and join their barrier plans in d->plan, with a barrier between segments.
// used receives the variants, for qd_dl_encode or a run. Unless
// d->in_flight_count is zero, only saved variants that the pending head
// submission does not use may be patched; otherwise return 1 and change
// nothing that the GPU reads.
int qd_dl_replay_segments(qd_decoder *d, const uint32_t *starts,
                           uint32_t segments, uint32_t count, variant **used,
                           int skip_first_barrier) {
  if (!segments || segments > SEGMENTS)
    return qd_dl_fail(d, "invalid graph segments");
  for (uint32_t s = 0; s < segments; ++s) {
    uint32_t begin = starts[s], end = s + 1 < segments ? starts[s + 1] : count;
    int wait = 0;
    variant *v = qd_dl_find_variant(d, d->ops + begin, end - begin, used, s, &wait);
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
        return qd_dl_fail(d, "repeated graph segment in one submission");
    // A new variant is saved before the next segment looks for its own.
    if (prepare_variant(d, v, d->ops + begin, end - begin))
      return -1;
    used[s] = v;
  }
  for (uint32_t s = 0; s < segments; ++s) {
    memcpy(d->plan + starts[s], used[s]->plan, used[s]->count);
    if (s && !(s == 1 && skip_first_barrier))
      d->plan[starts[s]] = 1;
  }
  return 0;
}

static void saved_handles(variant *const *used, uint32_t segments,
                          uint32_t handles[SEGMENTS]) {
  for (uint32_t s = 0; s < segments; ++s)
    handles[s] = (uint32_t)used[s]->saved;
}

// Encode the variants of qd_dl_replay_segments into slot.
int qd_dl_encode(qd_decoder *d, uint32_t slot, variant *const *used,
                 uint32_t segments) {
  uint32_t handles[SEGMENTS];
  saved_handles(used, segments, handles);
  return stage_encode_saved_list(slot, handles, segments, d->plan);
}

static int run_saved(qd_decoder *d, variant **used, uint32_t segments,
                     int (*ready)(void *), double built) {
  double patched = qd_dl_now();
  uint32_t handles[SEGMENTS];
  saved_handles(used, segments, handles);
  double seconds = stage_run_saved_list(handles, segments, d->plan, ready, d);
  if (seconds > 0) {
    double wait_s = stage_phase_seconds(3) + stage_gpu_seconds() +
                    stage_phase_seconds(4);
    d->last_wait_s = wait_s > 0 ? wait_s : 0;
  } else {
    d->last_wait_s = 0;
  }
  if (!(seconds > 0)) {
    // A short row read abandons the encoded command buffer uncommitted; that
    // path is untested, so any failed submission ends the session.
    if (ready)
      ready(d);
    d->broken = 1;
    if (!d->error[0])
      qd_dl_fail(d, "Metal dispatch failed");
    return -2;
  }
  d->gpu_seconds += stage_gpu_seconds();
  d->phases[1] += patched - built;
  for (uint32_t i = 0; i < 5; ++i)
    d->phases[2 + i] += stage_phase_seconds(i);
  return 0;
}

// Run d->ops as one submission. ready(d) runs between encoding and commit. A
// failed run ends the session.
int qd_dl_submit_segments(qd_decoder *d, const uint32_t *starts,
                           uint32_t segments, uint32_t count,
                           int (*ready)(void *), double built,
                           int skip_first_barrier) {
  variant *used[SEGMENTS];
  if (qd_dl_replay_segments(d, starts, segments, count, used, skip_first_barrier))
    return -1;
  return run_saved(d, used, segments, ready, built);
}

void qd_decoder_kv_store(qd_decoder *d, q4_kv_store *store, uint32_t layers) {
  d->kv_store = store;
  d->kv_schedule.capacity = layers;
  d->kv_schedule.splits = d->kv_splits;
  qd_model_kv_schedule(d->model, &d->kv_schedule);
}

// With one shared layer buffer, finish the append and all selector bands
// before the CPU swaps the selected history in. The next range consumes
// these rows before its final append can overwrite them.
static int submit_backed(qd_decoder *d, uint32_t count, int (*ready)(void *),
                         double built) {
  const qd_kv_schedule *s = &d->kv_schedule;
  uint32_t begin = 0;
  if (!s->count || s->count != s->capacity)
    goto failed;
  for (uint32_t i = 0; i <= s->count; ++i) {
    const qd_kv_split *p = i < s->count ? &s->splits[i] : NULL;
    uint32_t end = p ? p->end : count;
    if (!p && begin == end)
      break; // the final layer only appended on this prefill chunk
    if (end <= begin || end > count)
      goto failed;
    int wait = 0;
    variant *v = qd_dl_find_variant(d, d->ops + begin, end - begin, NULL, 0, &wait);
    if (!v || prepare_variant(d, v, d->ops + begin, end - begin))
      goto failed;
    memcpy(d->plan, v->plan, v->count);
    if (run_saved(d, &v, 1, ready, built))
      return -2;
    ready = NULL;
    if (!p)
      break;
    uint16_t *k = stage_data(p->keys), *vdata = stage_data(p->values);
    if (end == count) {
      if (i + 1 != s->count || q4_kv_append(d->kv_store, i, s->start, s->rows, k, vdata))
        goto failed;
    } else {
      const uint32_t *picks = p->picks == UINT32_MAX ? NULL : stage_data(p->picks);
      if ((!picks && p->picks != UINT32_MAX) ||
          q4_kv_step(d->kv_store, i, s->start, s->rows, picks, k, vdata))
        goto failed;
    }
    begin = end;
    built = qd_dl_now();
  }
  return 0;

failed:
  if (ready)
    ready(d);
  d->broken = 1;
  return d->error[0] ? -1 : qd_dl_fail(d, "Qwen4 KV backing transfer failed");
}

static int submit(qd_decoder *d, uint32_t count, int (*ready)(void *),
                  double built) {
  if (d->kv_store)
    return submit_backed(d, count, ready, built);
  const uint32_t start = 0;
  return qd_dl_submit_segments(d, &start, 1, count, ready, built, 0);
}

// Append rows (1-4) trunk tokens. verify writes row r's greedy ID to
// vocab.row_token.<r> (NativeTarget.verify) and, for more than one row, keeps
// each row's state for restore_prefix. The PLE history advances by all rows.
int qd_dl_trunk_rows(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                      int verify, uint32_t *next) {
  d->error[0] = 0;
  if (d->broken)
    return qd_dl_fail(d, "an earlier decode step failed");
  if (!d->ple_ready)
    return qd_dl_fail(d, "PLE tables are not set");
  for (uint32_t r = 0; r < rows; ++r)
    if (tokens[r] >= VOCAB)
      return qd_dl_fail(d, "token outside the vocabulary");
  double t0 = qd_dl_now();
  // The rows depend only on the tokens and their history; read them while
  // the graph is built and encoded, and wait just before the commit.
  if (qd_dl_ple_plan(d, tokens, rows) || qd_dl_ple_start(d))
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
    qd_dl_fail(d, status ? qd_error(d->model) : "unmapped input buffer");
    qd_dl_ple_finish(d);
    return -1;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    ids[r] = tokens[r];
    positions[r] = (int32_t)qv_position(d->vision, d->position + r);
  }
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  status = submit(d, count, qd_dl_ple_finish, t1);
  if (status) {
    if (status == -1)
      qd_dl_ple_finish(d);
    return -1;
  }
  // A later submission (including DFlash/MTP commit) replaces the stamp buffer.
  if (verify && stage_profiling() && getenv("QUENCH_TRACE_VERIFY")) {
    uint32_t stamps = stage_stamp_count();
    for (uint32_t k = 0; k + 1 < stamps; ++k) {
      uint32_t op = stage_stamp_op(k), end = stage_stamp_op(k + 1);
      fprintf(stderr, "verify\t%u\t%u\t%u\t%.9f\t", d->position, rows, op,
              stage_stamp_seconds(k + 1) - stage_stamp_seconds(k));
      // Kernels without a barrier between them share an interval.
      for (uint32_t i = op; i < end && i < count; ++i)
        fprintf(stderr, "%s%s", i > op ? "+" : "", d->ops[i].kernel);
      fputc('\n', stderr);
    }
  }
  return qd_dl_trunk_advance(d, tokens, rows, verify, next);
}

// After a trunk submission of rows tokens: advance the history, position and
// bank, and read each row's greedy ID.
int qd_dl_trunk_advance(qd_decoder *d, const uint32_t *tokens, uint32_t rows,
                        int verify, uint32_t *next) {
  qd_dl_advance_history(d, d->history, tokens, rows);
  d->position += rows;
  d->bank = 1 - d->bank;
  if (verify)
    d->pending_delta = 0;
  // The argmax reports the vocabulary size for nonfinite logits; the state
  // has advanced, so the session cannot continue.
  if (verify && qd_model_has_fast_decode(d->model) && d->has_topk_meta) {
    const uint32_t *meta = stage_data(d->topk_meta);
    if (!meta) {
      d->broken = 1;
      return qd_dl_fail(d, "unmapped top-k metadata");
    }
    for (uint32_t r = 0; r < rows; ++r) {
      next[r] = meta[r];
      if (next[r] >= VOCAB) {
        d->broken = 1;
        return qd_dl_fail(d, "nonfinite vocabulary logits");
      }
    }
    return 0;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    uint32_t out = !verify ? d->token : r ? d->row_tokens[r] : d->row_token;
    next[r] = *(const uint32_t *)stage_data(out);
    if (next[r] >= VOCAB) {
      d->broken = 1;
      return qd_dl_fail(d, "nonfinite vocabulary logits");
    }
  }
  return 0;
}

int qd_dl_trunk_step(qd_decoder *d, uint32_t token, int verify,
                      uint32_t *next) {
  return qd_dl_trunk_rows(d, &token, 1, verify, next);
}

int qd_decoder_step(qd_decoder *d, uint32_t token, uint32_t *next) {
  return qd_dl_trunk_step(d, token, 0, next);
}

// qd_decoder_run one step after another (with dispatch timestamps on).
int qd_dl_run_serial(qd_decoder *d, uint32_t token, uint32_t count,
                     uint32_t *out, double *seconds) {
  for (uint32_t i = 0; i < count; ++i) {
    double start = qd_dl_now();
    if (qd_decoder_step(d, token, &out[i]))
      return -1;
    token = out[i];
    if (seconds)
      seconds[i] = qd_dl_now() - start;
  }
  return 0;
}

// MTP: the checkpoint draft head with single-row verification
// (native_mtp.speculative_greedy without batch_verify).

int qd_decoder_mtp(qd_decoder *d, uint32_t depth, uint32_t vocab_limit,
                   uint32_t head_offset, int batch) {
  if (!depth || depth > MAX_DEPTH || !vocab_limit || vocab_limit > VOCAB)
    return qd_dl_fail(d, "unsupported draft depth or vocabulary");
  qd_model *m = d->model;
  if (qd_binding(m, "mtp.ids", &d->head_ids) ||
      qd_binding(m, "mtp.hidden", &d->head_hidden) ||
      qd_binding(m, "mtp.positions", &d->head_positions) ||
      qd_binding(m, "vocab.row_token.0", &d->row_token))
    return qd_dl_fail(d, qd_error(m));
  if (batch) {
    char name[32];
    for (uint32_t j = 0; j < QD_VERIFY_ROWS; ++j) {
      snprintf(name, sizeof name, "vocab.row_token.%u", j);
      if (qd_binding(m, name, &d->row_tokens[j]))
        return qd_dl_fail(d, qd_error(m));
    }
    if (qd_binding(m, "ple.conv_state", &d->conv_state))
      return qd_dl_fail(d, qd_error(m));
    d->has_topk_meta = !qd_binding(m, "vocab.topk_meta", &d->topk_meta);
  }
  char name[40];
  for (uint32_t i = 0; i < MAX_DEPTH; ++i) {
    snprintf(name, sizeof name, "mtp.draft.positions.%u", i);
    if (qd_binding(m, name, &d->draft_positions[i]))
      return qd_dl_fail(d, qd_error(m));
    snprintf(name, sizeof name, "mtp.draft.token.%u", i);
    if (qd_binding(m, name, &d->draft_token[i]))
      return qd_dl_fail(d, qd_error(m));
  }
  if (qd_binding(m, "mtp.draft.ids.0", &d->draft_ids) ||
      qd_binding(m, "mtp.draft.hidden.0", &d->draft_hidden))
    return qd_dl_fail(d, qd_error(m));
  d->batch = batch;
  d->mtp = 1;
  d->depth = depth;
  d->vocab_limit = vocab_limit;
  d->head_offset = head_offset;
  return 0;
}

int qd_decoder_dflash(qd_decoder *d, const qd_dflash *df, uint32_t max_rows) {
  if (max_rows && (max_rows < 3 || max_rows > QD_DFLASH_BLOCK))
    return qd_dl_fail(d, "DFlash2 verification needs 3-8 rows");
  if (!df)
    return qd_dl_fail(d, "missing DFlash2 model");
  qd_model *m = d->model;
  if (!qd_model_has_dflash(m))
    return qd_dl_fail(d, "model is not prepared for DFlash2");
  char name[32];
  for (uint32_t j = 0; j < QD_VERIFY_ROWS; ++j) {
    snprintf(name, sizeof name, "vocab.row_token.%u", j);
    if (qd_binding(m, name, &d->row_tokens[j]))
      return qd_dl_fail(d, qd_error(m));
  }
  d->row_token = d->row_tokens[0];
  if (qd_binding(m, "ple.conv_state", &d->conv_state) ||
      qd_binding(m, "dflash.ids", &d->dflash_ids) ||
      qd_binding(m, "dflash.proj_h", &d->dflash_proj_h) ||
      qd_binding(m, "dflash.topk_vals", &d->dflash_topk_vals) ||
      qd_binding(m, "dflash.topk_ids", &d->dflash_topk_ids) ||
      qd_binding(m, "dflash.topk_meta", &d->dflash_topk_meta))
    return qd_dl_fail(d, qd_error(m));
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

// Append rows tokens with the prefill kernels and no vocabulary head. The
// rows' final hidden states stay in io.mixed for qd_dl_row_picks.
int qd_dl_chunk_rows(qd_decoder *d, const uint32_t *tokens, uint32_t rows) {
  double t0 = qd_dl_now();
  if (qd_dl_ple_plan(d, tokens, rows) || qd_dl_ple_start(d))
    return -1;
  uint32_t count;
  int status = qd_build_prefill(d->model, d->position, d->bank, rows, 0, d->ops,
                                MAX_OPS, &count);
  uint32_t *ids = stage_data(d->ids);
  int32_t *positions = stage_data(d->positions);
  if (status || !ids || !positions) {
    qd_dl_fail(d, status ? qd_error(d->model) : "unmapped input buffer");
    qd_dl_ple_finish(d);
    return -1;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    ids[r] = tokens[r];
    positions[r] = (int32_t)qv_position(d->vision, d->position + r);
  }
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  status = submit(d, count, qd_dl_ple_finish, t1);
  if (status) {
    if (status == -1)
      qd_dl_ple_finish(d);
    return -1;
  }
  qd_dl_advance_history(d, d->history, tokens, rows);
  d->position += rows;
  d->bank = 1 - d->bank;
  return 0;
}

// Score rows row..row+7 of the last chunk. Results land where an eight-row
// verification leaves them.
int qd_dl_row_picks(qd_decoder *d, uint32_t row) {
  double t0 = qd_dl_now();
  uint32_t count;
  if (qd_build_row_picks(d->model, row, d->ops, MAX_OPS, &count))
    return qd_dl_fail(d, qd_error(d->model));
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  return submit(d, count, NULL, t1);
}

static int dflash_commit_chunk(qd_decoder *d, uint32_t position, uint32_t rows) {
  double t0 = qd_dl_now();
  uint32_t count;
  if (qd_build_dflash_commit(d->model, position, rows, d->ops, MAX_OPS, &count))
    return qd_dl_fail(d, qd_error(d->model));
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  return submit(d, count, NULL, t1);
}

uint32_t qd_decoder_head_offset(const qd_decoder *d) { return d->head_offset; }

// NativeMTP.prime: fold rows confirmed prompt pairs (the trunk residual of
// each chunk row and the prompt ID after it) into the head's cache.
static int prime_head(qd_decoder *d, const uint16_t *hidden,
                      const uint32_t *tokens, uint32_t rows) {
  double t0 = qd_dl_now();
  uint32_t count;
  if (qd_build_head(d->model, d->head_offset, rows, 0, d->vocab_limit, d->ops,
                    MAX_OPS, &count, NULL))
    return qd_dl_fail(d, qd_error(d->model));
  uint32_t *ids = stage_data(d->head_ids);
  int32_t *positions = stage_data(d->head_positions);
  uint16_t *x = stage_data(d->head_hidden);
  if (!ids || !positions || !x)
    return qd_dl_fail(d, "unmapped head input buffer");
  for (uint32_t i = 0; i < rows; ++i) {
    ids[i] = tokens[i];
    positions[i] = (int32_t)(d->head_offset + i);
  }
  memcpy(x, hidden, (size_t)rows * STREAMS * 2);
  double t1 = qd_dl_now();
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
  double t0 = qd_dl_now();
  uint32_t count;
  if (qd_build_prime(d->model, d->head_offset, rows, bank, d->ops, MAX_OPS,
                     &count))
    return qd_dl_fail(d, qd_error(d->model));
  uint32_t *ids = stage_data(d->head_ids);
  int32_t *positions = stage_data(d->head_positions);
  if (!ids || !positions)
    return qd_dl_fail(d, "unmapped head input buffer");
  for (uint32_t i = 0; i < rows; ++i) {
    ids[i] = tokens[i];
    positions[i] = (int32_t)(d->head_offset + i);
  }
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  if (submit(d, count, NULL, t1))
    return -1;
  d->head_offset += rows;
  return 0;
}

void qd_decoder_prefill_progress(
    qd_decoder *d, int (*fn)(void *context, uint32_t done, uint32_t total),
    void *context) {
  d->progress = fn;
  d->progress_context = context;
}

int qd_decoder_was_cancelled(const qd_decoder *d) { return d->cancelled; }

void qd_decoder_prefill_ahead(qd_decoder *d, const uint32_t *ids, uint32_t rows, uint32_t end) {
  d->prompt_end = end;
  d->ahead_ids = ids;
  d->ahead_rows = rows;
}

void qd_decoder_prefill_drop(qd_decoder *d) {
  if (d->primed_rows)
    qd_dl_ple_finish(d);
  d->primed_rows = d->ahead_rows = d->prompt_end = 0;
}

int qd_decoder_prefill(qd_decoder *d, const uint32_t *ids, uint32_t count,
                       const uint32_t *chunks, uint32_t chunk_count,
                       uint32_t *next, uint16_t *hidden, double *seconds) {
  d->error[0] = 0;
  d->cancelled = 0;
  if (d->broken)
    return qd_dl_fail(d, "an earlier decode step failed");
  if (!d->ple_ready)
    return qd_dl_fail(d, "PLE tables are not set");
  if (!qd_positions_fit(qd_model_capacity(d->model), d->position, count))
    return qd_dl_fail(d, "prefill beyond cache capacity");
  if (!next && (!d->dflash || d->mtp || hidden))
    return qd_dl_fail(d, "only DFlash checkpoints can omit the next token");
  if (chunk_count > count)
    return qd_dl_fail(d, "more chunks than prompt IDs");
  uint64_t total = 0;
  for (uint32_t c = 0; c < chunk_count; ++c) {
    if (!chunks[c] || chunks[c] > d->max_rows)
      return qd_dl_fail(d, "a prefill chunk is empty or above the model's largest");
    total += chunks[c];
  }
  if (!count || total != count)
    return qd_dl_fail(d, "the chunks do not cover the prompt");
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= VOCAB)
      return qd_dl_fail(d, "token outside the vocabulary");
  // Continuing a sequence: the head learns the last row before this prompt
  // with the prompt's first ID, as the chunk loop pairs every other row.
  if (d->carry && d->mtp && prime_head(d, d->carry_hidden, ids, 1))
    return -1;
  d->carry = 0;
  int overlap_ple = !d->kv_store && d->has_packed_alt && !stage_profiling() &&
                    !d->in_flight_count && !stage_slots_busy();
  // The previous call may have started on this one's first rows.
  int primed = overlap_ple && d->primed_rows == chunks[0] && d->primed_ids == ids &&
               d->primed_at == d->position;
  if (d->primed_rows && !primed)
    qd_dl_ple_finish(d);
  d->primed_rows = 0;
  const uint32_t *ahead_ids = d->ahead_ids;
  uint32_t ahead_rows = overlap_ple ? d->ahead_rows : 0, slot = primed ? d->primed_slot : 0;
  d->ahead_rows = 0;
  overlap_ple = overlap_ple && (chunk_count > 1 || primed || ahead_rows);
  uint32_t done = 0, rows = 0;
  if (overlap_ple && !primed &&
      (qd_dl_ple_plan(d, ids, chunks[0]) || ple_start_into(d, d->packed)))
    return -1;
  for (uint32_t c = 0; c < chunk_count; ++c, done += rows) {
    rows = chunks[c];
    const uint32_t *tokens = ids + done;
    int last = c + 1 == chunk_count;
    double t0 = qd_dl_now();
    uint32_t pbuf = overlap_ple ? ((slot + c) & 1u) : 0u;
    qd_model_ple_slot(d->model, pbuf);
    if (!overlap_ple && (qd_dl_ple_plan(d, tokens, rows) || qd_dl_ple_start(d))) {
      qd_model_ple_slot(d->model, 0);
      return -1;
    }
    uint32_t n;
    uint32_t remaining = count - done - rows;
    // A checkpoint needs the same taps and ring commit as a final
    // chunk, but has at least one more prompt row and needs no logits.
    uint32_t after = last && !next ? 1 : remaining;
    int status = qd_build_prefill_chunk(d->model, d->position, d->bank, rows,
                                        after, d->ops, MAX_OPS, &n);
    uint32_t *in = stage_data(d->ids);
    int32_t *positions = stage_data(d->positions);
    if (status || !in || !positions) {
      qd_dl_fail(d, status ? qd_error(d->model) : "unmapped input buffer");
      qd_dl_ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return -1;
    }
    for (uint32_t r = 0; r < rows; ++r) {
      in[r] = tokens[r];
      positions[r] = (int32_t)qv_position(d->vision, d->position + r);
    }
    if (d->vision && qd_dl_visual_rows(d, in, rows)) {
      qd_dl_ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return qd_dl_fail(d, "unmapped image embedding buffer");
    }
    double t1 = qd_dl_now();
    d->phases[0] += t1 - t0;
    if (overlap_ple) {
      const uint32_t start = 0;
      variant *used[1];
      if (qd_dl_replay_segments(d, &start, 1, n, used, 0)) {
        qd_dl_ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
      d->phases[1] += qd_dl_now() - t1;
      int encoded = qd_dl_encode(d, 0, used, 1);
      int unread = qd_dl_ple_finish(d); // joined even when encoding failed
      if (encoded || unread || stage_commit_slot(0)) {
        d->broken = 1;
        qd_model_ple_slot(d->model, 0);
        if (!d->error[0])
          qd_dl_fail(d, "cannot submit prefill chunk");
        return -1;
      }
      // Overlap the next chunk's PLE gather with chunk c executing on the GPU.
      const uint32_t *next_ids = last ? ahead_ids : ids + done + rows;
      uint32_t next_rows = last ? ahead_rows : chunks[c + 1];
      if (next_rows) {
        uint32_t next_hist[2] = {d->history[0], d->history[1]};
        qd_dl_advance_history(d, next_hist, tokens, rows);
        uint32_t next_buf = (1u - pbuf) ? d->packed_alt : d->packed;
        if (ple_plan_from(d, next_hist, next_ids, next_rows) ||
            ple_start_into(d, next_buf)) {
          stage_wait_slot(0);
          qd_model_ple_slot(d->model, 0);
          return -1;
        }
      }
      // A step that needs memory which is missing now reports it.
      if (d->prompt_end)
        (void)qd_model_grow(d->model, d->prompt_end);
      d->prompt_end = 0;
      if (qd_dl_finish_slot(d, 0)) {
        qd_dl_ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
    } else {
      status = submit(d, n, qd_dl_ple_finish, t1);
      if (status) {
        if (status == -1)
          qd_dl_ple_finish(d);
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
    qd_dl_advance_history(d, d->history, tokens, rows);
    d->position += rows;
    d->bank = 1 - d->bank;
    const uint16_t *residual = stage_data(d->residual[d->bank]);
    if (!residual) {
      d->broken = 1;
      qd_dl_ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return qd_dl_fail(d, "unmapped residual buffer");
    }
    // The head learns each row's residual with the prompt ID that follows.
    uint32_t following = count - done - 1 < rows ? count - done - 1 : rows;
    // The head folds more than eight rows in one prime, otherwise as
    // NativeMTP.prime does.
    if (d->mtp && following > 8 && !d->prime_parts) {
      if (prime_chunk(d, d->bank, tokens + 1, following)) {
        qd_dl_ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
      following = 0;
    }
    for (uint32_t at = 0; d->mtp && at < following; at += 8) {
      uint32_t part = following - at < 8 ? following - at : 8;
      if (prime_head(d, residual + (size_t)at * STREAMS, tokens + 1 + at, part)) {
        qd_dl_ple_finish(d);
        qd_model_ple_slot(d->model, 0);
        return -1;
      }
    }
    // The caller ends each segment at a snapshot or the prompt end.
    // Earlier whole chunks will be fully overwritten before any draft reads.
    if (d->dflash && remaining < QD_DFLASH_WINDOW &&
        dflash_commit_chunk(d, d->position - rows, rows)) {
      qd_dl_ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return -1;
    }
    if (last && next) {
      *next = *(const uint32_t *)stage_data(d->token);
      if (*next >= VOCAB) {
        d->broken = 1;
        qd_model_ple_slot(d->model, 0);
        return qd_dl_fail(d, "nonfinite vocabulary logits");
      }
      if (hidden)
        memcpy(hidden, residual + (size_t)(rows - 1) * STREAMS, STREAMS * 2);
    }
    if (seconds)
      seconds[c] = qd_dl_now() - t0;
    // The chunk has finished on the GPU. Stopping here leaves a consistent
    // prefix of done + rows positions; drain the next chunk's PLE gather.
    if (!last && d->progress && d->progress(d->progress_context, done + rows, count)) {
      d->cancelled = 1;
      int status = qd_dl_ple_finish(d);
      qd_model_ple_slot(d->model, 0);
      return status;
    }
  }
  if (ahead_rows) {
    d->primed_ids = ahead_ids;
    d->primed_rows = ahead_rows;
    d->primed_at = d->position;
    d->primed_slot = (slot + chunk_count) & 1u;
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
    variant *v = qd_dl_find_variant(d, d->ops + begin, end - begin, NULL, 0, &wait);
    if (!v || prepare_variant(d, v, d->ops + begin, end - begin))
      return -1;
  }
  return 0;
}

uint32_t qd_decoder_evictions(const qd_decoder *d) { return d->evictions; }

int qd_decoder_variant_limit(qd_decoder *d, uint32_t limit) {
  if (limit < 8 || limit > VARIANTS || qd_decoder_variants(d) > limit)
    return qd_dl_fail(d, "variant limit outside 8-256 or below the saved count");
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
    return qd_dl_fail(d, "an earlier decode step failed");
  if (!d->dflash &&
      (depth > MAX_DEPTH || (depth && (!vocab_limit || vocab_limit > VOCAB))))
    return qd_dl_fail(d, "unsupported draft depth or vocabulary");
  qd_model *m = d->model;
  // Every kernel the C graphs can use, prefill included, so no request
  // compiles a pipeline.
  const char *kernels[512];
  uint32_t kinds = 0;
  for (uint32_t i = 0; kinds < 512; ++i) {
    const qd_signature *s = qd_signature_at(i);
    if (!s)
      break;
    if ((!strncmp(s->name, "exl3_", 5) || !strncmp(s->name, "decoder_f16_", 12)) &&
        !qd_model_has_exl3(m))
      continue;
    if (strncmp(s->name, "tq_", 3) || qd_model_has_trellis(m))
      kernels[kinds++] = s->name;
  }
  const char *direct;
  for (uint32_t i = 0; qd_model_has_int8_prefill(m) && kinds < 512 && (direct = qd_direct_kernel(i)); ++i)
    kernels[kinds++] = direct;
  if (stage_compile_pipelines(kernels, kinds))
    return qd_dl_fail(d, "cannot compile the graph pipelines");
  // The first submission waits while the mapped model becomes resident.
  if (stage_warm_residency() < 0)
    return qd_dl_fail(d, "cannot make the model resident");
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
    for (b.shortlist = 0; b.shortlist < 2; ++b.shortlist)
      if (!qd_build_dflash_block(m, &b, d->ops, MAX_OPS, &count, starts,
                                 &segments) &&
          warm(d, starts, segments, count))
        return -1;
#ifndef QD_DRAFT_ROUTER
    return 0;
#endif
    // The dual-head generator also warms the MTP folds and proposals.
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

