// Qwen4 speculative decode, MTP/DFlash2 drafting, copy drafts and sampling.
#include "decode_loop_internal.h"
#include <errno.h>
#include <fcntl.h>

// Head and rollback work owed before the next verification. The inputs it
// reads (fold rows, the PLE convolution window) are written to the device
// when the work is decided, while the GPU is idle.
typedef struct {
  qd_block block;
} owed;

// Wait for a slot committed by head_begin or verify_encode and account it.
int qd_dl_finish_slot(qd_decoder *d, uint32_t slot) {
  double tw = qd_dl_now();
  double seconds = stage_wait_slot(slot);
  d->last_wait_s = qd_dl_now() - tw;
  if (!slot)
    d->in_flight_count = 0;
  if (!(seconds > 0)) {
    d->broken = 1;
    if (!d->error[0])
      qd_dl_fail(d, "Metal dispatch failed");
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
    return qd_dl_fail(d, "an earlier decode step failed");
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
  double t0 = qd_dl_now();
  uint32_t count, starts[SEGMENTS], segments;
  if (
#ifdef QD_DRAFT_ROUTER
      !d->dflash &&
#endif
      qd_build_block(d->model, b, d->ops, MAX_OPS, &count, starts, &segments)) {
    d->broken = 1;
    return qd_dl_fail(d, qd_error(d->model));
  }
  if (predicts) {
    uint32_t *ids = stage_data(d->draft_ids);
    uint16_t *x = stage_data(d->draft_hidden);
    if (!ids || !x)
      return qd_dl_fail(d, "unmapped draft input buffer");
    ids[0] = pending;
    memcpy(x, hidden, STREAMS * 2);
    for (uint32_t i = 0; i < predicts; ++i) {
      int32_t *position = stage_data(d->draft_positions[i]);
      if (!position)
        return qd_dl_fail(d, "unmapped draft input buffer");
      position[0] = (int32_t)(d->head_offset + i);
    }
  }
#ifdef QD_DRAFT_ROUTER
  // dflash_begin submits both heads together after staging the inputs.
  if (d->dflash) {
    *pending_head = 0;
    return 0;
  }
#endif
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  int skip_first_barrier = b->restore_count && !b->flush_delta;
  if (!async) {
    *pending_head = 0;
    return qd_dl_submit_segments(d, starts, segments, count, NULL, t1,
                           skip_first_barrier);
  }
  variant *used[SEGMENTS];
  if (qd_dl_replay_segments(d, starts, segments, count, used, skip_first_barrier))
    return -1;
  d->phases[1] += qd_dl_now() - t1;
  int encoded = qd_dl_encode(d, 0, used, segments);
  if (encoded || stage_commit_slot(0)) {
    d->broken = 1;
    return qd_dl_fail(d, "cannot submit the draft head");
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
  if (submitted && qd_dl_finish_slot(d, 0))
    return -1;
  memset(b, 0, sizeof *b);
  d->head_offset += predicts;
  for (uint32_t i = 0; i < predicts; ++i) {
    drafts[i] = *(const uint32_t *)stage_data(d->draft_token[i]);
    // A nonfinite draft reports the limit; later chained drafts are garbage.
    if (drafts[i] >= d->vocab_limit) {
      d->broken = 1;
      return qd_dl_fail(d, "nonfinite draft logits");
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
    return qd_dl_fail(d, "an earlier decode step failed");
  if (stage_profiling())
    return 1;
  double t0 = qd_dl_now();
  uint32_t count;
  qd_model_pending_delta(d->model, d->pending_delta);
  if (qd_build_verify_rows(d->model, d->position, d->bank, rows, d->ops,
                           MAX_OPS, &count))
    return qd_dl_fail(d, qd_error(d->model));
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  const uint32_t start = 0;
  variant *used[1];
  int status = qd_dl_replay_segments(d, &start, 1, count, used, 0);
  if (status)
    return status;
  d->phases[1] += qd_dl_now() - t1;
  status = qd_dl_encode(d, 1, used, 1);
  if (status) {
    d->broken = 1;
    return qd_dl_fail(d, "cannot encode the verification");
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
      return qd_dl_fail(d, "token outside the vocabulary");
    }
  double t0 = qd_dl_now();
  uint32_t *ids = stage_data(d->ids);
  int32_t *positions = stage_data(d->positions);
  if (!ids || !positions ||
      (!d->reading && (qd_dl_ple_plan(d, tokens, rows) || qd_dl_ple_start(d)))) {
    d->broken = 1;
    return ids && positions ? -1 : qd_dl_fail(d, "unmapped input buffer");
  }
  for (uint32_t r = 0; r < rows; ++r) {
    ids[r] = tokens[r];
    positions[r] = (int32_t)qv_position(d->vision, d->position + r);
  }
  d->phases[0] += qd_dl_now() - t0;
  if (qd_dl_ple_finish(d) || stage_commit_slot(1)) {
    d->broken = 1;
    if (!d->error[0])
      qd_dl_fail(d, "cannot commit the verification");
    return -1;
  }
  if (qd_dl_finish_slot(d, 1))
    return -1;
  return qd_dl_trunk_advance(d, tokens, rows, 1, next);
}

// Build the plain step at the current position and bank and encode it into
// slot while the other slot's step runs. Returns 1 when it must wait for that
// step instead: its variant is not encoded yet, the step uses it, or eviction
// is needed.
static int step_encode(qd_decoder *d, uint32_t slot, variant **used) {
  double t0 = qd_dl_now();
  uint32_t count;
  if (qd_build(d->model, d->position, d->bank, d->ops, MAX_OPS, &count))
    return qd_dl_fail(d, qd_error(d->model));
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  const uint32_t start = 0;
  int status = qd_dl_replay_segments(d, &start, 1, count, used, 0);
  if (status)
    return status;
  d->phases[1] += qd_dl_now() - t1;
  status = qd_dl_encode(d, slot, used, 1);
  if (status)
    return qd_dl_fail(d, "cannot encode the decode step");
  return 0;
}

// Write the encoded step's input, read its PLE rows and commit it; advance
// the history, position and bank as trunk_advance does.
static int step_commit(qd_decoder *d, uint32_t slot, uint32_t token) {
  if (token >= VOCAB)
    return qd_dl_fail(d, "token outside the vocabulary");
  double t0 = qd_dl_now();
  uint32_t *ids = stage_data(d->ids);
  int32_t *positions = stage_data(d->positions);
  if (!ids || !positions)
    return qd_dl_fail(d, "unmapped input buffer");
  if (qd_dl_ple_plan(d, &token, 1) || qd_dl_ple_start(d))
    return -1;
  ids[0] = token;
  positions[0] = (int32_t)qv_position(d->vision, d->position);
  d->phases[0] += qd_dl_now() - t0;
  if (qd_dl_ple_finish(d) || stage_commit_slot(slot))
    return d->error[0] ? -1 : qd_dl_fail(d, "cannot commit the decode step");
  qd_dl_advance_history(d, d->history, &token, 1);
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
    return qd_dl_fail(d, "an earlier decode step failed");
  if (!d->ple_ready)
    return qd_dl_fail(d, "PLE tables are not set");
  if (d->kv_store || stage_profiling() || d->in_flight_count || stage_slots_busy())
    return qd_dl_run_serial(d, token, count, out, seconds);
#ifdef QD_BLOCK_PROBE
  if (probe_init(count + 1) || probe.mode != 'p' || probe.ids[0] != token)
    return qd_dl_fail(d, "invalid plain probe");
#endif
  uint32_t slot = 0;
  int encoded = 0; // the step for out[i] is encoded in slot
  variant *used = NULL;
  for (uint32_t i = 0; i < count; ++i) {
    double start = qd_dl_now();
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
    if (qd_dl_finish_slot(d, slot))
      return -1;
    out[i] = *(const uint32_t *)stage_data(d->token);
    if (out[i] >= VOCAB) {
      qd_dl_fail(d, "nonfinite vocabulary logits");
      if (encoded)
        goto broken;
      d->broken = 1;
      return -1;
    }
    token = out[i];
#ifdef QD_BLOCK_PROBE
    probe_record(i + 1, 'p', 1, 1, &token, qd_dl_now() - start);
    token = probe.ids[i + 1];
#endif
    slot = 1 - slot;
    if (seconds)
      seconds[i] = qd_dl_now() - start;
  }
  return 0;
broken:
  d->broken = 1;
  if (!d->error[0])
    qd_dl_fail(d, "Metal dispatch failed");
  return -1;
}

// Owe a head fold of rows (hidden, token) pairs at the head offset.
static int owe_fold(qd_decoder *d, owed *o, uint32_t rows,
                    const uint16_t *hidden, const uint32_t *tokens) {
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
    return qd_dl_fail(d, "unmapped PLE convolution state");
  memcpy(conv, d->ple_checkpoint, sizeof d->ple_checkpoint);
  o->block.restore_count = count;
  o->block.restore_position = start;
  o->block.restore_bank = d->bank;
  if (qd_model_has_deferred_delta(d->model))
    d->pending_delta = count;
  d->position = start + count;
  d->history[0] = history[0];
  d->history[1] = history[1];
  qd_dl_advance_history(d, d->history, tokens, count);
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
    return qd_dl_fail(d, "unsupported copied drafts per block");
  c->limit = limit;
  c->count = c->misses = c->pause = 0;
  c->blocks = c->proposed = c->accepted = 0;
  if (!gram)
    return 0;
  if (gram > 64 || count > capacity)
    return qd_dl_fail(d, "unsupported copy gram or history");
  if (capacity > c->capacity) {
    uint32_t *grown = realloc(c->ids, (size_t)capacity * sizeof *grown);
    if (!grown)
      return qd_dl_fail(d, "cannot allocate the copy history");
    c->ids = grown;
    c->capacity = capacity;
  }
  if (!c->latest && !(c->latest = malloc(COPY_TABLE * sizeof *c->latest)))
    return qd_dl_fail(d, "cannot allocate the copy table");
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

void qd_decoder_preempt(qd_decoder *d,
                        int (*check)(void *context, uint32_t generated),
                        void *context) {
  d->preempt_check = check;
  d->preempt_context = context;
  d->paused = 0;
}

void qd_decoder_resume_state(qd_decoder *d, uint32_t generated,
                             uint32_t last_df_rows,
                             const uint32_t copy_state[5],
                             const uint32_t mtp_stats[4]) {
  d->resume_generated = generated;
  d->resume_last_df_rows = last_df_rows;
  if (copy_state)
    memcpy(d->resume_copy, copy_state, sizeof d->resume_copy);
  else
    memset(d->resume_copy, 0, sizeof d->resume_copy);
  if (mtp_stats)
    memcpy(d->resume_mtp, mtp_stats, sizeof d->resume_mtp);
  else
    memset(d->resume_mtp, 0, sizeof d->resume_mtp);
}

int qd_decoder_was_paused(const qd_decoder *d) { return d->paused; }

void qd_decoder_get_turn_meta(const qd_decoder *d, uint32_t *last_df_rows,
                              uint32_t copy_state[5]) {
  if (last_df_rows)
    *last_df_rows = d->saved_last_df_rows;
  if (copy_state) {
    copy_state[0] = d->copy.misses;
    copy_state[1] = d->copy.pause;
    copy_state[2] = d->copy.blocks;
    copy_state[3] = d->copy.proposed;
    copy_state[4] = d->copy.accepted;
  }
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

void qd_decoder_seen(qd_decoder *d, uint32_t id) { mark_seen(d, id); }

// The host's view of the logits behind every pick.
static int bind_scores(qd_decoder *d) {
  if (qd_binding(d->model, "vocab.scores", &d->scores))
    return qd_dl_fail(d, "no vocabulary scores");
  for (uint32_t r = 3; d->batch && r <= QD_VERIFY_ROWS; ++r) {
    char name[48];
    snprintf(name, sizeof name, "vocab.batch_scores.%u", r);
    if (qd_binding(d->model, name, &d->batch_scores[r]))
      return qd_dl_fail(d, "no batched vocabulary scores");
  }
  return 0;
}

int qd_decoder_constrain(qd_decoder *d, const qd_constraint *c) {
  if (c && bind_scores(d))
    return -1;
  d->constraint = c;
  return 0;
}

void qd_decoder_sampling_end(qd_decoder *d) {
  d->sampling = d->gpu_topk = 0;
  d->constraint = NULL;
  d->prompt_seen = NULL;
  qd_model_sampling_mode(d->model, 0, NULL);
}

int qd_decoder_sampling(qd_decoder *d, const qd_sampling *s,
                        const uint32_t *prompt, uint32_t count) {
  if (!s || !(s->temperature > 0)) {
    qd_decoder_sampling_end(d);
    return 0;
  }
  d->sampling = 1;
  d->gpu_topk = 0;
  d->constraint = NULL;
  if (!d->batch && (d->mtp || d->dflash))
    return qd_dl_fail(d, "sampling with drafts needs batched verification");
  if (bind_scores(d))
    return -1;
  d->sample = *s;
  if (!d->seen && !(d->seen = malloc(qd_target_history_bytes(VOCAB))))
    return qd_dl_fail(d, "out of memory");
  if (!d->candidates &&
      !(d->candidates = malloc(2 * VOCAB * sizeof *d->candidates)))
    return qd_dl_fail(d, "out of memory");
  if (!d->probs && !(d->probs = malloc(VOCAB * sizeof *d->probs)))
    return qd_dl_fail(d, "out of memory");
  d->prompt_seen = qd_target_begin(d->seen, VOCAB, s, prompt, count);
  qd_model *m = d->model;
  if (!d->batch) {
    // Each plain step projects a single full vocabulary. Use the same
    // target sampler as prefill and leave the draft buffers unbound.
    qd_model_sampling_mode(m, 0, NULL);
    return 0;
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
    if (!gseen)
      return qd_dl_fail(d, "unmapped sampling history");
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

static qd_target_row target_row(qd_decoder *d, const uint16_t *logits) {
  return (qd_target_row){.sample = &d->sample, .vocab = VOCAB, .logits = logits,
                         .seen = d->seen, .prompt = d->prompt_seen,
                         .c = d->candidates, .probs = d->probs};
}

uint32_t qd_decoder_draw(qd_decoder *d, const uint16_t *logits, uint32_t index) {
  if (!d->sampling) {
    uint32_t best = VOCAB;
    float peak = -INFINITY;
    for (uint32_t i = 0; i < VOCAB; ++i) {
      float value = bf16(logits[i]);
      if (!isfinite(value))
        return VOCAB;
      if (value > peak) {
        peak = value;
        best = i;
      }
    }
    return best;
  }
  double u = (double)(mix64(d->sample.seed ^ mix64(index)) >> 11) * 0x1.0p-53;
  return qd_target_pick(target_row(d, logits), NULL, u, 0);
}

static inline double sample_uniform(uint64_t seed, uint32_t index, uint32_t tag) {
  return (double)(mix64(seed ^ mix64(((uint64_t)index << 3) | tag)) >> 11) *
         0x1.0p-53;
}

// What qs_hold does, for output index, in this decoder's own way to draw.
static uint32_t hold(qd_decoder *d, uint32_t id, qd_target_row row, uint32_t index) {
  const qd_constraint *c = d->constraint;
  if (!c || !d->sampling)
    return qs_hold(c, id, row.logits, VOCAB, NULL);
  return qd_target_hold(row, c, id, sample_uniform(d->sample.seed, index, 4));
}

uint32_t qd_decoder_hold(qd_decoder *d, uint32_t id, const uint16_t *logits,
                         uint32_t index) {
  return hold(d, id, target_row(d, logits), index);
}

// Holds the greedy IDs of a verified block, up to the one that ends it.
static int hold_rows(qd_decoder *d, uint32_t count, uint32_t cursor,
                     const uint32_t *guesses, uint32_t *verified) {
  const uint16_t *logits = stage_data(count ? d->batch_scores[count + 1] : d->scores);
  if (!logits || count == 1)
    return qd_dl_fail(d, "unmapped vocabulary scores");
  for (uint32_t r = 0; r <= count; ++r) {
    verified[r] = qd_decoder_hold(d, verified[r], logits + (size_t)r * VOCAB, cursor + r);
    if (verified[r] >= VOCAB)
      return qd_dl_fail(d, "no ID may come next");
    if (r == count || verified[r] != guesses[r] || is_stop(d, verified[r]))
      break;
  }
  return 0;
}

static int sampled_rows(qd_decoder *d, uint32_t count, uint32_t cursor,
                        int copied, const uint32_t *guesses, uint32_t *verified) {
  // Sampled verification uses one row or three through eight rows.
  if (count == 1 || count >= QD_VERIFY_ROWS)
    return qd_dl_fail(d, "invalid sampled verification width");
  const float *values = stage_data(d->topk_vals);
  const uint32_t *ids = stage_data(d->topk_ids);
  const uint16_t *logits =
      stage_data(count ? d->batch_scores[count + 1] : d->scores);
  if (!values || !ids || !logits)
    return qd_dl_fail(d, "unmapped sampling results");
  uint32_t intra[MAX_COPY], intra_n = 0;
  for (uint32_t r = 0; r <= count; ++r) {
    qd_target_row row = target_row(d, logits + (size_t)r * VOCAB);
    row.intra = intra;
    row.intra_n = intra_n;
    row.values = values + r * 64;
    row.ids = ids + r * 64;
    qd_proposal q = {0};
    int propose = r < count && !copied;
    if (propose) {
      q.id = guesses[r];
      if (d->dflash) {
        q.n = QD_DFLASH_TOPK;
        q.ids = d->dflash_cand_ids + (size_t)r * q.n;
        q.probs = d->dflash_q_probs + (size_t)r * q.n;
      } else {
        const uint32_t *n = stage_data(d->draft_dist_n[r]);
        if (!n)
          return qd_dl_fail(d, "unmapped draft distribution");
        q.n = *n;
        q.ids = stage_data(d->draft_dist_ids[r]);
        q.probs = stage_data(d->draft_dist_probs[r]);
      }
    }
    uint32_t x = qd_target_pick(row, propose ? &q : NULL,
                                sample_uniform(d->sample.seed, cursor + r, propose ? 2 : 0),
                                sample_uniform(d->sample.seed, cursor + r, 1));
    x = hold(d, x, row, cursor + r);
    if (x >= VOCAB)
      return qd_dl_fail(d, "invalid sampling distribution");
    verified[r] = x;
    if (r == count || x != guesses[r] || is_stop(d, x))
      break;
    if (qd_target_new(row, x))
      intra[intra_n++] = x;
  }
  return 0;
}

int qd_decoder_stream(qd_decoder *d,
                      int (*emit)(void *, uint32_t *, uint32_t),
                      void *context, const uint32_t *stops, uint32_t count) {
  if (count > QD_STOP_IDS)
    return qd_dl_fail(d, "too many stop IDs");
  d->emit = emit;
  d->emit_context = context;
  if (count)
    memcpy(d->stop_ids, stops, count * sizeof *stops);
  d->stop_count = count;
  return 0;
}

// Emit before advancing. A stop or cancellation leaves the final ID
// pending, and the callback can replace it before the next PLE lookup.
int qd_decoder_plain_stream(qd_decoder *d, uint32_t first, uint32_t max_tokens,
                            uint32_t *tokens) {
  uint32_t i = 0;
  if (d->resume_generated) {
    i = d->resume_generated;
    d->resume_generated = 0;
  }
  d->generated = i;
  d->paused = 0;
  if (d->mtp || d->dflash)
    return qd_dl_fail(d, "plain streaming needs a plain engine");
  if (max_tokens > i && !qd_positions_fit(qd_model_capacity(d->model),
                                          d->position, max_tokens - i - 1))
    return qd_dl_fail(d, "decode beyond cache capacity");
  uint32_t next = first;
  for (; i < max_tokens; ++i) {
    if (i && qd_decoder_step(d, tokens[i - 1], &next))
      return -1;
    if (i && d->sampling)
      next = qd_decoder_draw(d, stage_data(d->scores), i);
    if (i && d->constraint)
      next = qd_decoder_hold(d, next, stage_data(d->scores), i);
    if (next >= VOCAB)
      return qd_dl_fail(d, "invalid output token");
    tokens[i] = next;
    ++d->generated;
    if (emit_new(d, tokens + i, 1))
      break;
    if (d->generated < max_tokens && d->preempt_check &&
        d->preempt_check(d->preempt_context, d->generated)) {
      d->paused = 1;
      break;
    }
  }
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
                        int do_draft, int async, int *pending,
                        [[maybe_unused]] const qd_block *mtp) {
  *pending = 0;
  if (d->broken)
    return qd_dl_fail(d, "an earlier decode step failed");
  b->do_draft = do_draft;
  b->draft_prefix = d->position;
  b->shortlist = d->dflash_shortlist;
  if (!b->restore_count && !b->flush_delta && !b->commit_rows && !do_draft)
    return 0;
  *pending = 1;
  double t0 = qd_dl_now();
  uint32_t count, starts[SEGMENTS], segments;
  if (qd_build_dflash_block(d->model, b, d->ops, MAX_OPS, &count, starts,
                            &segments)) {
    d->broken = 1;
    return qd_dl_fail(d, qd_error(d->model));
  }
#ifdef QD_DRAFT_ROUTER
  if (mtp && append_mtp(d, mtp, starts, &segments, &count))
    return -1;
#endif
  if (do_draft) {
    uint32_t *ids = stage_data(d->dflash_ids);
    if (!ids)
      return qd_dl_fail(d, "unmapped DFlash2 input buffer");
    ids[0] = anchor;
    uint32_t mask_id = qd_dflash_mask_token(d->dflash);
    for (uint32_t i = 1; i < QD_DFLASH_BLOCK; ++i)
      ids[i] = mask_id;
  }
  double t1 = qd_dl_now();
  d->phases[0] += t1 - t0;
  int skip_first_barrier = b->restore_count && !b->flush_delta;
  if (!async) {
    *pending = 0;
    return qd_dl_submit_segments(d, starts, segments, count, NULL, t1,
                           skip_first_barrier);
  }
  variant *used[SEGMENTS];
  if (qd_dl_replay_segments(d, starts, segments, count, used, skip_first_barrier))
    return -1;
  d->phases[1] += qd_dl_now() - t1;
  int encoded = qd_dl_encode(d, 0, used, segments);
  if (encoded || stage_commit_slot(0)) {
    d->broken = 1;
    return qd_dl_fail(d, "cannot submit DFlash2 draft block");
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
  if (submitted && qd_dl_finish_slot(d, 0))
    return -1;
  memset(b, 0, sizeof *b);
  if (!do_draft)
    return 0;
  double select_start = selector_s ? qd_dl_now() : 0;
  const uint32_t *meta = stage_data(d->dflash_topk_meta);
  const uint32_t *cids = stage_data(d->dflash_topk_ids);
  const float *unary = stage_data(d->dflash_topk_vals);
  const uint16_t *proj_h = stage_data(d->dflash_proj_h);
  if (!meta || !cids || !unary || !proj_h) {
    d->broken = 1;
    return qd_dl_fail(d, "unmapped DFlash2 output buffer");
  }
  for (uint32_t s = 0; s < QD_DFLASH_SLOTS; ++s) {
    if (meta[s] >= VOCAB) {
      d->broken = 1;
      return qd_dl_fail(d, "nonfinite DFlash2 draft logits");
    }
  }
  uint32_t ids[QD_DFLASH_SLOTS * QD_DFLASH_TOPK];
  for (uint32_t i = 0; i < QD_DFLASH_SLOTS * QD_DFLASH_TOPK; ++i)
    ids[i] = d->dflash_shortlist ? qd_dflash_shortlist_id(cids[i]) : cids[i];
  if (d->sampling)
    memcpy(d->dflash_cand_ids, ids, sizeof d->dflash_cand_ids);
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
  qd_dflash_select(d->dflash, anchor, ids, unary, QD_DFLASH_TOPK, proj_h, !d->sampling,
                   d->sampling ? d->sample.temperature : 1.0f, uniforms, drafts,
                   d->sampling ? d->dflash_q_probs : NULL, slot_conf);
  if (selector_s)
    *selector_s = qd_dl_now() - select_start;
  return 0;
}

void qd_decoder_bulk_copy(qd_decoder *d, int on) { d->bulk_copy = on; }

// Rows for a bulk copy block here, or 0. The drafts go to guesses.
static uint32_t bulk_rows(qd_decoder *d, uint32_t room, uint32_t *guesses) {
  // Short contexts, which take the masked plan, stay with ordinary blocks.
  if (!d->bulk_copy || !d->dflash || d->position < 2051 ||
      !qd_model_has_fast_decode(d->model) || !d->has_topk_meta ||
      (d->sampling && !d->gpu_topk))
    return 0;
  uint32_t most = room < BULK_ROWS ? room : BULK_ROWS;
  most = most < d->max_rows ? most : d->max_rows;
  uint32_t rows = copy_propose(&d->copy, guesses, most ? most - 1 : 0) + 1;
  rows = rows / 64 * 64;
  return rows && qd_verify_span(d->position, rows) == rows ? rows : 0;
}

// Verify the pending token and rows - 1 copied drafts in one prefill chunk,
// then score eight rows at a time up to the first rejection. Emits kept + 1
// IDs into out and returns kept, or -1. The caller has submitted all owed work.
static int bulk_block(qd_decoder *d, const uint32_t *inputs, uint32_t rows,
                      uint32_t cursor, uint32_t *out) {
  const uint16_t *conv = stage_data(d->conv_state);
  if (!conv)
    return qd_dl_fail(d, "unmapped PLE convolution state");
  memcpy(d->ple_checkpoint, conv, sizeof d->ple_checkpoint);
  uint32_t start = d->position, bank = d->bank;
  uint32_t history[2] = {d->history[0], d->history[1]}, keep = 0;
  if (qd_dl_chunk_rows(d, inputs, rows))
    return -1;
  for (int more = 1; more && keep < rows;) {
    uint32_t base = keep;
    if (qd_dl_row_picks(d, base))
      return -1;
    if (d->sampling) {
      // Copied rows draw directly from the target, as the last row does.
      if (sampled_rows(d, MAX_COPY, cursor + base, 1, inputs + base + 1, out + base))
        return -1;
    } else {
      const uint32_t *picks = stage_data(d->topk_meta);
      if (!picks)
        return qd_dl_fail(d, "unmapped top-k metadata");
      memcpy(out + base, picks, QD_VERIFY_ROWS * sizeof *out);
      if (d->constraint &&
          hold_rows(d, MAX_COPY, cursor + base, inputs + base + 1, out + base))
        return -1;
    }
    for (uint32_t r = 0; r < QD_VERIFY_ROWS; ++r) {
      uint32_t id = out[base + r];
      if (id >= VOCAB) {
        d->broken = 1;
        return qd_dl_fail(d, "nonfinite vocabulary logits");
      }
      if (base + r + 1 == rows || id != inputs[base + r + 1] || is_stop(d, id)) {
        more = 0;
        break;
      }
      // The next group's presence penalty covers this group's IDs.
      mark_seen(d, id);
      ++keep;
    }
  }
  if (keep + 1 == rows)
    return (int)keep;
  // Return to the state before the chunk and append only the kept rows.
  uint16_t *restored = stage_data(d->conv_state);
  if (!restored)
    return qd_dl_fail(d, "unmapped PLE convolution state");
  memcpy(restored, d->ple_checkpoint, sizeof d->ple_checkpoint);
  d->position = start, d->bank = bank;
  d->history[0] = history[0], d->history[1] = history[1];
  uint32_t ignored[QD_VERIFY_ROWS];
  if (keep + 1 <= QD_VERIFY_ROWS ? qd_dl_trunk_rows(d, inputs, keep + 1, 1, ignored)
                                 : qd_dl_chunk_rows(d, inputs, keep + 1))
    return -1;
  return (int)keep;
}

// The anchor is known before the draft returns. Ask for its scattered PLE
// pieces while the GPU works. Verification still plans and reads every row.
static void advise_anchor(qd_decoder *d, uint32_t anchor) {
#if defined(__APPLE__) && defined(F_RDADVISEV) && defined(READ_ADVISE_RANGES_MAX)
  if (!d->ple_mapped || anchor >= VOCAB || qd_dl_ple_plan(d, &anchor, 1))
    return;
  int saved = errno;
  struct radvisory ranges[READ_ADVISE_RANGES_MAX];
  for (uint32_t i = 0; i < d->pieces;) {
    int fd = d->piece_fds[i];
    struct radvisoryv hint = {.rav_ranges = ranges};
    do {
      ranges[hint.rav_count++] = (struct radvisory){
          (off_t)d->piece_offsets[i], (int)d->piece_sizes[i]};
      ++i;
    } while (i < d->pieces && d->piece_fds[i] == fd &&
             hint.rav_count < READ_ADVISE_RANGES_MAX);
    if (fcntl(fd, F_RDADVISEV, &hint))
      break;
  }
  errno = saved;
#else
  (void)d;
  (void)anchor;
#endif
}

int qd_decoder_speculate(qd_decoder *d, uint32_t first,
                         const uint16_t *first_hidden, uint32_t max_tokens,
                         uint32_t *tokens, uint32_t *drafts, uint32_t *stats) {
  if (!d->mtp && !d->dflash)
    return qd_dl_fail(d, "MTP or DFlash2 is not configured");
  uint32_t resume_n = d->resume_generated;
  d->resume_generated = 0;
  d->paused = 0;
  if (max_tokens > resume_n &&
      !qd_positions_fit(qd_model_capacity(d->model), d->position,
                        max_tokens - resume_n - 1))
    return qd_dl_fail(d, "speculation beyond cache capacity");
  uint16_t (*verified_hidden)[STREAMS] = d->verified_hidden;
  uint16_t *hidden = d->draft_hidden_host;
  if (first_hidden)
    memcpy(hidden, first_hidden, STREAMS * 2);
  owed o = {0};
  qd_dflash_block dfb = {0};
  uint32_t n = 0, drafted = 0, last_df_rows = QD_VERIFY_ROWS;
  const int profile = d->dflash && getenv("QUENCH_PROFILE_DRAFT");
  double phase_start[QD_PHASES], t_start = 0, gpu_start = 0;
  typedef struct {
    uint32_t blocks, kept, reencoded;
    double draft_gpu, verify_gpu, select, elapsed;
    double draft_begin, verify_enc, draft_wait, reencode, verify_host,
        verify_wait, post_host;
  } dflash_block_timing;
  dflash_block_timing timings[QD_VERIFY_ROWS + 1] = {0},
                      copy_timings[QD_VERIFY_ROWS + 1] = {0};
  double flush_wall = 0, flush_gpu = 0;
  if (profile) {
    memcpy(phase_start, d->phases, sizeof phase_start);
    t_start = qd_dl_now();
    gpu_start = d->gpu_seconds;
  }
  uint32_t proposed = 0, accepted = 0, calls = 0, blocks = 0;
  copier *c = &d->copy;
  int stopped = 0;
  uint32_t full_copies = 0; // full copy blocks in a row
  d->generated = 0;
  if (resume_n) {
    n = resume_n;
    d->generated = n;
    last_df_rows = d->resume_last_df_rows ? d->resume_last_df_rows : QD_VERIFY_ROWS;
    c->misses = d->resume_copy[0];
    c->pause = d->resume_copy[1];
    c->blocks = d->resume_copy[2];
    c->proposed = d->resume_copy[3];
    c->accepted = d->resume_copy[4];
    proposed = d->resume_mtp[0];
    accepted = d->resume_mtp[1];
    calls = d->resume_mtp[2];
    blocks = d->resume_mtp[3];
  } else if (max_tokens) {
    tokens[n++] = first;
    stopped = emit_new(d, tokens, 1);
    if (c->gram)
      copy_add(c, tokens[0]);
  }
#ifdef QD_BLOCK_PROBE
  if (probe_init(max_tokens) || probe.ids[0] != first || !d->batch ||
      d->constraint || d->sampling || resume_n || probe.mode == 'p')
    return qd_dl_fail(d, "invalid greedy block probe");
  int dense = probe.mode != 't' && probe.mode != 'r';
#endif
#ifdef QD_WIDTH_ROUTER
  width_trial trial = {0};
  if (!d->dflash || d->mtp || !d->batch || d->depth != 7 || resume_n || d->sampling ||
      d->preempt_check || d->constraint || profile || width_open(&trial))
    return qd_dl_fail(d, "expected fresh greedy eight-row DFlash2 and a valid width policy");
#endif
#if defined(QD_DRAFT_ROUTER) || defined(QD_ROW_ROUTER)
  draft_router router;
  if (!d->dflash || !d->batch || resume_n || d->preempt_check || d->constraint || d->sampling ||
      router_init(&router, getenv("QUENCH_ROUTER_POLICY")))
    return qd_dl_fail(d, "router requires a fresh greedy request and a valid policy");
#ifdef QD_ROW_ROUTER
  if (d->mtp || d->depth != QD_DFLASH_SLOTS ||
      (router.policy != ROUTE_LEARNED && router.policy != ROUTE_COLLECT))
    return qd_dl_fail(d, "single-row routing requires eight-row DFlash2 and learned or collect");
  const char *weight_key = "QUENCH_ROW_WEIGHTS";
#else
  if (!d->mtp || d->depth != 2)
    return qd_dl_fail(d, "draft router requires depth-two MTP");
  const char *weight_key = "QUENCH_ROUTER_WEIGHTS";
#endif
  if (router.policy == ROUTE_LEARNED && router_load(&router, getenv(weight_key)))
    return qd_dl_fail(d, "invalid or missing draft router weights");
#endif
#ifdef QD_VERIFY16_TRIAL
  wide_trial wide = {0};
  if (!d->dflash || d->mtp || !d->batch || d->depth != 7 || resume_n ||
      d->sampling || d->constraint || d->preempt_check || !d->bulk_copy ||
      !qd_model_has_fast_decode(d->model) || !d->has_topk_meta || profile ||
      max_tokens != 257 || d->max_rows < 16 || wide_open(&wide))
    return qd_dl_fail(d, "expected greedy 257-ID DFlash2 verification trial");
#endif
  while (!stopped && n < max_tokens) {
#ifdef QD_BLOCK_PROBE
    double probe_start = qd_dl_now();
    char route = dense ? probe.mode : probe.plan[n];
    if (route != 'a')
      c->pause = 0;
#endif
    uint32_t remaining = max_tokens - n, pending = tokens[n - 1];
    if (d->batch)
      remaining = qd_verify_span(d->position, remaining);
    uint32_t head_start = d->head_offset;
    uint32_t guesses[MAX_COPY], count;
#ifdef QD_DRAFT_ROUTER
    // qd_decoder_mtp sets depth to two. DFlash2 still proposes seven.
    count = remaining - 1 < QD_DFLASH_SLOTS ? remaining - 1 : QD_DFLASH_SLOTS;
#else
    count = remaining - 1 < d->depth ? remaining - 1 : d->depth;
#endif
    // Keep one sampling schedule across fast and masked plans. The masked
    // two-row plan overwrites its first logits, so skip a lone proposal.
    const int reads_logits = d->batch && (d->sampling || d->constraint);
    if (reads_logits && count == 1)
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
        // A single copy would reintroduce the two-row case above.
        if (copied < 2 && (reads_logits || copied < room))
          copied = 0;
      }
    }
#ifdef QD_BLOCK_PROBE
    if (route == 'd' || route == 'm' || route == 's')
      copied = 0;
    if (route == 's' || (dense && route == 'c' && !copied))
      count = 0;
    if (dense)
      full_copies = 0;
#endif
    uint32_t bulk_inputs[BULK_ROWS] = {pending}, bulk = 0;
    if (copied == MAX_COPY && full_copies >= BULK_AFTER)
      bulk = bulk_rows(d, max_tokens - n, bulk_inputs + 1);
#ifdef QD_BLOCK_PROBE
    if (route == 'c')
      bulk = 0;
#endif
#ifdef QD_VERIFY16_TRIAL
    // Preserve the attention boundaries. Replay stops at the first
    // divergent prefix and never substitutes a reference for a target ID.
    bulk = 0;
    if (remaining >= 16) {
      if (wide.replay) {
        if (!memcmp(tokens, wide.reference, n * sizeof *tokens)) {
          memcpy(bulk_inputs + 1, wide.reference + n, 15 * sizeof *tokens);
          bulk = 16;
        }
      } else if (copied == MAX_COPY && copy_propose(c, bulk_inputs + 1, 15) == 15) {
        bulk = 16;
      }
    }
    double wide_start = bulk ? qd_dl_now() : 0;
#endif
    if (bulk) {
      uint32_t picked[BULK_ROWS], start = d->position;
      // Submit what the last block still owes, as after the last block.
      if (d->pending_delta) {
        dfb.flush_delta = d->pending_delta;
        dfb.flush_bank = d->bank;
        d->pending_delta = 0;
      }
      int owed_pending = 0;
      if (dflash_begin(d, &dfb, 0, 0, 0, &owed_pending, NULL) ||
          dflash_end(d, &dfb, 0, 0, owed_pending, NULL, NULL, NULL))
        return -1;
      int kept = bulk_block(d, bulk_inputs, bulk, n, picked);
      if (kept < 0)
        return -1;
      uint32_t rows = (uint32_t)kept + 1;
#ifdef QD_VERIFY16_TRIAL
      ++wide.passes;
      wide.emitted += rows;
      wide.full += rows == 16;
      wide.seconds += qd_dl_now() - wide_start;
#endif
      dfb.commit_position = start;
      dfb.commit_rows = rows;
      ++blocks, ++calls, ++c->blocks;
#ifdef QD_DRAFT_ROUTER
      router_observe(&router, 'b', bulk - 1, rows - 1);
      o.block.fold_rows = 0; // The MTP head is retired for this request.
#elif defined(QD_ROW_ROUTER)
      router_observe(&router, 'c', bulk - 1, rows - 1);
#endif
      proposed += bulk - 1, c->proposed += bulk - 1;
      accepted += rows - 1, c->accepted += rows - 1;
      if (rows < bulk)
        full_copies = 0;
      const uint16_t *residual = stage_data(d->residual[d->bank]);
      if (!residual)
        return qd_dl_fail(d, "unmapped residual buffer");
      memcpy(hidden, residual + (size_t)(rows - 1) * STREAMS, STREAMS * 2);
#ifdef QD_BLOCK_PROBE
      probe_record(n, 'b', bulk, rows, picked, qd_dl_now() - probe_start);
#endif
      memcpy(tokens + n, picked, rows * sizeof *tokens);
      n += rows;
      stopped = emit_new(d, tokens + n - rows, rows);
      for (uint32_t i = n - rows; i < n; ++i)
        copy_add(c, tokens[i]);
      if (!stopped && n < max_tokens && d->preempt_check &&
          d->preempt_check(d->preempt_context, n)) {
        d->paused = 1;
        break;
      }
      continue;
    }
    if (copied)
      count = copied;
    // The previous block's rollback and fold (or DFlash2 commit), then this
    // block's drafts. A batched verification of pre_rows tokens is encoded
    // while they run; DFlash2 may then shrink the verified width from the
    // selector's per-slot confidences.
    d->sample_cursor = n;
    int head_pending, encoded = 0;
    double block_start_s = profile ? qd_dl_now() : 0;
    double before_gpu = d->gpu_seconds, selector_s = 0;
    double t_db0 = block_start_s, t_db1 = block_start_s;
    double t_ve0 = 0, t_ve1 = 0, t_dw = 0, t_re = 0, t_vh = 0, t_vw = 0;
    int df_draft = d->dflash && !copied && count > 0;
#ifdef QD_WIDTH_ROUTER
    int width_candidate = df_draft && count == 7;
    int width_trace = width_candidate && trial.mode != WIDTH_FROZEN;
    double width_start = width_trace ? qd_dl_now() : 0;
#endif
#if defined(QD_DRAFT_ROUTER) || defined(QD_ROW_ROUTER)
    int collect = router.policy == ROUTE_COLLECT && router_candidate(&router, remaining, copied != 0);
    double example_start = collect ? qd_dl_now() : 0;
#ifdef QD_ROW_ROUTER
    int single = router_selected(&router, remaining, copied != 0);
    char source = copied ? 'c' : single ? 's' : 'd';
    if (single) {
      // Still commit the preceding taps and rollback. Verify only the
      // pending token, exactly as on a one-row tail of a greedy request.
      df_draft = 0;
      count = 0;
    }
#else
    int use_mtp = router_mtp(&router, remaining, copied != 0);
    char source = copied ? 'c' : use_mtp ? 'm' : 'd';
    if (!router.retired && d->head_offset + 1 != d->position)
      return qd_dl_fail(d, "router draft history out of sync");
    if (use_mtp) {
      // The router always starts with DFlash2. A pending DFlash2 commit
      // owns the submission even on passes proposed by the MTP head.
      if (!dfb.commit_rows)
        return qd_dl_fail(d, "missing DFlash2 commit before MTP");
      df_draft = 0;
      count = d->depth;
      if (head_begin(d, &o, count, pending, hidden, 0, &head_pending))
        return -1;
    }
#endif
#endif
    uint32_t pre_rows = count + 1;
    if (df_draft && count >= 2 && last_df_rows < pre_rows)
      pre_rows = last_df_rows;
    // Timestamp collection requires synchronous dispatches. Check before
    // submitting the head, since slot encoding would fail before verify_encode.
    int overlap = !d->no_overlap && !stage_profiling();
    d->last_wait_s = 0;
    if (d->dflash) {
      // The copy history also holds the prompt.
      // The compact two-range projection is specific to the Q6 head.
      d->dflash_shortlist = qd_model_has_fast_decode(d->model) && !qd_model_has_exl3(d->model) &&
          (c->gram ? qd_dflash_use_shortlist(c->ids, c->count)
                   : qd_dflash_use_shortlist(tokens, n));
      if (dflash_begin(d, &dfb, pending, df_draft, overlap, &head_pending, &o.block))
        return -1;
      if (head_pending && df_draft)
        advise_anchor(d, pending);
      if (profile) {
        t_db1 = qd_dl_now();
        if (!overlap) {
          t_dw += d->last_wait_s;
          double adj = t_db1 - d->last_wait_s;
          t_db1 = adj > t_db0 ? adj : t_db0;
        }
      }
    } else if (head_begin(d, &o, copied ? 0 : count, pending, hidden,
                          d->batch && overlap, &head_pending)) {
      return -1;
    }
    if (head_pending) {
      if (profile)
        t_ve0 = qd_dl_now();
      int status = verify_encode(d, pre_rows);
      if (status < 0) {
        qd_dl_finish_slot(d, 0); // leave no submission pending
        d->broken = 1;
        return -1;
      }
      encoded = !status;
      // On copy blocks all verify tokens are already known: overlap their PLE
      // gather with the in-flight restore + head fold on the GPU.
      if (copied && encoded) {
        uint32_t pre_inputs[MAX_COPY + 1] = {pending};
        memcpy(pre_inputs + 1, guesses, count * sizeof *guesses);
        if (qd_dl_ple_plan(d, pre_inputs, count + 1) || qd_dl_ple_start(d)) {
          stage_discard_slot(1);
          qd_dl_finish_slot(d, 0);
          d->broken = 1;
          return -1;
        }
      }
      if (profile)
        t_ve1 = qd_dl_now();
    }
    float df_conf[QD_DFLASH_SLOTS] = {0};
    if (d->dflash) {
      d->last_wait_s = 0;
      if (dflash_end(d, &dfb, pending, df_draft, head_pending, guesses,
                     df_conf, profile ? &selector_s : NULL)) {
        if (encoded)
          stage_discard_slot(1);
        qd_dl_ple_finish(d);
        return -1;
      }
#ifdef QD_DRAFT_ROUTER
      // dflash_end has already waited for the combined submission.
      if (head_end(d, &o, use_mtp ? count : 0, 0, guesses)) {
        if (encoded)
          stage_discard_slot(1);
        qd_dl_ple_finish(d);
        return -1;
      }
#endif
      if (profile && head_pending)
        t_dw += d->last_wait_s;
      if (df_draft && count >= 2) {
        // Selected by local whole-request trials. Never let a sampled
        // continuation depend on timing or a greedy trial's fitted cost.
        uint32_t opt_rows = qd_plan.slope && !d->sampling
            ? qd_verify_width(df_conf, 3, count + 1, pre_rows, 0, 0.82,
                              qd_plan.slope, 0.020)
            : qd_dflash_choose_rows(df_conf, count + 1, pre_rows, d->sampling);
#ifdef QD_BLOCK_PROBE
        // The width depends on the last pass as well as confidence. A
        // scheduled pass needs the width of the edge the optimizer priced.
        if (probe.mode == 'r' && route == 'd' && probe.widths[n] >= 3 &&
            probe.widths[n] <= count + 1)
          opt_rows = probe.widths[n];
#endif
#ifdef QD_WIDTH_ROUTER
        if (width_candidate)
          opt_rows = width_pick(&trial, df_conf, pre_rows, opt_rows, encoded);
#endif
        last_df_rows = opt_rows;
        count = opt_rows - 1;
        if (encoded && opt_rows != pre_rows) {
          double tr0 = profile ? qd_dl_now() : 0;
          stage_discard_slot(1);
          encoded = 0;
          if (profile)
            t_re = qd_dl_now() - tr0;
        }
      }
    } else if (head_end(d, &o, copied ? 0 : count, head_pending, guesses)) {
      if (encoded)
        stage_discard_slot(1);
      qd_dl_ple_finish(d);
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
          return qd_dl_fail(d, "unmapped PLE convolution state");
        memcpy(d->ple_checkpoint, conv, sizeof d->ple_checkpoint);
      }
      double tv0 = profile ? qd_dl_now() : 0;
      d->last_wait_s = 0;
      if (encoded ? verify_commit(d, inputs, count + 1, verified)
                  : qd_dl_trunk_rows(d, inputs, count + 1, 1, verified))
        return -1;
      if (profile) {
        double tv_tot = qd_dl_now() - tv0;
        t_vw = d->last_wait_s;
        t_vh = tv_tot > t_vw ? tv_tot - t_vw : 0;
      }
      const uint16_t *rows_out = stage_data(d->residual[d->bank]);
      memcpy(verified_hidden, rows_out, (size_t)(count + 1) * STREAMS * 2);
      ++calls;
      if (d->sampling && d->gpu_topk) {
        if (sampled_rows(d, count, n, copied != 0, guesses, verified))
          return -1;
      } else if (d->sampling) {
        // Fallback when GPU top-k buffers are unavailable.
        for (uint32_t r = 0; r <= count; ++r) {
          const uint16_t *logits =
              count + 1 >= 3 ? (const uint16_t *)stage_data(d->batch_scores[count + 1]) +
                                   (size_t)r * VOCAB
                             : stage_data(d->scores);
          if (!logits)
            return qd_dl_fail(d, "unmapped vocabulary scores");
          verified[r] = qd_decoder_hold(d, qd_decoder_draw(d, logits, n + r), logits, n + r);
          if (verified[r] >= VOCAB)
            return qd_dl_fail(d, "invalid sampled token");
          if (r == count || verified[r] != guesses[r] || is_stop(d, guesses[r]))
            break;
          qd_decoder_seen(d, guesses[r]);
        }
      } else if (d->constraint && hold_rows(d, count, n, guesses, verified)) {
        return -1;
      }
      while (keep < count && verified[keep] == guesses[keep] &&
             !is_stop(d, guesses[keep]))
        ++keep;
#ifdef QD_BLOCK_PROBE
      char source = copied ? 'c' : !d->dflash ? 'm' : count ? 'd' : 's';
      probe_record(n, source, count + 1, keep + 1, verified, qd_dl_now() - probe_start);
      if (dense) {
        keep = 0;
        verified[0] = probe.ids[n];
      }
#endif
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
      if (qd_dl_trunk_step(d, input, 1, &verified[rows]))
        return -1;
      verified[rows] = qd_decoder_hold(d, verified[rows], stage_data(d->scores), n + i);
      if (verified[rows] >= VOCAB)
        return qd_dl_fail(d, "invalid output token");
      memcpy(verified_hidden[rows], stage_data(d->residual[d->bank]), STREAMS * 2);
      ++rows;
      ++calls;
      if (i == count || verified[i] != guesses[i] || is_stop(d, guesses[i]))
        break;
      ++keep;
    }
    ++blocks;
    proposed += count;
    accepted += keep;
    double verify_end_gpu = d->gpu_seconds;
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
#ifdef QD_WIDTH_ROUTER
      if (width_trace) {
        fprintf(stderr, "width_pass %u %u %u %u %.9f", n, pre_rows, count + 1, keep,
                qd_dl_now() - width_start);
        for (unsigned i = 0; i < 7; ++i)
          fprintf(stderr, " %.17g", df_conf[i]);
        fputc('\n', stderr);
      }
#endif
#if defined(QD_DRAFT_ROUTER) || defined(QD_ROW_ROUTER)
      // Pair features from the previous pass with this observed outcome.
      if (collect) {
        fprintf(stderr, "example %u %u %u %.9f", n, count + 1, rows, qd_dl_now() - example_start);
        for (unsigned i = 0; i < ROUTER_FEATURES; ++i)
          fprintf(stderr, " %.17g", router.features[i]);
        fputc('\n', stderr);
      }
      router_observe(&router, source, count, keep);
      if (df_draft && (router.policy == ROUTE_LEARNED || router.policy == ROUTE_COLLECT))
        router_features(&router, df_conf, count, keep, verified_hidden[rows - 1], STREAMS);
#endif
#ifdef QD_DRAFT_ROUTER
      if (!router.retired && n + rows < max_tokens) {
        // The first MTP prediction already appended (hidden, pending).
        // Replace every speculative suffix with actual target residuals.
        if (use_mtp) {
          d->head_offset = head_start + 1;
          if (keep && owe_fold(d, &o, keep, verified_hidden[0], guesses))
            return -1;
        } else {
          uint32_t ids[MAX_COPY + 1] = {pending};
          memcpy(ids + 1, guesses, keep * sizeof *guesses);
          memcpy(d->copy_fold[0], hidden, STREAMS * 2);
          memcpy(d->copy_fold[1], verified_hidden[0], (size_t)keep * STREAMS * 2);
          if (owe_fold(d, &o, rows, d->copy_fold[0], ids))
            return -1;
        }
      }
#endif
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
      memcpy(d->copy_fold[0], hidden, STREAMS * 2);
      memcpy(d->copy_fold[1], verified_hidden[0], (size_t)keep * STREAMS * 2);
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
    full_copies = copied == MAX_COPY && keep == copied ? full_copies + 1 : 0;
    for (uint32_t i = 0; i < keep; ++i)
      tokens[n++] = guesses[i];
    tokens[n++] = verified[rows - 1];
    memcpy(hidden, verified_hidden[rows - 1], STREAMS * 2);
    stopped = emit_new(d, tokens + n - rows, rows);
    if (c->gram)
      for (uint32_t i = n - rows; i < n; ++i)
        copy_add(c, tokens[i]);
    if (profile && (df_draft || copied)) {
      uint32_t w = count + 1;
      double el = qd_dl_now() - block_start_s;
      double db = t_db1 - t_db0;
      double ve = t_ve1 - t_ve0;
      double accounted = db + ve + t_dw + selector_s + t_re + t_vh + t_vw;
      double ph = el > accounted ? el - accounted : 0;
      dflash_block_timing *slot = df_draft ? &timings[w] : &copy_timings[w];
      slot->blocks++;
      slot->kept += keep;
      slot->reencoded += (df_draft && pre_rows != w);
      slot->draft_gpu += verify_start_gpu - before_gpu;
      slot->verify_gpu += verify_end_gpu - verify_start_gpu;
      slot->select += selector_s;
      slot->elapsed += el;
      slot->draft_begin += db;
      slot->verify_enc += ve;
      slot->draft_wait += t_dw;
      slot->reencode += t_re;
      slot->verify_host += t_vh;
      slot->verify_wait += t_vw;
      slot->post_host += ph;
    }
    if (!stopped && n < max_tokens && d->preempt_check &&
        d->preempt_check(d->preempt_context, n)) {
      d->paused = 1;
      break;
    }
  }
#if defined(QD_DRAFT_ROUTER) || defined(QD_ROW_ROUTER)
  fprintf(stderr, "router d=%u m=%u c=%u s=%u switches=%u accepted=%u proposed=%u\n",
          router.d, router.m, router.c, router.s, router.switches, router.accepted, router.proposed);
#endif
  d->generated = n;
#ifdef QD_VERIFY16_TRIAL
  fprintf(stderr, "verify16 %u %u %u %u %.9f\n", wide.passes, wide.emitted,
          wide.full, verify16_layers, wide.seconds);
#endif
#ifdef QD_WIDTH_ROUTER
  width_print(&trial);
#endif
  d->saved_last_df_rows = last_df_rows;
  // Leave the trunk and head/DFlash2 caches synced through all fed rows.
  if (d->dflash) {
    if (d->pending_delta) {
      dfb.flush_delta = d->pending_delta;
      dfb.flush_bank = d->bank;
      d->pending_delta = 0;
    }
    int sub = 0;
    double tf0 = profile ? qd_dl_now() : 0, tfg0 = d->gpu_seconds;
    if (dflash_begin(d, &dfb, 0, 0, 0, &sub, NULL) ||
        dflash_end(d, &dfb, 0, 0, sub, NULL, NULL, NULL))
      return -1;
    if (profile) {
      flush_wall = qd_dl_now() - tf0;
      flush_gpu = d->gpu_seconds - tfg0;
    }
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
                    "phase_ms=", n, blocks, (qd_dl_now() - t_start) * 1e3,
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
    double tot_db = 0, tot_ve = 0, tot_dw = 0, tot_sel = 0, tot_re = 0,
           tot_vh = 0, tot_vw = 0, tot_ph = 0, tot_dg = 0, tot_vg = 0, tot_el = 0;
    for (int kind = 0; kind < 2; ++kind) {
      const dflash_block_timing *arr = kind ? copy_timings : timings;
      const char *name = kind ? "copy" : "dflash";
      for (uint32_t w = 1; w <= QD_VERIFY_ROWS; ++w) {
        if (!arr[w].blocks)
          continue;
        fprintf(stderr,
                "dflash_detail kind=%s rows=%u blocks=%u kept=%u changed=%u "
                "draft_begin_ms=%.3f verify_enc_ms=%.3f draft_wait_ms=%.3f "
                "selector_ms=%.3f reencode_ms=%.3f verify_host_ms=%.3f "
                "verify_wait_ms=%.3f post_host_ms=%.3f draft_gpu_ms=%.3f "
                "verify_gpu_ms=%.3f block_ms=%.3f\n",
                name, w, arr[w].blocks, arr[w].kept, arr[w].reencoded,
                arr[w].draft_begin * 1e3, arr[w].verify_enc * 1e3,
                arr[w].draft_wait * 1e3, arr[w].select * 1e3,
                arr[w].reencode * 1e3, arr[w].verify_host * 1e3,
                arr[w].verify_wait * 1e3, arr[w].post_host * 1e3,
                arr[w].draft_gpu * 1e3, arr[w].verify_gpu * 1e3,
                arr[w].elapsed * 1e3);
        tot_db += arr[w].draft_begin;
        tot_ve += arr[w].verify_enc;
        tot_dw += arr[w].draft_wait;
        tot_sel += arr[w].select;
        tot_re += arr[w].reencode;
        tot_vh += arr[w].verify_host;
        tot_vw += arr[w].verify_wait;
        tot_ph += arr[w].post_host;
        tot_dg += arr[w].draft_gpu;
        tot_vg += arr[w].verify_gpu;
        tot_el += arr[w].elapsed;
      }
    }
    fprintf(stderr,
            "dflash_totals draft_begin_ms=%.3f verify_enc_ms=%.3f draft_wait_ms=%.3f "
            "selector_ms=%.3f reencode_ms=%.3f verify_host_ms=%.3f "
            "verify_wait_ms=%.3f post_host_ms=%.3f flush_ms=%.3f "
            "draft_gpu_ms=%.3f verify_gpu_ms=%.3f flush_gpu_ms=%.3f blocks_ms=%.3f\n",
            tot_db * 1e3, tot_ve * 1e3, tot_dw * 1e3, tot_sel * 1e3,
            tot_re * 1e3, tot_vh * 1e3, tot_vw * 1e3, tot_ph * 1e3,
            flush_wall * 1e3, tot_dg * 1e3, tot_vg * 1e3, flush_gpu * 1e3,
            tot_el * 1e3);
  }
  stats[0] = proposed;
  stats[1] = accepted;
  stats[2] = calls;
  stats[3] = blocks;
  stats[4] = drafted;
  return 0;
}
