#include "row_engine.h"

#include "stage_device.h"
#include "vision.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EFAIL(e, ...) qd_rows_fail((e)->error, (e)->error_size, __VA_ARGS__)

double qd_rows_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int qd_rows_fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// ---- Forward passes ---------------------------------------------------------

static int load_ids(qd_rows *e, const uint32_t *ids, uint32_t rows) {
  uint32_t *dev = stage_data(e->io_ids);
  if (!dev)
    return EFAIL(e, "unmapped token buffer");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  return 0;
}

int qd_rows_run(qd_rows *e, const uint32_t *ids, uint32_t rows, qd_rows_output output) {
  uint32_t count;
  if (load_ids(e, ids, rows) || e->build(e->graph, e->pos, rows, output, e->ops, &count))
    return -1;
  if (e->run_ops) {
    if (e->run_ops(e->run_context, e->ops, count, rows))
      return -1;
  } else if (qd_graph_cache_run(&e->cache, e->ops, count, &e->gpu_seconds, e->error,
                                e->error_size)) {
    return -1;
  }
  e->pos += rows;
  return 0;
}

static int build_step(void *engine, uint32_t pos, qd_op *ops, uint32_t *count) {
  const qd_rows *e = engine;
  return e->build(e->graph, pos, 1, QD_ROWS_LAST, ops, count);
}

int qd_rows_step(qd_rows *e, uint32_t id, int more, qd_step_pipeline *p) {
  if (stage_profiling() || e->run_ops) {
    qd_step_discard(p);
    return qd_rows_run(e, &id, 1, QD_ROWS_LAST);
  }
  if (load_ids(e, &id, 1)) {
    qd_step_discard(p);
    return -1;
  }
  if (qd_step_run(&e->cache, p, e->pos, more, build_step, e, e->ops, &e->gpu_seconds, e->error,
                  e->error_size))
    return -1;
  e->pos += 1u;
  return 0;
}

// ---- Requests ---------------------------------------------------------------

typedef struct {
  const qd_engine_request *q;
  qd_engine_result *r;
  uint32_t *out; // receives the emitted IDs when set
  uint32_t prompt, max_tokens;
  const uint32_t *stops;
  uint32_t stop_count;
  const qd_engine_sampling *sampling; // NULL: greedy
  int copies;
  double start, gpu_base;
} qd_rows_job;

static void qd_rows_begin(qd_rows *e, qd_engine_result *r) {
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
}

static int qd_rows_check(qd_rows *e, const qd_engine_request *q) {
  if (e->failed)
    return EFAIL(e, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, q->count, q->max_tokens))
    return EFAIL(e, "request exceeds capacity %u", e->options.capacity);
  for (uint32_t i = 0; i < q->count; ++i)
    if (q->ids[i] >= e->vocab)
      return EFAIL(e, "token ID outside vocabulary");
  return 0;
}

static int qd_rows_start(qd_rows *e, const qd_engine_request *q, uint32_t *out, qd_engine_result *r,
                         qd_rows_job *j) {
  *j = (qd_rows_job){.q = q, .r = r, .out = out, .prompt = q->count, .max_tokens = q->max_tokens,
                     .stops = q->stops, .stop_count = q->stop_count,
                     .copies = e->copier.gram != 0, .start = qd_rows_now()};
  if (q->sampling && q->sampling->temperature > 0.f)
    j->sampling = q->sampling;
  if (j->sampling && qs_begin(&e->sampler, e->vocab, j->sampling, q->ids, q->count))
    return EFAIL(e, "invalid sampling parameters or allocation failure");
  e->failed = 1;
  memcpy(e->history, q->ids, (size_t)q->count * sizeof *e->history);
  e->copier.misses = e->copier.pause = 0;
  return 0;
}

static int qd_rows_prefill(qd_rows *e, const qd_engine_request *q, qd_engine_result *r) {
  e->reusing = q->reuse;
  if (e->reusing) {
    if (qd_park_resume(&e->park, stage_data, q->ids, q->count, r))
      return EFAIL(e, "cannot allocate a prompt snapshot");
  } else {
    qd_park_clear_live(&e->park);
  }
  // The graph builder resets any recurrent state on a cold start.
  e->pos = r->reused;
  uint32_t turn = e->reusing && q->turn_mark > e->pos && q->turn_mark < q->count ? q->turn_mark : 0;
  r->chunk_seconds = e->chunk_s;
  while (e->pos < q->count) {
    uint32_t start = e->pos, end = q->count - start > e->options.chunk ? start + e->options.chunk
                                                                       : q->count;
    for (uint32_t s = 0; s < q->split_count; ++s)
      if (q->splits[s] > start && q->splits[s] < end)
        end = q->splits[s];
    if (turn > start && turn < end)
      end = turn;
    double t = qd_rows_now();
    if (qd_rows_run(e, q->ids + start, end - start,
                    end == q->count ? QD_ROWS_LAST : QD_ROWS_STATE))
      return -1;
    e->chunk_s[r->chunks++] = qd_rows_now() - t;
    if (turn && end == turn)
      qd_park_save_turn(&e->park, stage_data, turn);
    if (end < q->count && q->prefill_progress && q->prefill_progress(q->context, end, q->count)) {
      qd_park_clear_live(&e->park);
      e->reusing = 0;
      return 1;
    }
  }
  if (e->reusing)
    qd_park_save_prompt(&e->park, stage_data, q->ids, q->count, r->reused);
  return 0;
}

static int64_t qd_rows_pick(qd_rows *e, const qd_rows_job *j, int verified, uint32_t row) {
  uint32_t V = e->vocab;
  const uint16_t *logits = (const uint16_t *)stage_data(e->logits) + (size_t)row * V;
  int64_t id = j->sampling ? qs_draw(e->sampler, logits, NULL)
               : verified  ? ((const uint32_t *)stage_data(e->row_tokens))[row]
                           : *(const uint32_t *)stage_data(e->token);
  if (id < 0 || id >= V)
    return -1;
  uint32_t held = qs_hold(j->q->constraint, (uint32_t)id, logits, V,
                          j->sampling ? e->sampler : NULL);
  return held < V ? (int64_t)held : -1;
}

// ---- Pausing ----------------------------------------------------------------

static int qd_rows_pause(qd_rows *e, const qd_rows_job *j, uint32_t n, double gpu_s) {
  const qd_engine_request *q = j->q;
  if (*q->turn_out || j->stop_count > QD_TURN_MAX_STOPS)
    return 0;
  size_t bytes = qd_park_turn_bytes(&e->park, e->pos);
  if (!qd_turn_fits(q->turn_max_bytes, j->prompt, n, bytes, 0))
    return 0;
  const qd_turn_source source = {
      .arch = e->arch, .capacity = e->options.capacity, .pos = e->pos,
      .prompt = e->history, .prompt_count = j->prompt,
      .generated = e->history + j->prompt, .gen_count = n,
      .max_tokens = j->max_tokens, .stops = j->stops, .stop_count = j->stop_count,
      .sampling = j->sampling, .sampler_rng = j->sampling ? qs_rng(e->sampler) : 0,
      .copy_misses = e->copier.misses, .copy_pause = e->copier.pause,
      .reuse = (uint32_t)e->reusing, .mtp = j->r->mtp, .copy = j->r->copy,
      .first_id_s = j->r->first_id_s, .decode_gpu_s = gpu_s,
  };
  qd_turn_state *ts = qd_turn_capture(&source, bytes);
  if (!ts)
    return EFAIL(e, "cannot save the turn");
  if (bytes)
    qd_park_turn_transfer(&e->park, stage_data, ts->device_state, e->pos, 0);
  qd_park_pause_marks(&e->park, ts, q->turn_max_bytes);
  *q->turn_out = ts;
  return 1;
}

static int qd_rows_resume(qd_rows *e, const qd_engine_request *q, qd_engine_result *r,
                          qd_rows_job *j) {
  const qd_turn_state *ts = q->resume_turn;
  if (e->failed || qd_turn_state_validate(ts, e->arch, e->options.capacity, e->vocab) ||
      ts->device_bytes != qd_park_turn_bytes(&e->park, ts->pos))
    return EFAIL(e, "invalid turn state");
  *j = (qd_rows_job){.q = q, .r = r, .prompt = ts->prompt_count, .max_tokens = ts->max_tokens,
                     .stops = ts->stops, .stop_count = ts->stop_count,
                     .sampling = ts->has_sampling ? &ts->sampling : NULL,
                     .copies = e->copier.gram != 0, .start = qd_rows_now(),
                     .gpu_base = ts->decode_gpu_s};
  if (j->sampling && qs_restore(&e->sampler, e->vocab, j->sampling, ts->sampler_rng, ts->ids,
                                ts->prompt_count, ts->generated))
    return EFAIL(e, "cannot restore the sampler");
  e->failed = 1;
  e->reusing = q->reuse && ts->reuse;
  qd_park_turn_transfer(&e->park, stage_data, ts->device_state, ts->pos, 1);
  if (e->reusing)
    qd_park_resume_marks(&e->park, q->resume_turn);
  e->pos = ts->pos;
  memcpy(e->history, ts->ids, ((size_t)ts->prompt_count + ts->generated) * sizeof *ts->ids);
  e->copier.misses = ts->copy_misses;
  e->copier.pause = ts->copy_pause;
  memcpy(r->mtp, ts->stats_mtp, sizeof r->mtp);
  memcpy(r->copy, ts->stats_copy, sizeof r->copy);
  r->first_id_s = ts->first_id_s;
  return 0;
}

// ---- Decoding ---------------------------------------------------------------

// The last emitted ID stays pending. On a stop inside a verify block, leave
// exactly the logits and greedy ID a single-row forward would have left.
static void keep_scores(qd_rows *e, uint32_t row) {
  uint16_t *all = stage_data(e->logits);
  memmove(all, all + (size_t)row * e->vocab, (size_t)e->vocab * sizeof *all);
  *(uint32_t *)stage_data(e->token) = ((uint32_t *)stage_data(e->row_tokens))[row];
}

// Copies have priority. Both sources must leave room for the last ID,
// which is emitted but never forwarded.
static int propose(qd_rows *e, const qd_rows_policy *policy, const qd_rows_job *j,
                   uint32_t n, uint32_t *block, int *copied) {
  uint32_t room = j->max_tokens - n;
  if (room > policy->verify_rows)
    room = policy->verify_rows;
  uint32_t drafts = j->copies ? qd_copy_propose(&e->copier, e->history, j->prompt + n,
                                                room, block + 1)
                              : 0;
  if (drafts && policy->limit_copies) {
    uint32_t limit = policy->limit_copies(policy->context, e->pos, drafts);
    if (limit < drafts)
      drafts = limit;
  }
  *copied = drafts != 0;
  if (drafts || !policy->propose || room <= 1u)
    return (int)drafts;
  int proposed = policy->propose(policy->context, block[0], room - 1u, block + 1,
                                 j->sampling != NULL);
  if (proposed >= (int)room)
    return EFAIL(e, "draft exceeds verification block");
  return proposed;
}

static int decode(qd_rows *e, const qd_rows_policy *policy, const qd_rows_job *j) {
  const qd_engine_request *q = j->q;
  const qd_turn_state *ts = q->resume_turn;
  qd_engine_result *r = j->r;
  uint32_t n = ts ? ts->generated : 0, id = ts ? ts->pending_id : 0;
  uint32_t block[QD_ROWS_MAX_VERIFY], drafts = 0, row = 0, start = 0;
  int copied = 0, pending = ts != NULL, status = -1;
  double first_at = qd_rows_now(), gpu0 = e->gpu_seconds;
  qd_step_pipeline p = {0};
  for (;;) {
    if (!pending) {
      int64_t choice = qd_rows_pick(e, j, drafts != 0, row);
      if (choice < 0) {
        EFAIL(e, "%s", policy->pick_error ? policy->pick_error
                                          : "no finite logits, or no ID may come next");
        goto done;
      }
      id = (uint32_t)choice;
      if (!n)
        r->first_id_s = (first_at = qd_rows_now()) - j->start;
      if (j->out)
        j->out[n] = id;
      ++n;
      int stop = n >= j->max_tokens;
      for (uint32_t s = 0; s < j->stop_count; ++s)
        stop |= j->stops[s] == id;
      // Test stop IDs before replacement, but accept drafts and advance
      // sampler/history using the ID the client actually kept.
      if (q->emit && q->emit(q->context, &id, 1))
        stop = 1;
      int accepted = row < drafts && id == block[row + 1u];
      if (accepted)
        ++r->mtp[1], r->copy[2] += (uint32_t)copied;
      if (drafts && (stop || !accepted)) {
        if (policy->commit && policy->commit(policy->context, row + 1u))
          goto done;
        e->pos = start + row + 1u;
        if (stop)
          keep_scores(e, row);
      }
      if (stop)
        break;
      if (id >= e->vocab) {
        EFAIL(e, "replacement token outside vocabulary");
        goto done;
      }
      if (j->sampling)
        qs_record(e->sampler, id);
      if (e->reusing)
        qd_park_push_live(&e->park, id);
      e->history[j->prompt + n - 1u] = id;
      if (accepted) {
        ++row;
        continue;
      }
      if (drafts && policy->observe)
        policy->observe(drafts, row);
      if (copied)
        qd_copy_observe(&e->copier, drafts, row);
      if (q->preempt_check && q->turn_out && q->preempt_check(q->context, n)) {
        qd_step_discard(&p);
        int st = qd_rows_pause(e, j, n, j->gpu_base + e->gpu_seconds - gpu0);
        if (st < 0)
          goto done;
        if (st)
          break;
      }
    }
    pending = 0;
    if (!policy->verify_rows) {
      if (qd_rows_run(e, &id, 1, QD_ROWS_LAST))
        goto done;
      continue;
    }
    block[0] = id;
    start = e->pos;
    row = 0;
    int proposed = propose(e, policy, j, n, block, &copied);
    if (proposed < 0)
      goto done;
    drafts = (uint32_t)proposed;
    ++r->mtp[2];
    if (drafts) {
      qd_step_discard(&p);
      if (copied)
        ++r->copy[0], r->copy[1] += drafts;
      r->mtp[0] += drafts, ++r->mtp[3];
      if (qd_rows_run(e, block, drafts + 1u, QD_ROWS_VERIFY))
        goto done;
    } else if (qd_rows_step(e, id, !policy->propose && n + 1u < j->max_tokens, &p)) {
      goto done;
    }
  }
  status = 0;
done:
  qd_step_discard(&p);
  if (status && !policy->verify_rows)
    return status;
  r->generated = n;
  r->decode_wall_s = qd_rows_now() - first_at;
  r->decode_gpu_s = j->gpu_base + e->gpu_seconds - gpu0;
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  r->scratch_bytes = *policy->scratch_bytes;
  return status;
}

int qd_rows_request(qd_rows *e, const qd_rows_policy *policy, const qd_engine_request *q,
                    uint32_t *out, qd_engine_result *r) {
  qd_rows_begin(e, r);
  if (q->turn_out)
    *q->turn_out = NULL;
  if (policy->verify_rows > QD_ROWS_MAX_VERIFY)
    return EFAIL(e, "verify block too large");
  qd_rows_job j;
  if (q->resume_turn) {
    if (qd_rows_resume(e, q, r, &j))
      return -1;
  } else {
    if (qd_rows_check(e, q))
      return -1;
    if (q->vision && !policy->vision)
      return EFAIL(e, "%s takes no images", policy->name);
    if (q->vision && (q->reuse || !policy->image_token || q->vision->pad != policy->image_token ||
                      !qv_valid(q->vision, q->ids, q->count, policy->hidden)))
      return EFAIL(e, "invalid image input");
    if (qd_rows_start(e, q, out, r, &j))
      return -1;
    if (policy->vision)
      *policy->vision = q->vision;
    int st = qd_rows_prefill(e, q, r);
    if (policy->vision)
      *policy->vision = NULL;
    if (st < 0)
      return -1;
    if (st) { // cancelled during prefill
      e->failed = 0;
      return 0;
    }
  }
  if (decode(e, policy, &j))
    return -1;
  e->failed = 0;
  return 0;
}
