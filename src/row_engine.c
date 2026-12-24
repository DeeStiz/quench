#include "row_engine.h"

#include "stage_device.h"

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
  if (load_ids(e, ids, rows) || e->build(e->graph, e->pos, rows, output, e->ops, &count) ||
      qd_graph_cache_run(&e->cache, e->ops, count, &e->gpu_seconds, e->error, e->error_size))
    return -1;
  e->pos += rows;
  return 0;
}

void qd_rows_discard(qd_rows_pipeline *p) {
  if (p->ready)
    stage_discard_slot(p->slot);
  p->ready = 0;
}

static int encode_row(qd_rows *e, uint32_t slot, uint32_t pos, qd_graph_variant **v) {
  uint32_t count;
  return e->build(e->graph, pos, 1, QD_ROWS_LAST, e->ops, &count)
             ? -1
             : qd_graph_cache_encode_slot(&e->cache, slot, e->ops, count, v, e->error,
                                          e->error_size);
}

int qd_rows_step(qd_rows *e, uint32_t id, int more, qd_rows_pipeline *p) {
  if (stage_profiling()) {
    qd_rows_discard(p);
    return qd_rows_run(e, &id, 1, QD_ROWS_LAST);
  }
  uint32_t slot = p->next_slot;
  qd_graph_variant *v = NULL;
  if (load_ids(e, &id, 1)) {
    qd_rows_discard(p);
    return -1;
  }
  if (p->ready && p->pos == e->pos) {
    slot = p->slot;
    v = p->variant;
    p->ready = 0;
  } else {
    qd_rows_discard(p);
    if (encode_row(e, slot, e->pos, &v))
      return -1;
  }
  if (stage_commit_slot(slot))
    return EFAIL(e, "cannot commit Metal slot %u", slot);
  qd_graph_cache_set_slot_in_flight(&e->cache, slot, v);
  if (more) {
    qd_graph_variant *next = NULL;
    int st = encode_row(e, slot ^ 1u, e->pos + 1u, &next);
    if (st < 0) {
      char ignored[8];
      qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, ignored, sizeof ignored);
      return -1;
    }
    if (!st)
      *p = (qd_rows_pipeline){.ready = 1, .slot = slot ^ 1u, .pos = e->pos + 1u, .variant = next};
  }
  if (qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, e->error, e->error_size)) {
    qd_rows_discard(p);
    return -1;
  }
  p->next_slot = slot ^ 1u;
  e->pos += 1u;
  return 0;
}

// ---- Requests ---------------------------------------------------------------

void qd_rows_begin(qd_rows *e, qd_engine_result *r) {
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
}

int qd_rows_check(qd_rows *e, const qd_engine_request *q) {
  if (e->failed)
    return EFAIL(e, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, q->count, q->max_tokens))
    return EFAIL(e, "request exceeds capacity %u", e->options.capacity);
  for (uint32_t i = 0; i < q->count; ++i)
    if (q->ids[i] >= e->vocab)
      return EFAIL(e, "token ID outside vocabulary");
  return 0;
}

int qd_rows_start(qd_rows *e, const qd_engine_request *q, uint32_t *out, qd_engine_result *r,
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

int qd_rows_prefill(qd_rows *e, const qd_engine_request *q, qd_engine_result *r) {
  e->reusing = q->reuse;
  if (e->reusing) {
    if (q35_park_resume(&e->park, stage_data, q->ids, q->count, r))
      return EFAIL(e, "cannot allocate a prompt snapshot");
  } else {
    q35_park_clear_live(&e->park);
  }
  // Positions are written before they are read, so a cold start needs no reset.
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
      q35_park_save_turn(&e->park, stage_data, turn);
    if (end < q->count && q->prefill_progress && q->prefill_progress(q->context, end, q->count)) {
      q35_park_clear_live(&e->park);
      e->reusing = 0;
      return 1;
    }
  }
  if (e->reusing)
    q35_park_save_prompt(&e->park, stage_data, q->ids, q->count, r->reused);
  return 0;
}

int64_t qd_rows_pick(qd_rows *e, const qd_rows_job *j, int verified, uint32_t row) {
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

int qd_rows_pause(qd_rows *e, const qd_rows_job *j, uint32_t n, double gpu_s) {
  const qd_engine_request *q = j->q;
  if (*q->turn_out || j->stop_count > QD_TURN_MAX_STOPS)
    return 0;
  size_t bytes = q35_park_turn_bytes(&e->park, e->pos);
  uint64_t total = sizeof(qd_turn_state) + ((uint64_t)j->prompt + n) * sizeof(uint32_t) + bytes;
  if (q->turn_max_bytes && total > q->turn_max_bytes)
    return 0;
  qd_turn_state *ts = qd_turn_state_new();
  uint8_t *device = malloc(bytes ? bytes : 1);
  if (!ts || !device ||
      qd_turn_state_set_ids(ts, e->history, j->prompt, e->history + j->prompt, n)) {
    free(device);
    qd_turn_state_free(ts);
    return EFAIL(e, "cannot save the turn");
  }
  q35_park_turn_transfer(&e->park, stage_data, device, e->pos, 0);
  ts->arch = e->arch;
  ts->capacity = e->options.capacity;
  ts->pos = e->pos;
  ts->pending_id = e->history[j->prompt + n - 1u];
  ts->max_tokens = j->max_tokens;
  ts->stop_count = j->stop_count;
  if (j->stop_count)
    memcpy(ts->stops, j->stops, j->stop_count * sizeof *j->stops);
  ts->has_sampling = j->sampling != NULL;
  if (j->sampling) {
    ts->sampling = *j->sampling;
    ts->sampler_rng = qs_rng(e->sampler);
  }
  ts->copy_misses = e->copier.misses;
  ts->copy_pause = e->copier.pause;
  ts->reuse = (uint32_t)e->reusing;
  memcpy(ts->stats_mtp, j->r->mtp, sizeof ts->stats_mtp);
  memcpy(ts->stats_copy, j->r->copy, sizeof ts->stats_copy);
  ts->first_id_s = j->r->first_id_s;
  ts->decode_gpu_s = gpu_s;
  ts->device_state = device;
  ts->device_bytes = bytes;
  q35_park_clear_live(&e->park);
  *q->turn_out = ts;
  return 1;
}

int qd_rows_resume(qd_rows *e, const qd_engine_request *q, qd_engine_result *r, qd_rows_job *j) {
  const qd_turn_state *ts = q->resume_turn;
  if (e->failed || qd_turn_state_validate(ts, e->arch, e->options.capacity, e->vocab) ||
      ts->device_bytes != q35_park_turn_bytes(&e->park, ts->pos))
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
  q35_park_clear_live(&e->park);
  q35_park_turn_transfer(&e->park, stage_data, ts->device_state, ts->pos, 1);
  if (e->reusing)
    q35_park_adopt(&e->park, ts->ids, ts->prompt_count + ts->generated);
  e->pos = ts->pos;
  memcpy(e->history, ts->ids, ((size_t)ts->prompt_count + ts->generated) * sizeof *ts->ids);
  e->copier.misses = ts->copy_misses;
  e->copier.pause = ts->copy_pause;
  memcpy(r->mtp, ts->stats_mtp, sizeof r->mtp);
  memcpy(r->copy, ts->stats_copy, sizeof r->copy);
  r->first_id_s = ts->first_id_s;
  return 0;
}
