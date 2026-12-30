// Pure-C23 deterministic turn-state snapshot implementation (see turn_state.h).
#include "turn_state.h"

#include <stdlib.h>
#include <string.h>

qd_turn_state *qd_turn_state_new(void) {
  qd_turn_state *ts = calloc(1, sizeof *ts);
  if (ts)
    ts->version = QD_TURN_STATE_VERSION;
  return ts;
}

void qd_turn_state_free(qd_turn_state *ts) {
  if (!ts)
    return;
  free(ts->ids);
  free(ts->carry);
  free(ts->aux);
  free(ts->device_state);
  if (ts->release_prompt)
    ts->release_prompt(ts->prompt.data);
  free(ts->prompt.data);
  free(ts->header.data);
  free(ts);
}

int qd_turn_fits(uint64_t limit, uint32_t prompt, uint32_t generated,
                 uint64_t device, uint64_t extra) {
  if (!limit)
    limit = UINT64_MAX;
  uint64_t base = sizeof(qd_turn_state) + ((uint64_t)prompt + generated) * sizeof(uint32_t);
  return device <= SIZE_MAX && base <= limit && device <= limit - base &&
         extra <= limit - base - device;
}

qd_turn_state *qd_turn_capture(const qd_turn_source *src, size_t device_bytes) {
  if (!src->gen_count || src->stop_count > QD_TURN_MAX_STOPS ||
      (src->stop_count && !src->stops))
    return NULL;
  qd_turn_state *ts = qd_turn_state_new();
  if (!ts)
    return NULL;
  if (qd_turn_state_set_ids(ts, src->prompt, src->prompt_count, src->generated, src->gen_count) ||
      (device_bytes && !(ts->device_state = malloc(device_bytes)))) {
    qd_turn_state_free(ts);
    return NULL;
  }
  ts->device_bytes = device_bytes;
  ts->arch = src->arch;
  ts->capacity = src->capacity;
  ts->pos = src->pos;
  ts->pending_id = src->generated[src->gen_count - 1u];
  ts->max_tokens = src->max_tokens;
  ts->stop_count = src->stop_count;
  if (src->stop_count)
    memcpy(ts->stops, src->stops, src->stop_count * sizeof *src->stops);
  if (src->sampling) {
    ts->has_sampling = 1;
    ts->sampling = *src->sampling;
    ts->sampler_rng = src->sampler_rng;
  }
  ts->copy_misses = src->copy_misses;
  ts->copy_pause = src->copy_pause;
  ts->reuse = src->reuse;
  if (src->mtp)
    memcpy(ts->stats_mtp, src->mtp, sizeof ts->stats_mtp);
  if (src->copy)
    memcpy(ts->stats_copy, src->copy, sizeof ts->stats_copy);
  ts->first_id_s = src->first_id_s;
  ts->decode_gpu_s = src->decode_gpu_s;
  return ts;
}

uint64_t qd_turn_state_bytes(const qd_turn_state *ts) {
  if (!ts)
    return 0;
  uint64_t id_count = (uint64_t)ts->prompt_count + ts->generated;
  return (uint64_t)sizeof(*ts) + id_count * sizeof(uint32_t) + ts->carry_bytes +
         ts->aux_bytes + ts->device_bytes + ts->prompt.bytes + ts->header.bytes;
}

uint8_t *qd_turn_state_mark(qd_turn_state *ts, uint64_t limit, uint32_t length,
                            size_t bytes, uint8_t **move) {
  if (!ts->reuse || !length || length > ts->prompt_count || !bytes)
    return NULL;
  qd_turn_mark *mark = length == ts->prompt_count ? &ts->prompt : &ts->header;
  uint64_t used = qd_turn_state_bytes(ts);
  if (!limit)
    limit = UINT64_MAX;
  if (mark->data || used >= limit || bytes > limit - used)
    return NULL;
  uint8_t *p = move ? *move : malloc(bytes);
  if (!p)
    return NULL;
  *mark = (qd_turn_mark){.data = p, .bytes = bytes, .length = length};
  if (move)
    *move = NULL;
  return p;
}

uint32_t qd_turn_mark_restore(qd_turn_mark *mark, uint8_t **dst, size_t bytes) {
  if (!mark->data || mark->bytes != bytes || !mark->length || mark->descriptor_size)
    return 0;
  uint32_t length = mark->length;
  free(*dst);
  *dst = mark->data;
  *mark = (qd_turn_mark){0};
  return length;
}

void qd_turn_move_prompt(qd_turn_state *ts, uint64_t limit, void *slot, size_t size,
                         uint64_t buffers, void (*release)(void *)) {
  if (!ts->reuse || !size || size > UINT32_MAX || buffers > SIZE_MAX - size || !release)
    return;
  uint8_t *p = malloc(size);
  if (!p)
    return;
  if (!qd_turn_state_mark(ts, limit, ts->prompt_count, size + buffers, &p)) {
    free(p);
    return;
  }
  memcpy(ts->prompt.data, slot, size);
  memset(slot, 0, size);
  ts->prompt.descriptor_size = (uint32_t)size;
  ts->release_prompt = release;
}

int qd_turn_install_prompt(qd_turn_state *ts, void *slot, size_t size,
                           void (*release)(void *)) {
  if (!release || ts->release_prompt != release || !ts->prompt.data ||
      ts->prompt.descriptor_size != size)
    return 0;
  release(slot);
  memcpy(slot, ts->prompt.data, size);
  free(ts->prompt.data);
  ts->prompt = (qd_turn_mark){0};
  ts->release_prompt = NULL;
  return 1;
}

void qd_turn_save_logits(qd_turn_state *ts, uint64_t limit, uint32_t length,
                         uint32_t token, const uint16_t *logits, uint32_t vocab) {
  if (length != ts->prompt_count || token >= vocab || !logits)
    return;
  size_t bytes = (size_t)vocab * sizeof *logits;
  uint8_t *p = qd_turn_state_mark(ts, limit, length, bytes, NULL);
  if (p) {
    memcpy(p, logits, bytes);
    ts->prompt_token = token;
  }
}

uint32_t qd_turn_restore_logits(const qd_turn_state *ts, uint32_t *token,
                                uint16_t *logits, uint32_t vocab) {
  size_t bytes = (size_t)vocab * sizeof *logits;
  if (!ts->prompt.data || ts->prompt.descriptor_size || ts->prompt.bytes != bytes ||
      ts->prompt_token >= vocab)
    return 0;
  memcpy(logits, ts->prompt.data, bytes);
  *token = ts->prompt_token;
  return ts->prompt_count;
}

int qd_turn_state_set_ids(qd_turn_state *ts, const uint32_t *prompt,
                          uint32_t prompt_count, const uint32_t *gen,
                          uint32_t gen_count) {
  if (!ts || (prompt_count && !prompt) || (gen_count && !gen))
    return -1;
  uint64_t total = (uint64_t)prompt_count + gen_count;
  if (total > QD_ENGINE_MAX_CAPACITY + 1u)
    return -1;
  uint32_t *buf = total ? malloc((size_t)total * sizeof *buf) : NULL;
  if (total && !buf)
    return -1;
  if (prompt_count)
    memcpy(buf, prompt, (size_t)prompt_count * sizeof *buf);
  if (gen_count)
    memcpy(buf + prompt_count, gen, (size_t)gen_count * sizeof *buf);
  free(ts->ids);
  ts->ids = buf;
  ts->prompt_count = prompt_count;
  ts->generated = gen_count;
  return 0;
}

int qd_turn_state_set_bytes(uint8_t **dst, size_t *dst_len, const void *src,
                            size_t len) {
  if (!dst || !dst_len || (len && !src))
    return -1;
  uint8_t *buf = len ? malloc(len) : NULL;
  if (len && !buf)
    return -1;
  if (len)
    memcpy(buf, src, len);
  free(*dst);
  *dst = buf;
  *dst_len = len;
  return 0;
}

int qd_turn_state_validate(const qd_turn_state *ts, uint32_t arch,
                           uint32_t capacity, uint32_t vocab) {
  if (!ts || ts->version != QD_TURN_STATE_VERSION || ts->arch != arch ||
      ts->capacity != capacity || !ts->prompt_count || !ts->generated ||
      !ts->max_tokens || ts->generated >= ts->max_tokens || !ts->ids ||
      ts->stop_count > QD_TURN_MAX_STOPS)
    return -1;
  if (ts->pos != ts->prompt_count + ts->generated - 1u)
    return -1;
  if (!qd_request_fits(capacity, ts->prompt_count, ts->max_tokens))
    return -1;
  if (ts->pending_id >= vocab || ts->ids[ts->pos] != ts->pending_id)
    return -1;
  for (uint32_t i = 0; i < ts->prompt_count + ts->generated; ++i)
    if (ts->ids[i] >= vocab)
      return -1;
  if (ts->carry_bytes && !ts->carry)
    return -1;
  if (ts->aux_bytes && !ts->aux)
    return -1;
  if (ts->device_bytes && !ts->device_state)
    return -1;
  if ((ts->prompt.bytes && (!ts->prompt.data || ts->prompt.length != ts->prompt_count)) ||
      (ts->header.bytes && (!ts->header.data || !ts->header.length ||
                            ts->header.length >= ts->prompt_count)))
    return -1;
  return 0;
}
