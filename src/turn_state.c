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
  free(ts);
}

uint64_t qd_turn_state_bytes(const qd_turn_state *ts) {
  if (!ts)
    return 0;
  uint64_t id_count = (uint64_t)ts->prompt_count + ts->generated;
  return (uint64_t)sizeof(*ts) + id_count * sizeof(uint32_t) + ts->carry_bytes +
         ts->aux_bytes + ts->device_bytes;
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
  return 0;
}
