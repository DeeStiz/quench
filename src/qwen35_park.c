// Qwen3.5 live conversation reuse, prompt snapshots and bounded host-RAM
// parking (see qwen35_park.h).
#include "qwen35_park.h"
#include "park_copy.h"
#include "park_shed.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

static unsigned char *queue(pc_batch *b, unsigned char *p, void *device, size_t n,
                            int restore) {
  if (restore)
    pc_add(b, device, p, n);
  else
    pc_add(b, p, device, n);
  return p + n;
}

// The rolling state (always) and the first rows of every attention cache,
// packed in visit order, to or from p.
static void transfer_state(const q35_park_store *st, q35_stage_data_fn data_fn,
                           unsigned char *p, uint32_t rows, int restore) {
  const q35_park_layout *l = &st->l;
  pc_batch b = {0};
  p = queue(&b, p, data_fn(l->logits), (size_t)l->vocab * 2u, restore);
  p = queue(&b, p, data_fn(l->token), sizeof(uint32_t), restore);
  size_t stride = (size_t)l->capacity * l->kv_row_bytes, n = (size_t)rows * l->kv_row_bytes;
  for (uint32_t v = 0; v < l->visits; ++v) {
    const q35_park_state *s = &l->state[v];
    if (s->kind == 'L') {
      p = queue(&b, p, data_fn(s->a), l->conv_bytes, restore);
      p = queue(&b, p, data_fn(s->b), l->rec_bytes, restore);
    } else if (rows) {
      unsigned char *k = data_fn(s->a), *vv = data_fn(s->b);
      for (uint32_t h = 0; h < l->kv_heads; ++h) {
        p = queue(&b, p, k + h * stride, n, restore);
        p = queue(&b, p, vv + h * stride, n, restore);
      }
    }
  }
  pc_run(&b);
  pc_free(&b);
}

static void discard(q35_history *h) {
  free(h->packed);
  free(h->mark);
  free(h->turn_mark);
  free(h->ids);
  *h = (q35_history){0};
}

static q35_history take_parked(q35_park_store *st, uint32_t i) {
  q35_history h = st->parked[i];
  st->parked_bytes -= h.bytes;
  --st->parked_count;
  memmove(&st->parked[i], &st->parked[i + 1], (st->parked_count - i) * sizeof h);
  st->parked[st->parked_count] = (q35_history){0};
  return h;
}

// Copy the live conversation to host memory and leave live empty. A
// conversation that cannot be parked (no budget, too large, no memory) is
// dropped. The mark comes along when the prompt is part of the history.
static void park_live(q35_park_store *st, q35_stage_data_fn data_fn) {
  q35_history *h = &st->live;
  size_t packed = st->rolling_bytes + st->kv_bytes_per_row * h->length;
  int mark = h->mark && h->prompt && h->prompt <= h->length;
  int turn = h->turn_mark && h->turn && h->turn <= h->length;
  size_t bytes = packed + (mark + turn) * st->rolling_bytes + (size_t)h->length * sizeof(uint32_t);
  if (!h->length || !st->park_count || bytes > st->park_bytes) {
    h->length = h->prompt = 0;
    return;
  }
  while (st->parked_count && (st->parked_count >= Q35_PARK_MAX ||
                              st->parked_count >= st->park_count ||
                              st->parked_bytes > st->park_bytes - bytes)) {
    q35_history old = take_parked(st, 0);
    discard(&old);
  }
  h->packed = malloc(packed);
  if (!h->packed) {
    h->length = h->prompt = 0;
    return;
  }
  transfer_state(st, data_fn, h->packed, h->length, 0);
  if (!mark) {
    free(h->mark);
    h->mark = NULL;
    h->prompt = 0;
  }
  if (!turn) {
    free(h->turn_mark);
    h->turn_mark = NULL;
    h->turn = 0;
  }
  uint32_t *ids = realloc(h->ids, (size_t)h->length * sizeof *ids);
  if (ids)
    h->ids = ids;
  h->bytes = bytes;
  st->parked_bytes += bytes;
  st->parked[st->parked_count++] = *h;
  *h = (q35_history){0};
}

// Positions of ids reusable from h: all of h, else its prompt (the mark),
// else none. Records the longest common prefix in r->shared.
static uint32_t matched(const q35_history *h, const uint32_t *ids, uint32_t count,
                        qd_engine_result *r) {
  uint32_t i = 0;
  while (i < h->length && i < count && h->ids[i] == ids[i])
    ++i;
  if (i > r->shared)
    r->shared = i;
  if (h->length && i == h->length)
    return i;
  if (h->prompt && h->mark && i >= h->prompt)
    return h->prompt;
  return h->turn && h->turn_mark && i >= h->turn ? h->turn : 0;
}

void q35_park_init(q35_park_store *st, const q35_park_layout *layout,
                   uint32_t park_count, uint64_t park_bytes) {
  memset(st, 0, sizeof *st);
  st->l = *layout;
  st->park_count = park_count;
  st->park_bytes = park_bytes;
  st->rolling_bytes = (size_t)layout->vocab * 2u + sizeof(uint32_t);
  for (uint32_t v = 0; v < layout->visits; ++v)
    if (layout->state[v].kind == 'L')
      st->rolling_bytes += layout->conv_bytes + layout->rec_bytes;
    else
      st->kv_bytes_per_row += 2ull * layout->kv_heads * layout->kv_row_bytes;
}

void q35_park_free(q35_park_store *st) {
  discard(&st->live);
  for (uint32_t i = 0; i < st->parked_count; ++i)
    discard(&st->parked[i]);
  memset(st, 0, sizeof *st);
}

void q35_park_clear_live(q35_park_store *st) {
  st->live.prompt = st->live.length = st->live.turn = 0;
}

int q35_park_resume(q35_park_store *st, q35_stage_data_fn data_fn,
                    const uint32_t *ids, uint32_t count, qd_engine_result *r) {
  q35_history *h = &st->live;
  uint32_t best = matched(h, ids, count, r), pick = Q35_PARK_MAX;
  for (uint32_t i = 0; i < st->parked_count; ++i) {
    uint32_t n = matched(&st->parked[i], ids, count, r);
    if (n > best)
      best = n, pick = i;
  }
  if (pick < Q35_PARK_MAX || !best) {
    double t = now();
    // Remove the selected entry before eviction, even with a one-slot budget.
    q35_history saved = {0};
    if (pick < Q35_PARK_MAX)
      saved = take_parked(st, pick);
    park_live(st, data_fn);
    if (saved.length) {
      discard(h);
      *h = saved;
      transfer_state(st, data_fn, h->packed, h->length, 1);
      free(h->packed);
      h->packed = NULL;
      h->bytes = 0;
      uint32_t *grown = realloc(h->ids, (size_t)st->l.capacity * sizeof *grown);
      if (!grown)
        return -1;
      h->ids = grown;
      r->reuse_source = QD_REUSE_PARKED;
    }
    r->park_s = now() - t;
  } else {
    r->reuse_source = best == count      ? QD_REUSE_EXACT
                      : best == h->length ? QD_REUSE_LIVE
                                          : QD_REUSE_SNAPSHOT;
  }
  if (best && best < h->length)
    transfer_state(st, data_fn, best == h->prompt ? h->mark : h->turn_mark, 0, 1);
  if (best < h->length)
    h->length = best; // the live IDs past the resume point are stale
  if (best < h->prompt)
    h->prompt = 0;
  if (best < h->turn)
    h->turn = 0;
  if (!h->ids)
    h->ids = malloc((size_t)st->l.capacity * sizeof(uint32_t));
  if (!h->mark)
    h->mark = malloc(st->rolling_bytes);
  if (!h->ids || !h->mark)
    return -1;
  r->reused = best;
  r->parked = st->parked_count;
  r->parked_bytes = st->parked_bytes;
  return 0;
}

void q35_park_save_prompt(q35_park_store *st, q35_stage_data_fn data_fn,
                          const uint32_t *ids, uint32_t count, uint32_t reused) {
  q35_history *h = &st->live;
  if (!h->ids || !h->mark)
    return;
  memcpy(h->ids, ids, (size_t)count * sizeof *ids);
  if (h->prompt != count || reused != count)
    transfer_state(st, data_fn, h->mark, 0, 0);
  h->prompt = h->length = count;
}

void q35_park_save_turn(q35_park_store *st, q35_stage_data_fn data_fn, uint32_t pos) {
  q35_history *h = &st->live;
  if (!h->turn_mark && !(h->turn_mark = malloc(st->rolling_bytes)))
    return; // the turn mark is optional
  transfer_state(st, data_fn, h->turn_mark, 0, 0);
  h->turn = pos;
}

void q35_park_push_live(q35_park_store *st, uint32_t id) {
  q35_history *h = &st->live;
  if (h->ids && h->prompt && h->length < st->l.capacity)
    h->ids[h->length++] = id;
}

// parked[] is oldest first. Remove from the highest index down so the
// remaining indexes stay put.
uint32_t q35_park_shed(q35_park_store *st, int level, uint64_t *freed) {
  qd_shed_entry list[Q35_PARK_MAX];
  uint32_t drop[Q35_PARK_MAX], n = st->parked_count;
  uint8_t gone[Q35_PARK_MAX] = {0};
  uint64_t released = 0;
  for (uint32_t i = 0; i < n; ++i)
    list[i] = (qd_shed_entry){st->parked[i].bytes, i};
  uint32_t k = qd_shed_select(level, list, n, drop);
  for (uint32_t j = 0; j < k; ++j)
    gone[drop[j]] = 1;
  for (uint32_t i = n; i-- > 0;)
    if (gone[i]) {
      q35_history h = take_parked(st, i);
      released += h.bytes;
      discard(&h);
    }
  if (freed)
    *freed = released;
  return k;
}
