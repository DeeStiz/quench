// Nemotron-H host-RAM prompt snapshots and bounded conversation parking.
#include "nemotron_h_park.h"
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

static unsigned char *queue_copy(pc_batch *b, unsigned char *p, void *buf,
                                 size_t n, int restore) {
  if (restore)
    pc_add(b, buf, p, n);
  else
    pc_add(b, p, buf, n);
  return p + n;
}

static void transfer_state(const nh_park_store *st, nh_stage_data_fn data_fn,
                           unsigned char *p, uint32_t rows, int restore) {
  pc_batch b = {0};
  p = queue_copy(&b, p, data_fn(st->handles.logits), (size_t)st->cfg.vocab * 2, restore);
  p = queue_copy(&b, p, data_fn(st->handles.token), sizeof(uint32_t), restore);
  for (uint32_t l = 0; l < st->cfg.layers; ++l) {
    const nh_park_layer *a = &st->handles.layers[l];
    if (st->cfg.kind[l] == 'M') {
      p = queue_copy(&b, p, data_fn(a->conv_state), st->conv_bytes, restore);
      p = queue_copy(&b, p, data_fn(a->ssm_state), st->ssm_bytes, restore);
    } else if (rows && st->cfg.kind[l] == '*') {
      size_t stride = st->kv_row_bytes;
      for (uint32_t h = 0; h < st->cfg.n_kv; ++h) {
        size_t offset = h * stride * st->capacity;
        p = queue_copy(&b, p, (unsigned char *)data_fn(a->k_cache) + offset,
                       rows * stride, restore);
        p = queue_copy(&b, p, (unsigned char *)data_fn(a->v_cache) + offset,
                       rows * stride, restore);
      }
    }
  }
  pc_run(&b);
  pc_free(&b);
}

static void discard(nh_history *h) {
  free(h->packed);
  free(h->mark);
  free(h->ids);
  *h = (nh_history){0};
}

static nh_history take_parked(nh_park_store *st, uint32_t i) {
  nh_history h = st->parked[i];
  st->parked_bytes -= h.bytes;
  --st->parked_count;
  memmove(&st->parked[i], &st->parked[i + 1], (st->parked_count - i) * sizeof h);
  st->parked[st->parked_count] = (nh_history){0};
  return h;
}

static void park_live(nh_park_store *st, nh_stage_data_fn data_fn) {
  nh_history *h = &st->live;
  size_t packed = st->rolling_bytes + st->kv_bytes_per_row * h->length;
  size_t bytes = packed + st->rolling_bytes + (size_t)st->capacity * sizeof(uint32_t);
  if (!h->length || !st->park_count || bytes > st->park_bytes) {
    h->length = h->prompt = 0;
    return;
  }
  while (st->parked_count >= NH_PARK_MAX || st->parked_count >= st->park_count ||
         st->parked_bytes > st->park_bytes - bytes) {
    nh_history old = take_parked(st, 0);
    discard(&old);
  }
  h->packed = malloc(packed);
  if (!h->packed) {
    h->length = h->prompt = 0;
    return;
  }
  transfer_state(st, data_fn, h->packed, h->length, 0);
  h->bytes = bytes;
  st->parked_bytes += bytes;
  st->parked[st->parked_count++] = *h;
  *h = (nh_history){0};
}

static uint32_t matched(const nh_history *h, const uint32_t *ids,
                        uint32_t count, qd_engine_result *r) {
  uint32_t i = 0;
  while (i < h->length && i < count && h->ids[i] == ids[i])
    ++i;
  if (i > r->shared)
    r->shared = i;
  return i == h->length ? i : i >= h->prompt ? h->prompt : 0;
}

void nh_park_init(nh_park_store *st, const nh_config *cfg,
                  const nh_park_handles *handles, uint32_t capacity,
                  uint32_t kv_row_bytes, uint32_t park_count,
                  uint64_t park_bytes) {
  memset(st, 0, sizeof *st);
  st->cfg = *cfg;
  st->handles = *handles;
  st->capacity = capacity;
  st->kv_row_bytes = kv_row_bytes;
  st->park_count = park_count;
  st->park_bytes = park_bytes;
  st->conv_bytes = (uint64_t)(cfg->conv_kernel - 1) * nh_conv_dim(cfg) * 2u;
  st->ssm_bytes = (uint64_t)cfg->m_heads * cfg->m_head_dim * cfg->m_state * 4u;
  for (uint32_t l = 0; l < cfg->layers; ++l) {
    if (cfg->kind[l] == 'M')
      st->rolling_bytes += st->conv_bytes + st->ssm_bytes;
    else if (cfg->kind[l] == '*')
      st->kv_bytes_per_row += 2ull * cfg->n_kv * kv_row_bytes;
  }
  st->rolling_bytes += (size_t)cfg->vocab * 2 + sizeof(uint32_t);
}

void nh_park_free(nh_park_store *st) {
  discard(&st->live);
  for (uint32_t i = 0; i < st->parked_count; ++i)
    discard(&st->parked[i]);
  memset(st, 0, sizeof *st);
}

void nh_park_reset_state(const nh_park_store *st, nh_stage_data_fn data_fn) {
  for (uint32_t l = 0; l < st->cfg.layers; ++l)
    if (st->cfg.kind[l] == 'M') {
      memset(data_fn(st->handles.layers[l].conv_state), 0, st->conv_bytes);
      memset(data_fn(st->handles.layers[l].ssm_state), 0, st->ssm_bytes);
    }
}

void nh_park_clear_live(nh_park_store *st) {
  st->live.prompt = st->live.length = 0;
}

int nh_park_resume(nh_park_store *st, nh_stage_data_fn data_fn,
                   const uint32_t *ids, uint32_t count, qd_engine_result *r) {
  nh_history *h = &st->live;
  uint32_t best = matched(h, ids, count, r), pick = NH_PARK_MAX;
  for (uint32_t i = 0; i < st->parked_count; ++i) {
    uint32_t n = matched(&st->parked[i], ids, count, r);
    if (n > best)
      best = n, pick = i;
  }
  if (pick < NH_PARK_MAX || !best) {
    double t = now();
    // Remove the selected entry before eviction, even with a one-slot budget.
    nh_history saved = {0};
    if (pick < NH_PARK_MAX)
      saved = take_parked(st, pick);
    park_live(st, data_fn);
    if (saved.length) {
      discard(h);
      *h = saved;
      transfer_state(st, data_fn, h->packed, h->length, 1);
      free(h->packed);
      h->packed = NULL;
      r->reuse_source = QD_REUSE_PARKED;
    }
    r->park_s = now() - t;
  } else {
    r->reuse_source = best == count      ? QD_REUSE_EXACT
                    : best == h->length  ? QD_REUSE_LIVE
                                         : QD_REUSE_SNAPSHOT;
  }
  if (best && best < h->length)
    transfer_state(st, data_fn, h->mark, 0, 1);
  if (!h->ids)
    h->ids = malloc((size_t)st->capacity * sizeof(uint32_t));
  if (!h->mark)
    h->mark = malloc(st->rolling_bytes);
  if (!h->ids || !h->mark)
    return -1;
  r->reused = best;
  r->parked = st->parked_count;
  r->parked_bytes = st->parked_bytes;
  return 0;
}

void nh_park_save_prompt(nh_park_store *st, nh_stage_data_fn data_fn,
                         const uint32_t *ids, uint32_t count, uint32_t reused) {
  memcpy(st->live.ids, ids, count * sizeof *ids);
  if (st->live.prompt != count || reused != count)
    transfer_state(st, data_fn, st->live.mark, 0, 0);
  st->live.prompt = st->live.length = count;
}

void nh_park_push_live(nh_park_store *st, uint32_t id) {
  if (st->live.ids && st->live.length < st->capacity)
    st->live.ids[st->live.length++] = id;
}

// parked[] is oldest first. Remove from the highest index down so the
// remaining indexes stay put.
uint32_t nh_park_shed(nh_park_store *st, int level, uint64_t *freed) {
  qd_shed_entry list[NH_PARK_MAX];
  uint32_t drop[NH_PARK_MAX], n = st->parked_count;
  uint8_t gone[NH_PARK_MAX] = {0};
  uint64_t released = 0;
  for (uint32_t i = 0; i < n; ++i)
    list[i] = (qd_shed_entry){st->parked[i].bytes, i};
  uint32_t k = qd_shed_select(level, list, n, drop);
  for (uint32_t j = 0; j < k; ++j)
    gone[drop[j]] = 1;
  for (uint32_t i = n; i-- > 0;)
    if (gone[i]) {
      nh_history h = take_parked(st, i);
      released += h.bytes;
      discard(&h);
    }
  if (freed)
    *freed = released;
  return k;
}
