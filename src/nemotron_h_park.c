// Nemotron-H host-RAM prompt snapshots and bounded conversation parking.
#include "nemotron_h_park.h"
#include "park_copy.h"
#include "park_shed.h"

#include <stdio.h>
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
                           unsigned char *p, uint32_t rows, int restore,
                           int include_head) {
  pc_batch b = {0};
  if (include_head) {
    p = queue_copy(&b, p, data_fn(st->handles.logits), (size_t)st->cfg.vocab * 2, restore);
    p = queue_copy(&b, p, data_fn(st->handles.token), sizeof(uint32_t), restore);
  }
  for (uint32_t l = 0; l < st->cfg.layers; ++l) {
    const nh_park_layer *a = &st->handles.layers[l];
    if (st->cfg.kind[l] == 'M') {
      p = queue_copy(&b, p, data_fn(a->conv_state), st->conv_bytes, restore);
      p = queue_copy(&b, p, data_fn(a->ssm_state), st->ssm_bytes, restore);
    } else if (rows && st->cfg.kind[l] == '*') {
      size_t k_stride = st->kv_row_bytes;
      size_t v_stride = st->kv_v_row_bytes ? st->kv_v_row_bytes : k_stride;
      for (uint32_t h = 0; h < st->cfg.n_kv; ++h) {
        p = queue_copy(&b, p,
                       (unsigned char *)data_fn(a->k_cache) + h * k_stride * st->capacity,
                       rows * k_stride, restore);
        p = queue_copy(&b, p,
                       (unsigned char *)data_fn(a->v_cache) + h * v_stride * st->capacity,
                       rows * v_stride, restore);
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
  transfer_state(st, data_fn, h->packed, h->length, 0, 1);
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

void nh_park_init_kv(nh_park_store *st, const nh_config *cfg,
                     const nh_park_handles *handles, uint32_t capacity,
                     uint32_t k_row_bytes, uint32_t v_row_bytes,
                     uint32_t park_count, uint64_t park_bytes) {
  memset(st, 0, sizeof *st);
  st->disk.lock_fd = -1;
  st->cfg = *cfg;
  st->handles = *handles;
  st->capacity = capacity;
  st->kv_row_bytes = k_row_bytes;
  st->kv_v_row_bytes = v_row_bytes ? v_row_bytes : k_row_bytes;
  st->park_count = park_count;
  st->park_bytes = park_bytes;
  st->conv_bytes = (uint64_t)(cfg->conv_kernel - 1) * nh_conv_dim(cfg) * 2u;
  st->ssm_bytes = (uint64_t)cfg->m_heads * cfg->m_head_dim * cfg->m_state * 4u;
  for (uint32_t l = 0; l < cfg->layers; ++l) {
    if (cfg->kind[l] == 'M')
      st->rolling_bytes += st->conv_bytes + st->ssm_bytes;
    else if (cfg->kind[l] == '*')
      st->kv_bytes_per_row +=
          (uint64_t)cfg->n_kv * ((uint64_t)st->kv_row_bytes + st->kv_v_row_bytes);
  }
  st->rolling_bytes += (size_t)cfg->vocab * 2 + sizeof(uint32_t);
}

void nh_park_init(nh_park_store *st, const nh_config *cfg,
                  const nh_park_handles *handles, uint32_t capacity,
                  uint32_t kv_row_bytes, uint32_t park_count,
                  uint64_t park_bytes) {
  nh_park_init_kv(st, cfg, handles, capacity, kv_row_bytes, kv_row_bytes,
                  park_count, park_bytes);
}

void nh_park_free(nh_park_store *st) {
  nh_park_disk_close(st);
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
      transfer_state(st, data_fn, h->packed, h->length, 1, 1);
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
    transfer_state(st, data_fn, h->mark, 0, 1, 1);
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
    transfer_state(st, data_fn, st->live.mark, 0, 0, 1);
  st->live.prompt = st->live.length = count;
}

void nh_park_push_live(nh_park_store *st, uint32_t id) {
  if (st->live.ids && st->live.length && st->live.length < st->capacity)
    st->live.ids[st->live.length++] = id;
}

void nh_park_adopt(nh_park_store *st, const uint32_t *ids, uint32_t count) {
  nh_history *h = &st->live;
  nh_park_clear_live(st);
  if (count > st->capacity ||
      (!h->ids && !(h->ids = malloc((size_t)st->capacity * sizeof *ids))))
    return; // not reusable, which costs the next turn a prefill
  memcpy(h->ids, ids, (size_t)count * sizeof *ids);
  h->length = count;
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

static size_t disk_payload_bytes(const nh_park_store *st, uint32_t len) {
  size_t head = (size_t)st->cfg.vocab * 2u + sizeof(uint32_t);
  size_t body = st->rolling_bytes - head;
  return (size_t)len * sizeof(uint32_t) + body + st->kv_bytes_per_row * len;
}

int nh_park_disk_key(const char *model_dir, const char *library_path,
                     int kv_cache_q4, uint32_t capacity, uint32_t chunk,
                     uint8_t key[32]) {
  return qp_model_namespace_hash("nemotron_h", qd_kv_name(kv_cache_q4),
                                 1, model_dir, NULL, library_path, capacity,
                                 chunk, key);
}

int nh_park_disk_open(nh_park_store *st, const char *root, uint64_t budget,
                      const uint8_t key[32], char *err, size_t err_size) {
  if (!st || !key)
    return -1;
  if (qp_private_open(&st->disk, root, "nemotron_h-v1", budget, err, err_size))
    return -1;
  memcpy(st->disk_key, key, sizeof st->disk_key);
  return 0;
}

void nh_park_disk_close(nh_park_store *st) {
  if (!st)
    return;
  qp_private_close(&st->disk);
}

void nh_park_disk_save(nh_park_store *st, nh_stage_data_fn data_fn,
                       const uint32_t *ids, uint32_t len, uint32_t chunk) {
  if (!st || !st->disk.store || !ids || !len || !chunk || (len % chunk) ||
      len > st->capacity)
    return;
  size_t id_bytes = (size_t)len * sizeof(uint32_t);
  size_t total = disk_payload_bytes(st, len);
  if (total > st->park_bytes)
    return;
  unsigned char *buf = malloc(total);
  if (!buf)
    return;
  memcpy(buf, ids, id_bytes);
  transfer_state(st, data_fn, buf + id_bytes, len, 0, 0);
  char err[160] = "";
  if (qp_store_put(st->disk.store, st->disk_key, ids, len, buf, total, err,
                   sizeof err) < 0)
    fprintf(stderr, "Nemotron-H prefix write failed: %s\n", err);
  free(buf);
}

uint32_t nh_park_disk_resume(nh_park_store *st, nh_stage_data_fn data_fn,
                             const uint32_t *ids, uint32_t limit,
                             uint32_t chunk) {
  uint32_t n = 0;
  if (!st || !st->disk.store || !ids || !limit || !chunk ||
      qp_store_find_prefix(st->disk.store, st->disk_key, ids, limit, &n) != 1 ||
      !n || n > limit || n > st->capacity || (n % chunk))
    return 0;
  size_t id_bytes = (size_t)n * sizeof(uint32_t);
  size_t total = disk_payload_bytes(st, n);
  if (total > st->park_bytes)
    return 0;
  unsigned char *buf = malloc(total);
  if (!buf)
    return 0;
  size_t got = 0;
  int ok = qp_store_get(st->disk.store, st->disk_key, ids, n, buf, total, &got) == 1 &&
           got == total && !memcmp(buf, ids, id_bytes);
  if (ok)
    transfer_state(st, data_fn, buf + id_bytes, n, 1, 0);
  free(buf);
  return ok ? n : 0;
}

size_t nh_park_turn_bytes(const nh_park_store *st, uint32_t rows) {
  size_t head = (size_t)st->cfg.vocab * 2u + sizeof(uint32_t);
  return (st->rolling_bytes - head) + st->kv_bytes_per_row * rows;
}

void nh_park_turn_transfer(const nh_park_store *st, nh_stage_data_fn data_fn,
                           unsigned char *buf, uint32_t rows, int restore) {
  transfer_state(st, data_fn, buf, rows, restore, 0);
}
