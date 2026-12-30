// Inkling-2-Loop host-RAM snapshots and bounded conversation parking.
#include "inkling2_park.h"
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

// Queue one device <-> host copy in the direction of save.
static void queue(pc_batch *b, void *device, uint8_t *host, size_t bytes, int save) {
  if (save)
    pc_add(b, host, device, bytes);
  else
    pc_add(b, device, host, bytes);
}

static void copy_conv_all(const ink_park_store *st, const ink_visit_state *vs,
                          ink_stage_data_fn data_fn, uint8_t *buf, int save) {
  size_t kv_sz = (size_t)3u * st->cfg.n_kv * st->cfg.head_dim * 4u;
  size_t h_sz = (size_t)3u * st->cfg.hidden * 4u;
  uint8_t *p = buf;
  pc_batch b = {0};
  for (uint32_t v = 0; v < st->cfg.num_visits; ++v) {
    queue(&b, data_fn(vs[v].conv_k), p, kv_sz, save);    p += kv_sz;
    queue(&b, data_fn(vs[v].conv_v), p, kv_sz, save);    p += kv_sz;
    queue(&b, data_fn(vs[v].conv_attn), p, h_sz, save);  p += h_sz;
    queue(&b, data_fn(vs[v].conv_mlp), p, h_sz, save);   p += h_sz;
  }
  pc_run(&b);
  pc_free(&b);
}

static void copy_sliding_all(const ink_park_store *st, const ink_visit_state *vs,
                             ink_stage_data_fn data_fn, uint8_t *buf, int save) {
  size_t one = (size_t)st->cfg.n_kv * st->cfg.ring_cap * st->kv_row_bytes;
  uint8_t *p = buf;
  pc_batch b = {0};
  for (uint32_t v = 0; v < st->cfg.num_visits; ++v) {
    if (!st->cfg.layer_is_sliding[st->cfg.visit_phys[v]])
      continue;
    queue(&b, data_fn(vs[v].k_cache), p, one, save); p += one;
    queue(&b, data_fn(vs[v].v_cache), p, one, save); p += one;
  }
  pc_run(&b);
  pc_free(&b);
}

static uint64_t global_kv_bytes(const ink_park_store *st, uint32_t len) {
  uint32_t gcount = 0;
  for (uint32_t v = 0; v < st->cfg.num_visits; ++v)
    if (!st->cfg.layer_is_sliding[st->cfg.visit_phys[v]])
      ++gcount;
  return (uint64_t)gcount * 2u * st->cfg.n_kv * len * st->kv_row_bytes;
}

static void copy_global_kv(const ink_park_store *st, const ink_visit_state *vs,
                           ink_stage_data_fn data_fn, uint8_t *buf, uint32_t len,
                           int save) {
  size_t head_stride = (size_t)st->capacity * st->kv_row_bytes;
  size_t copy_bytes = (size_t)len * st->kv_row_bytes;
  uint8_t *p = buf;
  pc_batch b = {0};
  for (uint32_t v = 0; v < st->cfg.num_visits; ++v) {
    if (st->cfg.layer_is_sliding[st->cfg.visit_phys[v]])
      continue;
    uint8_t *kb = data_fn(vs[v].k_cache);
    uint8_t *vb = data_fn(vs[v].v_cache);
    for (uint32_t h = 0; h < st->cfg.n_kv; ++h) {
      queue(&b, kb + h * head_stride, p, copy_bytes, save); p += copy_bytes;
      queue(&b, vb + h * head_stride, p, copy_bytes, save); p += copy_bytes;
    }
  }
  pc_run(&b);
  pc_free(&b);
}

void ink_park_release_snapshot(void *p) {
  ink_snapshot *s = p;
  free(s->ids);
  free(s->conv_data);
  free(s->sliding_data);
  free(s->dspark_local);
  free(s->logits);
  memset(s, 0, sizeof *s);
}

static void drop_park(ink_parked *p) {
  free(p->ids);
  free(p->conv_data);
  free(p->sliding_data);
  free(p->global_data);
  free(p->dspark_local);
  free(p->dspark_global);
  ink_park_release_snapshot(&p->mark);
  memset(p, 0, sizeof *p);
}

// Host bytes a snapshot holds besides its IDs.
static uint64_t snapshot_bytes(const ink_park_store *st, const ink_snapshot *s,
                               uint64_t ds_local) {
  return st->conv_bytes + st->sliding_bytes + (uint64_t)st->cfg.unpadded_vocab * 2u +
         (s->dspark_local ? ds_local : 0u) + (uint64_t)s->len * sizeof(uint32_t);
}

// The newest valid snapshot whose IDs are a prefix of ids[0..len), or -1.
static int prefix_snapshot(const ink_park_store *st, const uint32_t *ids, uint32_t len) {
  int best = -1;
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i) {
    const ink_snapshot *s = &st->snaps[i];
    if (!s->valid || !s->len || s->len > len ||
        memcmp(s->ids, ids, (size_t)s->len * sizeof(uint32_t)))
      continue;
    if (best < 0 || s->len > st->snaps[best].len)
      best = (int)i;
  }
  return best;
}

// Move a snapshot's buffers into the least recent snapshot slot.
static void install_snapshot(ink_park_store *st, ink_snapshot *from) {
  ink_snapshot *slot = &st->snaps[0];
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i) {
    if (!st->snaps[i].valid) {
      slot = &st->snaps[i];
      break;
    }
    if (st->snaps[i].tick < slot->tick)
      slot = &st->snaps[i];
  }
  ink_park_release_snapshot(slot);
  *slot = *from;
  memset(from, 0, sizeof *from);
  slot->tick = ++st->reuse_tick;
  slot->valid = 1;
}

int ink_park_init(ink_park_store *st, const ink_config *cfg, uint32_t capacity,
                  uint32_t kv_row_bytes, uint32_t park_count,
                  uint64_t park_bytes, uint32_t min_park_len) {
  memset(st, 0, sizeof *st);
  st->disk.lock_fd = -1;
  st->cfg = *cfg;
  st->capacity = capacity;
  st->kv_row_bytes = kv_row_bytes;
  st->park_count = park_count;
  st->park_bytes = park_bytes;
  st->min_park_len = min_park_len ? min_park_len : INK_PARK_MIN;
  size_t conv_kv_sz = (size_t)3u * cfg->n_kv * cfg->head_dim * 4u;
  size_t conv_h_sz = (size_t)3u * cfg->hidden * 4u;
  st->conv_bytes = (uint64_t)cfg->num_visits * (2u * conv_kv_sz + 2u * conv_h_sz);
  uint32_t sliding_v = 0;
  for (uint32_t v = 0; v < cfg->num_visits; ++v)
    if (cfg->layer_is_sliding[cfg->visit_phys[v]])
      ++sliding_v;
  st->sliding_bytes =
      (uint64_t)sliding_v * 2u * cfg->n_kv * cfg->ring_cap * kv_row_bytes;
  st->live = calloc(capacity, sizeof(uint32_t));
  return st->live ? 0 : -1;
}

void ink_park_free(ink_park_store *st) {
  ink_park_disk_close(st);
  free(st->live);
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i)
    ink_park_release_snapshot(&st->snaps[i]);
  for (uint32_t i = 0; i < INK_MAX_PARKED; ++i)
    drop_park(&st->parks[i]);
  memset(st, 0, sizeof *st);
}

void ink_park_forget(ink_park_store *st) {
  st->live_len = 0;
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i)
    st->snaps[i].valid = 0;
}

void ink_park_reset_conv(const ink_park_store *st, const ink_visit_state *vs,
                         ink_stage_data_fn data_fn, const ink_dspark_hooks *ds) {
  size_t kv_sz = (size_t)3u * st->cfg.n_kv * st->cfg.head_dim * 4u;
  size_t h_sz = (size_t)3u * st->cfg.hidden * 4u;
  for (uint32_t v = 0; v < st->cfg.num_visits; ++v) {
    memset(data_fn(vs[v].conv_k), 0, kv_sz);
    memset(data_fn(vs[v].conv_v), 0, kv_sz);
    memset(data_fn(vs[v].conv_attn), 0, h_sz);
    memset(data_fn(vs[v].conv_mlp), 0, h_sz);
  }
  if (ds && ds->ctx && ds->reset)
    ds->reset(ds->ctx);
}

uint64_t ink_park_total(const ink_park_store *st, uint32_t *count) {
  uint64_t bytes = 0;
  uint32_t n = 0;
  for (uint32_t i = 0; i < INK_MAX_PARKED; ++i)
    if (st->parks[i].valid)
      bytes += st->parks[i].bytes, ++n;
  if (count)
    *count = n;
  return bytes;
}

void ink_park_take_snapshot(ink_park_store *st, const ink_visit_state *vs,
                            ink_stage_data_fn data_fn,
                            const ink_dspark_hooks *ds, const uint32_t *ids,
                            uint32_t len, uint32_t first,
                            const uint16_t *logits) {
  ink_snapshot *slot = &st->snaps[0];
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i) {
    if (!st->snaps[i].valid) {
      slot = &st->snaps[i];
      break;
    }
    if (st->snaps[i].tick < slot->tick)
      slot = &st->snaps[i];
  }
  free(slot->ids);
  slot->ids = malloc((size_t)len * sizeof(uint32_t));
  if (!slot->conv_data)
    slot->conv_data = malloc(st->conv_bytes);
  if (!slot->sliding_data)
    slot->sliding_data = malloc(st->sliding_bytes);
  if (!slot->logits)
    slot->logits = malloc((size_t)st->cfg.unpadded_vocab * 2u);
  int has_ds = ds && ds->ctx && ds->local_bytes;
  if (has_ds && !slot->dspark_local)
    slot->dspark_local = malloc(ds->local_bytes);
  if (!slot->ids || !slot->conv_data || !slot->sliding_data || !slot->logits ||
      (has_ds && !slot->dspark_local)) {
    slot->valid = 0;
    return;
  }
  memcpy(slot->ids, ids, (size_t)len * sizeof(uint32_t));
  copy_conv_all(st, vs, data_fn, slot->conv_data, 1);
  copy_sliding_all(st, vs, data_fn, slot->sliding_data, 1);
  if (has_ds)
    ds->copy_local(ds->ctx, slot->dspark_local, 1);
  if (logits) {
    memcpy(slot->logits, logits, (size_t)st->cfg.unpadded_vocab * 2u);
    slot->has_logits = 1;
  } else {
    slot->has_logits = 0;
  }
  slot->len = len;
  slot->first = first;
  slot->tick = ++st->reuse_tick;
  slot->valid = 1;
}

static void park_live(ink_park_store *st, const ink_visit_state *vs,
                      ink_stage_data_fn data_fn, const ink_dspark_hooks *ds) {
  if (!st->park_count || !st->park_bytes || st->live_len < st->min_park_len)
    return;
  uint64_t gbytes = global_kv_bytes(st, st->live_len);
  uint64_t ds_lbytes = (ds && ds->ctx) ? ds->local_bytes : 0;
  uint64_t ds_gbytes =
      (ds && ds->ctx && ds->global_bytes) ? ds->global_bytes(ds->ctx, st->live_len) : 0;
  uint64_t need = st->conv_bytes + st->sliding_bytes + gbytes + ds_lbytes +
                  ds_gbytes + (uint64_t)st->live_len * sizeof(uint32_t);
  if (need > st->park_bytes)
    return;
  // Carry the prompt snapshot along when the budget admits it too.
  int mark = prefix_snapshot(st, st->live, st->live_len);
  if (mark >= 0) {
    uint64_t with = need + snapshot_bytes(st, &st->snaps[mark], ds_lbytes);
    if (with <= st->park_bytes)
      need = with;
    else
      mark = -1;
  }
  uint32_t limit = st->park_count < INK_MAX_PARKED ? st->park_count : INK_MAX_PARKED;
  for (;;) {
    uint32_t cnt = 0;
    uint64_t used = ink_park_total(st, &cnt);
    if (cnt < limit && used + need <= st->park_bytes)
      break;
    int oldest = -1;
    for (uint32_t i = 0; i < limit; ++i)
      if (st->parks[i].valid &&
          (oldest < 0 || st->parks[i].tick < st->parks[oldest].tick))
        oldest = (int)i;
    if (oldest < 0)
      return;
    drop_park(&st->parks[oldest]);
  }
  int slot = -1;
  for (uint32_t i = 0; i < limit; ++i)
    if (!st->parks[i].valid) {
      slot = (int)i;
      break;
    }
  if (slot < 0)
    return;
  ink_parked *p = &st->parks[slot];
  p->ids = malloc((size_t)st->live_len * sizeof(uint32_t));
  p->conv_data = malloc(st->conv_bytes);
  p->sliding_data = malloc(st->sliding_bytes);
  p->global_data = gbytes ? malloc(gbytes) : NULL;
  if (ds_lbytes)
    p->dspark_local = malloc(ds_lbytes);
  if (ds_gbytes)
    p->dspark_global = malloc(ds_gbytes);
  if (!p->ids || !p->conv_data || !p->sliding_data ||
      (gbytes && !p->global_data) || (ds_lbytes && !p->dspark_local) ||
      (ds_gbytes && !p->dspark_global)) {
    drop_park(p);
    return;
  }
  memcpy(p->ids, st->live, (size_t)st->live_len * sizeof(uint32_t));
  copy_conv_all(st, vs, data_fn, p->conv_data, 1);
  copy_sliding_all(st, vs, data_fn, p->sliding_data, 1);
  if (gbytes)
    copy_global_kv(st, vs, data_fn, p->global_data, st->live_len, 1);
  if (ds_lbytes)
    ds->copy_local(ds->ctx, p->dspark_local, 1);
  if (ds_gbytes)
    ds->copy_global(ds->ctx, p->dspark_global, st->live_len, 1);
  if (mark >= 0) {
    p->mark = st->snaps[mark];
    memset(&st->snaps[mark], 0, sizeof st->snaps[mark]);
  }
  p->len = st->live_len;
  p->bytes = need;
  p->tick = ++st->reuse_tick;
  p->valid = 1;
}

void ink_park_prune_snapshots(ink_park_store *st, uint32_t from) {
  for (uint32_t i = 0; i < INK_SNAPSHOTS; ++i)
    if (st->snaps[i].len > from)
      st->snaps[i].valid = 0;
}

static void restore_snapshot(const ink_park_store *st, const ink_visit_state *vs,
                             ink_stage_data_fn data_fn, const ink_dspark_hooks *ds,
                             const ink_snapshot *s, uint32_t count, ink_resume_info *out) {
  copy_conv_all(st, vs, data_fn, s->conv_data, 0);
  copy_sliding_all(st, vs, data_fn, s->sliding_data, 0);
  if (ds && ds->ctx && s->dspark_local)
    ds->copy_local(ds->ctx, s->dspark_local, 0);
  out->from = s->len;
  if (s->len == count) {
    out->have_first = 1;
    out->first = s->first;
    out->exact_logits = s->has_logits ? s->logits : NULL;
  }
}

// Picks the deepest of: the live sequence (a strict prefix of the prompt), a
// prompt snapshot, a parked conversation (a strict prefix) or a parked
// conversation's prompt snapshot. Ties prefer the choice that copies least.
void ink_park_store_live(ink_park_store *st, const ink_visit_state *vs,
                         ink_stage_data_fn data_fn, const ink_dspark_hooks *ds) {
  if (st->park_count && st->live_len >= st->min_park_len)
    park_live(st, vs, data_fn, ds);
  ink_park_forget(st);
}

void ink_park_resume(ink_park_store *st, const ink_visit_state *vs,
                     ink_stage_data_fn data_fn, const ink_dspark_hooks *ds,
                     const uint32_t *ids, uint32_t count,
                     ink_resume_info *out) {
  memset(out, 0, sizeof *out);
  out->reuse_source = QD_REUSE_NONE;
  uint32_t live = st->live_len > 0 && st->live_len < count &&
                          !memcmp(st->live, ids, (size_t)st->live_len * sizeof(uint32_t))
                      ? st->live_len
                      : 0;
  int best_s = prefix_snapshot(st, ids, count);
  uint32_t snap = best_s >= 0 ? st->snaps[best_s].len : 0;
  int best_p = -1, full = 0;
  uint32_t park = 0;
  for (uint32_t i = 0; st->park_count && i < INK_MAX_PARKED; ++i) {
    const ink_parked *p = &st->parks[i];
    if (!p->valid)
      continue;
    uint32_t n = 0;
    int whole = 0;
    if (p->len < count && !memcmp(p->ids, ids, (size_t)p->len * sizeof(uint32_t)))
      n = p->len, whole = 1;
    else if (p->mark.valid && p->mark.len <= count &&
             !memcmp(p->mark.ids, ids, (size_t)p->mark.len * sizeof(uint32_t)))
      n = p->mark.len;
    if (n > park)
      park = n, best_p = (int)i, full = whole;
  }
  if (live && live >= snap && live >= park) {
    out->from = live;
    out->reuse_source = QD_REUSE_LIVE;
    return;
  }
  if (snap && snap >= park) {
    restore_snapshot(st, vs, data_fn, ds, &st->snaps[best_s], count, out);
    out->reuse_source = out->have_first ? QD_REUSE_EXACT : QD_REUSE_SNAPSHOT;
    return;
  }
  if (!st->park_count)
    return;
  // Detach the winner before parking live, even with one slot.
  double tp0 = now();
  ink_parked selected = {0};
  if (best_p >= 0) {
    selected = st->parks[best_p];
    st->parks[best_p] = (ink_parked){0};
  }
  ink_park_store_live(st, vs, data_fn, ds);
  if (best_p >= 0) {
    ink_parked *p = &selected;
    copy_conv_all(st, vs, data_fn, p->conv_data, 0);
    copy_sliding_all(st, vs, data_fn, p->sliding_data, 0);
    if (p->global_data)
      copy_global_kv(st, vs, data_fn, p->global_data, p->len, 0);
    if (ds && ds->ctx) {
      if (p->dspark_local)
        ds->copy_local(ds->ctx, p->dspark_local, 0);
      if (p->dspark_global)
        ds->copy_global(ds->ctx, p->dspark_global, p->len, 0);
    }
    out->from = p->len;
    // The device now holds the parked conversation, so its prompt snapshot
    // is valid again: reinstall it, then resume from it when only it matches.
    if (p->mark.valid) {
      install_snapshot(st, &p->mark);
      if (!full)
        restore_snapshot(st, vs, data_fn, ds, &st->snaps[prefix_snapshot(st, ids, count)],
                         count, out);
    }
    out->reuse_source = QD_REUSE_PARKED;
    drop_park(p);
  }
  out->park_s = now() - tp0;
}

void ink_park_record_live(ink_park_store *st, const uint32_t *prompt_ids,
                          uint32_t prompt_count, const uint32_t *gen_ids,
                          uint32_t gen_count, uint32_t pos) {
  if (gen_count > 0 && pos == prompt_count + gen_count - 1) {
    memcpy(st->live, prompt_ids, (size_t)prompt_count * sizeof(uint32_t));
    memcpy(st->live + prompt_count, gen_ids,
           (size_t)(gen_count - 1) * sizeof(uint32_t));
    st->live_len = pos;
  } else {
    st->live_len = 0;
  }
}

uint32_t ink_park_shed(ink_park_store *st, int level, uint64_t *freed) {
  qd_shed_entry list[INK_MAX_PARKED];
  uint32_t slot[INK_MAX_PARKED], drop[INK_MAX_PARKED], n = 0;
  uint64_t released = 0;
  for (uint32_t i = 0; i < INK_MAX_PARKED; ++i)
    if (st->parks[i].valid) {
      list[n] = (qd_shed_entry){st->parks[i].bytes, st->parks[i].tick};
      slot[n++] = i;
    }
  uint32_t k = qd_shed_select(level, list, n, drop);
  for (uint32_t j = 0; j < k; ++j) {
    released += st->parks[slot[drop[j]]].bytes;
    drop_park(&st->parks[slot[drop[j]]]);
  }
  if (freed)
    *freed = released;
  return k;
}

static uint64_t disk_payload_bytes(const ink_park_store *st,
                                   const ink_dspark_hooks *ds, uint32_t len) {
  uint64_t gbytes = global_kv_bytes(st, len);
  uint64_t ds_l = (ds && ds->ctx) ? ds->local_bytes : 0;
  uint64_t ds_g =
      (ds && ds->ctx && ds->global_bytes) ? ds->global_bytes(ds->ctx, len) : 0;
  return (uint64_t)len * sizeof(uint32_t) + st->conv_bytes + st->sliding_bytes +
         gbytes + ds_l + ds_g;
}

int ink_park_disk_key(const char *model_dir, const char *library_path,
                      int kv_cache_q4, int has_dspark, const char *companions, uint32_t capacity,
                      uint32_t chunk, uint8_t key[32]) {
  char fmt[32];
  snprintf(fmt, sizeof fmt, "%s-ds%d", kv_cache_q4 ? "nvfp4" : "bf16",
           has_dspark != 0);
  return qp_model_namespace_hash("inkling2_loop", fmt, 1, model_dir, companions,
                                 library_path, capacity, chunk, key);
}

int ink_park_disk_open(ink_park_store *st, const char *root, uint64_t budget,
                       const uint8_t key[32], char *err, size_t err_size) {
  if (!st || !key)
    return -1;
  if (qp_private_open(&st->disk, root, "inkling2-v1", budget, err, err_size))
    return -1;
  memcpy(st->disk_key, key, sizeof st->disk_key);
  return 0;
}

void ink_park_disk_close(ink_park_store *st) {
  if (!st)
    return;
  qp_private_close(&st->disk);
}

void ink_park_disk_save(ink_park_store *st, const ink_visit_state *vs,
                        ink_stage_data_fn data_fn, const ink_dspark_hooks *ds,
                        const uint32_t *ids, uint32_t len, uint32_t chunk) {
  if (!st || !st->disk.store || !vs || !ids || !len || !chunk ||
      (len % chunk) || len > st->capacity)
    return;
  uint64_t id_bytes = (uint64_t)len * sizeof(uint32_t);
  uint64_t gbytes = global_kv_bytes(st, len);
  uint64_t ds_l = (ds && ds->ctx) ? ds->local_bytes : 0;
  uint64_t ds_g =
      (ds && ds->ctx && ds->global_bytes) ? ds->global_bytes(ds->ctx, len) : 0;
  uint64_t total = disk_payload_bytes(st, ds, len);
  if (total > st->park_bytes || total > SIZE_MAX)
    return;
  uint8_t *buf = malloc((size_t)total);
  if (!buf)
    return;
  uint8_t *p = buf;
  memcpy(p, ids, (size_t)id_bytes); p += id_bytes;
  copy_conv_all(st, vs, data_fn, p, 1); p += st->conv_bytes;
  copy_sliding_all(st, vs, data_fn, p, 1); p += st->sliding_bytes;
  if (gbytes) {
    copy_global_kv(st, vs, data_fn, p, len, 1);
    p += gbytes;
  }
  if (ds_l) {
    ds->copy_local(ds->ctx, p, 1);
    p += ds_l;
  }
  if (ds_g)
    ds->copy_global(ds->ctx, p, len, 1);
  char err[160] = "";
  if (qp_store_put(st->disk.store, st->disk_key, ids, len, buf, (size_t)total,
                   err, sizeof err) < 0)
    fprintf(stderr, "Inkling-2 prefix write failed: %s\n", err);
  free(buf);
}

uint32_t ink_park_disk_resume(ink_park_store *st, const ink_visit_state *vs,
                              ink_stage_data_fn data_fn,
                              const ink_dspark_hooks *ds, const uint32_t *ids,
                              uint32_t limit, uint32_t chunk) {
  uint32_t n = 0;
  if (!st || !st->disk.store || !vs || !ids || !limit || !chunk ||
      qp_store_find_prefix(st->disk.store, st->disk_key, ids, limit, &n) != 1 ||
      !n || n > limit || n > st->capacity || (n % chunk))
    return 0;
  uint64_t id_bytes = (uint64_t)n * sizeof(uint32_t);
  uint64_t gbytes = global_kv_bytes(st, n);
  uint64_t ds_l = (ds && ds->ctx) ? ds->local_bytes : 0;
  uint64_t ds_g =
      (ds && ds->ctx && ds->global_bytes) ? ds->global_bytes(ds->ctx, n) : 0;
  uint64_t total = disk_payload_bytes(st, ds, n);
  if (total > st->park_bytes || total > SIZE_MAX)
    return 0;
  uint8_t *buf = malloc((size_t)total);
  if (!buf)
    return 0;
  size_t got = 0;
  int ok = qp_store_get(st->disk.store, st->disk_key, ids, n, buf, (size_t)total,
                        &got) == 1 &&
           got == total && !memcmp(buf, ids, (size_t)id_bytes);
  if (ok) {
    uint8_t *p = buf + id_bytes;
    copy_conv_all(st, vs, data_fn, p, 0); p += st->conv_bytes;
    copy_sliding_all(st, vs, data_fn, p, 0); p += st->sliding_bytes;
    if (gbytes) {
      copy_global_kv(st, vs, data_fn, p, n, 0);
      p += gbytes;
    }
    if (ds_l) {
      ds->copy_local(ds->ctx, p, 0);
      p += ds_l;
    }
    if (ds_g)
      ds->copy_global(ds->ctx, p, n, 0);
  }
  free(buf);
  return ok ? n : 0;
}

uint64_t ink_park_turn_bytes(const ink_park_store *st,
                             const ink_dspark_hooks *ds, uint32_t len) {
  uint64_t ds_l = (ds && ds->ctx) ? ds->local_bytes : 0;
  uint64_t ds_g =
      (ds && ds->ctx && ds->global_bytes) ? ds->global_bytes(ds->ctx, len) : 0;
  return st->conv_bytes + st->sliding_bytes + global_kv_bytes(st, len) + ds_l +
         ds_g;
}

void ink_park_turn_transfer(const ink_park_store *st, const ink_visit_state *vs,
                            ink_stage_data_fn data_fn,
                            const ink_dspark_hooks *ds, uint8_t *buf,
                            uint32_t len, int save) {
  uint64_t gbytes = global_kv_bytes(st, len);
  uint64_t ds_l = (ds && ds->ctx) ? ds->local_bytes : 0;
  uint64_t ds_g =
      (ds && ds->ctx && ds->global_bytes) ? ds->global_bytes(ds->ctx, len) : 0;
  uint8_t *p = buf;
  copy_conv_all(st, vs, data_fn, p, save);
  p += st->conv_bytes;
  copy_sliding_all(st, vs, data_fn, p, save);
  p += st->sliding_bytes;
  if (gbytes) {
    copy_global_kv(st, vs, data_fn, p, len, save);
    p += gbytes;
  }
  if (ds_l) {
    ds->copy_local(ds->ctx, p, save);
    p += ds_l;
  }
  if (ds_g)
    ds->copy_global(ds->ctx, p, len, save);
}
