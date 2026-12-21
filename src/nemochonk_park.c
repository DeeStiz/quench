// Host-RAM parking for the converted Mistral 5 NemoChonk engine (see
// nemochonk_park.h).
#include "nemochonk_park.h"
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

static unsigned char *queue(pc_batch *b, unsigned char *p, void *device, size_t n,
                            int restore) {
  if (restore)
    pc_add(b, device, p, n);
  else
    pc_add(b, p, device, n);
  return p + n;
}

// Caches are position major (nemochonk_attn.h): the first rows are one span.
static size_t attn_row_bytes(const nk_forward *f) {
  return 2u * (size_t)f->d.attn.kv_heads * f->d.attn.head_dim;
}

size_t nk_park_state_bytes(const nk_forward *f, uint32_t length) {
  size_t gdp = ncg_state_bytes(&f->d.gdp) + ncg_conv_bytes(&f->d.gdp);
  size_t row = 2u * attn_row_bytes(f) + f->d.attn.index_dim + 4u;
  size_t bytes = (size_t)f->vocab * 2u + sizeof(uint32_t);
  for (uint32_t i = 0; i < f->blocks; ++i)
    bytes += f->block[i].mixer == NCR_MIX_GDP ? gdp : row * length;
  return bytes;
}

// Only the attention rows below the prompt: the GDP state, logits and ID a
// resume needs are the prompt snapshot (nemochonk_prefix.h), and rows past
// the prompt were written by decode steps, which a resume never keeps.
static void transfer(const nk_forward *f, nk_data_fn data, unsigned char *p, uint32_t rows,
                     int restore) {
  size_t kv = (size_t)rows * attn_row_bytes(f);
  pc_batch b = {0};
  for (uint32_t i = 0; rows && i < f->blocks; ++i) {
    const nk_block *k = &f->block[i];
    if (k->mixer == NCR_MIX_GDP)
      continue;
    p = queue(&b, p, data(k->attn_cache.k), kv, restore);
    p = queue(&b, p, data(k->attn_cache.v), kv, restore);
    p = queue(&b, p, data(k->attn_cache.ik), (size_t)rows * f->d.attn.index_dim, restore);
    p = queue(&b, p, data(k->attn_cache.iks), (size_t)rows * 4u, restore);
  }
  pc_run(&b);
  pc_free(&b);
}

static void drop(nk_parked *e) {
  nk_prefix_clear(&e->p);
  free(e->packed);
  *e = (nk_parked){0};
}

static nk_parked take(nk_park_store *s, uint32_t i) {
  nk_parked e = s->list[i];
  s->bytes -= e.bytes;
  --s->count;
  memmove(&s->list[i], &s->list[i + 1], (s->count - i) * sizeof e);
  s->list[s->count] = (nk_parked){0};
  return e;
}

// Copies live to host memory and empties live: its IDs, prompt snapshot and
// the attention rows below the prompt. A conversation that cannot be parked
// stays live and is overwritten by the request.
static void park_live(nk_park_store *s, nk_prefix *live, const nk_forward *f, nk_data_fn data) {
  if (!live->length || !live->ids || !live->prompt || !live->snapshot || !s->park_count)
    return;
  size_t rolling = nk_park_state_bytes(f, 0);
  size_t packed = nk_park_state_bytes(f, live->prompt) - rolling;
  size_t bytes = packed + rolling + (size_t)live->length * sizeof(uint32_t);
  if (bytes > s->park_bytes)
    return;
  while (s->count && (s->count >= NK_PARK_MAX || s->count >= s->park_count ||
                      s->bytes > s->park_bytes - bytes)) {
    nk_parked old = take(s, 0);
    drop(&old);
  }
  nk_parked e = {.packed = malloc(packed ? packed : 1), .bytes = bytes};
  if (!e.packed)
    return;
  transfer(f, data, e.packed, live->prompt, 0);
  e.p = *live;
  *live = (nk_prefix){0};
  uint32_t *ids = realloc(e.p.ids, (size_t)e.p.length * sizeof *ids);
  if (ids)
    e.p.ids = ids;
  s->list[s->count++] = e;
  s->bytes += bytes;
}

void nk_park_init(nk_park_store *s, uint32_t park_count, uint64_t park_bytes) {
  *s = (nk_park_store){.park_count = park_count,
                       .park_bytes = park_bytes,
                       .disk = {.lock_fd = -1}};
}

void nk_park_free(nk_park_store *s) {
  nk_park_disk_close(s);
  for (uint32_t i = 0; i < s->count; ++i)
    drop(&s->list[i]);
  *s = (nk_park_store){0};
}

int nk_park_select(nk_park_store *s, nk_prefix *live, const nk_forward *f, nk_data_fn data,
                   const uint32_t *ids, uint32_t count, qd_engine_result *r) {
  uint32_t best = nk_prefix_match(live, ids, count, &r->shared), pick = NK_PARK_MAX;
  for (uint32_t i = 0; i < s->count; ++i) {
    uint32_t n = nk_prefix_match(&s->list[i].p, ids, count, &r->shared);
    if (n > best)
      best = n, pick = i;
  }
  int restored = 0;
  if (s->park_count && (pick < NK_PARK_MAX || (!best && live->length))) {
    double t = now();
    // Remove the selected entry before eviction, even with a one-slot budget.
    nk_parked saved = {0};
    if (pick < NK_PARK_MAX)
      saved = take(s, pick);
    park_live(s, live, f, data);
    if (saved.packed) {
      nk_prefix_clear(live);
      transfer(f, data, saved.packed, saved.p.prompt, 1);
      free(saved.packed);
      *live = saved.p;
      live->capacity = f->capacity;
      uint32_t *grown = realloc(live->ids, (size_t)f->capacity * sizeof *grown);
      if (!grown) {
        nk_prefix_clear(live);
        return -1;
      }
      live->ids = grown;
      // The device now holds the rows below the prompt; the snapshot
      // supplies the rest of the state at the end of the prompt.
      nk_prefix_rewind(live, f, data);
      restored = 1;
    }
    r->park_s = now() - t;
  }
  r->parked = s->count;
  r->parked_bytes = s->bytes;
  return restored;
}

// list[] is oldest first. Remove from the highest index down so the
// remaining indexes stay put.
uint32_t nk_park_shed(nk_park_store *s, int level, uint64_t *freed) {
  qd_shed_entry entries[NK_PARK_MAX];
  uint32_t order[NK_PARK_MAX], n = s->count;
  uint8_t gone[NK_PARK_MAX] = {0};
  uint64_t released = 0;
  for (uint32_t i = 0; i < n; ++i)
    entries[i] = (qd_shed_entry){s->list[i].bytes, i};
  uint32_t k = qd_shed_select(level, entries, n, order);
  for (uint32_t j = 0; j < k; ++j)
    gone[order[j]] = 1;
  for (uint32_t i = n; i-- > 0;)
    if (gone[i]) {
      nk_parked e = take(s, i);
      released += e.bytes;
      drop(&e);
    }
  if (freed)
    *freed = released;
  return k;
}

static size_t disk_gdp_bytes(const nk_forward *f) {
  size_t per = ncg_state_bytes(&f->d.gdp) + ncg_conv_bytes(&f->d.gdp), bytes = 0;
  for (uint32_t i = 0; i < f->blocks; ++i)
    if (f->block[i].mixer == NCR_MIX_GDP)
      bytes += per;
  return bytes;
}

static void transfer_gdp(const nk_forward *f, nk_data_fn data, unsigned char *p,
                         int restore) {
  size_t st = ncg_state_bytes(&f->d.gdp), cv = ncg_conv_bytes(&f->d.gdp);
  pc_batch b = {0};
  for (uint32_t i = 0; i < f->blocks; ++i) {
    const nk_block *k = &f->block[i];
    if (k->mixer != NCR_MIX_GDP)
      continue;
    p = queue(&b, p, data(k->gdp_cache.state), st, restore);
    p = queue(&b, p, data(k->gdp_cache.conv), cv, restore);
  }
  pc_run(&b);
  pc_free(&b);
}

static size_t disk_payload_bytes(const nk_forward *f, uint32_t len) {
  size_t head = (size_t)f->vocab * 2u + sizeof(uint32_t);
  return (size_t)len * sizeof(uint32_t) + nk_park_state_bytes(f, len) - head;
}

int nk_park_disk_key(const char *model_dir, const char *library_path,
                     uint32_t capacity, uint32_t chunk, uint8_t key[32]) {
  return qp_model_namespace_hash("mistral5", "bf16", 1, model_dir, NULL,
                                 library_path, capacity, chunk, key);
}

int nk_park_disk_open(nk_park_store *s, const char *root, uint64_t budget,
                      const uint8_t key[32], char *err, size_t err_size) {
  if (!s || !key)
    return -1;
  if (qp_private_open(&s->disk, root, "nemochonk-v1", budget, err, err_size))
    return -1;
  memcpy(s->disk_key, key, sizeof s->disk_key);
  return 0;
}

void nk_park_disk_close(nk_park_store *s) {
  if (!s)
    return;
  qp_private_close(&s->disk);
}

void nk_park_disk_save(nk_park_store *s, const nk_forward *f, nk_data_fn data,
                       const uint32_t *ids, uint32_t len, uint32_t chunk) {
  if (!s || !s->disk.store || !f || !ids || !len || !chunk || (len % chunk) ||
      len > f->capacity)
    return;
  size_t id_bytes = (size_t)len * sizeof(uint32_t);
  size_t gdp_bytes = disk_gdp_bytes(f);
  size_t total = disk_payload_bytes(f, len);
  if (total > s->park_bytes)
    return;
  unsigned char *buf = malloc(total);
  if (!buf)
    return;
  memcpy(buf, ids, id_bytes);
  transfer_gdp(f, data, buf + id_bytes, 0);
  transfer(f, data, buf + id_bytes + gdp_bytes, len, 0);
  char err[160] = "";
  if (qp_store_put(s->disk.store, s->disk_key, ids, len, buf, total, err,
                   sizeof err) < 0)
    fprintf(stderr, "NemoChonk prefix write failed: %s\n", err);
  free(buf);
}

uint32_t nk_park_disk_resume(nk_park_store *s, const nk_forward *f,
                             nk_data_fn data, const uint32_t *ids,
                             uint32_t limit, uint32_t chunk) {
  uint32_t n = 0;
  if (!s || !s->disk.store || !f || !ids || !limit || !chunk ||
      qp_store_find_prefix(s->disk.store, s->disk_key, ids, limit, &n) != 1 ||
      !n || n > limit || n > f->capacity || (n % chunk))
    return 0;
  size_t id_bytes = (size_t)n * sizeof(uint32_t);
  size_t gdp_bytes = disk_gdp_bytes(f);
  size_t total = disk_payload_bytes(f, n);
  if (total > s->park_bytes)
    return 0;
  unsigned char *buf = malloc(total);
  if (!buf)
    return 0;
  size_t got = 0;
  int ok = qp_store_get(s->disk.store, s->disk_key, ids, n, buf, total, &got) == 1 &&
           got == total && !memcmp(buf, ids, id_bytes);
  if (ok) {
    transfer_gdp(f, data, buf + id_bytes, 1);
    transfer(f, data, buf + id_bytes + gdp_bytes, n, 1);
  }
  free(buf);
  return ok ? n : 0;
}

size_t nk_park_turn_bytes(const nk_forward *f, uint32_t rows) {
  size_t head = (size_t)f->vocab * 2u + sizeof(uint32_t);
  return nk_park_state_bytes(f, rows) - head;
}

void nk_park_turn_transfer(const nk_forward *f, nk_data_fn data,
                           unsigned char *buf, uint32_t rows, int restore) {
  size_t gdp_bytes = disk_gdp_bytes(f);
  transfer_gdp(f, data, buf, restore);
  transfer(f, data, buf + gdp_bytes, rows, restore);
}
