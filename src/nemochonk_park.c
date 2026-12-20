// Host-RAM parking for the converted Mistral 5 NemoChonk engine (see
// nemochonk_park.h).
#include "nemochonk_park.h"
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

static void transfer(const nk_forward *f, nk_data_fn data, unsigned char *p, uint32_t rows,
                     int restore) {
  size_t state = ncg_state_bytes(&f->d.gdp), conv = ncg_conv_bytes(&f->d.gdp);
  size_t kv = (size_t)rows * attn_row_bytes(f);
  pc_batch b = {0};
  p = queue(&b, p, data(f->logits), (size_t)f->vocab * 2u, restore);
  p = queue(&b, p, data(f->token), sizeof(uint32_t), restore);
  for (uint32_t i = 0; i < f->blocks; ++i) {
    const nk_block *k = &f->block[i];
    if (k->mixer == NCR_MIX_GDP) {
      p = queue(&b, p, data(k->gdp_cache.state), state, restore);
      p = queue(&b, p, data(k->gdp_cache.conv), conv, restore);
    } else if (rows) {
      p = queue(&b, p, data(k->attn_cache.k), kv, restore);
      p = queue(&b, p, data(k->attn_cache.v), kv, restore);
      p = queue(&b, p, data(k->attn_cache.ik), (size_t)rows * f->d.attn.index_dim, restore);
      p = queue(&b, p, data(k->attn_cache.iks), (size_t)rows * 4u, restore);
    }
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

// Copies live to host memory and empties live. A conversation that cannot
// be parked stays live and is overwritten by the request.
static void park_live(nk_park_store *s, nk_prefix *live, const nk_forward *f, nk_data_fn data) {
  if (!live->length || !live->ids || !s->park_count)
    return;
  size_t packed = nk_park_state_bytes(f, live->length);
  size_t snapshot = live->prompt && live->snapshot ? nk_park_state_bytes(f, 0) : 0;
  size_t bytes = packed + snapshot + (size_t)live->length * sizeof(uint32_t);
  if (bytes > s->park_bytes)
    return;
  while (s->count && (s->count >= NK_PARK_MAX || s->count >= s->park_count ||
                      s->bytes > s->park_bytes - bytes)) {
    nk_parked old = take(s, 0);
    drop(&old);
  }
  nk_parked e = {.packed = malloc(packed), .bytes = bytes};
  if (!e.packed)
    return;
  transfer(f, data, e.packed, live->length, 0);
  e.p = *live;
  *live = (nk_prefix){0};
  if (!snapshot) {
    free(e.p.snapshot);
    e.p.snapshot = NULL;
    e.p.prompt = 0;
  }
  uint32_t *ids = realloc(e.p.ids, (size_t)e.p.length * sizeof *ids);
  if (ids)
    e.p.ids = ids;
  s->list[s->count++] = e;
  s->bytes += bytes;
}

void nk_park_init(nk_park_store *s, uint32_t park_count, uint64_t park_bytes) {
  *s = (nk_park_store){.park_count = park_count, .park_bytes = park_bytes};
}

void nk_park_free(nk_park_store *s) {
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
      transfer(f, data, saved.packed, saved.p.length, 1);
      free(saved.packed);
      *live = saved.p;
      live->capacity = f->capacity;
      uint32_t *grown = realloc(live->ids, (size_t)f->capacity * sizeof *grown);
      if (!grown) {
        nk_prefix_clear(live);
        return -1;
      }
      live->ids = grown;
      // nk_prefix_save writes the next prompt checkpoint here.
      if (!live->snapshot && !(live->snapshot = malloc(nk_park_state_bytes(f, 0)))) {
        nk_prefix_clear(live);
        return -1;
      }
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
