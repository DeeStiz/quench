// Modular host-RAM conversation parking for Gemma 4. See gemma4_park.h.
#include "gemma4_park.h"
#include "park_copy.h"
#include "park_shed.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  uint32_t valid;
  uint32_t slide_start;
  uint32_t slide_len;
  uint32_t saved_count;
  uint32_t saved_token;
  uint32_t *history;
  uint16_t *saved_logits;
  uint8_t *kv;
  uint64_t bytes;
  uint64_t tick;
} park_slot;

struct gemma4_park {
  park_slot *slots;
  uint32_t max_slots;
  uint32_t count;
  uint64_t max_bytes;
  uint64_t total_bytes;
  uint64_t clock;
  qp_private_store disk;
  uint8_t disk_key[32];
};

static void free_slot(park_slot *s) {
  free(s->history);
  free(s->saved_logits);
  free(s->kv);
  memset(s, 0, sizeof *s);
}

static void remove_slot(gemma4_park *p, uint32_t idx) {
  if (idx >= p->count)
    return;
  p->total_bytes -= p->slots[idx].bytes;
  free_slot(&p->slots[idx]);
  if (idx + 1u < p->count)
    memmove(&p->slots[idx], &p->slots[idx + 1u],
            (size_t)(p->count - idx - 1u) * sizeof *p->slots);
  p->count--;
}

static uint32_t lru_index(const gemma4_park *p) {
  uint32_t best = 0;
  for (uint32_t i = 1; i < p->count; ++i)
    if (p->slots[i].tick < p->slots[best].tick)
      best = i;
  return best;
}

// Queue the copy of rows [start, start + len) of a ring of `slots` rows
// to (save) or from a contiguous host buffer: at most two spans.
static void ring_queue(pc_batch *b, uint8_t *ring, uint8_t *host, uint32_t slots,
                       uint32_t start, uint32_t len, size_t row_bytes, int save) {
  if (!len)
    return;
  uint32_t s0 = start % slots;
  uint32_t first = slots - s0;
  if (first > len)
    first = len;
  uint8_t *r[2] = {ring + (size_t)s0 * row_bytes, ring};
  uint8_t *h[2] = {host, host + (size_t)first * row_bytes};
  size_t n[2] = {(size_t)first * row_bytes, (size_t)(len - first) * row_bytes};
  for (int i = 0; i < 2; ++i)
    if (save)
      pc_add(b, h[i], r[i], n[i]);
    else
      pc_add(b, r[i], h[i], n[i]);
}

// Copy every layer's K and V between the live caches and a slot's packed
// payload: full layers' first `valid` rows, sliding layers' ring rows
// [slide_start, slide_start + slide_len).
static void copy_kv(const gemma4_config *cfg, const gemma4_roles *roles,
                    void *(*data_fn)(unsigned), uint8_t *host, uint32_t valid,
                    uint32_t slide_start, uint32_t slide_len, int save) {
  size_t glb_row = (size_t)cfg->global_kv_heads * cfg->global_head_dim * 2u;
  size_t loc_row = (size_t)cfg->kv_heads * cfg->head_dim * 2u;
  pc_batch b = {0};
  for (uint32_t i = 0; i < cfg->layers; ++i) {
    if (!gemma4_owns_kv(cfg, i))
      continue; // reads the cache of an earlier layer
    const gemma4_layer *l = &roles->layers[i];
    uint8_t *cache[2] = {data_fn(l->kc), data_fn(l->vc)};
    for (int kv = 0; kv < 2; ++kv) {
      if (cfg->layer_is_full[i]) {
        size_t nbytes = (size_t)valid * glb_row;
        if (save)
          pc_add(&b, host, cache[kv], nbytes);
        else
          pc_add(&b, cache[kv], host, nbytes);
        host += nbytes;
      } else {
        ring_queue(&b, cache[kv], host, l->slots, slide_start, slide_len, loc_row, save);
        host += (size_t)slide_len * loc_row;
      }
    }
  }
  pc_run(&b);
  pc_free(&b);
}

gemma4_park *gemma4_park_open(uint32_t max_slots, uint64_t max_bytes) {
  if (!max_slots || !max_bytes)
    return NULL;
  if (max_slots > 16u)
    max_slots = 16u;
  gemma4_park *p = calloc(1, sizeof *p);
  if (!p)
    return NULL;
  p->slots = calloc(max_slots, sizeof *p->slots);
  if (!p->slots) {
    free(p);
    return NULL;
  }
  p->max_slots = max_slots;
  p->max_bytes = max_bytes;
  p->disk.lock_fd = -1;
  return p;
}

void gemma4_park_close(gemma4_park *p) {
  if (!p)
    return;
  gemma4_park_disk_close(p);
  for (uint32_t i = 0; i < p->count; ++i)
    free_slot(&p->slots[i]);
  free(p->slots);
  free(p);
}

uint32_t gemma4_park_count(const gemma4_park *p) { return p ? p->count : 0u; }
uint64_t gemma4_park_bytes(const gemma4_park *p) {
  return p ? p->total_bytes : 0u;
}

static uint64_t kv_payload_bytes(const gemma4_config *cfg, uint32_t valid,
                                 uint32_t slide_len) {
  uint64_t total = 0;
  uint64_t glb_row = (uint64_t)cfg->global_kv_heads * cfg->global_head_dim * 2u;
  uint64_t loc_row = (uint64_t)cfg->kv_heads * cfg->head_dim * 2u;
  for (uint32_t i = 0; i < cfg->layers; ++i) {
    if (!gemma4_owns_kv(cfg, i))
      continue;
    if (cfg->layer_is_full[i])
      total += (uint64_t)valid * glb_row * 2u;
    else
      total += (uint64_t)slide_len * loc_row * 2u;
  }
  return total;
}

int gemma4_park_save(gemma4_park *p, const gemma4_config *cfg,
                     const gemma4_roles *roles, void *(*data_fn)(unsigned),
                     const uint32_t *history, uint32_t valid, uint32_t written,
                     uint32_t saved_count, uint32_t saved_token,
                     const uint16_t *saved_logits, uint32_t min_tokens) {
  if (!p || !valid || valid < min_tokens)
    return 0;

  // Determine the oldest still-resident sliding ring position.
  uint32_t ring_slots = UINT32_MAX;
  for (uint32_t i = 0; i < cfg->layers; ++i)
    if (!cfg->layer_is_full[i] && roles->layers[i].slots < ring_slots)
      ring_slots = roles->layers[i].slots;
  uint32_t ring_oldest =
      (ring_slots != UINT32_MAX && written > ring_slots) ? written - ring_slots
                                                         : 0u;

  // Preserve sliding keys back to the thought-stripped prompt anchor (plus one
  // extra row so a non-exact replay of the final token at anchor-1 still fits).
  uint32_t anchor =
      (saved_count && saved_count < valid) ? saved_count : valid;
  uint32_t want_start = anchor >= cfg->window ? anchor - cfg->window : 0u;
  uint32_t slide_start = want_start > ring_oldest ? want_start : ring_oldest;
  uint32_t need_valid = valid >= cfg->window ? valid - cfg->window : 0u;
  if (slide_start > need_valid)
    return 0; // Live sliding ring already evicted required keys.
  uint32_t slide_len = valid - slide_start;

  uint64_t kv_bytes = kv_payload_bytes(cfg, valid, slide_len);
  uint64_t hist_bytes = (uint64_t)valid * sizeof(uint32_t);
  uint64_t log_bytes =
      (saved_count && saved_logits) ? (uint64_t)cfg->vocab * sizeof(uint16_t)
                                    : 0u;
  uint64_t entry_bytes = kv_bytes + hist_bytes + log_bytes;
  if (entry_bytes > p->max_bytes)
    return 0;

  // Deduplicate exact match so repeated switches do not grow slot usage.
  for (uint32_t i = 0; i < p->count; ++i) {
    if (p->slots[i].valid == valid &&
        !memcmp(p->slots[i].history, history, hist_bytes)) {
      remove_slot(p, i);
      break;
    }
  }

  while (p->count &&
         (p->count >= p->max_slots || p->total_bytes + entry_bytes > p->max_bytes))
    remove_slot(p, lru_index(p));
  if (p->count >= p->max_slots || p->total_bytes + entry_bytes > p->max_bytes)
    return 0;

  park_slot s = {0};
  s.history = malloc((size_t)hist_bytes);
  s.kv = malloc((size_t)(kv_bytes ? kv_bytes : 1u));
  if (log_bytes)
    s.saved_logits = malloc((size_t)log_bytes);
  if (!s.history || !s.kv || (log_bytes && !s.saved_logits)) {
    free_slot(&s);
    return -1;
  }

  memcpy(s.history, history, (size_t)hist_bytes);
  if (log_bytes) {
    memcpy(s.saved_logits, saved_logits, (size_t)log_bytes);
    s.saved_count = saved_count;
    s.saved_token = saved_token;
  }
  s.valid = valid;
  s.slide_start = slide_start;
  s.slide_len = slide_len;
  s.bytes = entry_bytes;
  s.tick = ++p->clock;

  copy_kv(cfg, roles, data_fn, s.kv, valid, slide_start, slide_len, 1);

  p->slots[p->count++] = s;
  p->total_bytes += entry_bytes;
  return 1;
}

uint32_t gemma4_park_match(const gemma4_park *p, const gemma4_config *cfg,
                           const uint32_t *ids, uint32_t count,
                           uint32_t *best_idx, int *best_exact) {
  if (!p || !count)
    return 0u;
  uint32_t best_n = 0u, idx = 0u;
  int exact_win = 0;
  for (uint32_t i = 0; i < p->count; ++i) {
    const park_slot *s = &p->slots[i];
    uint32_t shared = 0u;
    while (shared < count && shared < s->valid && s->history[shared] == ids[shared])
      ++shared;
    int exact = (shared == count && s->saved_count == count && s->saved_logits);
    uint32_t n = shared - (uint32_t)(shared == count && !exact);
    if (!n)
      continue;
    uint32_t earliest = n >= cfg->window ? n - cfg->window + 1u : 0u;
    if (earliest < s->slide_start)
      continue;
    if (n > best_n || (n == best_n && exact && !exact_win) ||
        (n == best_n && exact == exact_win && s->tick > p->slots[idx].tick)) {
      best_n = n;
      idx = i;
      exact_win = exact;
    }
  }
  if (best_n) {
    if (best_idx)
      *best_idx = idx;
    if (best_exact)
      *best_exact = exact_win;
  }
  return best_n;
}

static void apply_slot(const park_slot *s, const gemma4_config *cfg,
                       const gemma4_roles *roles, void *(*data_fn)(unsigned),
                       uint32_t *history, uint32_t *saved_count,
                       uint32_t *saved_token, uint16_t *saved_logits) {
  uint32_t valid = s->valid;
  memcpy(history, s->history, (size_t)valid * sizeof(uint32_t));
  if (s->saved_count && s->saved_logits && saved_logits) {
    memcpy(saved_logits, s->saved_logits,
           (size_t)cfg->vocab * sizeof(uint16_t));
    *saved_count = s->saved_count;
    *saved_token = s->saved_token;
  } else {
    *saved_count = 0u;
    *saved_token = 0u;
  }
  copy_kv(cfg, roles, data_fn, s->kv, valid, s->slide_start, s->slide_len, 0);
}

uint32_t gemma4_park_restore(gemma4_park *p, const gemma4_config *cfg,
                             const gemma4_roles *roles,
                             void *(*data_fn)(unsigned), uint32_t idx,
                             uint32_t *history, uint32_t *saved_count,
                             uint32_t *saved_token, uint16_t *saved_logits) {
  if (!p || idx >= p->count)
    return 0u;
  uint32_t valid = p->slots[idx].valid;
  apply_slot(&p->slots[idx], cfg, roles, data_fn, history, saved_count,
             saved_token, saved_logits);
  remove_slot(p, idx);
  return valid;
}

uint32_t gemma4_park_swap(gemma4_park *p, const gemma4_config *cfg,
                          const gemma4_roles *roles,
                          void *(*data_fn)(unsigned), uint32_t idx,
                          uint32_t *history, uint32_t live_valid,
                          uint32_t live_written, uint32_t *saved_count,
                          uint32_t *saved_token, uint16_t *saved_logits,
                          uint32_t min_tokens, uint32_t *out_slide_start) {
  if (!p || idx >= p->count)
    return 0u;
  // Detach target first so parking the outgoing live state cannot evict it.
  park_slot target = p->slots[idx];
  p->total_bytes -= target.bytes;
  if (idx + 1u < p->count)
    memmove(&p->slots[idx], &p->slots[idx + 1u],
            (size_t)(p->count - idx - 1u) * sizeof *p->slots);
  p->count--;

  gemma4_park_save(p, cfg, roles, data_fn, history, live_valid, live_written,
                   *saved_count, *saved_token, saved_logits, min_tokens);

  uint32_t valid = target.valid;
  if (out_slide_start)
    *out_slide_start = target.slide_start;
  apply_slot(&target, cfg, roles, data_fn, history, saved_count, saved_token,
             saved_logits);
  free_slot(&target);
  return valid;
}

uint32_t gemma4_park_shed(gemma4_park *p, int level, uint64_t *freed) {
  uint32_t n = p ? p->count : 0, k = 0;
  uint64_t before = p ? p->total_bytes : 0;
  if (n) {
    qd_shed_entry *list = malloc(n * sizeof *list);
    uint32_t *drop = malloc(n * sizeof *drop);
    uint8_t *gone = calloc(n, 1);
    if (list && drop && gone) {
      for (uint32_t i = 0; i < n; ++i)
        list[i] = (qd_shed_entry){p->slots[i].bytes, p->slots[i].tick};
      k = qd_shed_select(level, list, n, drop);
      for (uint32_t j = 0; j < k; ++j)
        gone[drop[j]] = 1;
      for (uint32_t i = n; i-- > 0;)
        if (gone[i])
          remove_slot(p, i);
    }
    free(list);
    free(drop);
    free(gone);
  }
  if (freed)
    *freed = before - (p ? p->total_bytes : 0);
  return k;
}

int gemma4_park_disk_key_mode(const char *model_dir, const char *library_path,
                              int int8_prefill, uint32_t capacity,
                              uint32_t chunk, uint8_t key[32]) {
  return qp_model_namespace_hash("gemma4", int8_prefill ? "bf16-a8" : "bf16", 1,
                                 model_dir, NULL, library_path, capacity, chunk,
                                 key);
}

int gemma4_park_disk_key(const char *model_dir, const char *library_path,
                         uint32_t capacity, uint32_t chunk, uint8_t key[32]) {
  return gemma4_park_disk_key_mode(model_dir, library_path, 0, capacity, chunk,
                                   key);
}

int gemma4_park_disk_open(gemma4_park *p, const char *root, uint64_t budget,
                          const uint8_t key[32], char *err, size_t err_size) {
  if (!p || !key)
    return -1;
  if (qp_private_open(&p->disk, root, "gemma4-v1", budget, err, err_size))
    return -1;
  memcpy(p->disk_key, key, sizeof p->disk_key);
  return 0;
}

void gemma4_park_disk_close(gemma4_park *p) {
  if (!p)
    return;
  qp_private_close(&p->disk);
}

int gemma4_park_disk_enabled(const gemma4_park *p) {
  return p && p->disk.store != NULL;
}

void gemma4_park_disk_save(gemma4_park *p, const gemma4_config *cfg,
                           const gemma4_roles *roles,
                           void *(*data_fn)(unsigned), const uint32_t *ids,
                           uint32_t len, uint32_t chunk) {
  if (!p || !p->disk.store || !cfg || !roles || !ids || !len || !chunk ||
      (len % chunk))
    return;
  uint32_t slide_start = len >= cfg->window ? len - cfg->window : 0u;
  uint32_t slide_len = len - slide_start;
  for (uint32_t i = 0; i < cfg->layers; ++i)
    if (!cfg->layer_is_full[i] && roles->layers[i].slots < slide_len)
      return;
  uint64_t id_bytes = (uint64_t)len * sizeof(uint32_t);
  uint64_t kv_bytes = kv_payload_bytes(cfg, len, slide_len);
  uint64_t total = id_bytes + kv_bytes;
  if (total > p->max_bytes || total > SIZE_MAX)
    return;
  uint8_t *buf = malloc((size_t)total);
  if (!buf)
    return;
  memcpy(buf, ids, (size_t)id_bytes);
  copy_kv(cfg, roles, data_fn, buf + id_bytes, len, slide_start, slide_len, 1);
  char err[160] = "";
  if (qp_store_put(p->disk.store, p->disk_key, ids, len, buf, (size_t)total,
                   err, sizeof err) < 0)
    fprintf(stderr, "Gemma 4 prefix write failed: %s\n", err);
  free(buf);
}

uint32_t gemma4_park_disk_resume(gemma4_park *p, const gemma4_config *cfg,
                                 const gemma4_roles *roles,
                                 void *(*data_fn)(unsigned),
                                 const uint32_t *ids, uint32_t limit,
                                 uint32_t chunk, uint32_t *out_slide_start) {
  uint32_t n = 0;
  if (!p || !p->disk.store || !cfg || !roles || !ids || !limit || !chunk ||
      qp_store_find_prefix(p->disk.store, p->disk_key, ids, limit, &n) != 1 ||
      !n || n > limit || (n % chunk))
    return 0;
  uint32_t slide_start = n >= cfg->window ? n - cfg->window : 0u;
  uint32_t slide_len = n - slide_start;
  for (uint32_t i = 0; i < cfg->layers; ++i)
    if (!cfg->layer_is_full[i] && roles->layers[i].slots < slide_len)
      return 0;
  uint64_t id_bytes = (uint64_t)n * sizeof(uint32_t);
  uint64_t kv_bytes = kv_payload_bytes(cfg, n, slide_len);
  uint64_t total = id_bytes + kv_bytes;
  if (total > p->max_bytes || total > SIZE_MAX)
    return 0;
  uint8_t *buf = malloc((size_t)total);
  if (!buf)
    return 0;
  size_t got = 0;
  int ok = qp_store_get(p->disk.store, p->disk_key, ids, n, buf, (size_t)total,
                        &got) == 1 &&
           got == total && !memcmp(buf, ids, (size_t)id_bytes);
  if (ok) {
    copy_kv(cfg, roles, data_fn, buf + id_bytes, n, slide_start, slide_len, 0);
    if (out_slide_start)
      *out_slide_start = slide_start;
  }
  free(buf);
  return ok ? n : 0;
}

uint64_t gemma4_park_turn_bytes(const gemma4_config *cfg, uint32_t valid,
                                uint32_t slide_start) {
  uint32_t slide_len = valid > slide_start ? valid - slide_start : 0u;
  return kv_payload_bytes(cfg, valid, slide_len);
}

void gemma4_park_turn_transfer(const gemma4_config *cfg,
                               const gemma4_roles *roles,
                               void *(*data_fn)(unsigned), uint8_t *buf,
                               uint32_t valid, uint32_t slide_start,
                               int save) {
  uint32_t slide_len = valid > slide_start ? valid - slide_start : 0u;
  copy_kv(cfg, roles, data_fn, buf, valid, slide_start, slide_len, save);
}
