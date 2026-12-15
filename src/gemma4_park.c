// Modular host-RAM conversation parking for Gemma 4. See gemma4_park.h.
#include "gemma4_park.h"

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

static void ring_copy_out(uint8_t *dst, const uint8_t *ring, uint32_t slots,
                          uint32_t start, uint32_t len, size_t row_bytes) {
  if (!len)
    return;
  uint32_t s0 = start % slots;
  uint32_t first = slots - s0;
  if (first > len)
    first = len;
  memcpy(dst, ring + (size_t)s0 * row_bytes, (size_t)first * row_bytes);
  if (len > first)
    memcpy(dst + (size_t)first * row_bytes, ring,
           (size_t)(len - first) * row_bytes);
}

static void ring_copy_in(uint8_t *ring, const uint8_t *src, uint32_t slots,
                         uint32_t start, uint32_t len, size_t row_bytes) {
  if (!len)
    return;
  uint32_t s0 = start % slots;
  uint32_t first = slots - s0;
  if (first > len)
    first = len;
  memcpy(ring + (size_t)s0 * row_bytes, src, (size_t)first * row_bytes);
  if (len > first)
    memcpy(ring, src + (size_t)first * row_bytes,
           (size_t)(len - first) * row_bytes);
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
  return p;
}

void gemma4_park_close(gemma4_park *p) {
  if (!p)
    return;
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

  uint8_t *dst = s.kv;
  size_t glb_row = (size_t)cfg->global_kv_heads * cfg->global_head_dim * 2u;
  size_t loc_row = (size_t)cfg->kv_heads * cfg->head_dim * 2u;
  for (uint32_t i = 0; i < cfg->layers; ++i) {
    const gemma4_layer *l = &roles->layers[i];
    const uint8_t *kc = (const uint8_t *)data_fn(l->kc);
    const uint8_t *vc = (const uint8_t *)data_fn(l->vc);
    if (cfg->layer_is_full[i]) {
      size_t nbytes = (size_t)valid * glb_row;
      memcpy(dst, kc, nbytes);
      dst += nbytes;
      memcpy(dst, vc, nbytes);
      dst += nbytes;
    } else {
      size_t nbytes = (size_t)slide_len * loc_row;
      ring_copy_out(dst, kc, l->slots, slide_start, slide_len, loc_row);
      dst += nbytes;
      ring_copy_out(dst, vc, l->slots, slide_start, slide_len, loc_row);
      dst += nbytes;
    }
  }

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
  const uint8_t *src = s->kv;
  size_t glb_row = (size_t)cfg->global_kv_heads * cfg->global_head_dim * 2u;
  size_t loc_row = (size_t)cfg->kv_heads * cfg->head_dim * 2u;
  for (uint32_t i = 0; i < cfg->layers; ++i) {
    const gemma4_layer *l = &roles->layers[i];
    uint8_t *kc = (uint8_t *)data_fn(l->kc);
    uint8_t *vc = (uint8_t *)data_fn(l->vc);
    if (cfg->layer_is_full[i]) {
      size_t nbytes = (size_t)valid * glb_row;
      memcpy(kc, src, nbytes);
      src += nbytes;
      memcpy(vc, src, nbytes);
      src += nbytes;
    } else {
      size_t nbytes = (size_t)s->slide_len * loc_row;
      ring_copy_in(kc, src, l->slots, s->slide_start, s->slide_len, loc_row);
      src += nbytes;
      ring_copy_in(vc, src, l->slots, s->slide_start, s->slide_len, loc_row);
      src += nbytes;
    }
  }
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
