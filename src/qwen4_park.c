// Qwen4 host-RAM snapshots, save points and shared-page conversation parking.
#include "qwen4_park.h"
#include "park_copy.h"
#include "park_shed.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  if (size)
    vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

void q4_park_forget(qwen4_park_state *e) {
  e->live_len = 0;
  e->live_ok = 0;
  for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i)
    e->snapshots[i].valid = 0;
  for (uint32_t i = 0; i < Q4_MARKS; ++i)
    e->marks[i].valid = 0;
}

void q4_park_free(qwen4_park_state *e) {
  q4_park_disk_close(e);
  free(e->live);
  for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i)
    q4_release_snapshot(&e->snapshots[i]);
  for (uint32_t i = 0; i < Q4_MARKS; ++i) {
    free(e->marks[i].ids);
    free(e->marks[i].data);
  }
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    q4_drop_parked(&e->parks[i]);
  memset(e, 0, sizeof *e);
}

// Copy the rolling state of bank out (save) or in (park_copy splits large
// copies across threads).
int q4_state_copy(qwen4_park_state *e, uint32_t bank, uint8_t *data, int save) {
  uint64_t offsets[Q4_STATE_PARTS];
  void *bufs[Q4_STATE_PARTS];
  uint64_t off = 0;
  for (uint32_t i = 0; i < e->state_count; ++i) {
    bufs[i] = stage_data(e->state_handles[bank][i]);
    if (!bufs[i])
      return -1;
    offsets[i] = off;
    off += e->state_sizes[i];
  }
  pc_span spans[Q4_STATE_PARTS];
  for (uint32_t i = 0; i < e->state_count; ++i)
    spans[i] = save ? (pc_span){data + offsets[i], bufs[i], e->state_sizes[i]}
                    : (pc_span){bufs[i], data + offsets[i], e->state_sizes[i]};
  pc_copy(spans, e->state_count);
  return 0;
}

// A consuming restore gives us the rolling state. A branch keeps its
// copy. A new q4_snapshot (no host state) reads the device bank.
void q4_take_into(qwen4_park_state *e, q4_snapshot *pool, uint32_t n,
                  const uint32_t *ids, uint32_t len, uint32_t bank,
                  uint32_t first, const uint16_t *hidden, uint8_t **rolling,
                  int move, int regular) {
  // Replace a q4_snapshot of the same length (the same IDs: every valid
  // q4_snapshot agrees with the trunk), else a free one, else the oldest.
  q4_snapshot *s = NULL;
  for (uint32_t i = 0; i < n && !s; ++i)
    if (pool[i].valid && pool[i].len == len)
      s = &pool[i];
  for (uint32_t i = 0; i < n && !s; ++i)
    if (!pool[i].valid)
      s = &pool[i];
  if (!s) {
    s = &pool[0];
    for (uint32_t i = 1; i < n; ++i)
      if (pool[i].tick < s->tick)
        s = &pool[i];
  }
  if (!move && !s->data && !(s->data = malloc(e->state_bytes)))
    return;
  uint32_t *grown = realloc(s->ids, (size_t)len * sizeof *grown);
  if (!grown)
    return;
  s->ids = grown;
  s->valid = 0;
  if (move) {
    free(s->data);
    s->data = *rolling;
    *rolling = NULL;
  } else if (rolling) {
    pc_copy(&(pc_span){s->data, *rolling, e->state_bytes}, 1);
  } else if (q4_state_copy(e, bank, s->data, 1))
    return;
  memcpy(s->ids, ids, (size_t)len * sizeof *ids);
  s->len = len;
  s->bank = bank;
  s->first = first;
  memcpy(s->hidden, hidden, sizeof s->hidden);
  s->regular = regular;
  s->has_logits = 0;
  s->tick = ++e->tick;
  s->valid = 1;
}

int q4_prefix_of(const uint32_t *a, uint32_t len, const uint32_t *ids,
                     uint32_t count) {
  return len <= count && !memcmp(a, ids, (size_t)len * sizeof *a);
}

// A shorter q4_snapshot only supplies state for prefill. An exact sampled
// retry also needs the scores, whose optional allocation can fail.
int q4_reusable_prompt(const q4_snapshot *s, const uint32_t *ids, uint32_t count,
                           int sampling) {
  return s->valid && (!sampling || s->len < count || s->has_logits) &&
         q4_prefix_of(s->ids, s->len, ids, count);
}

static int reserve(const qwen4_park_state *e, uint32_t end) {
  return e->reserve ? e->reserve(e->reserve_ctx, end) : 0;
}

uint64_t q4_cache_bytes(const qwen4_park_state *e, uint32_t len) {
  uint64_t bytes = 0;
  for (uint32_t i = 0; i < e->part_count; ++i) {
    const q4_cache_part *c = &e->parts[i];
    bytes += c->heads * ((len + c->per - 1) / c->per) * c->unit;
  }
  return bytes;
}

// Compare the actual bytes as well as the IDs. Different prefill chunk
// boundaries can change a cache even when the token prefix is identical.
// The memory of a growing cache comes in steps of whole pages, so each page of
// a head is in one piece.
int q4_cache_transfer(qwen4_park_state *e, q4_parked *q, uint32_t len,
                          enum q4_cache_action action, uint32_t *matched) {
  uint32_t full = q->len / Q4_PAGE_IDS, tail = q->len % Q4_PAGE_IDS;
  uint32_t pages = (len + Q4_PAGE_IDS - 1) / Q4_PAGE_IDS;
  uint32_t first = action == Q4_SAVE_TAIL ? full :
                   action == Q4_SAVE_PAGES ? q->host_pages : 0;
  if (action == Q4_SAVE_TAIL && !tail)
    return 0;
  if (action == Q4_RESTORE && reserve(e, len))
    return -1;
  uint64_t offsets[2][Q4_CACHE_PARTS], sizes[2] = {0};
  uint32_t equal[Q4_CACHE_PARTS];
  uint8_t missing[Q4_CACHE_PARTS] = {0};
  for (uint32_t i = 0; i < e->part_count; ++i) {
    const q4_cache_part *c = &e->parts[i];
    equal[i] = pages;
    for (int last = 0; last < 2; ++last) {
      uint32_t n = last ? tail : Q4_PAGE_IDS;
      offsets[last][i] = sizes[last];
      sizes[last] += c->heads * ((n + c->per - 1) / c->per) * c->unit;
    }
  }
  const uint64_t (*off)[Q4_CACHE_PARTS] = offsets;
  uint32_t *same = equal;
  uint8_t *lost = missing;
#ifdef __APPLE__
  dispatch_apply(e->part_count, DISPATCH_APPLY_AUTO, ^(size_t i) {
#else
  for (size_t i = 0; i < e->part_count; ++i) {
#endif
    const q4_cache_part *c = &e->parts[i];
    uint64_t span = Q4_PAGE_IDS / c->per * c->unit;
    for (uint32_t j = first; j < pages; ++j) {
      int last = j == full;
      // A consuming restore already has this suffix in place.
      if (!last && action == Q4_RESTORE && j >= q->host_pages)
        continue;
      uint8_t *host = last ? q->data + e->state_bytes : q->pages[j]->data;
      uint64_t step = last ? (tail + c->per - 1) / c->per * c->unit : span;
      uint32_t count = len - j * Q4_PAGE_IDS;
      uint64_t bytes = count < Q4_PAGE_IDS ? (count + c->per - 1) / c->per * c->unit : span;
      for (uint32_t h = 0; h < c->heads; ++h) {
        uint8_t *a = host + off[last][i] + h * step;
        size_t there = 0;
        uint8_t *b = stage_span(c->handle, h * c->stride + j * span, &there);
        if (!b || there < bytes) {
          lost[i] = 1;
          goto next_part;
        }
        if (action == Q4_SAVE_TAIL || action == Q4_SAVE_PAGES)
          memcpy(a, b, bytes);
        else if (action == Q4_RESTORE)
          memcpy(b, a, bytes);
        else if (memcmp(a, b, bytes)) {
          same[i] = j;
          goto next_part;
        }
      }
    }
  next_part:;
#ifdef __APPLE__
  });
#else
  }
#endif
  for (uint32_t i = 0; i < e->part_count; ++i)
    if (missing[i])
      return -1;
  if (matched) {
    *matched = pages;
    for (uint32_t i = 0; i < e->part_count; ++i)
      if (equal[i] < *matched)
        *matched = equal[i];
  }
  return 0;
}

// A parked suffix stays on the device until a write can overwrite it.
// Host copies form a contiguous prefix. On overlap, save through the last
// affected complete page, including any earlier pages still on the device.
int q4_preserve_range(qwen4_park_state *e, uint32_t begin, uint32_t end,
                      const q4_parked *consuming) {
  if (begin >= end)
    return 0;
  uint32_t first = begin / Q4_PAGE_IDS, needed = (end - 1) / Q4_PAGE_IDS + 1;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
    q4_parked *q = &e->parks[i];
    if (!q->valid || q == consuming)
      continue;
    uint32_t pages = q->len / Q4_PAGE_IDS;
    if (pages > needed)
      pages = needed;
    if (pages <= first || pages <= q->host_pages)
      continue;
    if (q4_cache_transfer(e, q, pages * Q4_PAGE_IDS, Q4_SAVE_PAGES, NULL))
      return fail(e->error, sizeof e->error, "cannot save a q4_parked page");
    q->host_pages = pages;
  }
  return 0;
}

int q4_preserve_pages(qwen4_park_state *e, uint32_t end, const q4_parked *consuming) {
  return q4_preserve_range(e, 0, end, consuming);
}

uint32_t q4_park_needs(const qwen4_park_state *e) {
  uint32_t end = 0;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
    const q4_parked *q = &e->parks[i];
    uint32_t pages = q->len / Q4_PAGE_IDS;
    if (q->valid && pages > q->host_pages && pages * Q4_PAGE_IDS > end)
      end = pages * Q4_PAGE_IDS;
  }
  return end;
}

// Save or restore the <= 3 trailing rows [len & ~3u .. len - 1] of index and
// positions needed when pool_index next completes block len / 4.
int q4_tail_copy(qwen4_park_state *e, uint32_t len, uint8_t *tail, int save) {
  uint32_t base = len & ~3u, rem = len - base;
  if (!rem || !e->tail_part_count)
    return 0;
  for (uint32_t i = 0; i < e->tail_part_count; ++i) {
    const q4_cache_part *c = &e->tail_parts[i];
    uint64_t bytes = (uint64_t)rem * c->unit;
    size_t there = 0;
    uint8_t *rows = stage_span(c->handle, (uint64_t)base * c->unit, &there);
    if (!rows || there < bytes)
      return -1;
    memcpy(save ? tail : rows, save ? rows : tail, bytes);
    tail += 4 * c->unit;
  }
  return 0;
}

void q4_release_snapshot(q4_snapshot *s) {
  free(s->ids);
  free(s->data);
  free(s->logits);
  free(s->tail);
  memset(s, 0, sizeof *s);
}

void q4_drop_parked(q4_parked *p) {
  q4_release_snapshot(&p->prompt);
  free(p->ids);
  free(p->data);
  for (uint32_t i = 0; i < p->len / Q4_PAGE_IDS; ++i)
    if (p->pages[i] && !--p->pages[i]->refs)
      free(p->pages[i]);
  free(p->tail);
  for (uint32_t i = 0; i < Q4_MARKS; ++i) {
    free(p->marks[i].data);
    free(p->marks[i].tail);
  }
  memset(p, 0, sizeof *p);
}

// The save points of the device's sequence up to len whose IDs agree with ids.
int q4_mark_in(const q4_snapshot *s, const uint32_t *ids, uint32_t len) {
  return s->valid && s->len < len && q4_prefix_of(s->ids, s->len, ids, len);
}

// Give the device's sequence q4_parked q's save points up to len.
void q4_adopt_marks(qwen4_park_state *e, q4_parked *q, uint32_t len, int consuming) {
  for (uint32_t i = 0; i < Q4_MARKS; ++i)
    e->marks[i].valid = 0;
  for (uint32_t i = 0; i < Q4_MARKS; ++i) {
    q4_snapshot *m = &q->marks[i];
    if (m->valid && m->len <= len)
      q4_take_into(e, e->marks, Q4_MARKS, q->ids, m->len, m->bank, 0, m->hidden,
                   &m->data, consuming, m->regular);
  }
}

// Count each page once at its position. The incoming conversation already
// pays for its pages. A full restore releases skip, a save-q4_point restore
// retains it. Recompute after each eviction as the last owner may change.
uint64_t q4_parked_total(const qwen4_park_state *e, const q4_parked *skip,
                             const q4_parked *incoming, uint32_t *count) {
  uint64_t bytes = 0, page = q4_cache_bytes(e, Q4_PAGE_IDS);
  *count = 0;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
    const q4_parked *p = &e->parks[i];
    if (!p->valid || p == skip)
      continue;
    bytes += p->bytes;
    ++*count;
    for (uint32_t j = 0; j < p->len / Q4_PAGE_IDS; ++j) {
      q4_cache_page *v = p->pages[j];
      if (v->refs == 1)
        continue;
      if (incoming && incoming->pages[j] == v) {
        bytes -= page;
        continue;
      }
      for (uint32_t k = 0; k < i; ++k) {
        const q4_parked *prior = &e->parks[k];
        if (prior != skip && prior->valid && prior->pages[j] == v) {
          bytes -= page;
          break;
        }
      }
    }
  }
  return bytes;
}


q4_point q4_resident(const qwen4_park_state *e) {
  q4_point p = {0};
  if (e->live_ok)
    p = (q4_point){e->live, e->live_len, e->live_bank, NULL, e->live_carry};
  for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i) {
    const q4_snapshot *s = &e->snapshots[i];
    if (s->valid && s->len > p.len)
      p = (q4_point){s->ids, s->len, s->bank, s->data, s->hidden};
  }
  for (uint32_t i = 0; i < Q4_MARKS; ++i) {
    const q4_snapshot *s = &e->marks[i];
    if (s->valid && s->len > p.len)
      p = (q4_point){s->ids, s->len, s->bank, s->data, s->hidden};
  }
  return p;
}

uint64_t q4_prompt_bytes(const qwen4_park_state *e, const q4_snapshot *s) {
  return e->state_bytes + e->tail_bytes + (uint64_t)s->len * sizeof *s->ids +
         Q4_VOCAB_IDS * sizeof *s->logits;
}

// Move the deepest prompt that this switch would invalidate. Leave any
// q4_snapshot needed to start the incoming request on the device. Replaying a
// prompt requires the prefill scores so the new request can sample afresh.
static int park_prompt(qwen4_park_state *e, q4_parked *q, uint32_t retained,
                       uint64_t room) {
  q4_snapshot *s = NULL;
  for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i) {
    q4_snapshot *v = &e->snapshots[i];
    if (v->valid && v->has_logits && v->len >= Q4_PARK_MIN && v->len > retained &&
        (!s || v->len > s->len) && q4_prefix_of(v->ids, v->len, q->ids, q->len))
      s = v;
  }
  if (!s || q4_prompt_bytes(e, s) > room)
    return 0;
  uint8_t *tail = e->tail_bytes ? malloc(e->tail_bytes) : NULL;
  if (e->tail_bytes && !tail)
    return 0;
  if (q4_tail_copy(e, s->len, tail, 1)) {
    free(tail);
    return -1;
  }
  q->bytes += q4_prompt_bytes(e, s);
  q->prompt = *s;
  q->prompt.tail = tail;
  if (e->live_ok && e->live_len == q->len && e->greedy_prompt == s->len)
    q->greedy_budget = e->greedy_budget;
  memset(s, 0, sizeof *s);
  return 0;
}

// Reserve host pages and save the resident conversation's private state.
// Skip oversized sequences. Return -1 on a device error.
// keep (the copy the request will restore) is never dropped.
static int park_point(qwen4_park_state *e, const q4_point *p, const q4_parked *keep,
                      int consuming, uint32_t retained) {
  uint32_t marks = 0;
  for (uint32_t i = 0; i < Q4_MARKS; ++i)
    marks += q4_mark_in(&e->marks[i], p->ids, p->len);
  uint64_t bytes = e->state_bytes * (1 + marks) + q4_cache_bytes(e, p->len) +
                   e->tail_bytes * (1 + marks);
  if (bytes > e->park_bytes)
    return 0;
  // An earlier copy of the same conversation is superseded.
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
    q4_parked *q = &e->parks[i];
    if (q != keep && q->valid && q->len <= p->len &&
        q4_prefix_of(q->ids, q->len, p->ids, p->len))
      q4_drop_parked(q);
  }
  uint32_t limit = e->park_count < Q4_MAX_PARKED ? e->park_count : Q4_MAX_PARKED, count;
  q4_parked *q = NULL, *peer = NULL;
  uint32_t shared = 0;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
    q4_parked *other = &e->parks[i];
    if (!other->valid) {
      q = other;
      continue;
    }
    uint32_t n = 0;
    // Only pages with a host copy are eligible for sharing.
    while (n + Q4_PAGE_IDS <= p->len && n < other->host_pages * Q4_PAGE_IDS &&
           !memcmp(p->ids + n, other->ids + n, Q4_PAGE_IDS * sizeof *p->ids))
      n += Q4_PAGE_IDS;
    if (n > shared)
      peer = other, shared = n;
  }
  if (!q)
    return 0;
  q->len = p->len;
  uint32_t matched = 0;
  if (peer && q4_cache_transfer(e, peer, shared, Q4_COMPARE, &matched)) {
    q4_drop_parked(q);
    return -1;
  }
  // Pin before eviction, even if the peer itself is the oldest entry.
  for (uint32_t j = 0; j < matched; ++j) {
    q->pages[j] = peer->pages[j];
    ++q->pages[j]->refs;
  }
  uint64_t existing;
  for (;;) {
    existing = q4_parked_total(e, consuming ? keep : NULL, q, &count);
    if (existing + bytes <= e->park_bytes && count < limit)
      break;
    q4_parked *oldest = NULL, *extra = NULL;
    for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
      q4_parked *v = &e->parks[i];
      if (!v->valid || v == keep)
        continue;
      if (!oldest || v->tick < oldest->tick)
        oldest = v;
      if (v->prompt.valid && (!extra || v->tick < extra->tick))
        extra = v;
    }
    // A continuation takes priority over any optional prompt. Freeing
    // just the prompt cannot help if we need a conversation slot.
    if (extra && count < limit) {
      extra->bytes -= q4_prompt_bytes(e, &extra->prompt);
      q4_release_snapshot(&extra->prompt);
      continue;
    }
    if (!oldest) {
      q4_drop_parked(q);
      return 0;
    }
    q4_drop_parked(oldest);
  }
  for (uint32_t j = matched; j < p->len / Q4_PAGE_IDS; ++j) {
    q->pages[j] = malloc(sizeof(q4_cache_page) + q4_cache_bytes(e, Q4_PAGE_IDS));
    if (!q->pages[j]) {
      q4_drop_parked(q);
      return 0;
    }
    q->pages[j]->refs = 1;
  }
  q->ids = malloc((size_t)p->len * sizeof *q->ids);
  q->data = malloc(e->state_bytes + q4_cache_bytes(e, p->len % Q4_PAGE_IDS));
  q->tail = e->tail_bytes ? malloc(e->tail_bytes) : NULL;
  if (!q->ids || !q->data || (e->tail_bytes && !q->tail)) {
    q4_drop_parked(q);
    return 0;
  }
  pc_span copies[1 + Q4_MARKS];
  size_t copy_count = 0;
  if (p->rolling)
    copies[copy_count++] = (pc_span){q->data, p->rolling, e->state_bytes};
  else if (q4_state_copy(e, p->bank, q->data, 1)) {
    q4_drop_parked(q);
    return -1;
  }
  // The next write will preserve any complete pages it touches.
  // Only the last incomplete page needs a private copy now.
  q->host_pages = matched;
  if (q4_cache_transfer(e, q, p->len, Q4_SAVE_TAIL, NULL) ||
      q4_tail_copy(e, p->len, q->tail, 1)) {
    q4_drop_parked(q);
    return -1;
  }
  // A prefix shared with the next request still needs its own copy.
  // Defer moves until all allocations and reads have succeeded.
  q4_snapshot *transfer[Q4_MARKS] = {0};
  for (uint32_t i = 0, j = 0; i < Q4_MARKS; ++i) {
    q4_snapshot *m = &e->marks[i];
    if (!q4_mark_in(m, p->ids, p->len))
      continue;
    q4_snapshot *k = &q->marks[j];
    if (m->len > retained)
      transfer[j] = m;
    else
      k->data = malloc(e->state_bytes);
    k->tail = e->tail_bytes ? malloc(e->tail_bytes) : NULL;
    if ((!transfer[j] && !k->data) || (e->tail_bytes && !k->tail)) {
      q4_drop_parked(q);
      return 0;
    }
    if (k->data)
      copies[copy_count++] = (pc_span){k->data, m->data, e->state_bytes};
    ++j;
    if (q4_tail_copy(e, m->len, k->tail, 1)) {
      q4_drop_parked(q);
      return -1;
    }
    memcpy(k->hidden, m->hidden, sizeof k->hidden);
    k->len = m->len;
    k->bank = m->bank;
    k->regular = m->regular;
    k->valid = 1;
  }
  pc_copy(copies, copy_count);
  memcpy(q->ids, p->ids, (size_t)p->len * sizeof *q->ids);
  memcpy(q->carry, p->carry, sizeof q->carry);
  q->bank = p->bank;
  q->bytes = bytes;
  if (park_prompt(e, q, retained, e->park_bytes - existing - bytes)) {
    q4_drop_parked(q);
    return -1;
  }
  for (uint32_t i = 0; i < marks; ++i)
    if (transfer[i]) {
      q->marks[i].data = transfer[i]->data;
      transfer[i]->data = NULL;
      transfer[i]->valid = 0;
    }
  q->tick = ++e->tick;
  q->valid = 1;
  return 0;
}

int q4_park(qwen4_park_state *e, const q4_point *p, const q4_parked *keep,
            int consuming, uint32_t retained) {
  return p->len < Q4_PARK_MIN ? 0 : park_point(e, p, keep, consuming, retained);
}

// Make a q4_parked conversation the live sequence: its state goes back to the
// device and the decoder continues from its end.
int q4_unpark_copy(qwen4_park_state *e, q4_parked *q) {
  if (q4_state_copy(e, q->bank, q->data, 0) ||
      q4_cache_transfer(e, q, q->len, Q4_RESTORE, NULL) ||
      q4_tail_copy(e, q->len, q->tail, 0))
    return fail(e->error, sizeof e->error, "cannot restore a q4_parked conversation");
  for (uint32_t i = 0; i < Q4_MARKS; ++i)
    if (q->marks[i].valid && q4_tail_copy(e, q->marks[i].len, q->marks[i].tail, 0))
      return fail(e->error, sizeof e->error, "cannot restore a q4_parked conversation");
  return 0;
}

void q4_unpark_commit(qwen4_park_state *e, q4_parked *q) {
  for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i)
    e->snapshots[i].valid = 0;
  memcpy(e->live, q->ids, (size_t)q->len * sizeof *q->ids);
  e->live_len = q->len;
  e->greedy_prompt = 0;
  e->live_bank = q->bank;
  memcpy(e->live_carry, q->carry, sizeof e->live_carry);
  e->live_ok = 1;
  q4_adopt_marks(e, q, q->len, 1);
  q4_drop_parked(q);
}

// Restore q4_parked q's caches up to its save q4_point at len; the device then
// holds that prefix with its save points. Move them only when the caller
// will consume the q4_parked slot immediately.
int q4_unpark_to(qwen4_park_state *e, q4_parked *q, uint32_t len, int consuming) {
  if (q4_cache_transfer(e, q, len, Q4_RESTORE, NULL))
    return fail(e->error, sizeof e->error, "cannot restore a q4_parked conversation");
  for (uint32_t i = 0; i < Q4_MARKS; ++i)
    if (q->marks[i].valid && q->marks[i].len <= len &&
        q4_tail_copy(e, q->marks[i].len, q->marks[i].tail, 0))
      return fail(e->error, sizeof e->error, "cannot restore a q4_parked conversation");
  e->live_ok = 0;
  e->live_len = 0;
  for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i)
    e->snapshots[i].valid = 0;
  q4_adopt_marks(e, q, len, consuming);
  q->tick = ++e->tick;
  return 0;
}

// Move just the prompt back to the device. A different budget or a sampled
// request may branch, so leave the original continuation q4_parked in that case.
int q4_unpark_prompt(qwen4_park_state *e, q4_parked *q, int consuming) {
  q4_snapshot *s = &q->prompt;
  if (q4_unpark_to(e, q, s->len, consuming))
    return -1;
  if (q4_tail_copy(e, s->len, s->tail, 0))
    return fail(e->error, sizeof e->error, "cannot restore the q4_parked prompt");
  q->bytes -= q4_prompt_bytes(e, s);
  free(s->tail);
  s->tail = NULL;
  q4_release_snapshot(&e->snapshots[0]);
  e->snapshots[0] = *s;
  memset(s, 0, sizeof *s);
  if (consuming)
    q4_drop_parked(q);
  return 0;
}

// Shared pages stay until their last parked owner goes, so the bytes
// released come from the deduplicated totals.
uint32_t q4_park_shed(qwen4_park_state *e, int level, uint64_t *freed) {
  qd_shed_entry list[Q4_PARK_SLOTS];
  uint32_t slot[Q4_PARK_SLOTS], drop[Q4_PARK_SLOTS], n = 0, count;
  for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i)
    if (e->parks[i].valid) {
      list[n] = (qd_shed_entry){e->parks[i].bytes, e->parks[i].tick};
      slot[n++] = i;
    }
  uint64_t before = q4_parked_total(e, NULL, NULL, &count);
  uint32_t k = qd_shed_select(level, list, n, drop);
  for (uint32_t j = 0; j < k; ++j)
    q4_drop_parked(&e->parks[slot[drop[j]]]);
  if (freed)
    *freed = before - q4_parked_total(e, NULL, NULL, &count);
  return k;
}

// The start is always aligned to a complete four-position index block.
static int cache_flat_copy(const qwen4_park_state *e, uint32_t start, uint32_t len,
                           uint8_t *buf, int save) {
  if (!save && reserve(e, len))
    return -1;
  pc_batch b = {0};
  uint8_t *p = buf;
  for (uint32_t i = 0; i < e->part_count; ++i) {
    const q4_cache_part *c = &e->parts[i];
    uint64_t bytes = ((uint64_t)len + c->per - 1u) / c->per * c->unit;
    for (uint32_t h = 0; h < c->heads; ++h)
      for (size_t at = start / c->per * c->unit, n; at < bytes; at += n, p += n) {
        uint8_t *dev = stage_span(c->handle, h * c->stride + at, &n);
        if (!dev || !n) {
          pc_free(&b);
          return -1;
        }
        if (n > bytes - at)
          n = bytes - at;
        pc_add(&b, save ? p : dev, save ? dev : p, n);
      }
  }
  pc_run(&b);
  pc_free(&b);
  return 0;
}

// The MTP head trails the trunk by one position. Re-copy the last
// four-token block so that its final key and pooled index travel together.
static uint32_t disk_start(const qwen4_park_state *e, uint32_t len) {
  return e->disk_tokens && len > Q4_MARK_EVERY ? len - Q4_MARK_EVERY - 4u : 0;
}

static uint64_t disk_payload_bytes(const qwen4_park_state *e, uint32_t len) {
  return (uint64_t)len * sizeof(uint32_t) + 8u +
         (uint64_t)Q4_STREAMS * sizeof(uint16_t) + e->state_bytes +
         q4_cache_bytes(e, len - disk_start(e, len)) + e->tail_bytes;
}

// Never write an increment that would evict its own dependencies. Earlier
// segments were read or written on this request and thus are most recent.
static int chain_fits(const qwen4_park_state *e, uint32_t len) {
  qp_stats stats;
  qp_store_stats(e->disk.store, &stats);
  uint64_t bytes = 0;
  for (uint32_t n = Q4_MARK_EVERY; n <= len; n += Q4_MARK_EVERY)
    bytes += QPK_HEADER_BYTES + n * sizeof(uint32_t) + disk_payload_bytes(e, n);
  return bytes <= stats.max_bytes;
}

int q4_park_disk_key(const char *model_dir, const char *dflash_dir,
                     const char *library_path, int kv_cache_q4, uint32_t depth,
                     int batch_verify, uint32_t vocab_limit,
                     int masked_attention, int prime_parts,
                     uint32_t short_chunk, uint32_t capacity, uint32_t chunk,
                     const char *verifier, int int8_prefill, uint8_t key[32]) {
  int use_df = dflash_dir && dflash_dir[0];
  char fmt[128];
  snprintf(fmt, sizeof fmt, "%s-%s-d%u-b%d-v%u-m%d-p%d-sc%u-%s%s",
           qd_kv_name(kv_cache_q4),
           use_df ? "df" : (depth ? "mtp" : "plain"), depth,
           batch_verify != 0, vocab_limit, masked_attention != 0,
           prime_parts != 0, short_chunk, verifier, int8_prefill ? "-a8" : "");
  return qp_model_namespace_hash("qwen4", fmt, 1, model_dir,
                                 use_df ? dflash_dir : NULL, library_path,
                                 capacity, chunk, key);
}

int q4_park_disk_open(qwen4_park_state *e, const char *root, uint64_t budget,
                      const uint8_t key[32], char *err, size_t err_size) {
  if (!e || !key)
    return -1;
  if (qp_private_open(&e->disk, root, "qwen4-v1", budget, err, err_size))
    return -1;
  memcpy(e->disk_key, key, sizeof e->disk_key);
  return 0;
}

void q4_park_disk_close(qwen4_park_state *e) {
  if (!e)
    return;
  qp_private_close(&e->disk);
}

// Incremental cuts land on a complete trunk block, but MTP still has
// three raw index rows waiting for the token just across the boundary.
static uint32_t disk_tail_end(const qwen4_park_state *e, uint32_t len) {
  return e->disk_tokens ? len - 1 : len;
}

int q4_park_disk_save(qwen4_park_state *e, const uint32_t *ids, uint32_t len,
                      uint32_t bank, const uint16_t hidden[Q4_STREAMS],
                      uint32_t chunk) {
  if (!e || !e->disk.store || !ids || !hidden || !len || !chunk || bank > 1)
    return 0;
  if (e->disk_tokens ? (len > e->disk_tokens || len % Q4_MARK_EVERY || !chain_fits(e, len))
                     : len % chunk)
    return 0;
  uint32_t start = disk_start(e, len);
  uint64_t id_bytes = (uint64_t)len * sizeof(uint32_t);
  uint64_t hid_bytes = (uint64_t)Q4_STREAMS * sizeof(uint16_t);
  uint64_t cache_bytes = q4_cache_bytes(e, len - start);
  uint64_t total = disk_payload_bytes(e, len);
  if (total > e->park_bytes || total > SIZE_MAX)
    return 0;
  uint8_t *buf = malloc((size_t)total);
  if (!buf)
    return 0;
  uint8_t *p = buf;
  memcpy(p, ids, (size_t)id_bytes);
  p += id_bytes;
  memcpy(p, &bank, sizeof bank);
  memset(p + sizeof bank, 0, 8u - sizeof bank);
  p += 8u;
  memcpy(p, hidden, (size_t)hid_bytes);
  p += hid_bytes;
  if (e->tail_bytes)
    memset(p + e->state_bytes + cache_bytes, 0, (size_t)e->tail_bytes);
  if (q4_state_copy(e, bank, p, 1) ||
      cache_flat_copy(e, start, len, p + e->state_bytes, 1) ||
      q4_tail_copy(e, disk_tail_end(e, len), p + e->state_bytes + cache_bytes, 1)) {
    free(buf);
    return 0;
  }
  char err[160] = "";
  int saved = qp_store_put(e->disk.store, e->disk_key, ids, len, buf, (size_t)total,
                           err, sizeof err);
  if (saved < 0)
    fprintf(stderr, "Qwen4 prefix write failed: %s\n", err);
  free(buf);
  return saved == 1;
}

// A miss (0) leaves the previous prefix intact. A device copy failure (-1)
// may have written part of this increment, so discard the entire restore.
static int disk_restore(qwen4_park_state *e, const uint32_t *ids, uint32_t n,
                        uint32_t *out_bank, uint16_t out_hidden[Q4_STREAMS]) {
  uint32_t start = disk_start(e, n);
  uint64_t id_bytes = (uint64_t)n * sizeof(uint32_t);
  uint64_t hid_bytes = (uint64_t)Q4_STREAMS * sizeof(uint16_t);
  uint64_t cache_bytes = q4_cache_bytes(e, n - start);
  uint64_t total = disk_payload_bytes(e, n);
  if (total > e->park_bytes || total > SIZE_MAX)
    return 0;
  uint8_t *buf = malloc((size_t)total);
  if (!buf)
    return 0;
  size_t got = 0;
  int ok = qp_store_get(e->disk.store, e->disk_key, ids, n, buf, (size_t)total,
                        &got) == 1 &&
           got == total && !memcmp(buf, ids, (size_t)id_bytes);
  uint32_t bank = 0;
  if (ok) {
    memcpy(&bank, buf + id_bytes, sizeof bank);
    ok = bank <= 1;
  }
  if (ok) {
    const uint8_t *p = buf + id_bytes + 8u;
    uint8_t *state_p = buf + id_bytes + 8u + hid_bytes;
    if (cache_flat_copy(e, start, n, state_p + e->state_bytes, 0) ||
        q4_tail_copy(e, disk_tail_end(e, n), state_p + e->state_bytes + cache_bytes, 0) ||
        q4_state_copy(e, bank, state_p, 0)) {
      ok = -1;
    } else {
      *out_bank = bank;
      memcpy(out_hidden, p, (size_t)hid_bytes);
    }
  }
  free(buf);
  return ok;
}

uint32_t q4_park_disk_resume(qwen4_park_state *e, const uint32_t *ids,
                             uint32_t limit, uint32_t chunk, uint32_t *out_bank,
                             uint16_t out_hidden[Q4_STREAMS]) {
  uint32_t n = 0;
  if (!e || !e->disk.store || !ids || !limit || !chunk || !out_bank || !out_hidden)
    return 0;
  if (e->disk_tokens && limit > e->disk_tokens)
    limit = e->disk_tokens;
  if (qp_store_find_prefix(e->disk.store, e->disk_key, ids, limit, &n) != 1 ||
      !n || n > limit)
    return 0;
  uint32_t step = e->disk_tokens ? Q4_MARK_EVERY : n;
  if (n % (e->disk_tokens ? step : chunk))
    return 0;
  for (uint32_t end = step; end <= n; end += step) {
    int rc = disk_restore(e, ids, end, out_bank, out_hidden);
    if (rc <= 0)
      return rc < 0 ? 0 : end - step;
  }
  return n;
}

static void release_turn_prompt(void *p) { q4_release_snapshot(p); }

void q4_pause_prompt(qwen4_park_state *e, qd_turn_state *ts, uint64_t limit) {
  for (uint32_t i = 0; ts->reuse && i < Q4_SNAPSHOTS; ++i) {
    q4_snapshot *s = &e->snapshots[i];
    if (!s->valid || s->len != ts->prompt_count ||
        !q4_prefix_of(s->ids, s->len, ts->ids, ts->prompt_count))
      continue;
    // The turn already holds KV and pooled indexes, but only the unpooled
    // rows of its last group of four. Rewinding to a prompt in an earlier
    // group needs that prompt's own trailing index and position rows.
    uint64_t tail = (s->len % 4 && s->len / 4 != ts->pos / 4) ? e->tail_bytes : 0;
    uint64_t bytes = e->state_bytes + (uint64_t)s->len * sizeof *s->ids + tail +
                     (s->logits ? Q4_VOCAB_IDS * sizeof *s->logits : 0);
    if (tail && (!(s->tail = malloc(tail)) || q4_tail_copy(e, s->len, s->tail, 1))) {
      free(s->tail);
      s->tail = NULL;
      return;
    }
    qd_turn_move_prompt(ts, limit, s, sizeof *s, bytes, release_turn_prompt);
    free(s->tail); // only still present if the snapshot did not fit
    s->tail = NULL;
    return;
  }
}

int q4_resume_prompt(qwen4_park_state *e, qd_turn_state *ts) {
  q4_snapshot *s = &e->snapshots[0];
  if (!qd_turn_install_prompt(ts, s, sizeof *s, release_turn_prompt))
    return 0;
  if (s->tail && q4_tail_copy(e, s->len, s->tail, 0)) {
    q4_release_snapshot(s);
    return 0;
  }
  free(s->tail);
  s->tail = NULL;
  return 1;
}

uint64_t q4_park_turn_bytes(const qwen4_park_state *e, uint32_t len) {
  return e->state_bytes + q4_cache_bytes(e, len) + e->tail_bytes;
}

int q4_park_turn_transfer(qwen4_park_state *e, uint32_t len, uint32_t bank,
                          uint8_t *buf, int save) {
  if (!e || bank > 1 || (!buf && q4_park_turn_bytes(e, len)))
    return -1;
  uint64_t cache_bytes = q4_cache_bytes(e, len);
  if (save && e->tail_bytes)
    memset(buf + e->state_bytes + cache_bytes, 0, (size_t)e->tail_bytes);
  if (q4_state_copy(e, bank, buf, save) ||
      cache_flat_copy(e, 0, len, buf + e->state_bytes, save) ||
      q4_tail_copy(e, len, buf + e->state_bytes + cache_bytes, save))
    return -1;
  return 0;
}

int q4_park_turn_restore(qwen4_park_state *e, uint32_t len, uint32_t end,
                         uint32_t bank, uint8_t *buf, int reuse) {
  // A short reply that ran during the pause would otherwise lose even its
  // next turn. Park it before protecting the pages this restore will write.
  if (reuse && e->park_count && e->live_ok && e->live_len) {
    q4_point live = {e->live, e->live_len, e->live_bank, NULL, e->live_carry};
    if (park_point(e, &live, NULL, 0, 0))
      return -1;
  }
  if (q4_preserve_pages(e, end > len ? end : len, NULL))
    return -1;
  q4_park_forget(e);
  return q4_park_turn_transfer(e, len, bank, buf, 0);
}
