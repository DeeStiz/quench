#include "muse_glimmer_park.h"
#include "muse_glimmer_draft.h"
#include "park_shed.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Reading a conversation back from disk takes as long as processing several
// hundred tokens. MIN_SAVED is the shortest one saved and the least it must gain.
enum { MAX_SLOTS = 64, MIN_HISTORY = 256, MIN_SAVED = 2048 };

typedef enum { MG_CHAT, MG_PREFIX, MG_SHALLOW } snapshot_kind;

typedef struct {
  mg15_state state;
  uint64_t bytes;
  uint64_t clock; // the disk store's (qp_store_clock), when this was the live state
  snapshot_kind type;
} snapshot;

struct mg15_park {
  const mg15_graph *g;
  mg15_copy copy;
  uint64_t limit, bytes;
  uint32_t capacity, count;
  int suspended;
  const mg15_prefix *disk; // conversations are saved here; NULL if they aren't
  mg15_span span;
  snapshot slots[MAX_SLOTS]; // oldest first
};

mg15_park *mg15_park_open(const mg15_graph *g, mg15_copy copy, uint32_t count,
                          uint64_t bytes) {
  if (!count || !bytes)
    return NULL;
  mg15_park *p = calloc(1, sizeof *p);
  if (p) {
    p->g = g;
    p->copy = copy;
    p->capacity = count < MAX_SLOTS ? count : MAX_SLOTS;
    p->limit = bytes;
  }
  return p;
}

static snapshot take(mg15_park *p, uint32_t index) {
  snapshot s = p->slots[index];
  --p->count;
  p->bytes -= s.bytes;
  memmove(p->slots + index, p->slots + index + 1, (p->count - index) * sizeof s);
  return s;
}

static void discard(mg15_park *p, uint32_t index);

void mg15_park_pressure(mg15_park *p, int elevated) {
  if (!p)
    return;
  p->suspended = elevated;
  while (elevated && p->count)
    discard(p, 0);
}

uint32_t mg15_park_shed(mg15_park *p, int level, uint64_t *freed) {
  uint32_t n = p ? p->count : 0, k = n;
  uint64_t before = p ? p->bytes : 0;
  if (level >= QD_SHED_CRITICAL) {
    mg15_park_pressure(p, 1); // the next request's sysctl check resets it
  } else if (n) {
    qd_shed_entry list[MAX_SLOTS];
    uint32_t drop[MAX_SLOTS];
    uint8_t gone[MAX_SLOTS] = {0};
    for (uint32_t i = 0; i < n; ++i)
      list[i] = (qd_shed_entry){p->slots[i].bytes, i};
    k = qd_shed_select(level, list, n, drop);
    for (uint32_t j = 0; j < k; ++j)
      gone[drop[j]] = 1;
    // Oldest first, as slots[] is, so that they have the same order on disk.
    for (uint32_t i = 0, at = 0; i < n; ++i)
      if (gone[i])
        discard(p, at);
      else
        ++at;
  }
  if (freed)
    *freed = before - (p ? p->bytes : 0);
  return k;
}

void mg15_park_close(mg15_park *p) {
  if (p)
    p->disk = NULL;
  mg15_park_pressure(p, 1);
  free(p);
}

uint32_t mg15_park_count(const mg15_park *p) { return p ? p->count : 0; }
uint64_t mg15_park_bytes(const mg15_park *p) { return p ? p->bytes : 0; }

static mg15_match match(const mg15_state *s, const uint32_t *ids, uint32_t count,
                        uint32_t slots, uint32_t window) {
  uint32_t n = 0;
  while (n < s->valid && n < count && ids[n] == s->history[n])
    ++n;
  mg15_match m = {.shared = n, .exact = n == count && s->saved_count == count};
  if (n && n == count && !m.exact)
    --n; // regenerate the next-token scores from the final prompt row
  uint64_t first = n >= window ? n - window + 1u : 0;
  if (first + slots >= s->written)
    m.reused = n;
  else
    m.exact = 0;
  return m;
}

// Store local slots at their physical ring offsets. Retaining the high-water
// mark prevents a branch rewind from exposing overwritten rows after restore.
static size_t layer_bytes(const mg15_graph *g, uint32_t i, const mg15_state *s) {
  uint32_t rows = s->valid;
  if (g->cfg.is_sliding[i] && rows > g->layers[i].slots)
    rows = g->layers[i].slots;
  return (size_t)rows * mg15_kv_dim(&g->cfg) * sizeof(uint16_t);
}

static size_t draft_bytes(const mg15_graph *g, const mg15_state *s) {
  if (!g->draft)
    return 0;
  uint32_t n = s->valid < g->draft->slots ? s->valid : g->draft->slots;
  return (size_t)n * MGDF_KV * sizeof(uint16_t);
}

typedef struct {
  uint32_t buffer;
  size_t bytes; // from its front
} cache_part;

enum { MAX_PARTS = 2 * (MG15_MAX_LAYERS + MGDF_LAYERS) };

// The caches of s->valid positions, in the order every copy of them has.
static uint32_t cache_parts(const mg15_graph *g, const mg15_state *s, cache_part part[MAX_PARTS]) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < g->cfg.layers; ++i) {
    size_t bytes = layer_bytes(g, i, s);
    part[n++] = (cache_part){g->layers[i].kc, bytes};
    part[n++] = (cache_part){g->layers[i].vc, bytes};
  }
  for (uint32_t i = 0; g->draft && i < MGDF_LAYERS; ++i) {
    size_t bytes = draft_bytes(g, s);
    part[n++] = (cache_part){g->draft->layer[i].kc, bytes};
    part[n++] = (cache_part){g->draft->layer[i].vc, bytes};
  }
  return n;
}

// Copy them between the device and `cursor`.
static int copy_caches(const mg15_graph *g, mg15_copy copy, const mg15_state *s,
                       uint8_t *cursor, int restore) {
  if (restore && mg15_reserve(g, s->valid))
    return -1;
  cache_part part[MAX_PARTS];
  uint32_t n = cache_parts(g, s, part);
  for (uint32_t i = 0; i < n; cursor += part[i++].bytes)
    if (copy(part[i].buffer, cursor, part[i].bytes, restore))
      return -1;
  return 0;
}

static int transfer(const mg15_park *p, snapshot *slot, mg15_state *live, int restore) {
  const mg15_graph *g = p->g;
  mg15_state *s = &slot->state;
  size_t scores = s->saved_count ? (size_t)g->cfg.vocab * sizeof(uint16_t) : 0;
  uint8_t *cursor = (uint8_t *)(s->history + s->valid);
  if (scores) {
    s->saved_logits = (uint16_t *)cursor;
    cursor += scores;
  }
  if (restore) {
    live->valid = s->valid;
    live->written = s->written;
    live->saved_count = s->saved_count;
    live->saved_token = s->saved_token;
    memcpy(live->history, s->history, s->valid * sizeof(uint32_t));
    if (scores)
      memcpy(live->saved_logits, s->saved_logits, scores);
  } else {
    memcpy(s->history, live->history, s->valid * sizeof(uint32_t));
    if (scores)
      memcpy(s->saved_logits, live->saved_logits, scores);
  }
  if (!copy_caches(g, p->copy, s, cursor, restore))
    return 0;
  if (restore) // the caches are part old, part new
    live->valid = live->written = live->saved_count = 0;
  return -1;
}

static uint64_t state_bytes(const mg15_park *p, const mg15_state *live) {
  uint64_t bytes = (uint64_t)live->valid * sizeof(uint32_t);
  if (live->saved_count)
    bytes += (uint64_t)p->g->cfg.vocab * sizeof(uint16_t);
  for (uint32_t i = 0; i < p->g->cfg.layers; ++i)
    bytes += 2u * layer_bytes(p->g, i, live);
  bytes += 2u * MGDF_LAYERS * draft_bytes(p->g, live);
  return bytes;
}

// ---- Conversations on disk ------------------------------------------------
//
// A record has the conversation's IDs and, as its tag, how far the rings were
// written. Its payload is that position again, now under the digest, and the
// caches. The prompt's scores are left out: an exact retry runs its last ID.

// The device's own memory, so that saving and loading need no room in host
// memory, of which there may be none left. NULL on failure; the caller frees it.
static qp_span *device_spans(const mg15_park *p, const mg15_state *s, uint32_t *written,
                             size_t *count) {
  cache_part part[MAX_PARTS];
  uint32_t parts = cache_parts(p->g, s, part);
  size_t room = 2u * MAX_PARTS, n = 1;
  qp_span *list = malloc(room * sizeof *list);
  if (!list)
    return NULL;
  list[0] = (qp_span){written, sizeof *written};
  for (uint32_t i = 0; i < parts; ++i)
    for (size_t at = 0, k = 0; at < part[i].bytes; at += k) {
      if (n == room) {
        qp_span *grown = realloc(list, (room *= 2u) * sizeof *list);
        if (!grown) {
          free(list);
          return NULL;
        }
        list = grown;
      }
      void *data = p->span(part[i].buffer, at, &k);
      if (!data || !k) {
        free(list);
        return NULL;
      }
      if (k > part[i].bytes - at)
        k = part[i].bytes - at;
      list[n++] = (qp_span){data, k};
    }
  *count = n;
  return list;
}

// A record as the state it was, without its caches.
static mg15_state recorded(const qp_record *r) {
  return (mg15_state){.valid = r->id_count, .written = r->tag,
                      .history = (uint32_t *)(uintptr_t)r->ids};
}

static double seconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

// Whether a record has an earlier state of the conversation s, which was live at
// `clock`: one that s continues, or branches from as far back as its rings reach.
// A record saved or used since then is no earlier state, whatever it holds.
static int is_earlier(const mg15_park *p, const qp_record *r, const mg15_state *s,
                      uint64_t clock) {
  mg15_state old = recorded(r);
  return r->used <= clock && match(&old, s->history, s->valid, mg15_ring_slots(p->g),
                                   p->g->cfg.sliding_window).reused;
}

// Save s, which was live at `clock`, in place of its earlier states.
static void save_spans(const mg15_park *p, const mg15_state *s, uint64_t clock,
                       const qp_span *spans, size_t count) {
  qp_store *store = p->disk->store;
  const uint8_t *key = p->disk->chat_key;
  double start = seconds(), mib = 0.0;
  for (size_t i = 0; i < count; ++i)
    mib += (double)spans[i].bytes / (1 << 20);
  // If the store is full, they make room, not another conversation.
  qp_record r;
  for (uint32_t at = 0; qp_store_next(store, key, &at, &r);)
    if (is_earlier(p, &r, s, clock))
      qp_store_expire(store, key, r.ids, r.id_count);
  char error[160] = "";
  int rc = qp_store_put_spans(store, key, s->history, s->valid, s->written, spans, count,
                              error, sizeof error);
  if (rc != 1) {
    fprintf(stderr, "Glimmer conversation of %u tokens (%.0f MiB) not saved: %s\n", s->valid, mib,
            rc ? error : "the disk or its limit has no room");
    return;
  }
  fprintf(stderr, "Glimmer conversation of %u tokens (%.0f MiB) saved in %.2f s\n", s->valid, mib,
          seconds() - start);
  for (uint32_t at = 0; qp_store_next(store, key, &at, &r);)
    if (is_earlier(p, &r, s, clock) && qp_store_drop(store, key, r.ids, r.id_count))
      at = 0; // dropping one moves the others
}

static void save_live(const mg15_park *p, const mg15_state *live) {
  if (!p->disk || live->valid < MIN_SAVED)
    return;
  uint32_t written = live->written;
  size_t count;
  qp_span *spans = device_spans(p, live, &written, &count);
  if (spans)
    save_spans(p, live, qp_store_clock(p->disk->store), spans, count);
  free(spans);
}

// Free a snapshot. A whole conversation goes to disk first.
static void discard(mg15_park *p, uint32_t index) {
  snapshot s = take(p, index);
  if (p->disk && s.type == MG_CHAT && s.state.valid >= MIN_SAVED) {
    size_t skip = s.state.valid * sizeof(uint32_t) +
                  (s.state.saved_count ? p->g->cfg.vocab * sizeof(uint16_t) : 0u);
    save_spans(p, &s.state, s.clock,
               (qp_span[]){{&s.state.written, sizeof s.state.written},
                           {(uint8_t *)s.state.history + skip, (size_t)s.bytes - skip}},
               2);
  }
  free(s.state.history);
}

// Read a record into the device's caches. Returns 1, 0 if it was missing or
// damaged and is now deleted, or -1 if there is no memory for it.
static int load(const mg15_park *p, const qp_record *r, mg15_state *live) {
  qp_store *store = p->disk->store;
  const uint8_t *key = p->disk->chat_key;
  mg15_state s = recorded(r);
  uint32_t written = 0;
  size_t count;
  // Until the whole record has been checked, the caches are part old, part new.
  live->valid = live->written = live->saved_count = 0;
  memcpy(live->history, s.history, s.valid * sizeof *s.history);
  qp_span *spans = mg15_reserve(p->g, s.valid) ? NULL : device_spans(p, &s, &written, &count);
  if (!spans)
    return -1;
  int got = qp_store_get_spans(store, key, live->history, s.valid, spans, count);
  free(spans);
  if (got < 0)
    return -1;
  if (!got || written != s.written) {
    qp_store_drop(store, key, live->history, s.valid);
    return 0;
  }
  live->valid = s.valid;
  live->written = written;
  return 1;
}

void mg15_park_save_chats(mg15_park *p, const mg15_prefix *disk, mg15_span span) {
  if (!p)
    return;
  p->disk = disk->store ? disk : NULL;
  p->span = span;
}

int mg15_park_saves(const mg15_park *p) { return p && p->disk; }

void mg15_park_save_all(mg15_park *p, const mg15_state *live) {
  if (!mg15_park_saves(p))
    return;
  // The live one first: the system may end the process before the last. Held,
  // it also outlasts the others in a small store.
  if (live) {
    save_live(p, live);
    qp_store_hold(p->disk->store, p->disk->chat_key, live->history, live->valid);
  }
  while (p->count)
    discard(p, 0);
  qp_store_hold(p->disk->store, NULL, NULL, 0);
}

// A restore needs the incoming bytes until the transfer finishes. Do
// not pin a shallow mark if this would prevent saving the outgoing
// chat or displace an additional chat or deeper checkpoint.
static int can_restore_shallow(const mg15_park *p, const mg15_state *live,
                               uint64_t incoming) {
  if (live->valid < MIN_HISTORY)
    return 1;
  uint64_t out = state_bytes(p, live);
  if (out > p->limit)
    return 1; // the outgoing chat cannot be parked even on a full miss
  uint64_t spare = p->limit - out;
  // Keep the newest suffix that would survive saving the chat alone.
  for (uint32_t i = p->count; i; --i) {
    const snapshot *s = &p->slots[i - 1u];
    if (s->type == MG_SHALLOW)
      continue;
    if (s->bytes > spare)
      break;
    spare -= s->bytes;
  }
  return incoming <= spare;
}

static snapshot *save(mg15_park *p, mg15_state *live, snapshot_kind type) {
  if (!p || p->suspended || live->valid < MIN_HISTORY)
    return NULL;
  uint64_t bytes = state_bytes(p, live);
  if (bytes > p->limit || bytes > SIZE_MAX)
    return NULL;
  for (uint32_t i = 0; i < p->count; ++i) {
    const mg15_state *s = &p->slots[i].state;
    if (s->valid == live->valid &&
        !memcmp(s->history, live->history, live->valid * sizeof(uint32_t))) {
      if (type != MG_CHAT) {
        if (type == MG_PREFIX && p->slots[i].type == MG_SHALLOW)
          p->slots[i].type = MG_PREFIX;
        return NULL;
      }
      free(take(p, i).state.history);
      break;
    }
  }
  while (p->count >= p->capacity || p->limit - p->bytes < bytes) {
    // Shallow checkpoints may occupy spare slots only. A deeper mark
    // must never displace another deep mark or a parked conversation.
    if (type == MG_SHALLOW)
      return NULL;
    uint32_t i = 0;
    while (i < p->count && p->slots[i].type != MG_SHALLOW)
      ++i;
    if (i == p->count && type == MG_PREFIX)
      return NULL;
    discard(p, i < p->count ? i : 0u);
  }
  snapshot slot = {.state = *live, .bytes = bytes, .type = type};
  if (p->disk)
    slot.clock = qp_store_clock(p->disk->store);
  slot.state.history = malloc((size_t)bytes);
  slot.state.saved_logits = NULL;
  if (!slot.state.history)
    return NULL; // cache admission is optional
  if (transfer(p, &slot, live, 0)) {
    free(slot.state.history);
    return NULL;
  }
  p->slots[p->count++] = slot;
  p->bytes += bytes;
  return &p->slots[p->count - 1u];
}

void mg15_park_mark(mg15_park *p, const mg15_state *state, int shallow,
                    const mg15_prefix *disk) {
  mg15_state prefix = *state;
  prefix.saved_count = 0;
  snapshot *s = save(p, &prefix, shallow ? MG_SHALLOW : MG_PREFIX);
  if (!s || !disk || !disk->store || prefix.written != prefix.valid)
    return;
  // Store just the flat token history and K/V bytes. Never persist the
  // snapshot struct, sampler, host pointers or speculative output rows.
  char error[160] = "";
  if (qp_store_put(disk->store, disk->key, prefix.history, prefix.valid,
                   s->state.history, (size_t)s->bytes, error, sizeof error) < 0)
    fprintf(stderr, "Glimmer prefix write failed: %s\n", error);
}

uint32_t mg15_park_resume(mg15_park *p, const mg15_prefix *disk, mg15_state *live,
                          const uint32_t *ids, uint32_t limit, uint32_t chunk) {
  uint32_t n = 0;
  if (!p || p->suspended || !disk || !disk->store || !chunk ||
      qp_store_find_prefix(disk->store, disk->key, ids, limit, &n) != 1 ||
      !n || n > limit || n > p->g->capacity || n % chunk)
    return 0;

  // Calculate the size from the bound model. Validate the entire record
  // before writing any live state. The temporary copy shares the host limit.
  snapshot s = {.state = {.valid = n, .written = n}};
  s.bytes = state_bytes(p, &s.state);
  if (s.bytes > p->limit - p->bytes || s.bytes > SIZE_MAX)
    return 0;
  s.state.history = malloc((size_t)s.bytes);
  if (!s.state.history)
    return 0;
  size_t got = 0;
  int ok = qp_store_get(disk->store, disk->key, ids, n, s.state.history,
                         (size_t)s.bytes, &got) == 1 &&
           got == s.bytes && !memcmp(s.state.history, ids, n * sizeof(*ids));
  if (!ok) {
    free(s.state.history);
    return 0;
  }
  if (transfer(p, &s, live, 1)) {
    free(s.state.history);
    return 0;
  }
  // Retain the verified copy in an unused host slot. A later branch
  // can rewind within its rings without a second read from disk.
  if (p->count < p->capacity) {
    s.type = n == limit ? MG_PREFIX : MG_SHALLOW;
    p->slots[p->count++] = s;
    p->bytes += s.bytes;
  } else {
    free(s.state.history);
  }
  return n;
}

uint32_t mg15_ring_slots(const mg15_graph *g) {
  uint32_t slots = g->capacity;
  for (uint32_t i = 0; i < g->cfg.layers; ++i)
    if (g->cfg.is_sliding[i] && g->layers[i].slots < slots)
      slots = g->layers[i].slots;
  return slots;
}

// Park a conversation that is about to lose the device's caches. If host memory
// has no room for it, it goes straight to disk.
static void park(mg15_park *p, mg15_state *live) {
  if (!save(p, live, MG_CHAT))
    save_live(p, live);
}

mg15_match mg15_park_select(mg15_park *p, const mg15_graph *g, mg15_state *live,
                            const uint32_t *ids, uint32_t count) {
  uint32_t slots = mg15_ring_slots(g);
  mg15_match best = match(live, ids, count, slots, g->cfg.sliding_window);
  if (!p || best.exact || best.reused == count)
    return best;
  uint32_t index = 0;
  for (uint32_t i = 0; i < p->count; ++i) {
    mg15_match m = match(&p->slots[i].state, ids, count, slots, g->cfg.sliding_window);
    if (m.reused > best.reused) {
      if (p->slots[i].type == MG_SHALLOW &&
          !can_restore_shallow(p, live, p->slots[i].bytes))
        continue;
      best = m;
      best.parked = 1;
      index = i;
    }
  }
  qp_record next, found = {0};
  uint32_t least = best.reused + MIN_SAVED;
  for (uint32_t at = 0; p->disk && qp_store_next(p->disk->store, p->disk->chat_key, &at, &next);) {
    mg15_state s = recorded(&next);
    mg15_match m = match(&s, ids, count, slots, g->cfg.sliding_window);
    if (s.valid <= g->capacity && m.reused >= least) {
      best = m;
      best.disk = 1;
      found = next;
      least = m.reused + 1u;
    }
  }
  if (best.disk) {
    // Making room for the outgoing conversation must not delete this one.
    qp_store_hold(p->disk->store, p->disk->chat_key, found.ids, found.id_count);
    park(p, live);
    qp_store_hold(p->disk->store, NULL, NULL, 0);
    int loaded = load(p, &found, live);
    if (!loaded) // choose among the others
      return mg15_park_select(p, g, live, ids, count);
    if (loaded < 0)
      best = (mg15_match){0};
  } else if (best.parked) {
    // Detach before admission, even with just one slot. Keep shared prefix
    // marks reusable if the outgoing conversation leaves space for them.
    snapshot s = take(p, index);
    // The detached payload remains resident until transfer finishes.
    // Account for it even while the outgoing KV is being copied.
    p->limit -= s.bytes;
    park(p, live);
    if (transfer(p, &s, live, 1))
      best = (mg15_match){0};
    p->limit += s.bytes;
    if (s.type != MG_CHAT && p->count < p->capacity && s.bytes <= p->limit - p->bytes) {
      p->slots[p->count++] = s;
      p->bytes += s.bytes;
    } else {
      free(s.state.history);
    }
  } else if (!best.reused || (best.shared < live->valid && live->valid - best.shared > g->cfg.sliding_window)) {
    park(p, live);
  }
  return best;
}

uint64_t mg15_park_turn_bytes(const mg15_graph *g, uint32_t valid) {
  mg15_state s = {.valid = valid};
  uint64_t bytes = 0;
  for (uint32_t i = 0; i < g->cfg.layers; ++i)
    bytes += 2u * layer_bytes(g, i, &s);
  bytes += 2u * MGDF_LAYERS * draft_bytes(g, &s);
  return bytes;
}

int mg15_park_turn_transfer(const mg15_graph *g, mg15_copy copy, uint8_t *buf,
                            uint32_t valid, int save) {
  mg15_state s = {.valid = valid};
  return copy_caches(g, copy, &s, buf, !save);
}
