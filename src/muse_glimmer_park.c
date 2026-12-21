#include "muse_glimmer_park.h"
#include "muse_glimmer_draft.h"
#include "park_shed.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_SLOTS = 64, MIN_HISTORY = 256 };

typedef enum { MG_CHAT, MG_PREFIX, MG_SHALLOW } snapshot_kind;

typedef struct {
  mg15_state state;
  uint64_t bytes;
  snapshot_kind type;
} snapshot;

struct mg15_park {
  const mg15_graph *g;
  void *(*data)(unsigned);
  uint64_t limit, bytes;
  uint32_t capacity, count;
  int suspended;
  snapshot slots[MAX_SLOTS]; // oldest first
};

mg15_park *mg15_park_open(const mg15_graph *g, void *(*data)(unsigned),
                          uint32_t count, uint64_t bytes) {
  if (!count || !bytes)
    return NULL;
  mg15_park *p = calloc(1, sizeof *p);
  if (p) {
    p->g = g;
    p->data = data;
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

void mg15_park_pressure(mg15_park *p, int elevated) {
  if (!p)
    return;
  p->suspended = elevated;
  while (elevated && p->count)
    free(take(p, 0).state.history);
}

// slots[] is oldest first; remove from the highest index down.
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
    for (uint32_t i = n; i-- > 0;)
      if (gone[i])
        free(take(p, i).state.history);
  }
  if (freed)
    *freed = before - (p ? p->bytes : 0);
  return k;
}

void mg15_park_close(mg15_park *p) {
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

static void transfer(const mg15_park *p, snapshot *slot, mg15_state *live, int restore) {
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
  for (uint32_t i = 0; i < g->cfg.layers; ++i) {
    const mg15_layer_handles *l = &g->layers[i];
    size_t bytes = layer_bytes(g, i, s);
    for (int v = 0; v < 2; ++v) {
      void *buf = p->data(v ? l->vc : l->kc);
      if (restore)
        memcpy(buf, cursor, bytes);
      else
        memcpy(cursor, buf, bytes);
      cursor += bytes;
    }
  }
  if (g->draft) {
    size_t bytes = draft_bytes(g, s);
    for (uint32_t i = 0; i < MGDF_LAYERS; ++i) {
      const mgdf_layer *l = &g->draft->layer[i];
      for (int v = 0; v < 2; ++v) {
        void *buf = p->data(v ? l->vc : l->kc);
        if (restore)
          memcpy(buf, cursor, bytes);
        else
          memcpy(cursor, buf, bytes);
        cursor += bytes;
      }
    }
  }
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
    free(take(p, i < p->count ? i : 0u).state.history);
  }
  snapshot slot = {.state = *live, .bytes = bytes, .type = type};
  slot.state.history = malloc((size_t)bytes);
  slot.state.saved_logits = NULL;
  if (!slot.state.history)
    return NULL; // cache admission is optional
  transfer(p, &slot, live, 0);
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
  transfer(p, &s, live, 1);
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

mg15_match mg15_park_select(mg15_park *p, const mg15_graph *g, mg15_state *live,
                            const uint32_t *ids, uint32_t count) {
  uint32_t slots = g->capacity;
  for (uint32_t i = 0; i < g->cfg.layers; ++i)
    if (g->cfg.is_sliding[i] && g->layers[i].slots < slots)
      slots = g->layers[i].slots;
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
  if (best.parked) {
    // Detach before admission, even with just one slot. Keep shared prefix
    // marks reusable if the outgoing conversation leaves space for them.
    snapshot s = take(p, index);
    // The detached payload remains resident until transfer finishes.
    // Account for it even while the outgoing KV is being copied.
    p->limit -= s.bytes;
    save(p, live, MG_CHAT);
    transfer(p, &s, live, 1);
    p->limit += s.bytes;
    if (s.type != MG_CHAT && p->count < p->capacity && s.bytes <= p->limit - p->bytes) {
      p->slots[p->count++] = s;
      p->bytes += s.bytes;
    } else {
      free(s.state.history);
    }
  } else if (!best.reused || (best.shared < live->valid && live->valid - best.shared > g->cfg.sliding_window)) {
    save(p, live, MG_CHAT);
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

void mg15_park_turn_transfer(const mg15_graph *g, void *(*data)(unsigned),
                             uint8_t *buf, uint32_t valid, int save) {
  mg15_state s = {.valid = valid};
  uint8_t *cursor = buf;
  for (uint32_t i = 0; i < g->cfg.layers; ++i) {
    const mg15_layer_handles *l = &g->layers[i];
    size_t bytes = layer_bytes(g, i, &s);
    for (int v = 0; v < 2; ++v) {
      void *dev = data(v ? l->vc : l->kc);
      if (save)
        memcpy(cursor, dev, bytes);
      else
        memcpy(dev, cursor, bytes);
      cursor += bytes;
    }
  }
  if (g->draft) {
    size_t bytes = draft_bytes(g, &s);
    for (uint32_t i = 0; i < MGDF_LAYERS; ++i) {
      const mgdf_layer *l = &g->draft->layer[i];
      for (int v = 0; v < 2; ++v) {
        void *dev = data(v ? l->vc : l->kc);
        if (save)
          memcpy(cursor, dev, bytes);
        else
          memcpy(dev, cursor, bytes);
        cursor += bytes;
      }
    }
  }
}
