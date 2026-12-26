#include "graph_cache.h"
#include "stage_device.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int gc_fail(char *error, size_t size, const char *fmt, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
  }
  return -1;
}

static uint64_t hash_ops(const qd_op *ops, uint32_t count) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *o = &ops[i];
    h = (h ^ (uintptr_t)o->kernel) * 1099511628211ull;
    h = (h ^ o->count ^ ((uint64_t)o->width << 8)) * 1099511628211ull;
    for (uint32_t j = 0; j < 3; ++j)
      h = (h ^ o->groups[j]) * 1099511628211ull;
    for (uint32_t j = 0; j < o->count; ++j)
      h = (h ^ o->buffers[j]) * 1099511628211ull;
  }
  return h;
}

static int same_shape(const qd_graph_variant *v, const qd_op *ops,
                      uint32_t count) {
  if (v->count != count)
    return 0;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *a = &v->ops[i], *b = &ops[i];
    if (a->kernel != b->kernel || a->count != b->count ||
        a->width != b->width || memcmp(a->groups, b->groups, sizeof a->groups) ||
        memcmp(a->buffers, b->buffers, a->count * sizeof *a->buffers))
      return 0;
  }
  return 1;
}

int qd_graph_cache_init(qd_graph_cache *c, uint32_t capacity) {
  memset(c, 0, sizeof *c);
  if (!capacity)
    return -1;
  c->entries = calloc(capacity, sizeof *c->entries);
  if (!c->entries)
    return -1;
  c->capacity = capacity;
  for (uint32_t i = 0; i < capacity; ++i) {
    c->entries[i].saved[0] = c->entries[i].saved[1] = -1;
    c->entries[i].reuse[0] = c->entries[i].reuse[1] = -1;
  }
  return 0;
}

void qd_graph_cache_free(qd_graph_cache *c) {
  if (!c || !c->entries)
    return;
  for (uint32_t i = 0; i < c->capacity; ++i) {
    free(c->entries[i].ops);
    free(c->entries[i].bank_params[0]);
    free(c->entries[i].bank_params[1]);
    free(c->entries[i].plan);
  }
  free(c->entries);
  memset(c, 0, sizeof *c);
}

static inline int variant_live(const qd_graph_variant *v) {
  return v->saved[0] >= 0 || v->saved[1] >= 0;
}

uint32_t qd_graph_cache_count(const qd_graph_cache *c) {
  uint32_t n = 0;
  if (!c || !c->entries)
    return 0;
  for (uint32_t i = 0; i < c->capacity; ++i)
    n += (uint32_t)variant_live(&c->entries[i]);
  return n;
}

static inline int cache_any_in_flight(const qd_graph_cache *c) {
  return c->in_flight != NULL || c->slot_in_flight[0] != NULL ||
         c->slot_in_flight[1] != NULL;
}

static inline int variant_is_in_flight(const qd_graph_cache *c,
                                       const qd_graph_variant *v) {
  return v == c->in_flight || v == c->slot_in_flight[0] ||
         v == c->slot_in_flight[1];
}

static qd_graph_variant *find_variant(qd_graph_cache *c, const qd_op *ops,
                                      uint32_t count, uint32_t target_slot,
                                      uint32_t *out_bank, int *need_wait,
                                      char *error, size_t error_size) {
  if (need_wait)
    *need_wait = 0;
  uint64_t key = hash_ops(ops, count);
  int busy = cache_any_in_flight(c);
  uint32_t other = target_slot ^ 1u;
  qd_graph_variant *other_v =
      c->slot_in_flight[other] ? c->slot_in_flight[other]
                               : (other == 0u ? c->in_flight : NULL);
  uint32_t other_bank = c->slot_in_flight[other] ? c->slot_bank[other] : 0u;
  qd_graph_variant *slot = NULL, *victim = NULL;
  for (uint32_t i = 0; i < c->capacity; ++i) {
    qd_graph_variant *v = &c->entries[i];
    if (variant_live(v)) {
      if (v->key == key && same_shape(v, ops, count)) {
        uint32_t bank = 0;
        if (other_v && v == other_v) {
          bank = other_bank ^ 1u;
          if (v->saved[bank] < 0) {
            if (need_wait)
              *need_wait = 1;
            else
              gc_fail(error, error_size, "variant is active in other slot");
            return NULL;
          }
        } else if (busy) {
          if (v->saved[target_slot] >= 0)
            bank = target_slot;
          else if (v->saved[0] >= 0)
            bank = 0;
          else if (v->saved[1] >= 0)
            bank = 1;
          else {
            if (need_wait)
              *need_wait = 1;
            else
              gc_fail(error, error_size, "cannot create bank while GPU active");
            return NULL;
          }
        } else if (need_wait) {
          // Idle split-slot encode: bind bank == target_slot so alternating
          // slots 0 and 1 lazily populate both independent constant banks.
          bank = target_slot;
        } else {
          // Synchronous run: reuse whichever bank already exists.
          bank = v->saved[0] >= 0 ? 0u : 1u;
        }
        v->used = ++c->tick;
        *out_bank = bank;
        return v;
      }
      if (!variant_is_in_flight(c, v) && (!victim || v->used < victim->used))
        victim = v;
    } else if (!slot) {
      slot = v;
    }
  }
  if (busy) {
    if (need_wait)
      *need_wait = 1;
    else
      gc_fail(error, error_size, "cannot create variant while slot active");
    return NULL;
  }
  if (!slot) {
    if (!victim || stage_slots_busy()) {
      gc_fail(error, error_size, "cannot evict graph variant while slot busy");
      return NULL;
    }
    slot = victim;
    free(slot->ops);
    free(slot->bank_params[0]);
    free(slot->bank_params[1]);
    free(slot->plan);
    slot->ops = NULL;
    slot->bank_params[0] = slot->bank_params[1] = NULL;
    slot->plan = NULL;
    for (uint32_t b = 0; b < 2; ++b) {
      if (slot->saved[b] >= 0)
        slot->reuse[b] = slot->saved[b];
      slot->saved[b] = -1;
    }
    ++c->evictions;
  }
  slot->key = key;
  slot->used = ++c->tick;
  *out_bank = need_wait ? target_slot : 0u;
  return slot;
}

static int prepare_variant(qd_graph_variant *v, uint32_t bank,
                           const qd_op *ops, uint32_t count, char *error,
                           size_t error_size) {
  if (v->saved[bank] >= 0) {
    uint32_t *bp = v->bank_params[bank];
    uint32_t saved_id = (uint32_t)v->saved[bank];
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t *cur = bp + (size_t)i * 8u;
      const uint32_t *nxt = ops[i].params;
      if (memcmp(cur, nxt, 8u * sizeof(uint32_t)) == 0)
        continue;
      for (uint32_t s = 0; s < 8; ++s)
        if (cur[s] != nxt[s]) {
          if (stage_patch_saved_u32(saved_id, i, s, nxt[s]))
            return gc_fail(error, error_size, "cannot patch saved op");
          cur[s] = nxt[s];
        }
    }
    return 0;
  }
  uint32_t begin = stage_op_count();
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *o = &ops[i];
    const qd_signature *sig = qd_lookup(o->kernel);
    if (!sig || sig->count != o->count) {
      stage_truncate_ops(begin);
      return gc_fail(error, error_size, "unknown kernel %s", o->kernel);
    }
    uint32_t rmask = ((1u << o->count) - 1u) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params,
                                o->groups[0], o->groups[1], o->groups[2],
                                o->width, rmask) < 0) {
      stage_truncate_ops(begin);
      return gc_fail(error, error_size, "cannot encode %s", o->kernel);
    }
  }
  int saved =
      v->reuse[bank] >= 0
          ? (stage_resave_range((uint32_t)v->reuse[bank], begin, begin + count)
                 ? -1
                 : v->reuse[bank])
          : stage_save_range(begin, begin + count);
  stage_truncate_ops(begin);
  if (saved < 0)
    return gc_fail(error, error_size, "cannot save graph variant");
  uint32_t *bp = malloc((size_t)count * 8u * sizeof *bp);
  if (!bp)
    return gc_fail(error, error_size, "out of memory");
  if (!v->ops) {
    v->ops = malloc(count * sizeof *v->ops);
    v->plan = malloc(count);
    if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan)) {
      free(bp);
      free(v->ops);
      free(v->plan);
      v->ops = NULL;
      v->plan = NULL;
      return gc_fail(error, error_size, "cannot plan barriers");
    }
    memcpy(v->ops, ops, count * sizeof *v->ops);
    v->count = count;
  }
  for (uint32_t i = 0; i < count; ++i)
    memcpy(bp + (size_t)i * 8u, ops[i].params, 8u * sizeof(uint32_t));
  free(v->bank_params[bank]);
  v->bank_params[bank] = bp;
  v->saved[bank] = saved;
  v->reuse[bank] = -1;
  return 0;
}

int qd_graph_cache_prepare(qd_graph_cache *c, const qd_op *ops, uint32_t count,
                           char *error, size_t error_size) {
  if (!count)
    return 0;
  uint32_t bank = 0;
  qd_graph_variant *v =
      find_variant(c, ops, count, 0, &bank, NULL, error, error_size);
  return (!v || prepare_variant(v, bank, ops, count, error, error_size)) ? -1 : 0;
}

int qd_graph_cache_run(qd_graph_cache *c, const qd_op *ops, uint32_t count,
                       double *gpu_seconds, char *error, size_t error_size) {
  if (!count)
    return 0;
  uint32_t bank = 0;
  qd_graph_variant *v =
      find_variant(c, ops, count, 0, &bank, NULL, error, error_size);
  if (!v || prepare_variant(v, bank, ops, count, error, error_size))
    return -1;
  double w = stage_run_saved((uint32_t)v->saved[bank], v->plan);
  if (w < 0)
    return gc_fail(error, error_size, "Metal dispatch failed");
  if (gpu_seconds)
    *gpu_seconds += stage_gpu_seconds();
  return 0;
}

int qd_graph_cache_encode_slot(qd_graph_cache *c, uint32_t slot,
                               const qd_op *ops, uint32_t count,
                               qd_graph_variant **out_variant, char *error,
                               size_t error_size) {
  if (!count || slot > 1u)
    return gc_fail(error, error_size, "invalid slot graph");
  int wait = 0;
  uint32_t bank = slot;
  qd_graph_variant *v =
      find_variant(c, ops, count, slot, &bank, &wait, error, error_size);
  if (!v)
    return wait ? 1 : -1;
  if (cache_any_in_flight(c) && v->saved[bank] < 0)
    return 1;
  if (prepare_variant(v, bank, ops, count, error, error_size))
    return -1;
  if (stage_encode_saved_slot(slot, (uint32_t)v->saved[bank], v->plan))
    return gc_fail(error, error_size, "cannot encode Metal slot %u", slot);
  c->last_bank[slot] = (uint8_t)bank;
  if (out_variant)
    *out_variant = v;
  return 0;
}

void qd_graph_cache_set_slot_in_flight(qd_graph_cache *c, uint32_t slot,
                                       qd_graph_variant *v) {
  if (slot > 1u)
    return;
  c->slot_in_flight[slot] = v;
  c->slot_bank[slot] = c->last_bank[slot];
  if (slot == 0u)
    c->in_flight = v;
}

void qd_graph_cache_set_in_flight(qd_graph_cache *c, qd_graph_variant *v) {
  qd_graph_cache_set_slot_in_flight(c, 0u, v);
}

int qd_graph_cache_wait_slot(qd_graph_cache *c, uint32_t slot,
                             double *gpu_seconds, char *error,
                             size_t error_size) {
  double w = stage_wait_slot(slot);
  if (slot <= 1u)
    c->slot_in_flight[slot] = NULL;
  if (slot == 0u)
    c->in_flight = NULL;
  if (w < 0)
    return gc_fail(error, error_size, "Metal slot %u failed", slot);
  if (gpu_seconds)
    *gpu_seconds += stage_gpu_seconds();
  return 0;
}

void qd_step_discard(qd_step_pipeline *p) {
  if (p->ready)
    stage_discard_slot(p->slot);
  p->ready = 0;
}

int qd_step_run(qd_graph_cache *c, qd_step_pipeline *p, uint32_t pos, int more,
                qd_step_build build, void *engine, qd_op *ops, double *gpu_seconds,
                char *error, size_t error_size) {
  uint32_t slot = p->next_slot, count = 0;
  qd_graph_variant *v = NULL;
  if (p->ready && p->pos == pos) {
    slot = p->slot;
    v = p->variant;
    p->ready = 0;
  } else {
    qd_step_discard(p);
    if (build(engine, pos, ops, &count) ||
        qd_graph_cache_encode_slot(c, slot, ops, count, &v, error, error_size))
      return -1;
  }
  if (stage_commit_slot(slot))
    return gc_fail(error, error_size, "cannot commit Metal slot %u", slot);
  qd_graph_cache_set_slot_in_flight(c, slot, v);
  if (more && !build(engine, pos + 1u, ops, &count)) {
    qd_graph_variant *next = NULL;
    int st = qd_graph_cache_encode_slot(c, slot ^ 1u, ops, count, &next, error, error_size);
    if (st < 0) {
      qd_graph_cache_wait_slot(c, slot, gpu_seconds, NULL, 0); // keep the first message
      return -1;
    }
    if (!st)
      *p = (qd_step_pipeline){.ready = 1, .slot = slot ^ 1u, .pos = pos + 1u, .variant = next};
  }
  if (qd_graph_cache_wait_slot(c, slot, gpu_seconds, error, error_size)) {
    qd_step_discard(p);
    return -1;
  }
  p->next_slot = slot ^ 1u;
  return 0;
}
