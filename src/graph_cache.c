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
    c->entries[i].saved = -1;
    c->entries[i].reuse = -1;
  }
  return 0;
}

void qd_graph_cache_free(qd_graph_cache *c) {
  if (!c || !c->entries)
    return;
  for (uint32_t i = 0; i < c->capacity; ++i) {
    free(c->entries[i].ops);
    free(c->entries[i].plan);
  }
  free(c->entries);
  memset(c, 0, sizeof *c);
}

uint32_t qd_graph_cache_count(const qd_graph_cache *c) {
  uint32_t n = 0;
  if (!c || !c->entries)
    return 0;
  for (uint32_t i = 0; i < c->capacity; ++i)
    n += (uint32_t)(c->entries[i].saved >= 0);
  return n;
}

static qd_graph_variant *find_variant(qd_graph_cache *c, const qd_op *ops,
                                      uint32_t count, int *need_wait,
                                      char *error, size_t error_size) {
  if (need_wait)
    *need_wait = 0;
  uint64_t key = hash_ops(ops, count);
  qd_graph_variant *slot = NULL, *victim = NULL;
  for (uint32_t i = 0; i < c->capacity; ++i) {
    qd_graph_variant *v = &c->entries[i];
    if (v->saved >= 0) {
      if (v->key == key && same_shape(v, ops, count)) {
        if (c->in_flight && v == c->in_flight) {
          if (need_wait)
            *need_wait = 1;
          else
            gc_fail(error, error_size, "variant is active in slot 0");
          return NULL;
        }
        v->used = ++c->tick;
        return v;
      }
      if (v != c->in_flight && (!victim || v->used < victim->used))
        victim = v;
    } else if (!slot) {
      slot = v;
    }
  }
  if (c->in_flight) {
    if (need_wait)
      *need_wait = 1;
    else
      gc_fail(error, error_size, "cannot create variant while slot 0 active");
    return NULL;
  }
  if (!slot) {
    if (!victim || stage_slots_busy()) {
      gc_fail(error, error_size, "cannot evict graph variant while slot busy");
      return NULL;
    }
    slot = victim;
    free(slot->ops);
    free(slot->plan);
    slot->ops = NULL;
    slot->plan = NULL;
    slot->reuse = slot->saved;
    slot->saved = -1;
    ++c->evictions;
  }
  slot->key = key;
  slot->used = ++c->tick;
  return slot;
}

static int prepare_variant(qd_graph_variant *v, const qd_op *ops,
                           uint32_t count, char *error, size_t error_size) {
  if (v->saved >= 0) {
    for (uint32_t i = 0; i < count; ++i)
      for (uint32_t s = 0; s < 8; ++s)
        if (v->ops[i].params[s] != ops[i].params[s]) {
          if (stage_patch_saved_u32((uint32_t)v->saved, i, s, ops[i].params[s]))
            return gc_fail(error, error_size, "cannot patch saved op");
          v->ops[i].params[s] = ops[i].params[s];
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
      v->reuse >= 0
          ? (stage_resave_range((uint32_t)v->reuse, begin, begin + count)
                 ? -1
                 : v->reuse)
          : stage_save_range(begin, begin + count);
  stage_truncate_ops(begin);
  if (saved < 0)
    return gc_fail(error, error_size, "cannot save graph variant");
  v->ops = malloc(count * sizeof *v->ops);
  v->plan = malloc(count);
  if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan)) {
    free(v->ops);
    free(v->plan);
    v->ops = NULL;
    v->plan = NULL;
    return gc_fail(error, error_size, "cannot plan barriers");
  }
  memcpy(v->ops, ops, count * sizeof *v->ops);
  v->count = count;
  v->saved = saved;
  v->reuse = -1;
  return 0;
}

int qd_graph_cache_prepare(qd_graph_cache *c, const qd_op *ops, uint32_t count,
                           char *error, size_t error_size) {
  if (!count)
    return 0;
  qd_graph_variant *v = find_variant(c, ops, count, NULL, error, error_size);
  return (!v || prepare_variant(v, ops, count, error, error_size)) ? -1 : 0;
}

int qd_graph_cache_run(qd_graph_cache *c, const qd_op *ops, uint32_t count,
                       double *gpu_seconds, char *error, size_t error_size) {
  if (!count)
    return 0;
  qd_graph_variant *v = find_variant(c, ops, count, NULL, error, error_size);
  if (!v || prepare_variant(v, ops, count, error, error_size))
    return -1;
  double w = stage_run_saved((uint32_t)v->saved, v->plan);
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
  if (!count)
    return gc_fail(error, error_size, "empty slot graph");
  int wait = 0;
  qd_graph_variant *v = find_variant(c, ops, count, &wait, error, error_size);
  if (!v)
    return wait ? 1 : -1;
  if (c->in_flight && v->saved < 0)
    return 1;
  if (prepare_variant(v, ops, count, error, error_size))
    return -1;
  if (stage_encode_saved_slot(slot, (uint32_t)v->saved, v->plan))
    return gc_fail(error, error_size, "cannot encode Metal slot %u", slot);
  if (out_variant)
    *out_variant = v;
  return 0;
}

void qd_graph_cache_set_in_flight(qd_graph_cache *c, qd_graph_variant *v) {
  c->in_flight = v;
}

int qd_graph_cache_wait_slot(qd_graph_cache *c, uint32_t slot,
                             double *gpu_seconds, char *error,
                             size_t error_size) {
  double w = stage_wait_slot(slot);
  if (slot == 0)
    c->in_flight = NULL;
  if (w < 0)
    return gc_fail(error, error_size, "Metal slot %u failed", slot);
  if (gpu_seconds)
    *gpu_seconds += stage_gpu_seconds();
  return 0;
}
