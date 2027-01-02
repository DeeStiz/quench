// Family-agnostic SSD expert mapper and slot remapper. See moe_experts.h.
#include "moe_experts.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t parts_of(qd_moe_kind kind) {
  switch (kind) {
  case QD_MOE_MLX_3:
  case QD_MOE_MXFP4_3:
    return 9;
  case QD_MOE_GGML_3:
    return 3;
  case QD_MOE_MLX_2:
    return 6;
  case QD_MOE_GGML_2:
    return 2;
  }
  return 0;
}

static void part_suffix(qd_moe_kind kind, uint32_t part, char *out, size_t size) {
  static const char *const mat3[] = {"gate_proj", "up_proj", "down_proj"};
  static const char *const mat2[] = {"fc1", "fc2"};
  static const char *const mlx_f[] = {"weight", "scales", "biases"};
  static const char *const mxfp4_f[] = {"weight", "scales", "bias"};
  switch (kind) {
  case QD_MOE_MLX_3:
    snprintf(out, size, "%s.%s", mat3[part / 3], mlx_f[part % 3]);
    return;
  case QD_MOE_MXFP4_3:
    snprintf(out, size, "%s.%s", mat3[part / 3], mxfp4_f[part % 3]);
    return;
  case QD_MOE_GGML_3:
    snprintf(out, size, "%s.weight", mat3[part]);
    return;
  case QD_MOE_MLX_2:
    snprintf(out, size, "%s.%s", mat2[part / 3], mlx_f[part % 3]);
    return;
  case QD_MOE_GGML_2:
    snprintf(out, size, "%s.weight", mat2[part]);
    return;
  }
}

static const qd_tensor *find_tensor(const qd_checkpoint *ck, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

int qd_moe_map_open(const qd_checkpoint *checkpoint, const qd_moe_spec *spec, qd_moe_map *m,
                    char *error, size_t size) {
  memset(m, 0, sizeof *m);
  uint32_t parts = parts_of(spec->kind);
  if (!checkpoint || !spec->layers || !spec->experts || !parts || parts > QD_STORE_PARTS ||
      !spec->prefix || !spec->bank) {
    snprintf(error, size, "invalid MoE expert map specification");
    return -1;
  }
  m->kind = spec->kind;
  uint32_t L = spec->layers, E = spec->experts;
  m->layer_id = calloc(L, sizeof *m->layer_id);
  m->path = calloc((size_t)L * parts, sizeof *m->path);
  m->offset = calloc((size_t)L * E * parts, sizeof *m->offset);
  m->size = calloc((size_t)L * E, 1);
  m->layer_bytes = calloc((size_t)L * parts, sizeof *m->layer_bytes);
  if (!m->layer_id || !m->path || !m->offset || !m->size || !m->layer_bytes) {
    snprintf(error, size, "out of memory");
    qd_moe_map_free(m);
    return -1;
  }
  qd_expert_files *f = &m->files;
  *f = (qd_expert_files){.layers = L, .experts = E, .parts = parts, .sizes = 1,
                         .directory = qd_checkpoint_directory(checkpoint),
                         .path = m->path, .offset = m->offset, .size = m->size};
  int ggml = spec->kind == QD_MOE_GGML_3 || spec->kind == QD_MOE_GGML_2;
  int varies = 0;
  uint64_t max_per[QD_STORE_PARTS] = {0};
  uint8_t part_dtype[QD_STORE_PARTS] = {0};
  uint32_t max_inter = 0;
  for (uint32_t l = 0; l < L; ++l) {
    uint32_t lid = spec->layer_id ? spec->layer_id[l] : l;
    uint32_t el = spec->layer_experts ? spec->layer_experts[l] : E;
    if (!el || el > E) {
      snprintf(error, size, "invalid per-layer expert count %u at layer %u", el, lid);
      qd_moe_map_free(m);
      return -1;
    }
    if (spec->layer_inter) {
      if (!spec->layer_inter[l]) {
        snprintf(error, size, "invalid per-layer expert width 0 at layer %u", lid);
        qd_moe_map_free(m);
        return -1;
      }
      if (spec->layer_inter[l] > max_inter)
        max_inter = spec->layer_inter[l];
    }
    m->layer_id[l] = lid;
    for (uint32_t p = 0; p < parts; ++p) {
      char suf[48], name[256];
      part_suffix(spec->kind, p, suf, sizeof suf);
      snprintf(name, sizeof name, "%s%u.%s.%s", spec->prefix, lid, spec->bank, suf);
      const qd_tensor *t = find_tensor(checkpoint, name);
      if (!t) {
        snprintf(error, size, "missing routed expert tensor %s", name);
        qd_moe_map_free(m);
        return -1;
      }
      if (t->rows != el || !t->bytes || t->bytes % el) {
        snprintf(error, size, "invalid routed expert tensor %s", name);
        qd_moe_map_free(m);
        return -1;
      }
      if (ggml && (!t->in_place || t->stored || t->dtype < QD_TYPE_GGML)) {
        snprintf(error, size, "%s: SSD paging requires in-place packed GGML experts", name);
        qd_moe_map_free(m);
        return -1;
      }
      if (!l) {
        part_dtype[p] = t->dtype;
      } else if (t->dtype != part_dtype[p]) {
        snprintf(error, size,
                 "%s: SSD expert paging requires uniform tensor type across layers", name);
        qd_moe_map_free(m);
        return -1;
      }
      uint64_t per = t->bytes / el;
      m->layer_bytes[(size_t)l * parts + p] = per;
      if (!l)
        f->bytes[0][p] = per;
      else if (f->bytes[0][p] != per)
        varies = 1;
      if (per > max_per[p])
        max_per[p] = per;
      m->path[(size_t)l * parts + p] = qd_checkpoint_shard(checkpoint, t->shard);
      for (uint32_t e = 0; e < el; ++e)
        m->offset[((size_t)l * E + e) * parts + p] = t->offset + (uint64_t)e * per;
    }
  }
  if (spec->layer_inter) {
    for (uint32_t l = 0; l < L; ++l) {
      uint64_t il = spec->layer_inter[l];
      for (uint32_t p = 0; p < parts; ++p) {
        uint64_t per = m->layer_bytes[(size_t)l * parts + p];
        if ((__uint128_t)per * max_inter != (__uint128_t)max_per[p] * il) {
          snprintf(error, size,
                   "SSD expert paging requires matching quantization across layers "
                   "(layer %u part %u: %llu bytes for width %llu vs max %llu for %u)",
                   m->layer_id[l], p, (unsigned long long)per, (unsigned long long)il,
                   (unsigned long long)max_per[p], max_inter);
          qd_moe_map_free(m);
          return -1;
        }
      }
    }
  } else if (varies) {
    snprintf(error, size,
             "SSD expert paging requires uniform per-expert byte size across layers");
    qd_moe_map_free(m);
    return -1;
  }
  if (varies) {
    for (uint32_t p = 0; p < parts; ++p)
      f->bytes[0][p] = max_per[p];
    f->layer_bytes = m->layer_bytes;
  } else {
    free(m->layer_bytes);
    m->layer_bytes = NULL;
  }
  return 0;
}

void qd_moe_map_free(qd_moe_map *m) {
  free(m->layer_id);
  free(m->path);
  free(m->offset);
  free(m->size);
  free(m->layer_bytes);
  memset(m, 0, sizeof *m);
}

void qd_moe_bind_layer(const qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                       qd_expert_layer *x) {
  qd_matrix *mats[3] = {&x->gate, &x->up, &x->down};
  if (m->kind == QD_MOE_GGML_3) {
    for (uint32_t i = 0; i < 3; ++i) {
      uint32_t h = qd_expert_store_buffer(store, moe_layer, i);
      mats[i]->weight = mats[i]->scales = mats[i]->biases = h;
    }
    return;
  }
  if (m->kind == QD_MOE_MLX_3 || m->kind == QD_MOE_MXFP4_3) {
    for (uint32_t i = 0; i < 3; ++i) {
      mats[i]->weight = qd_expert_store_buffer(store, moe_layer, i * 3u);
      mats[i]->scales = qd_expert_store_buffer(store, moe_layer, i * 3u + 1u);
      mats[i]->biases = qd_expert_store_buffer(store, moe_layer, i * 3u + 2u);
    }
  }
}

void qd_moe_bind_2(const qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                   qd_matrix *fc1, qd_matrix *fc2) {
  qd_matrix *mats[2] = {fc1, fc2};
  if (m->kind == QD_MOE_GGML_2) {
    for (uint32_t i = 0; i < 2; ++i) {
      uint32_t h = qd_expert_store_buffer(store, moe_layer, i);
      mats[i]->weight = mats[i]->scales = mats[i]->biases = h;
    }
    return;
  }
  if (m->kind == QD_MOE_MLX_2) {
    for (uint32_t i = 0; i < 2; ++i) {
      mats[i]->weight = qd_expert_store_buffer(store, moe_layer, i * 3u);
      mats[i]->scales = qd_expert_store_buffer(store, moe_layer, i * 3u + 1u);
      mats[i]->biases = qd_expert_store_buffer(store, moe_layer, i * 3u + 2u);
    }
  }
}

static uint32_t slot_of(const qd_expert_store *store, const qd_moe_map *m, uint32_t layer,
                        uint32_t expert) {
  return (uint32_t)(qd_expert_store_at(store, layer, expert, 0) / m->files.bytes[0][0]);
}

int qd_moe_load_step(qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                     uint32_t *ids, uint32_t count, char *error, size_t size) {
  uint32_t stack[QD_STEP_ROWS * QD_EXPERTS_TOP_MAX], *list = stack;
  if (count > sizeof stack / sizeof *stack && !(list = malloc((size_t)count * sizeof *list))) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  memcpy(list, ids, (size_t)count * sizeof *list);
  int st = qd_expert_store_load(store, moe_layer, list, count, 0);
  if (!st)
    for (uint32_t i = 0; i < count; ++i)
      ids[i] = slot_of(store, m, moe_layer, list[i]);
  if (list != stack)
    free(list);
  if (st || qd_expert_store_wait(store)) {
    snprintf(error, size, "cannot read experts of layer %u: %s", m->layer_id[moe_layer],
             strerror(errno));
    return -1;
  }
  return 0;
}

int qd_moe_load_chunk(qd_expert_store *store, const qd_moe_map *m, uint32_t moe_layer,
                      uint32_t *owner, const uint32_t *runs, uint32_t max_runs, char *error,
                      size_t size) {
  uint32_t n = runs[0];
  if (n > max_runs) {
    snprintf(error, size, "invalid expert plan (%u runs, limit %u)", n, max_runs);
    return -1;
  }
  if (!n)
    return 0;
  uint32_t stack[QD_EXPERTS_MAX], *list = stack;
  if (n > sizeof stack / sizeof *stack && !(list = malloc((size_t)n * sizeof *list))) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  for (uint32_t i = 0; i < n; ++i)
    list[i] = owner[runs[1u + i] & 0xffffffu];
  int st = qd_expert_store_load(store, moe_layer, list, n, 1);
  if (!st) {
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t run = runs[1u + i], first = run & 0xffffffu, tiles = (run >> 24) & 0xfu;
      uint32_t slot = slot_of(store, m, moe_layer, list[i]);
      for (uint32_t j = 0; j < tiles; ++j)
        owner[first + j] = slot;
    }
  }
  if (list != stack)
    free(list);
  if (st || qd_expert_store_wait(store)) {
    snprintf(error, size, "cannot read experts of layer %u: %s", m->layer_id[moe_layer],
             strerror(errno));
    return -1;
  }
  return 0;
}

int qd_moe_is_expert_tensor(const char *name) {
  return strstr(name, ".mlp.switch_mlp.") != NULL ||
         strstr(name, ".mlp.experts.") != NULL ||
         strstr(name, ".mixer.switch_mlp.") != NULL;
}
