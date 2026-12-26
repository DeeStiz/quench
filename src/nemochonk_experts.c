// See nemochonk_experts.h.
#include "nemochonk_experts.h"
#include "nemochonk_embedding.h"
#include "nemochonk_moe.h"
#include "weight_read.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int nk_resident_split(const char *name) {
  return nk_resident(name) && !strstr(name, ".experts.") && !strstr(name, ".mlp.switch_mlp.");
}

static const qd_tensor *find(const m5_config *c, const m5_converted *v, const qd_checkpoint *k,
                             uint32_t sublayer, const char *part, char *error, size_t size) {
  char name[160];
  m5_place at;
  snprintf(name, sizeof name, "layers.%u.experts.%s", sublayer, part);
  if (v->mlx) {
    if (m5_mlx_name(c, name, &at)) {
      snprintf(error, size, "no MLX name for %s", name);
      return NULL;
    }
    memcpy(name, at.name, sizeof name);
  }
  for (uint32_t i = 0; i < qd_checkpoint_count(k); ++i)
    if (!strcmp(qd_checkpoint_tensor(k, i)->name, name))
      return qd_checkpoint_tensor(k, i);
  snprintf(error, size, "missing NemoChonk tensor %s", name);
  return NULL;
}

static int read_table(const qd_checkpoint *k, const qd_tensor *t, uint32_t *table, char *error,
                      size_t size) {
  const char *shard = qd_checkpoint_shard(k, t->shard);
  int fd = openat(qd_checkpoint_directory(k), shard, O_RDONLY | O_CLOEXEC);
  int st = fd < 0 ? -1 : qd_weight_read_one(fd, table, t->offset, t->bytes);
  if (st)
    snprintf(error, size, "%s: %s", shard, strerror(errno));
  if (fd >= 0)
    close(fd);
  return st;
}

// Use two buffers with one shared slot number. Read just the packed bytes
// belonging to that expert: the next one in the file can start earlier than
// the next slot does in memory.
static int map_gguf(const m5_config *c, const m5_converted *v, const qd_checkpoint *k,
                    nk_expert_map *m, char *error, size_t size) {
  const char *const names[] = {"w1.weight", "w2.weight"};
  qd_expert_files *f = &m->files;
  f->layer_bytes = m->layer_bytes;
  for (uint32_t l = 0; l < f->layers; ++l)
    for (uint32_t p = 0; p < 2; ++p) {
      const qd_tensor *t = find(c, v, k, m->block[l], names[p], error, size);
      if (!t)
        return -1;
      if (!t->in_place || t->stored || t->dtype < QD_TYPE_GGML || t->rank != 3 ||
          t->rows != f->experts || !t->bytes || t->bytes % f->experts ||
          t->bytes / f->experts > UINT32_MAX) {
        snprintf(error, size, "invalid packed expert tensor %s", t->name);
        return -1;
      }
      uint64_t bytes = t->bytes / f->experts;
      m->path[2 * l + p] = qd_checkpoint_shard(k, t->shard);
      m->layer_bytes[2 * l + p] = bytes;
      m->ggml[l][p] = (uint8_t)(t->dtype - QD_TYPE_GGML);
      if (bytes > f->bytes[0][p])
        f->bytes[0][p] = bytes;
      for (uint32_t e = 0; e < f->experts; ++e)
        m->offset[((size_t)l * f->experts + e) * 2 + p] = t->offset + e * bytes;
    }
  return 0;
}

int nk_expert_map_open(const m5_config *c, const m5_converted *v, const qd_checkpoint *checkpoint,
                       nk_expert_map *m, char *error, size_t size) {
  static const char *const mlx[] = {"w1.weight", "w1.scales", "w2.weight", "w2.scales"};
  static const char *const packed[] = {"codes", "scales"};
  memset(m, 0, sizeof *m);
  uint32_t E = c->experts, layers = 0, parts = v->mlx ? 4 : 2;
  for (uint32_t b = 0; b < c->blocks; ++b) {
    m->layer[b] = c->block[b].ffn == M5_FFN_MOE ? (int32_t)layers : -1;
    if (m->layer[b] >= 0)
      m->block[layers++] = b;
  }
  qd_expert_files *f = &m->files;
  *f = (qd_expert_files){.layers = layers, .experts = E, .parts = parts,
                         .sizes = v->mlx || c->gguf ? 1 : 3,
                         .directory = qd_checkpoint_directory(checkpoint)};
  m->path = calloc((size_t)layers * parts, sizeof *m->path);
  m->offset = calloc((size_t)layers * E * parts, sizeof *m->offset);
  m->size = calloc((size_t)layers * E, 1);
  uint32_t *table = c->gguf ? NULL : malloc((size_t)E * M5_EXPERT_RECORD * sizeof *table);
  if (!m->path || !m->offset || !m->size || (!c->gguf && !table)) {
    snprintf(error, size, "out of memory");
    nk_expert_map_free(m);
    free(table);
    return -1;
  }
  f->path = m->path;
  f->offset = m->offset;
  f->size = m->size;
  if (c->gguf) {
    if (!map_gguf(c, v, checkpoint, m, error, size))
      return 0;
    nk_expert_map_free(m);
    return -1;
  }
  int st = 0;
  for (uint32_t k = 0; !v->mlx && k < f->sizes; ++k) {
    f->bytes[k][0] = m5_expert_words(c, k + 2) * 4;
    f->bytes[k][1] = m5_expert_values(c) * 2;
  }
  for (uint32_t l = 0; l < layers && !st; ++l) {
    uint32_t sublayer = c->block[m->block[l]].mixer_sublayer;
    const qd_tensor *t = v->mlx ? NULL : find(c, v, checkpoint, sublayer, "table", error, size);
    if (!v->mlx) {
      if (!t || t->bytes != (uint64_t)E * M5_EXPERT_RECORD * 4) {
        st = -1;
        break;
      }
      st = read_table(checkpoint, t, table, error, size);
    }
    for (uint32_t p = 0; p < parts && !st; ++p) {
      if (!(t = find(c, v, checkpoint, sublayer, v->mlx ? mlx[p] : packed[p], error, size))) {
        st = -1;
        break;
      }
      m->path[l * parts + p] = qd_checkpoint_shard(checkpoint, t->shard);
      if (v->mlx)
        f->bytes[0][p] = t->bytes / E;
      for (uint32_t e = 0; e < E; ++e) {
        const uint32_t *r = table + (size_t)e * M5_EXPERT_RECORD;
        if (!v->mlx)
          m->size[(size_t)l * E + e] = (uint8_t)(r[NCM_REC_BITS] - 2u);
        m->offset[((size_t)l * E + e) * parts + p] =
            t->offset + (v->mlx  ? e * f->bytes[0][p]
                         : p == 0 ? r[NCM_REC_UP] * 4ull
                                  : r[NCM_REC_UP_SB] * 2ull);
      }
    }
  }
  free(table);
  if (st)
    nk_expert_map_free(m);
  return st;
}

void nk_expert_map_free(nk_expert_map *m) {
  free(m->path);
  free(m->offset);
  free(m->size);
  memset(m, 0, sizeof *m);
}
