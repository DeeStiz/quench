// Gemma 4 E2B and E4B per-layer inputs; see gemma4_table.h.
#include "gemma4_table.h"
#include "gguf.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void gemma4_table_strides(const gemma4_config *c, size_t stride[GEMMA4_TABLE_PARTS]) {
  uint32_t width = c->layers * c->layer_inputs;
  memset(stride, 0, GEMMA4_TABLE_PARTS * sizeof *stride);
  if (!width || !c->input_table.group)
    return;
  if (c->input_table.bits >= QD_TYPE_GGML) { // the blocks hold the scales
    uint64_t bytes = 0;
    if (!qg_tensor_bytes(c->input_table.bits - (uint32_t)QD_TYPE_GGML, 1,
                         (const uint64_t[]){width}, NULL, &bytes))
      stride[0] = (size_t)bytes;
    return;
  }
  stride[0] = (size_t)qd_affine_words(c->input_table, width) * 4u;
  stride[1] = stride[2] = (size_t)qd_affine_groups(c->input_table, width) * 2u;
}

int gemma4_table_open(gemma4_table *t, const gemma4_config *c, const qd_checkpoint *ck,
                      char *error, size_t size) {
  static const char *const leaves[GEMMA4_TABLE_PARTS] = {"weight", "scales", "biases"};
  memset(t, 0, sizeof *t);
  gemma4_table_strides(c, t->stride);
  size_t page = (size_t)sysconf(_SC_PAGESIZE);
  for (int p = 0; p < GEMMA4_TABLE_PARTS; ++p) {
    if (p && !t->stride[p])
      continue;
    char name[96];
    snprintf(name, sizeof name, GEMMA4_TABLE_NAME ".%s", leaves[p]);
    const qd_tensor *x = NULL;
    for (uint32_t i = 0; i < qd_checkpoint_count(ck) && !x; ++i)
      if (!strcmp(qd_checkpoint_tensor(ck, i)->name, name))
        x = qd_checkpoint_tensor(ck, i);
    if (!x || !t->stride[p] || x->bytes != (uint64_t)c->vocab * t->stride[p]) {
      snprintf(error, size, "%s is missing or has another size", name);
      goto bad;
    }
    int fd = openat(qd_checkpoint_directory(ck), qd_checkpoint_shard(ck, x->shard),
                    O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || (uint64_t)st.st_size < x->offset + x->bytes) {
      snprintf(error, size, "%s: %s", name, fd < 0 ? strerror(errno) : "the file is truncated");
      if (fd >= 0)
        close(fd);
      goto bad;
    }
    size_t lead = (size_t)(x->offset % page);
    void *map = mmap(NULL, lead + (size_t)x->bytes, PROT_READ, MAP_PRIVATE, fd,
                     (off_t)(x->offset - lead));
    int code = errno;
    close(fd);
    if (map == MAP_FAILED) {
      snprintf(error, size, "%s: %s", name, strerror(code));
      goto bad;
    }
    t->map[p] = map;
    t->mapped[p] = lead + (size_t)x->bytes;
    t->data[p] = (const uint8_t *)map + lead;
    // A long prompt touches thousands of rows, which would fault in one by one.
    // The pages stay the system's to take back.
    madvise(map, t->mapped[p], MADV_WILLNEED);
  }
  t->rows = c->vocab;
  return 0;
bad:
  gemma4_table_close(t);
  return -1;
}

void gemma4_table_close(gemma4_table *t) {
  for (int p = 0; p < GEMMA4_TABLE_PARTS; ++p)
    if (t->map[p])
      munmap(t->map[p], t->mapped[p]);
  memset(t, 0, sizeof *t);
}

enum { GEMMA4_TABLE_CHUNK = 32, GEMMA4_TABLE_PARALLEL = 64 };

typedef struct {
  const gemma4_table *t;
  const uint32_t *ids;
  uint32_t count;
  uint8_t *const *out;
} table_copy_job;

static void copy_table_chunk(void *context, size_t c) {
  const table_copy_job *j = context;
  uint32_t lo = (uint32_t)(c * GEMMA4_TABLE_CHUNK);
  uint32_t hi = lo + GEMMA4_TABLE_CHUNK < j->count ? lo + GEMMA4_TABLE_CHUNK : j->count;
  for (int p = 0; p < GEMMA4_TABLE_PARTS; ++p) {
    size_t stride = j->t->stride[p];
    if (!stride)
      continue;
    const uint8_t *src = j->t->data[p];
    uint8_t *dst = j->out[p];
    for (uint32_t i = lo; i < hi; ++i) {
      const uint32_t id = j->ids[i] == UINT32_MAX ? 0 : j->ids[i]; // <pad>
      memcpy(dst + (size_t)i * stride, src + (size_t)id * stride, stride);
    }
  }
}

int gemma4_table_copy(const gemma4_table *t, const uint32_t *ids, uint32_t count,
                      uint8_t *const out[GEMMA4_TABLE_PARTS]) {
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= t->rows && ids[i] != UINT32_MAX)
      return -1;
  if (count >= GEMMA4_TABLE_PARALLEL) {
    table_copy_job job = {t, ids, count, out};
    size_t chunks = (count + GEMMA4_TABLE_CHUNK - 1u) / GEMMA4_TABLE_CHUNK;
#ifdef __APPLE__
    dispatch_apply_f(chunks, DISPATCH_APPLY_AUTO, &job, copy_table_chunk);
#else
    for (size_t c = 0; c < chunks; ++c)
      copy_table_chunk(&job, c);
#endif
    return 0;
  }
  for (int p = 0; p < GEMMA4_TABLE_PARTS; ++p) {
    size_t stride = t->stride[p];
    if (!stride)
      continue;
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t id = ids[i] == UINT32_MAX ? 0 : ids[i]; // <pad>
      memcpy(out[p] + (size_t)i * stride, t->data[p] + (size_t)id * stride, stride);
    }
  }
  return 0;
}
