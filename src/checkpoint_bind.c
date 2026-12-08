// Bind a checkpoint's backbone tensors as Metal buffers, as
// ForwardDevice.bind_extents does.
//
// Tensors are taken shard by shard in file order and grouped into spans of
// adjacent payloads (at most 1 GiB from the span's first page). A tensor
// whose file offset is 16-byte aligned, or that belongs to a packed affine
// family (weight, scales and biases), is a slice of the span's file mapping;
// the short-token kernels read the families through byte-aligned loads. Any
// other tensor is copied into a sealed, aligned buffer.
#include "checkpoint.h"
#include "decode_graph.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
int stage_map_file(int fd, uint64_t offset, size_t bytes);
int stage_mapped_slice(unsigned source, size_t skip, size_t size);
int stage_seal_buffer(unsigned index);

struct qd_backbone {
  qd_checkpoint *checkpoint;
  qd_bound_tensor *tensors;
  uint32_t count;
  qd_bound_span *spans;
  uint32_t span_count;
};

static int fail(char *error, size_t size, const char *format, const char *a,
                const char *b) {
  if (size)
    snprintf(error, size, format, a, b);
  return -1;
}

static int by_file(const void *a, const void *b) {
  const qd_bound_tensor *p = a, *q = b;
  int shard = strcmp(p->shard, q->shard);
  if (shard)
    return shard;
  return (p->offset > q->offset) - (p->offset < q->offset);
}

static int by_name(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

// Names of the weight, scales and biases of every complete affine family.
static int mark_quantized(qd_bound_tensor *t, uint32_t count) {
  const char **names = malloc((count ? count : 1) * sizeof *names);
  if (!names)
    return -1;
  for (uint32_t i = 0; i < count; ++i)
    names[i] = t[i].name;
  qsort(names, count, sizeof *names, by_name);
  for (uint32_t i = 0; i < count; ++i) {
    const char *dot = strrchr(t[i].name, '.');
    if (!dot || strcmp(dot + 1, "scales"))
      continue;
    size_t stem = (size_t)(dot + 1 - t[i].name);
    char name[512];
    if (stem + 8 > sizeof name)
      continue;
    int complete = 1;
    for (const char *const *s = (const char *const[]){"weight", "biases", NULL};
         *s && complete; ++s) {
      memcpy(name, t[i].name, stem);
      strcpy(name + stem, *s);
      const char *key = name;
      complete = bsearch(&key, names, count, sizeof *names, by_name) != NULL;
    }
    if (!complete)
      continue;
    for (uint32_t j = 0; j < count; ++j)
      if (!strncmp(t[j].name, t[i].name, stem) &&
          (!strcmp(t[j].name + stem, "weight") ||
           !strcmp(t[j].name + stem, "scales") ||
           !strcmp(t[j].name + stem, "biases")))
        t[j].quantized = 1;
  }
  free(names);
  return 0;
}

static int copy_tensor(int fd, qd_bound_tensor *t) {
  int handle = stage_buffer(t->bytes);
  uint8_t *data = handle < 0 ? NULL : stage_data((unsigned)handle);
  if (!data)
    return -1;
  for (uint64_t done = 0; done < t->bytes;) {
    ssize_t n = pread(fd, data + done, t->bytes - done, (off_t)(t->offset + done));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    done += (uint64_t)n;
  }
  if (stage_seal_buffer((unsigned)handle))
    return -1;
  t->handle = (uint32_t)handle;
  return 0;
}

static int bind_span(qd_backbone *b, int fd, qd_bound_tensor *t, uint32_t n,
                     char *error, size_t size) {
  uint64_t start = t[0].offset, end = t[n - 1].offset + t[n - 1].bytes;
  int backing = -1;
  for (uint32_t i = 0; i < n; ++i) {
    if (t[i].offset % 16 == 0 || t[i].quantized) {
      if (backing < 0) {
        backing = stage_map_file(fd, start, end - start);
        if (backing < 0)
          return fail(error, size, "cannot map %s: %s", t[i].shard,
                      strerror(errno));
        b->spans[b->span_count++] = (qd_bound_span){
            (uint32_t)backing, t[i].shard, start, end - start};
      }
      int handle = stage_mapped_slice((unsigned)backing, t[i].offset - start,
                                      t[i].bytes);
      if (handle < 0)
        return fail(error, size, "cannot slice %s%s", t[i].name, "");
      t[i].handle = (uint32_t)handle;
      t[i].mapped = 1;
      t[i].remainder = (uint32_t)(t[i].offset % 16);
    } else if (copy_tensor(fd, &t[i])) {
      return fail(error, size, "cannot copy %s%s", t[i].name, "");
    }
  }
  return 0;
}

qd_backbone *qd_backbone_bind(const char *directory, char *error,
                              size_t error_size) {
  qd_backbone *b = calloc(1, sizeof *b);
  if (!b)
    return NULL;
  b->checkpoint = qd_checkpoint_open(directory, error, error_size);
  if (!b->checkpoint) {
    qd_backbone_free(b);
    return NULL;
  }
  qd_checkpoint *c = b->checkpoint;
  uint32_t total = qd_checkpoint_count(c);
  b->tensors = calloc(total ? total : 1, sizeof *b->tensors);
  b->spans = calloc(total ? total : 1, sizeof *b->spans);
  if (!b->tensors || !b->spans) {
    fail(error, error_size, "out of memory%s%s", "", "");
    qd_backbone_free(b);
    return NULL;
  }
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(c, i);
    if (t->component != QD_BACKBONE || !t->bytes)
      continue;
    b->tensors[b->count++] = (qd_bound_tensor){
        .name = t->name,
        .shard = qd_checkpoint_shard(c, t->shard),
        .offset = t->offset,
        .bytes = t->bytes};
  }
  qsort(b->tensors, b->count, sizeof *b->tensors, by_file);
  if (mark_quantized(b->tensors, b->count)) {
    fail(error, error_size, "out of memory%s%s", "", "");
    qd_backbone_free(b);
    return NULL;
  }
  const uint64_t page = (uint64_t)getpagesize(), limit = 1ull << 30;
  for (uint32_t i = 0; i < b->count;) {
    const char *shard = b->tensors[i].shard;
    int fd = openat(qd_checkpoint_directory(c), shard, O_RDONLY);
    if (fd < 0) {
      fail(error, error_size, "%s: %s", shard, strerror(errno));
      qd_backbone_free(b);
      return NULL;
    }
    int status = 0;
    while (!status && i < b->count && !strcmp(b->tensors[i].shard, shard)) {
      // tools/bench_loader.py mapped_spans.
      uint32_t first = i;
      uint64_t start = b->tensors[i].offset;
      uint64_t end = start + b->tensors[i].bytes;
      for (++i; i < b->count && !strcmp(b->tensors[i].shard, shard); ++i) {
        const qd_bound_tensor *t = &b->tensors[i];
        if (t->offset != end || t->offset + t->bytes - start / page * page > limit)
          break;
        end = t->offset + t->bytes;
      }
      status = bind_span(b, fd, b->tensors + first, i - first, error,
                         error_size);
    }
    close(fd);
    if (status) {
      qd_backbone_free(b);
      return NULL;
    }
  }
  return b;
}

void qd_backbone_free(qd_backbone *b) {
  if (!b)
    return;
  free(b->tensors);
  free(b->spans);
  qd_checkpoint_close(b->checkpoint);
  free(b);
}

uint32_t qd_backbone_count(const qd_backbone *b) { return b->count; }
const qd_bound_tensor *qd_backbone_tensor(const qd_backbone *b, uint32_t i) {
  return i < b->count ? &b->tensors[i] : NULL;
}
uint32_t qd_backbone_spans(const qd_backbone *b) { return b->span_count; }
const qd_bound_span *qd_backbone_span(const qd_backbone *b, uint32_t i) {
  return i < b->span_count ? &b->spans[i] : NULL;
}
