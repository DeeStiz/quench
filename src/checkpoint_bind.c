// Bind a checkpoint component's tensors as Metal buffers, and the views the
// decode graph reads. ForwardDevice.bind_extents (tests/reference) binds the
// same tensors in place, but maps whole groups.
//
// A tensor whose file offset is 16-byte aligned, or (untyped) that belongs to
// a packed affine family (weight, scales and biases) or holds packed trellis
// words, is read in place as a slice of a file mapping; these kernels use
// byte-aligned loads. Any other tensor is copied into a sealed, aligned
// buffer. bind_layout.c groups adjacent payloads of a shard (at most 1 GiB from
// the first page) and maps only the tensors read in place: copies at a
// group's ends stay out of the mapping, and copies inside it split the mapping
// wherever that frees a whole page. The memory planner uses the same layout.
#include "bind_layout.h"
#include "checkpoint.h"
#include "exl3_banks.h"
#include "decode_graph.h"
#include "gguf_read.h"
#include "mapped_read.h"
#include "stage_device.h"
#include "weight_read.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct qd_weights {
  qd_checkpoint *checkpoint;
  qd_bound_tensor *tensors;
  uint32_t count, capacity;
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
  if (p->offset != q->offset)
    return p->offset > q->offset ? 1 : -1;
  return strcmp(p->name, q->name); // the tensors that one GGUF matrix becomes
}

typedef struct {
  const char *name;
  uint32_t idx;
} named_index;

static int ends_with(const char *s, const char *suffix) {
  size_t n = strlen(s), k = strlen(suffix);
  return n >= k && !strcmp(s + n - k, suffix);
}

static int by_named_index(const void *a, const void *b) {
  const named_index *p = a, *q = b;
  return strcmp(p->name, q->name);
}

static named_index *find_named(named_index *sorted, uint32_t count,
                               const char *name) {
  named_index key = {.name = name};
  return bsearch(&key, sorted, count, sizeof *sorted, by_named_index);
}

static void mark_suffix(qd_bound_tensor *t, named_index *sorted, uint32_t count,
                        char *buf, size_t stem, const char *suffix) {
  strcpy(buf + stem, suffix);
  named_index *hit = find_named(sorted, count, buf);
  if (hit)
    t[hit->idx].quantized = 1;
}

// Names of the weight, scales (and optional biases) of every quantized family
// (MLX affine weight+scales+biases, or microscaled NVFP4/MXFP8 weight+scales).
static int mark_quantized(qd_bound_tensor *t, uint32_t count) {
  named_index *sorted = malloc((count ? count : 1) * sizeof *sorted);
  if (!sorted)
    return -1;
  for (uint32_t i = 0; i < count; ++i)
    sorted[i] = (named_index){.name = t[i].name, .idx = i};
  qsort(sorted, count, sizeof *sorted, by_named_index);
  for (uint32_t i = 0; i < count; ++i) {
    // Only the packed trellis bitstream has a byte-aligned Metal reader.
    // Its sign and scale arrays retain the typed alignment requirement.
    if (ends_with(t[i].name, ".tq_words")) {
      t[i].quantized = 1;
      continue;
    }
    const char *dot = strrchr(t[i].name, '.');
    if (!dot)
      continue;
    if (!strcmp(dot + 1, "weight_scale")) {
      size_t stem = (size_t)(dot + 1 - t[i].name);
      char name[512];
      if (stem + 14 > sizeof name)
        continue;
      memcpy(name, t[i].name, stem);
      strcpy(name + stem, "weight_packed");
      if (!find_named(sorted, count, name))
        continue;
      t[i].quantized = 1;
      mark_suffix(t, sorted, count, name, stem, "weight_packed");
      mark_suffix(t, sorted, count, name, stem, "weight_offset");
      mark_suffix(t, sorted, count, name, stem, "weight_min");
      continue;
    }
    if (strcmp(dot + 1, "scales"))
      continue;
    size_t stem = (size_t)(dot + 1 - t[i].name);
    char name[512];
    if (stem + 8 > sizeof name)
      continue;
    memcpy(name, t[i].name, stem);
    strcpy(name + stem, "weight");
    if (!find_named(sorted, count, name))
      continue;
    t[i].quantized = 1;
    mark_suffix(t, sorted, count, name, stem, "weight");
    mark_suffix(t, sorted, count, name, stem, "biases");
  }
  free(sorted);
  return 0;
}

// A sealed, aligned copy of size bytes from data.
static int sealed_copy(const void *data, uint64_t size) {
  int handle = stage_buffer(size);
  void *target = handle < 0 ? NULL : stage_data((unsigned)handle);
  if (!target)
    return -1;
  memcpy(target, data, size);
  return stage_seal_buffer((unsigned)handle) ? -1 : handle;
}

// Copies the tensors [i, end) of a shard that the GPU can't read in place, all in
// one read. Those that a GGUF file stores in another form follow one by one.
static int copy_tensors(qd_weights *w, int fd, const qd_bind_record *records, uint32_t i,
                        uint32_t end, char *error, size_t size) {
  size_t capacity = end - i;
  for (uint32_t j = i; j < end; ++j) {
    const qd_stored *s = w->tensors[j].stored;
    if (s && s->change == QD_EXL3_BANK)
      capacity += ((const qd_exl3_bank *)s)->experts - 1;
  }
  if (capacity > UINT32_MAX)
    return fail(error, size, "too many pieces in %s%s", w->tensors[i].shard, "");
  qd_weight_piece *pieces = malloc(capacity * sizeof *pieces);
  if (!pieces)
    return fail(error, size, "out of memory%s%s", "", "");
  uint32_t n = 0, copies = 0;
  int status = 0;
  for (uint32_t j = i; j < end && !status; ++j) {
    qd_bound_tensor *t = &w->tensors[j];
    if (records[j].zero_copy)
      continue;
    ++copies;
    int handle = stage_buffer(t->bytes);
    void *data = handle < 0 ? NULL : stage_data((unsigned)handle);
    if (!data) {
      status = fail(error, size, "cannot copy %s%s", t->name, "");
      break;
    }
    t->handle = (uint32_t)handle;
    if (!t->stored)
      pieces[n++] = (qd_weight_piece){data, t->offset, t->bytes};
    else if (t->stored->change == QD_EXL3_BANK) {
      const qd_exl3_bank *bank = (const qd_exl3_bank *)t->stored;
      uint8_t *dst = data;
      for (uint32_t e = 0; e < bank->experts; ++e) {
        if (t->dtype == QD_TYPE_U32) {
          // Read the actual multiplier into the third word before selecting
          // the book. The other two words come from the validated shapes.
          uint32_t *entry = (uint32_t *)dst;
          entry[0] = bank->word[e];
          entry[1] = bank->bits2[e];
          if (!bank->book) {
            entry[2] = 0;
            dst += 12;
            continue;
          }
          dst += 8;
        }
        pieces[n++] = (qd_weight_piece){dst, bank->file[e], bank->size[e]};
        dst += bank->size[e];
      }
    }
  }
  if (!status && copies)
    stage_pin_buffers();
  if (!status && qd_weight_read(fd, pieces, n))
    status = fail(error, size, "cannot read %s: %s", w->tensors[i].shard, strerror(errno));
  free(pieces);
  for (uint32_t j = i; j < end && !status; ++j) {
    const qd_bound_tensor *t = &w->tensors[j];
    if (t->stored && t->stored->change == QD_EXL3_BANK) {
      if (t->dtype == QD_TYPE_U32) {
        const qd_exl3_bank *bank = (const qd_exl3_bank *)t->stored;
        if (!bank->book)
          continue;
        uint32_t *entry = stage_data(t->handle);
        for (uint32_t e = 0; e < bank->experts; ++e, entry += 3) {
          if (entry[2] != (bank->book == 2 ? 0x83dcd12du : 0xcbac1fedu))
            return fail(error, size, "%s: invalid EXL3 multiplier%s", t->name, "");
          entry[2] = bank->book;
        }
      }
      continue;
    }
    if (t->stored && t->stored->group) { // .biases, .scales, .weight
      if (end - j < 3 || t[1].offset != t->offset || t[2].offset != t->offset)
        return fail(error, size, "%s: its other tensors are missing%s", t->name, "");
      if (qd_gguf_read_affine(fd, t->stored, t->rows, t[1].columns * t->stored->group,
                              stage_data(t[2].handle),
                              stage_data(t[1].handle), stage_data(t->handle)))
        status = fail(error, size, "cannot read %s: %s", t[2].name, strerror(errno));
      j += 2;
      continue;
    }
    if (t->stored && qd_gguf_read(fd, t->stored, t->rows, t->bytes, stage_data(t->handle)))
      status = fail(error, size, "cannot read %s: %s", t->name, strerror(errno));
  }
  for (uint32_t j = i; j < end && !status; ++j)
    if (!records[j].zero_copy && stage_seal_buffer(w->tensors[j].handle))
      status = fail(error, size, "cannot copy %s%s", w->tensors[j].name, "");
  return status;
}

// Binds tensors [i, end) of one shard: a tensor read in place is a slice of
// its span's mapping (made on first use), any other is copied.
static int bind_shard(qd_weights *w, int fd, const qd_bind_record *records,
                      const qd_bind_span *layout, uint32_t spans, uint32_t *k, uint32_t i,
                      uint32_t end, char *error, size_t size) {
  int backing = -1;
  uint32_t mapped = UINT32_MAX;
  if (copy_tensors(w, fd, records, i, end, error, size))
    return -1;
  for (; i < end; ++i) {
    qd_bound_tensor *t = &w->tensors[i];
    if (!records[i].zero_copy)
      continue;
    while (*k < spans && layout[*k].first + layout[*k].count <= i)
      ++*k;
    if (*k == spans || layout[*k].first > i)
      return fail(error, size, "%s: no span holds %s", t->shard, t->name);
    const qd_bind_span *s = &layout[*k];
    if (mapped != *k) {
      backing = stage_map_file(fd, s->start, s->end - s->start);
      if (backing < 0)
        return fail(error, size, "cannot map %s: %s", t->shard, strerror(errno));
      const void *data = stage_mapped_data((unsigned)backing);
      if (qd_prefetch_mapped(fd, data, s->start, s->end - s->start))
        stage_pin_buffers();
      w->spans[w->span_count++] =
          (qd_bound_span){(uint32_t)backing, t->shard, s->start, s->end - s->start};
      mapped = *k;
    }
    int handle = stage_mapped_slice((unsigned)backing, t->offset - s->start, t->bytes);
    if (handle < 0)
      return fail(error, size, "cannot slice %s%s", t->name, "");
    t->handle = (uint32_t)handle;
    t->mapped = 1;
    t->remainder = (uint32_t)(t->offset % 16);
  }
  return 0;
}

static qd_bound_tensor *append(qd_weights *w) {
  if (w->count == w->capacity) {
    uint32_t capacity = w->capacity ? 2 * w->capacity : 64;
    qd_bound_tensor *grown = realloc(w->tensors, capacity * sizeof *grown);
    if (!grown)
      return NULL;
    w->tensors = grown;
    w->capacity = capacity;
  }
  qd_bound_tensor *t = &w->tensors[w->count++];
  memset(t, 0, sizeof *t);
  return t;
}

// A derived binding of tensor i, rows [first, first + rows): a view when the
// GPU may read it in place (as ForwardDevice.upload decides), else, or when
// copy is set, an aligned copy.
static int derive(qd_weights *w, uint32_t i, const char *suffix,
                  uint64_t first, uint64_t rows, int copy) {
  const qd_bound_tensor source = w->tensors[i];
  uint64_t width = source.bytes / source.rows, skip = first * width;
  char *name = malloc(strlen(source.name) + strlen(suffix) + 1);
  qd_bound_tensor *t = name ? append(w) : NULL;
  if (!t) {
    free(name);
    return -1;
  }
  strcpy(stpcpy(name, source.name), suffix);
  *t = (qd_bound_tensor){.name = name,
                         .shard = source.shard,
                         .offset = source.offset + skip,
                         .bytes = rows * width,
                         .rows = rows,
                         .columns = source.columns,
                         .rank = source.rank,
                         .dtype = source.dtype,
                         .quantized = source.quantized,
                         .source = i + 1};
  uint32_t remainder = (uint32_t)((source.remainder + skip) % 16);
  if (!copy && (!remainder || source.quantized)) {
    int handle = stage_mapped_slice(source.handle, skip, t->bytes);
    if (handle < 0)
      return -1;
    t->handle = (uint32_t)handle;
    t->mapped = source.mapped;
    t->remainder = remainder;
    return 0;
  }
  const uint8_t *data = stage_mapped_data(source.handle);
  int handle = data ? sealed_copy(data + skip, t->bytes) : -1;
  if (handle < 0)
    return -1;
  t->handle = (uint32_t)handle;
  return 0;
}

// Rows 512:640 of each indexer query-key projection, the rows the
// short-context graph reads.
static int index_slices(qd_weights *w, char *error, size_t size) {
  for (uint32_t i = 0, n = w->count; i < n; ++i) {
    const qd_bound_tensor *t = &w->tensors[i];
    if (!strstr(t->name, ".self_attn.indexer.index_qk_proj.") ||
        !(ends_with(t->name, ".weight") || ends_with(t->name, ".scales") ||
          ends_with(t->name, ".biases")))
      continue;
    if (t->rows < 640 || t->bytes % t->rows)
      return fail(error, size, "%s: expected at least 640 equal rows%s",
                  t->name, "");
    if (derive(w, i, "[512:640]", 512, 128, 0))
      return fail(error, size, "cannot slice %s%s", t->name, "[512:640]");
  }
  return 0;
}

static qd_weights *bind_weights(const qd_checkpoint *c, const char *directory,
                                uint32_t component, int typed, int (*keep)(const char *),
                                char *error, size_t error_size) {
  if (component != QD_BACKBONE && component != QD_MTP) {
    fail(error, error_size, "cannot bind this component%s%s", "", "");
    return NULL;
  }
  qd_weights *w = calloc(1, sizeof *w);
  if (!w) {
    fail(error, error_size, "out of memory%s%s", "", "");
    return NULL;
  }
  if (!c) {
    w->checkpoint = qd_checkpoint_open(directory, error, error_size);
    if (!w->checkpoint) {
      qd_weights_free(w);
      return NULL;
    }
    c = w->checkpoint;
  }
  if (qd_checkpoint_runnable(c, error, error_size)) {
    qd_weights_free(w);
    return NULL;
  }
  uint32_t total = qd_checkpoint_count(c);
  w->spans = calloc(total ? total : 1, sizeof *w->spans);
  if (!w->spans) {
    fail(error, error_size, "out of memory%s%s", "", "");
    qd_weights_free(w);
    return NULL;
  }
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(c, i);
    if (t->component != component || !t->bytes || (keep && !keep(t->name)))
      continue;
    qd_bound_tensor *b = append(w);
    if (!b) {
      fail(error, error_size, "out of memory%s%s", "", "");
      qd_weights_free(w);
      return NULL;
    }
    *b = (qd_bound_tensor){.name = t->name,
                           .shard = qd_checkpoint_shard(c, t->shard),
                           .offset = t->offset,
                           .bytes = t->bytes,
                           .rows = t->rows,
                           .columns = t->columns,
                           .rank = t->rank,
                           .dtype = t->dtype,
                           .stored = t->stored};
  }
  if (!w->count) {
    fail(error, error_size, "%s: no %s tensors", directory,
         component == QD_MTP ? "MTP" : "backbone");
    qd_weights_free(w);
    return NULL;
  }
  qsort(w->tensors, w->count, sizeof *w->tensors, by_file);
  if (mark_quantized(w->tensors, w->count)) {
    fail(error, error_size, "out of memory%s%s", "", "");
    qd_weights_free(w);
    return NULL;
  }
  // Which tensors are read in place, and the spans that hold them
  // (bind_layout.c, which the memory planner shares).
  qd_bind_record *records = malloc(w->count * sizeof *records);
  qd_bind_span *layout = malloc(w->count * sizeof *layout);
  if (!records || !layout) {
    free(records), free(layout);
    fail(error, error_size, "out of memory%s%s", "", "");
    qd_weights_free(w);
    return NULL;
  }
  for (uint32_t i = 0, file = 0; i < w->count; ++i) {
    const qd_bound_tensor *t = &w->tensors[i];
    file += i && strcmp(t->shard, w->tensors[i - 1].shard);
    records[i] = (qd_bind_record){t->offset, t->bytes, file,
                                  (uint8_t)(!t->stored &&
                                            (t->offset % 16 == 0 || (!typed && t->quantized)))};
  }
  uint32_t spans = qd_bind_layout(records, w->count, (uint64_t)getpagesize(),
                                  QD_BIND_SPLIT_COPIES, layout);
  int status = 0;
  for (uint32_t i = 0, k = 0; !status && i < w->count;) {
    const char *shard = w->tensors[i].shard;
    uint32_t end = i;
    while (end < w->count && records[end].file == records[i].file)
      ++end;
    int fd = openat(qd_checkpoint_directory(c), shard, O_RDONLY);
    if (fd < 0) {
      status = fail(error, error_size, "%s: %s", shard, strerror(errno));
      break;
    }
    status = bind_shard(w, fd, records, layout, spans, &k, i, end, error, error_size);
    close(fd);
    i = end;
  }
  free(records), free(layout);
  if (status) {
    qd_weights_free(w);
    return NULL;
  }
  if (index_slices(w, error, error_size)) {
    qd_weights_free(w);
    return NULL;
  }
  return w;
}

qd_weights *qd_weights_bind(const char *directory, uint32_t component,
                            char *error, size_t error_size) {
  return bind_weights(NULL, directory, component, 0, NULL, error, error_size);
}

qd_weights *qd_weights_bind_typed(const char *directory, uint32_t component,
                                  char *error, size_t error_size) {
  return bind_weights(NULL, directory, component, 1, NULL, error, error_size);
}

qd_weights *qd_weights_bind_packed(const qd_checkpoint *checkpoint, uint32_t component,
                                   char *error, size_t error_size) {
  if (!checkpoint) {
    fail(error, error_size, "missing checkpoint%s%s", "", "");
    return NULL;
  }
  return bind_weights(checkpoint, "checkpoint", component, 0, NULL, error, error_size);
}

qd_weights *qd_weights_bind_selected(const qd_checkpoint *checkpoint,
                                      uint32_t component, int (*keep)(const char *),
                                      char *error, size_t error_size) {
  if (!checkpoint) {
    fail(error, error_size, "missing checkpoint%s%s", "", "");
    return NULL;
  }
  return bind_weights(checkpoint, "checkpoint", component, 1, keep, error, error_size);
}

int qd_weights_align(qd_weights *w, const char *pattern, char *error,
                     size_t error_size) {
  for (uint32_t i = 0, n = w->count; i < n; ++i) {
    const qd_bound_tensor *t = &w->tensors[i];
    if (t->source || !t->mapped || !t->remainder || !strstr(t->name, pattern))
      continue;
    int known = 0;
    for (uint32_t j = 0; j < w->count && !known; ++j)
      known = w->tensors[j].source == i + 1 &&
              ends_with(w->tensors[j].name, "@aligned");
    if (!known && derive(w, i, "@aligned", 0, t->rows, 1))
      return fail(error, error_size, "cannot copy %s%s", t->name, "@aligned");
  }
  return 0;
}

void qd_weights_free(qd_weights *w) {
  if (!w)
    return;
  for (uint32_t i = 0; i < w->count; ++i)
    if (w->tensors[i].source)
      free((char *)w->tensors[i].name);
  free(w->tensors);
  free(w->spans);
  qd_checkpoint_close(w->checkpoint);
  free(w);
}

uint32_t qd_weights_count(const qd_weights *w) { return w->count; }
const qd_bound_tensor *qd_weights_tensor(const qd_weights *w, uint32_t i) {
  return i < w->count ? &w->tensors[i] : NULL;
}
uint32_t qd_weights_spans(const qd_weights *w) { return w->span_count; }
const qd_bound_span *qd_weights_span(const qd_weights *w, uint32_t i) {
  return i < w->span_count ? &w->spans[i] : NULL;
}
