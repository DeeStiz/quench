// Writes small GGUF files, for tests.
#ifndef QUENCH_TESTS_GGUF_WRITER_H
#define QUENCH_TESTS_GGUF_WRITER_H

#include "../src/gguf.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  FILE *f; // a temporary file
} part;

typedef struct {
  part settings, tensors, payload;
  uint64_t setting_count, tensor_count;
} writer;

static inline part new_part(void) {
  part p = {tmpfile()};
  assert(p.f);
  return p;
}
static inline void put(part *p, const void *data, size_t n) { assert(fwrite(data, 1, n, p->f) == n); }
static inline void put32(part *p, uint32_t v) { put(p, &v, sizeof v); }
static inline void put64(part *p, uint64_t v) { put(p, &v, sizeof v); }
static inline void put_text(part *p, const char *s) { put64(p, strlen(s)), put(p, s, strlen(s)); }

static inline void set(writer *w, const char *key, uint32_t type) {
  put_text(&w->settings, key), put32(&w->settings, type);
  ++w->setting_count;
}
static inline void set_text(writer *w, const char *key, const char *value) {
  set(w, key, QG_META_STRING), put_text(&w->settings, value);
}
static inline void set_int(writer *w, const char *key, uint32_t value) {
  set(w, key, QG_META_UINT32), put32(&w->settings, value);
}
static inline void set_float(writer *w, const char *key, float value) {
  set(w, key, QG_META_FLOAT32), put(&w->settings, &value, sizeof value);
}
static inline void set_list(writer *w, const char *key, uint32_t type, uint64_t count) {
  set(w, key, QG_META_ARRAY), put32(&w->settings, type), put64(&w->settings, count);
}

static inline writer new_writer(const char *architecture) {
  writer w = {new_part(), new_part(), new_part(), 0, 0};
  if (architecture)
    set_text(&w, "general.architecture", architecture);
  return w;
}

static int g_four_dims; // as llama-quantize writes them

static inline void bank_tensor(writer *w, const char *name, uint32_t type, uint64_t columns,
                               uint64_t rows, uint64_t banks, const void *data, size_t bytes) {
  put_text(&w->tensors, name);
  const uint32_t dims = banks ? 3 : columns ? 2 : 1;
  put32(&w->tensors, g_four_dims ? 4 : dims);
  if (columns)
    put64(&w->tensors, columns);
  put64(&w->tensors, rows);
  if (banks)
    put64(&w->tensors, banks);
  for (uint32_t i = dims; g_four_dims && i < 4; ++i)
    put64(&w->tensors, 1);
  put32(&w->tensors, type);
  put64(&w->tensors, (uint64_t)ftell(w->payload.f));
  if (data)
    put(&w->payload, data, bytes);
  else
    for (size_t i = 0; i < bytes; ++i)
      fputc((int)(i % 251), w->payload.f);
  for (size_t i = bytes; i % 32; ++i)
    fputc(0, w->payload.f);
  ++w->tensor_count;
}

// columns 0 makes a vector.
static inline void tensor(writer *w, const char *name, uint32_t type, uint64_t columns, uint64_t rows,
                   const void *data, size_t bytes) {
  bank_tensor(w, name, type, columns, rows, 0, data, bytes);
}

static inline void finish(writer *w, const char *path) {
  FILE *f = fopen(path, "wb");
  assert(f);
  const uint32_t version = 3;
  part *parts[] = {&w->settings, &w->tensors, &w->payload};
  fwrite("GGUF", 1, 4, f), fwrite(&version, 4, 1, f);
  fwrite(&w->tensor_count, 8, 1, f), fwrite(&w->setting_count, 8, 1, f);
  for (int i = 0; i < 3; ++i) {
    if (i == 2)
      while (ftell(f) % 32)
        fputc(0, f);
    rewind(parts[i]->f);
    for (int c; (c = fgetc(parts[i]->f)) != EOF;)
      fputc(c, f);
    fclose(parts[i]->f);
  }
  assert(!fclose(f));
}

#endif
