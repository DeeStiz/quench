// Qwen4 per-layer embedding (PLE) table reader. See engine.h / ple_layout.h.
#include "engine.h"
#include "checkpoint.h"
#include "ple_layout.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { VOCAB_IDS = 248320 };

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  if (size)
    vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

// ---- PLE tables -----------------------------------------------------------

#define PLE "language_model.model.layers.1.ple.ple_embedding."

static const qd_tensor *tensor(const qd_checkpoint *c, const char *name) {
  for (uint32_t i = 0, n = qd_checkpoint_count(c); i < n; ++i)
    if (!strcmp(qd_checkpoint_tensor(c, i)->name, name))
      return qd_checkpoint_tensor(c, i);
  return NULL;
}

static int read_at(int fd, void *data, size_t size, uint64_t offset) {
  for (size_t done = 0; done < size;) {
    ssize_t n = pread(fd, (char *)data + done, size - done, (off_t)(offset + done));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    done += (size_t)n;
  }
  return 0;
}

// A shard file opened once and kept for the decoder's row reads.
static int shard_fd(qd_ple_tables *t, const qd_checkpoint *c, uint32_t shard,
                    int32_t *by_shard) {
  if (by_shard[shard] >= 0)
    return by_shard[shard];
  int fd = openat(qd_checkpoint_directory(c), qd_checkpoint_shard(c, shard),
                  O_RDONLY);
  if (fd < 0)
    return -1;
  t->open_fds[t->open_count++] = fd;
  return by_shard[shard] = fd;
}

static int constants(qd_ple_tables *t, const qd_checkpoint *c, int32_t *by_shard,
                     const char *name, uint64_t *out, uint32_t count,
                     char *error, size_t size) {
  char key[160];
  snprintf(key, sizeof key, PLE "%s", name);
  const qd_tensor *x = tensor(c, key);
  if (!x || x->dtype != QD_TYPE_I64 || x->rank != 1 || x->rows != count)
    return fail(error, size, "invalid PLE hash table %s", name);
  int fd = shard_fd(t, c, x->shard, by_shard);
  int64_t values[16];
  if (fd < 0 || read_at(fd, values, 8 * count, x->offset))
    return fail(error, size, "cannot read %s: %s", key, strerror(errno));
  for (uint32_t i = 0; i < count; ++i) {
    if (values[i] < 0)
      return fail(error, size, "negative PLE constant in %s", name);
    out[i] = (uint64_t)values[i];
  }
  return 0;
}

static json_t *text_config(const char *directory, json_t **root, char *error,
                           size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t e;
  *root = json_load_file(path, 0, &e);
  if (!*root) {
    fail(error, size, "%s: %s", path, e.text);
    return NULL;
  }
  json_t *text = json_object_get(*root, "text_config");
  return json_is_object(text) ? text : *root;
}

static int integer(json_t *config, const char *key, uint64_t *out) {
  json_t *v = json_object_get(config, key);
  if (!strcmp(key, "eos_token_id") && json_is_array(v))
    v = json_array_get(v, 0);
  if (!json_is_integer(v) || json_integer_value(v) < 0)
    return -1;
  *out = (uint64_t)json_integer_value(v);
  return 0;
}

int qd_ple_tables_read(const char *directory, qd_ple_tables *t, char *error,
                       size_t size) {
  memset(t, 0, sizeof *t);
  json_t *root;
  json_t *config = text_config(directory, &root, error, size);
  if (!config)
    return -1;
  uint64_t ngram, heads, dim, parts;
  json_t *layers = json_object_get(config, "ple_layer_ids");
  int status = integer(config, "eos_token_id", &t->eos) ||
               integer(config, "vocab_size", &t->vocab) ||
               integer(config, "ngram_size", &ngram) ||
               integer(config, "heads_per_ngram", &heads) ||
               integer(config, "ple_embed_dim", &dim) ||
               integer(config, "split_ngram_parts", &parts);
  if (status || t->vocab != VOCAB_IDS || t->eos >= t->vocab ||
      ngram != 3 || heads != 8 || dim != 2048 ||
      json_array_size(layers) != 1 ||
      json_integer_value(json_array_get(layers, 0)) != 2 || !parts ||
      parts > QD_PLE_MAX_SHARDS) {
    json_decref(root);
    return fail(error, size, "unsupported Qwen4 PLE configuration");
  }
  json_decref(root);
  qd_checkpoint *c = qd_checkpoint_open(directory, error, size);
  if (!c)
    return -1;
  uint32_t shards = qd_checkpoint_shards(c);
  int32_t *by_shard = malloc(shards * sizeof *by_shard);
  t->shards = (uint32_t)parts;
  t->fds = malloc(3 * parts * sizeof *t->fds);
  t->starts = malloc(3 * parts * sizeof *t->starts);
  t->strides = malloc(3 * parts * sizeof *t->strides);
  t->rows = malloc(parts * sizeof *t->rows);
  t->open_fds = malloc(shards * sizeof *t->open_fds);
  if (!by_shard || !t->fds || !t->starts || !t->strides || !t->rows ||
      !t->open_fds) {
    status = fail(error, size, "out of memory");
    goto done;
  }
  for (uint32_t i = 0; i < shards; ++i)
    by_shard[i] = -1;
  if (constants(t, c, by_shard, "layer_multipliers", t->multipliers, 3, error, size) ||
      constants(t, c, by_shard, "ngram_heads_vocab_sizes", t->sizes, 16, error, size) ||
      constants(t, c, by_shard, "ngram_heads_offsets", t->offsets, 16, error, size)) {
    status = -1;
    goto done;
  }
  uint64_t end = qd_ple_end(t->sizes, t->offsets);
  if (!end) {
    status = fail(error, size, "invalid PLE head ranges");
    goto done;
  }
  if (!qd_ple_multipliers_valid(t->multipliers, t->vocab)) {
    status = fail(error, size, "invalid PLE hash multipliers");
    goto done;
  }
  // Each logical row: 64 code bytes, 8 scale bytes and 8 bias bytes.
  static const char *const fields[3] = {"weight", "scales", "biases"};
  static const uint32_t widths[3] = {64, 8, 8};
  uint64_t stop = 0;
  for (uint32_t s = 0; s < parts; ++s) {
    for (uint32_t j = 0; j < 3; ++j) {
      char key[192];
      snprintf(key, sizeof key, PLE "ngram_embedding.shards.%u.%s", s, fields[j]);
      const qd_tensor *x = tensor(c, key);
      if (!x || !x->rows || x->rank != 2 ||
          x->dtype != (j ? QD_TYPE_BF16 : QD_TYPE_U32) ||
          x->bytes / x->rows != widths[j] ||
          (j && x->rows != t->rows[s])) {
        status = fail(error, size, "invalid packed PLE table %s", key);
        goto done;
      }
      int fd = shard_fd(t, c, x->shard, by_shard);
      if (fd < 0) {
        status = fail(error, size, "%s: %s", key, strerror(errno));
        goto done;
      }
      t->fds[3 * s + j] = fd;
      t->starts[3 * s + j] = x->offset;
      t->strides[3 * s + j] = widths[j];
      t->rows[s] = x->rows;
    }
    if (ckd_add(&stop, stop, t->rows[s])) {
      status = fail(error, size, "overflow in PLE table lengths");
      goto done;
    }
  }
  if (stop < end)
    status = fail(error, size, "PLE tables do not cover the head ranges");
done:
  free(by_shard);
  qd_checkpoint_close(c);
  if (status)
    qd_ple_tables_free(t);
  return status;
}

void qd_ple_tables_free(qd_ple_tables *t) {
  for (uint32_t i = 0; i < t->open_count; ++i)
    close(t->open_fds[i]);
  free(t->fds);
  free(t->starts);
  free(t->strides);
  free(t->rows);
  free(t->open_fds);
  memset(t, 0, sizeof *t);
}
