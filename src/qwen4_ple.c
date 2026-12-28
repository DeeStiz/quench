// Qwen4 per-layer embedding (PLE) table reader. See engine.h / ple_layout.h.
#include "engine.h"
#include "checkpoint.h"
#include "gguf.h"
#include "gguf_model.h"
#include "ple_layout.h"
#include "qwen4_config.h"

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

// The oQ export (language_model. prefix, equal row shards and stored hash
// constants), GGUF (the same prefix, one table, constants in the settings) or
// the mlx-lm text export (model. prefix, one table per head, constants rebuilt
// from the config).
static const char *const ple_prefixes[] = {
    "language_model.model.layers.1.ple.ple_embedding.",
    "model.layers.1.ple.ple_embedding.",
};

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

// A stored constant; 1 when the checkpoint does not have it.
static int constants(qd_ple_tables *t, const qd_checkpoint *c, int32_t *by_shard,
                     const char *prefix, const char *name, uint64_t *out,
                     uint32_t count, char *error, size_t size) {
  char key[160];
  snprintf(key, sizeof key, "%s%s", prefix, name);
  const qd_tensor *x = tensor(c, key);
  if (!x)
    return 1;
  if (x->dtype != QD_TYPE_I64 || x->rank != 1 || x->rows != count)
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
  *root = qd_load_model_json(path, 0, &e);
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

// The same constants where a GGUF file has them, among the settings.
static int listed(json_t *config, const char *name, uint64_t *out, uint32_t count) {
  json_t *list = json_object_get(config, name);
  if (json_array_size(list) != count)
    return 0;
  for (uint32_t i = 0; i < count; ++i) {
    json_int_t v = json_integer_value(json_array_get(list, i));
    if (v < 0)
      return 0;
    out[i] = (uint64_t)v;
  }
  return 1;
}

// GGUF's single table of whole rows (128 values on Qwen4, 160 on Qwen4-Exp).
static int whole_rows(qd_ple_tables *t, const qd_checkpoint *c, int32_t *by_shard,
                      const qd_tensor *x, uint32_t head_dim, char *error, size_t size) {
  uint64_t width = x->rows ? x->bytes / x->rows : 0;
  uint64_t q8_row = (uint64_t)(head_dim / 32u) * 34u;
  uint64_t bf16_row = (uint64_t)head_dim * 2u;
  if (x->rank != 2 || x->bytes != width * x->rows ||
      (!(x->dtype == QD_TYPE_GGML + QG_TYPE_Q8_0 && width == q8_row) &&
       !(x->dtype == QD_TYPE_BF16 && width == bf16_row)))
    return fail(error, size, "%s: n-gram rows must be %u values of Q8_0 or BF16", x->name,
                head_dim);
  int fd = shard_fd(t, c, x->shard, by_shard);
  if (fd < 0)
    return fail(error, size, "%s: %s", x->name, strerror(errno));
  for (uint32_t j = 0; j < 3; ++j) {
    t->fds[j] = fd;
    t->starts[j] = j ? 0 : x->offset;
    t->strides[j] = j ? 0 : (uint32_t)width;
  }
  t->shards = 1;
  t->row = (uint32_t)width;
  t->rows[0] = x->rows;
  return 0;
}

int qd_ple_tables_read(const char *directory, qd_ple_tables *t, char *error,
                       size_t size) {
  memset(t, 0, sizeof *t);
  json_t *root;
  json_t *config = text_config(directory, &root, error, size);
  if (!config)
    return -1;
  uint64_t ngram, heads, dim, parts, base = 0, seed = 1234;
  json_t *layers = json_object_get(config, "ple_layer_ids");
  integer(config, "ngram_vocab_size_base", &base);
  integer(config, "seed", &seed); // absent from config.json: the reference's 1234
  int status = integer(config, "eos_token_id", &t->eos) ||
               integer(config, "vocab_size", &t->vocab) ||
               integer(config, "ngram_size", &ngram) ||
               integer(config, "heads_per_ngram", &heads) ||
               integer(config, "ple_embed_dim", &dim) ||
               integer(config, "split_ngram_parts", &parts);
  if (status || t->vocab != VOCAB_IDS || t->eos >= t->vocab ||
      ngram != 3 || heads != 8 || (dim != 2048 && dim != 2560) ||
      json_array_size(layers) != 1 ||
      json_integer_value(json_array_get(layers, 0)) != 2 || !parts ||
      parts > QD_PLE_MAX_SHARDS) {
    json_decref(root);
    return fail(error, size, "unsupported Qwen4 PLE configuration");
  }
  uint32_t head_dim = (uint32_t)(dim / QD_PLE_HEADS);
  int in_config[3] = {listed(config, "layer_multipliers", t->multipliers, 3),
                      listed(config, "ngram_heads_vocab_sizes", t->sizes, 16),
                      listed(config, "ngram_heads_offsets", t->offsets, 16)};
  json_decref(root);
  qd_checkpoint *c = qd_checkpoint_open(directory, error, size);
  if (!c)
    return -1;
  uint32_t shards = qd_checkpoint_shards(c);
  int32_t *by_shard = malloc(shards * sizeof *by_shard);
  // Room for the shards or, in an mlx-lm export, the 16 head tables.
  uint64_t slots = parts > QD_PLE_HEADS ? parts : QD_PLE_HEADS;
  t->shards = (uint32_t)parts;
  t->row = head_dim / 2u + (head_dim / 32u) * 4u;
  t->fds = malloc(3 * slots * sizeof *t->fds);
  t->starts = malloc(3 * slots * sizeof *t->starts);
  t->strides = malloc(3 * slots * sizeof *t->strides);
  t->rows = malloc(slots * sizeof *t->rows);
  t->open_fds = malloc(shards * sizeof *t->open_fds);
  if (!by_shard || !t->fds || !t->starts || !t->strides || !t->rows ||
      !t->open_fds) {
    status = fail(error, size, "out of memory");
    goto done;
  }
  for (uint32_t i = 0; i < shards; ++i)
    by_shard[i] = -1;
  const char *prefix = NULL;
  const qd_tensor *whole = NULL;
  int per_head = 0, exl3 = 0;
  for (size_t i = 0; i < sizeof ple_prefixes / sizeof *ple_prefixes && !prefix; ++i) {
    char key[192];
    snprintf(key, sizeof key, "%sngram_embedding.shards.0.weight", ple_prefixes[i]);
    if (tensor(c, key))
      prefix = ple_prefixes[i];
    snprintf(key, sizeof key, "%sngram_embedding.0.weight", ple_prefixes[i]);
    if (!prefix && tensor(c, key))
      prefix = ple_prefixes[i], per_head = 1;
    snprintf(key, sizeof key, "%sngram_embedding.weight", ple_prefixes[i]);
    if (!prefix && (whole = tensor(c, key)))
      prefix = ple_prefixes[i];
    snprintf(key, sizeof key, "%sngram_embedding.shard_0.trellis", ple_prefixes[i]);
    if (!prefix && tensor(c, key))
      prefix = ple_prefixes[i], exl3 = 1;
  }
  if (!prefix) {
    status = fail(error, size, "no Qwen4 PLE tables in %s", directory);
    goto done;
  }
  uint64_t derived[3][16];
  int have[3];
  have[0] = constants(t, c, by_shard, prefix, exl3 ? "ngram_embedding.layer_multipliers"
                                                   : "layer_multipliers",
                      t->multipliers, 3, error, size);
  have[1] = constants(t, c, by_shard, prefix, exl3 ? "ngram_embedding.head_vocab_sizes"
                                                   : "ngram_heads_vocab_sizes",
                      t->sizes, 16, error, size);
  have[2] = constants(t, c, by_shard, prefix, exl3 ? "ngram_embedding.head_offsets"
                                                   : "ngram_heads_offsets",
                      t->offsets, 16, error, size);
  if (have[0] < 0 || have[1] < 0 || have[2] < 0) {
    status = -1;
    goto done;
  }
  for (uint32_t i = 0; i < 3; ++i)
    have[i] = have[i] && !in_config[i];
  if (have[0] || have[1] || have[2]) {
    if (!per_head) {
      status = fail(error, size, "missing PLE hash table");
      goto done;
    }
    if (qd_ple_derive(base, t->vocab, seed, 0, derived[1], derived[2], derived[0])) {
      status = fail(error, size, "PLE hash constants are missing and the config "
                                 "has no ngram_vocab_size_base");
      goto done;
    }
    if (have[0])
      memcpy(t->multipliers, derived[0], 3 * sizeof *t->multipliers);
    if (have[1])
      memcpy(t->sizes, derived[1], sizeof t->sizes);
    if (have[2])
      memcpy(t->offsets, derived[2], sizeof t->offsets);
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
  if (whole) {
    status = whole_rows(t, c, by_shard, whole, head_dim, error, size);
    if (!status && t->rows[0] < end)
      status = fail(error, size, "PLE tables do not cover the head ranges");
    goto done;
  }
  // EXL3 stores each ring in one contiguous piece. The reader uses the
  // same per-token history and head offsets as the other PLE formats.
  if (exl3) {
    char key[192];
    snprintf(key, sizeof key, "%sngram_embedding.head_bias", prefix);
    const qd_tensor *bias = tensor(c, key);
    if (!bias || bias->rank != 2 || bias->rows != 16 || bias->columns != 128 ||
        bias->dtype != QD_TYPE_F16) {
      status = fail(error, size, "invalid EXL3 PLE bias %s", key);
      goto done;
    }
    uint64_t stop = 0;
    for (uint32_t s = 0; s < parts; ++s) {
      snprintf(key, sizeof key, "%sngram_embedding.shard_%u.trellis", prefix, s);
      const qd_tensor *x = tensor(c, key);
      if (!x || !x->rows || x->rank != 2 || x->dtype != QD_TYPE_I16 ||
          !q4_exl3_ple_bits(x->bytes / x->rows) ||
          (s && x->bytes / x->rows != t->row) || ckd_add(&stop, stop, x->rows)) {
        status = fail(error, size, "invalid EXL3 PLE table %s", key);
        goto done;
      }
      int fd = shard_fd(t, c, x->shard, by_shard);
      if (fd < 0) {
        status = fail(error, size, "%s: %s", key, strerror(errno));
        goto done;
      }
      t->row = (uint32_t)(x->bytes / x->rows);
      t->fds[3 * s] = fd;
      t->starts[3 * s] = x->offset;
      t->strides[3 * s] = t->row;
      t->strides[3 * s + 1] = t->strides[3 * s + 2] = 0;
      t->rows[s] = x->rows;
    }
    if (stop < end)
      status = fail(error, size, "EXL3 PLE tables do not cover the head ranges");
    goto done;
  }
  // Each logical row: head_dim/2 code bytes (4-bit values), then scale and
  // bias bytes per 32 values (oQ) or per 64 values (mlx-lm when head_dim % 64 == 0).
  static const char *const fields[3] = {"weight", "scales", "biases"};
  uint32_t group = per_head && head_dim % 64u == 0 ? 64u : 32u;
  const uint32_t widths[3] = {head_dim / 2u, (head_dim / group) * 2u, (head_dim / group) * 2u};
  if (per_head)
    parts = QD_PLE_HEADS;
  t->shards = (uint32_t)parts;
  uint64_t stop = 0;
  for (uint32_t s = 0; s < parts; ++s) {
    for (uint32_t j = 0; j < 3; ++j) {
      char key[192];
      snprintf(key, sizeof key, per_head ? "%sngram_embedding.%u.%s"
                                         : "%sngram_embedding.shards.%u.%s",
               prefix, s, fields[j]);
      const qd_tensor *x = tensor(c, key);
      if (!x || !x->rows || x->rank != 2 ||
          x->dtype != (j ? QD_TYPE_BF16 : QD_TYPE_U32) ||
          x->bytes / x->rows != widths[j] ||
          (j && x->rows != t->rows[s]) ||
          (per_head && x->rows != t->sizes[s])) {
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
