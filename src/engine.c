// A greedy request in C: tools/native_generate.py's native paths (C prefill,
// then the C decode or MTP loop) with the checkpoint bound and the state
// created in C.
#include "engine.h"

#include "checkpoint.h"
#include "decode_graph.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint32_t copy_limit(const qd_engine_options *o) {
  return o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT;
}

int stage_open(const char *path);
void stage_close(void);

enum { LAYERS = 40, LIMIT = QD_POSITION_LIMIT, MAX_CHUNKS = LIMIT + 1 };

struct qd_engine {
  qd_engine_options options;
  qd_weights *backbone, *mtp;
  qd_ple_tables ple;
  qd_model *model;
  qd_decoder *decoder;
  int opened, used, failed;
  double bind_s, prewarm_s;
  uint32_t prewarm_variants;
  uint32_t *chunks; // MAX_CHUNKS prefill chunk sizes
  double *seconds;  // and their times
  char error[512];
};

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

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
  if (!x || x->bytes != 8ull * count || x->rows != count)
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
  if (json_is_array(v))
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
  if (status || ngram != 3 || heads != 8 || dim != 2048 ||
      json_array_size(layers) != 1 ||
      json_integer_value(json_array_get(layers, 0)) != 2 || !parts ||
      parts > 4096) {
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
  for (uint32_t h = 0, sum = 0; h < 16; sum += (uint32_t)t->sizes[h], ++h)
    if (!t->sizes[h] || t->offsets[h] != sum) {
      status = fail(error, size, "invalid PLE head ranges");
      goto done;
    }
  for (uint32_t i = 0; i < 3; ++i)
    if (t->multipliers[i] && (t->vocab - 1) > (uint64_t)INT64_MAX / t->multipliers[i]) {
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
      if (!x || !x->rows || x->bytes != x->rows * widths[j] ||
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
    stop += t->rows[s];
  }
  if (stop < t->offsets[15] + t->sizes[15])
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

// ---- Engine ---------------------------------------------------------------

static int layer_kinds(const char *directory, uint8_t *kinds, uint32_t *ple_layer,
                       char *error, size_t size) {
  json_t *root;
  json_t *config = text_config(directory, &root, error, size);
  if (!config)
    return -1;
  json_t *types = json_object_get(config, "layer_types");
  json_t *ple = json_object_get(config, "ple_layer_ids");
  int status = json_array_size(types) == LAYERS && json_array_size(ple) == 1 &&
                       json_integer_value(json_array_get(ple, 0)) == 2
                   ? 0
                   : -1;
  for (uint32_t i = 0; !status && i < LAYERS; ++i) {
    const char *kind = json_string_value(json_array_get(types, i));
    if (!kind)
      status = -1;
    else
      kinds[i] = strcmp(kind, "linear_attention") ? 1 : 0;
  }
  json_decref(root);
  *ple_layer = 1;
  return status ? fail(error, size, "unsupported Qwen4 layer configuration") : 0;
}

static int model_error(qd_engine *e, const char *what) {
  return fail(e->error, sizeof e->error, "%s: %s", what, qd_error(e->model));
}

static int decoder_error(qd_engine *e, const char *what) {
  return fail(e->error, sizeof e->error, "%s: %s", what,
              qd_decoder_error(e->decoder));
}

static int setup(qd_engine *e, const char *directory, const char *metallib) {
  const qd_engine_options *o = &e->options;
  char *error = e->error;
  size_t size = sizeof e->error;
  if (!o->capacity || o->depth > 3 || !o->chunk || o->chunk > QD_MAX_CHUNK ||
      (o->batch_verify && !o->depth))
    return fail(error, size, "invalid engine options");
  uint8_t kinds[LAYERS];
  uint32_t ple_layer;
  if (layer_kinds(directory, kinds, &ple_layer, error, size))
    return -1;
  if (stage_open(metallib))
    return fail(error, size, "cannot open the Metal library %s", metallib);
  e->opened = 1;
  double start = now();
  if (!(e->backbone = qd_weights_bind(directory, 0, error, size)) ||
      (o->depth && !(e->mtp = qd_weights_bind(directory, 1, error, size))) ||
      qd_weights_align(e->backbone, ".mlp.shared_expert.down_proj.", error, size) ||
      qd_ple_tables_read(directory, &e->ple, error, size))
    return -1;
  if (o->vocab_limit > e->ple.vocab)
    return fail(error, size, "draft vocabulary beyond the checkpoint's");
  if (!(e->model = qd_model_new(o->capacity, LAYERS, kinds, ple_layer)))
    return fail(error, size, "invalid capacity %u", o->capacity);
  if (qd_model_bind_weights(e->model, e->backbone) ||
      (e->mtp && qd_model_bind_weights(e->model, e->mtp)))
    return model_error(e, "bind weights");
  if (qd_model_max_rows(e->model, o->chunk))
    return model_error(e, "chunk");
  qd_model_scratch_limit(e->model, o->scratch_limit ? o->scratch_limit
                                                     : QD_ENGINE_SCRATCH_LIMIT);
  qd_model_own_state(e->model, o->depth && o->batch_verify);
  if (qd_prepare(e->model))
    return model_error(e, "prepare");
  if (!(e->decoder = qd_decoder_new(e->model)))
    return fail(error, size, "cannot create the decoder");
  const qd_ple_tables *t = &e->ple;
  if (qd_decoder_ple(e->decoder, t->eos, t->multipliers, t->sizes, t->offsets,
                     t->shards, t->fds, t->starts, t->strides, t->rows))
    return decoder_error(e, "PLE tables");
  uint32_t limit = o->vocab_limit ? o->vocab_limit : (uint32_t)t->vocab;
  if (o->depth && qd_decoder_mtp(e->decoder, o->depth, limit, 0, o->batch_verify))
    return decoder_error(e, "MTP");
  qd_decoder_overlap(e->decoder, o->overlap);
  qd_decoder_prime_parts(e->decoder, o->prime_parts);
  if (o->copy_gram && (!o->depth || !o->batch_verify))
    return fail(error, size, "copy drafts require MTP with batched verification");
  if (o->copy_gram && qd_decoder_copy(e->decoder, o->copy_gram, copy_limit(o), NULL, 0,
                                       o->capacity + 1))
    return decoder_error(e, "copy drafts");
  if (o->variant_limit &&
      qd_decoder_variant_limit(e->decoder, o->variant_limit))
    return decoder_error(e, "variant limit");
  e->bind_s = now() - start;
  if (o->prewarm) {
    start = now();
    if (qd_decoder_prewarm(e->decoder, o->depth, o->depth ? limit : 0,
                           o->batch_verify))
      return decoder_error(e, "prewarm");
    e->prewarm_s = now() - start;
    e->prewarm_variants = qd_decoder_variants(e->decoder);
  }
  return 0;
}

qd_engine *qd_engine_open(const char *directory, const char *metallib,
                          const qd_engine_options *options, char *error,
                          size_t error_size) {
  qd_engine *e = calloc(1, sizeof *e);
  if (e && (!(e->chunks = malloc(MAX_CHUNKS * sizeof *e->chunks)) ||
            !(e->seconds = malloc(MAX_CHUNKS * sizeof *e->seconds)))) {
    free(e->chunks);
    free(e);
    e = NULL;
  }
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (setup(e, directory, metallib)) {
    fail(error, error_size, "%s", e->error);
    qd_engine_close(e);
    return NULL;
  }
  return e;
}

int qd_engine_generate(qd_engine *e, const uint32_t *ids, uint32_t count,
                       uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  const qd_engine_options *o = &e->options;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  if (!count || !tokens || count + tokens - 1 > LIMIT ||
      count + tokens - 1 > o->capacity)
    return fail(e->error, sizeof e->error,
                "the request must stay below position %u and within the "
                "capacity",
                LIMIT);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->ple.vocab)
      return fail(e->error, sizeof e->error, "token ID outside the vocabulary");
  // tools/prompt_chunks.py.
  uint32_t *chunks = e->chunks, n = 0,
           stop = count - (o->reserve_last ? 1 : 0);
  for (uint32_t i = 0; i < stop; i += o->chunk)
    chunks[n++] = stop - i < o->chunk ? stop - i : o->chunk;
  if (o->reserve_last)
    chunks[n++] = 1;
  r->chunks = n;
  uint32_t limit = o->vocab_limit ? o->vocab_limit : (uint32_t)e->ple.vocab;
  // Later requests start from zeroed state, as the first did, and an empty
  // draft-head cache.
  e->failed = 1; // until the request completes
  if (e->used) {
    double reset = now();
    if (qd_model_reset_state(e->model))
      return model_error(e, "reset");
    if (o->depth &&
        qd_decoder_mtp(e->decoder, o->depth, limit, 0, o->batch_verify))
      return decoder_error(e, "MTP");
    r->reset_s = now() - reset;
  }
  e->used = 1;
  double *seconds = e->seconds;
  uint16_t hidden[8192];
  double start = now();
  qd_decoder *d = e->decoder;
  if (qd_decoder_start(d, 0, 0, (uint32_t)e->ple.eos, (uint32_t)e->ple.eos) ||
      qd_decoder_prefill(d, ids, count, chunks, n, &out[0], hidden, seconds))
    return decoder_error(e, "prefill");
  double first = now();
  r->first_id_s = first - start;
  double gpu = qd_decoder_gpu_seconds(d);
  uint32_t overlapped = qd_decoder_overlapped(d);
  if (o->depth) {
    uint32_t *drafts = malloc((size_t)tokens * o->depth * sizeof *drafts);
    uint32_t stats[5];
    int status = !drafts ||
                 qd_decoder_mtp(d, o->depth, limit, qd_decoder_head_offset(d),
                                o->batch_verify) ||
                 qd_decoder_copy(d, o->copy_gram, copy_limit(o), ids, count,
                                 count + tokens) ||
                 qd_decoder_speculate(d, out[0], hidden, tokens, out, drafts, stats);
    free(drafts);
    if (status)
      return decoder_error(e, "speculate");
    memcpy(r->mtp, stats, sizeof r->mtp);
    qd_decoder_copy_stats(d, r->copy);
  } else if (tokens > 1) {
    double *steps = malloc((tokens - 1) * sizeof *steps);
    int status = !steps || qd_decoder_run(d, out[0], tokens - 1, out + 1, steps);
    free(steps);
    if (status)
      return decoder_error(e, "decode");
  }
  r->decode_wall_s = now() - first;
  r->decode_gpu_s = qd_decoder_gpu_seconds(d) - gpu;
  r->overlapped = qd_decoder_overlapped(d) - overlapped;
  r->variants = qd_decoder_variants(d);
  r->evictions = qd_decoder_evictions(d);
  r->scratch_bytes = qd_model_scratch_bytes(e->model);
  r->chunk_seconds = seconds;
  e->failed = 0;
  return 0;
}

const char *qd_engine_error(const qd_engine *e) { return e->error; }

void qd_engine_close(qd_engine *e) {
  if (!e)
    return;
  qd_decoder_free(e->decoder);
  qd_model_free(e->model);
  qd_weights_free(e->mtp);
  qd_weights_free(e->backbone);
  qd_ple_tables_free(&e->ple);
  if (e->opened)
    stage_close();
  free(e->chunks);
  free(e->seconds);
  free(e);
}
