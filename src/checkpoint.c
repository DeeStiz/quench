// Safetensors checkpoint index; see checkpoint.h. All payloads stay on disk.
#include "checkpoint.h"
#include "exl3_banks.h"
#include "gguf.h"
#include "gguf_model.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <jansson.h>

struct qd_checkpoint {
  int directory;
  char **shards;
  uint32_t shard_count;
  qd_tensor *tensors;
  uint32_t count, capacity;
  uint64_t payload[QD_COMPONENTS], disk_bytes;
};

typedef struct {
  char *error;
  size_t size;
  int draft;
  int consolidated; // Mistral consolidated names (consolidated.safetensors.index.json)
} context;

static int bad(context *x, const char *format, ...) {
  if (x->size && !x->error[0]) {
    va_list args;
    va_start(args, format);
    vsnprintf(x->error, x->size, format, args);
    va_end(args);
  }
  return -1;
}

static int open_file(context *x, int directory, const char *name,
                     uint64_t *size) {
  int fd = openat(directory, name, O_RDONLY | O_NONBLOCK);
  if (fd < 0)
    return bad(x, "%s: %s", name, strerror(errno));
  struct stat st;
  if (fstat(fd, &st) < 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    close(fd);
    return bad(x, "%s: expected regular file", name);
  }
  *size = (uint64_t)st.st_size;
  return fd;
}

static int read_exact(context *x, int fd, void *buffer, size_t size,
                      const char *name) {
  char *p = buffer;
  while (size) {
    ssize_t n = read(fd, p, size);
    if (n < 0 && errno == EINTR)
      continue;
    if (n < 0)
      return bad(x, "read %s: %s", name, strerror(errno));
    if (n == 0)
      return bad(x, "%s: unexpected end of file", name);
    size -= (size_t)n;
    p += n;
  }
  return 0;
}

static json_t *read_object(context *x, int fd, uint64_t size,
                           const char *name) {
  // The safetensors limit also bounds the local index parser.
  if (!size || size > 100000000) {
    bad(x, "%s: invalid metadata length", name);
    return NULL;
  }
  char *bytes = malloc((size_t)size);
  if (!bytes) {
    bad(x, "out of memory reading %s", name);
    return NULL;
  }
  if (read_exact(x, fd, bytes, (size_t)size, name)) {
    free(bytes);
    return NULL;
  }
  json_error_t error;
  json_t *obj = json_loadb(bytes, (size_t)size, JSON_REJECT_DUPLICATES, &error);
  free(bytes);
  if (!obj) {
    bad(x, "%s: %s", name, error.text);
    return NULL;
  }
  if (!json_is_object(obj)) {
    json_decref(obj);
    bad(x, "%s: expected JSON object", name);
    return NULL;
  }
  return obj;
}

static const char *string_value(context *x, json_t *obj, const char *where) {
  if (!json_is_string(obj)) {
    bad(x, "%s: expected string", where);
    return NULL;
  }
  const char *s = json_string_value(obj);
  if (strlen(s) != (size_t)json_string_length(obj)) {
    bad(x, "%s: embedded NUL", where);
    return NULL;
  }
  return s;
}

static int unsigned_value(context *x, json_t *obj, const char *where,
                          uint64_t *out) {
  if (!json_is_integer(obj) || json_integer_value(obj) < 0)
    return bad(x, "%s: expected nonnegative integer", where);
  *out = (uint64_t)json_integer_value(obj);
  return 0;
}

// Mistral consolidated names (docs/nemochonk.md): the trunk is unprefixed,
// the MTP head is mtp_*, and the Pixtral-style encoder, merger and adapter
// sit beside it.
static int classify_consolidated(context *x, const char *name) {
  if (!strncmp(name, "mtp_", 4))
    return QD_MTP;
  if (!strncmp(name, "vision_encoder.", 15) || !strncmp(name, "patch_merger.", 13) ||
      !strncmp(name, "pre_mm_projector_norm.", 22) ||
      !strncmp(name, "vision_language_adapter.", 24))
    return QD_VISION;
  // A converted checkpoint (quench_nemochonk.json) keeps these prefixes; its
  // packed embedding and head add .scales and .biases beside .weight.
  if (!strncmp(name, "layers.", 7) || !strncmp(name, "tok_embeddings.", 15) ||
      !strcmp(name, "norm.weight") || !strncmp(name, "output.", 7) ||
      !strncmp(name, "wide_residual_readout.", 22))
    return QD_BACKBONE;
  return bad(x, "%s: unknown tensor namespace", name);
}

// Qwen4 n-gram tables: the oQ export's equal row shards (shards.N), the
// mlx-lm export's one table per head (ngram_embedding.N) or GGUF's single one.
static int ngram_table(const char *name) {
  const char *at = strstr(name, ".ple_embedding.ngram_embedding.");
  if (!at)
    return 0;
  at += sizeof ".ple_embedding.ngram_embedding." - 1;
  return !strncmp(at, "shards.", 7) || (*at >= '0' && *at <= '9') || !strcmp(at, "weight");
}

static int classify(context *x, const char *name) {
  if (x->draft)
    return QD_BACKBONE;
  if (x->consolidated)
    return classify_consolidated(x, name);
  if (!strncmp(name, "language_model.", sizeof "language_model." - 1))
    return ngram_table(name) ? QD_PLE : QD_BACKBONE;
  if (!strncmp(name, "mtp.", 4))
    return QD_MTP;
  // Qwen towers, Unified Gemma projections and Glimmer's vision modules (in
  // MLX conversions without the leading model.) live outside the text backbone.
  if (!strncmp(name, "model.visual.", 13) ||
      !strncmp(name, "model.vision_tower.", 19) ||
      !strncmp(name, "model.vision_adapter.", 21) ||
      !strncmp(name, "model.vision_projection.", 24) ||
      !strncmp(name, "vision_tower.", 13) || !strncmp(name, "vision_embedder.", 16) ||
      !strncmp(name, "vision_adapter.", 15) || !strncmp(name, "vision_projection.", 18) ||
      !strncmp(name, "vision_model.", 13) || !strncmp(name, "radio_model.", 12) ||
      !strncmp(name, "vision_projector.", 17) ||
      !strncmp(name, "embed_vision.", 13) || !strncmp(name, "multi_modal_projector.", 22) ||
      !strncmp(name, "model.multi_modal_projector.", 28))
    return QD_VISION;
  if (!strncmp(name, "embed_audio.", 12) || !strncmp(name, "audio_encoder.", 14) ||
      !strncmp(name, "audio_tower.", 12) || !strncmp(name, "audio_model.", 12) ||
      !strncmp(name, "audio_projector.", 16))
    return QD_AUDIO;
  if (!strcmp(name, "model.embed_tokens.trellis"))
    return bad(x, "EXL3 embeddings must be F16 or BF16");
  // Qwen4 mlx-lm exports put per-head PLE tables under model.layers.
  if (!strncmp(name, "model.layers.", 13) && ngram_table(name))
    return QD_PLE;
  // Nemotron-H (mlx-lm nemotron_h layout): trunk under backbone., head apart.
  if (!strncmp(name, "backbone.", 9) || !strncmp(name, "lm_head.", 8) ||
      !strncmp(name, "model.language_model.", 21) ||
      !strncmp(name, "model.layers.", 13) ||
      !strncmp(name, "model.hyper_connection_mixer.", sizeof "model.hyper_connection_mixer." - 1) ||
      !strcmp(name, "model.embed_tokens.biases") || !strcmp(name, "model.embed_tokens.scales") ||
      !strcmp(name, "model.embed_tokens.weight") || !strcmp(name, "model.norm.weight"))
    return QD_BACKBONE;
  // Dory2.0: what starts, repeats and ends its loops.
  if (!strncmp(name, "model.loop_", 11) || !strncmp(name, "model.state_update.", 19) ||
      !strcmp(name, "model.norm_f.weight"))
    return QD_BACKBONE;
  // Qwen3-TTS: talker and code predictor, speaker encoder, and the 12 Hz
  // codec in speech_tokenizer/ (docs/qwen3-tts.md).
  if (!strncmp(name, "talker.", 7))
    return QD_BACKBONE;
  if (!strncmp(name, "speaker_encoder.", 16) || !strncmp(name, "decoder.", 8) ||
      !strncmp(name, "encoder.", 8))
    return QD_AUDIO;
  return bad(x, "%s: unknown tensor namespace", name);
}

typedef struct {
  uint64_t begin, end, rows;
} span;

static int tensor_span(context *x, const char *name, const json_t *tensor,
                       uint64_t payload, span *out) {
  const char *dtype = string_value(x, json_object_get(tensor, "dtype"), name);
  if (!dtype)
    return -1;
  uint64_t bytes;
  if (!strcmp(dtype, "U8") || !strcmp(dtype, "I8") || !strcmp(dtype, "F8_E4M3"))
    bytes = 1;
  else if (!strcmp(dtype, "BF16") || !strcmp(dtype, "F16") || !strcmp(dtype, "I16"))
    bytes = 2;
  else if (!strcmp(dtype, "U32") || !strcmp(dtype, "F32") || !strcmp(dtype, "I32"))
    bytes = 4;
  else if (!strcmp(dtype, "I64") || !strcmp(dtype, "U64"))
    bytes = 8;
  else
    return bad(x, "%s: unsupported tensor dtype %s", name, dtype);
  json_t *shape = json_object_get(tensor, "shape");
  if (!json_is_array(shape))
    return bad(x, "%s: invalid shape", name);
  out->rows = 1;
  for (size_t i = 0; i < json_array_size(shape); ++i) {
    uint64_t dim;
    if (unsigned_value(x, json_array_get(shape, i), name, &dim))
      return -1;
    if (!i)
      out->rows = dim;
    if (ckd_mul(&bytes, bytes, dim))
      return bad(x, "%s: shape overflow", name);
  }
  json_t *range = json_object_get(tensor, "data_offsets");
  if (!json_is_array(range) || json_array_size(range) != 2)
    return bad(x, "%s: invalid data_offsets", name);
  if (unsigned_value(x, json_array_get(range, 0), name, &out->begin) ||
      unsigned_value(x, json_array_get(range, 1), name, &out->end))
    return -1;
  if (out->end > payload || out->end < out->begin ||
      out->end - out->begin != bytes)
    return bad(x, "%s: payload range disagrees with file bounds or shape", name);
  return 0;
}

int qd_draft_range(const char *name, const json_t *tensor, uint64_t payload,
                   uint64_t *begin, uint64_t *end, char *error, size_t size) {
  context x = {.error = error, .size = size};
  if (size)
    error[0] = 0;
  span s;
  if (tensor_span(&x, name, tensor, payload, &s))
    return -1;
  if (strcmp(json_string_value(json_object_get(tensor, "dtype")), "BF16") ||
      s.begin == s.end)
    return bad(&x, "%s: expected a nonempty BF16 tensor", name);
  *begin = s.begin;
  *end = s.end;
  return 0;
}

// An omitted trailing dimension means a lower rank. The byte count alone
// cannot distinguish a projection from its transpose.
static int draft_shape(const json_t *tensor, uint32_t rows,
                       uint32_t columns, uint32_t depth) {
  json_t *dims = json_object_get(tensor, "shape");
  size_t n = depth ? 3 : columns ? 2 : 1;
  return json_array_size(dims) == n &&
         json_integer_value(json_array_get(dims, 0)) == rows &&
         (!columns || json_integer_value(json_array_get(dims, 1)) == columns) &&
         (!depth || json_integer_value(json_array_get(dims, 2)) == depth);
}

// Layer names carry the same layout at every layer number. Unknown extra
// tensors still go through the common payload and dtype checks.
int qd_matches_draft_layout(const qd_draft_layout *layouts, const char *name,
                            const json_t *tensor) {
  if (!strncmp(name, "layers.", 7)) {
    const char *suffix = strchr(name + 7, '.');
    if (suffix)
      name = suffix + 1;
  }
  for (const qd_draft_layout *l = layouts; l->name; ++l)
    if (!strcmp(name, l->name))
      return draft_shape(tensor, l->rows, l->columns, l->depth);
  return 1;
}

static int order_spans(const void *a, const void *b) {
  const span *p = a, *q = b;
  if (p->begin != q->begin)
    return p->begin < q->begin ? -1 : 1;
  return (p->end > q->end) - (p->end < q->end);
}

static int add_tensor(context *x, qd_checkpoint *c, const char *name,
                      uint32_t shard, uint64_t offset, uint64_t bytes,
                      uint64_t rows, int component, const json_t *tensor) {
  if (c->count == c->capacity) {
    uint32_t capacity = c->capacity ? 2 * c->capacity : 1024;
    qd_tensor *grown = realloc(c->tensors, capacity * sizeof *grown);
    if (!grown)
      return bad(x, "out of memory indexing tensors");
    c->tensors = grown;
    c->capacity = capacity;
  }
  char *copy = strdup(name);
  if (!copy)
    return bad(x, "out of memory indexing tensors");
  const char *dtype = json_string_value(json_object_get(tensor, "dtype"));
  uint8_t type = !strcmp(dtype, "BF16") ? QD_TYPE_BF16
                 : !strcmp(dtype, "F16") ? QD_TYPE_F16
                 : !strcmp(dtype, "I16") ? QD_TYPE_I16
                 : !strcmp(dtype, "I32") ? QD_TYPE_I32
                 : !strcmp(dtype, "I64") ? QD_TYPE_I64
                 : !strcmp(dtype, "U32") ? QD_TYPE_U32
                 : !strcmp(dtype, "F32") ? QD_TYPE_F32
                 : !strcmp(dtype, "U8") ? QD_TYPE_U8
                 : !strcmp(dtype, "F8_E4M3") ? QD_TYPE_E4M3
                                         : QD_TYPE_OTHER;
  const json_t *shape = json_object_get(tensor, "shape");
  uint32_t rank = (uint32_t)json_array_size(shape);
  uint64_t columns = (uint64_t)json_integer_value(json_array_get(shape, 1));
  if (!strcmp(name, "model.visual.patch_embed.proj.weight") &&
      (rank != 5 || columns != 3 ||
       json_integer_value(json_array_get(shape, 2)) != 2 ||
       json_integer_value(json_array_get(shape, 3)) != 16 ||
       json_integer_value(json_array_get(shape, 4)) != 16)) {
    free(copy);
    return bad(x, "%s: expected [out,3,2,16,16]", name);
  }
  c->tensors[c->count++] = (qd_tensor){copy, shard, offset, bytes, rows, columns,
                                       rank, (uint8_t)component, type, 0, NULL};
  return 0;
}

// Qwen3 and Qwen3.5 use plain embeddings and no PLE. Check for their
// routed trellises in either a complete single shard or the full file map.
static int text_banks(context *x, qd_checkpoint *c, const json_t *fields) {
  if (json_object_get(fields, "model.layers.0.mlp.experts.0.gate_proj.trellis"))
    return qd_exl3_banks(c->tensors, &c->count, QD_EXL3_Q3, x->error, x->size);
  if (json_object_get(fields, "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis"))
    return qd_exl3_banks(c->tensors, &c->count, QD_EXL3_Q35, x->error, x->size);
  return 0;
}

static int read_shard(context *x, qd_checkpoint *c, uint32_t shard,
                      json_t *map) {
  const char *name = c->shards[shard];
  uint64_t size;
  int fd = open_file(x, c->directory, name, &size);
  if (fd < 0)
    return -1;
  unsigned char prefix[8];
  if (size < sizeof prefix) {
    close(fd);
    return bad(x, "%s: truncated length prefix", name);
  }
  if (read_exact(x, fd, prefix, sizeof prefix, name)) {
    close(fd);
    return -1;
  }
  uint64_t header_size = 0;
  for (unsigned i = 0; i < 8; ++i)
    header_size |= (uint64_t)prefix[i] << (i * 8);
  if (header_size > size - sizeof prefix) {
    close(fd);
    return bad(x, "%s: truncated header", name);
  }
  json_t *header = read_object(x, fd, header_size, name);
  close(fd);
  if (!header)
    return -1;
  uint64_t payload = size - sizeof prefix - header_size;
  size_t capacity = json_object_size(header);
  span *spans = calloc(capacity ? capacity : 1, sizeof *spans);
  int status = spans ? 0 : bad(x, "out of memory indexing %s", name);
  size_t count = 0;
  const char *key;
  json_t *value;
  json_object_foreach(header, key, value) {
    if (status)
      break;
    if (!strcmp(key, "__metadata__"))
      continue;
    // Converters may index alignment gaps as __pad__.<n> tensors
    // (docs/nemochonk.md#converted-checkpoint). They hold no weights and are
    // not in the index's weight map, but they tile the payload like any
    // tensor, so the gap check below still sees every byte accounted for.
    if (!strncmp(key, "__pad__.", 8)) {
      span s;
      if (tensor_span(x, key, value, payload, &s)) {
        status = -1;
        break;
      }
      spans[count++] = s;
      continue;
    }
    const char *assigned = map ? string_value(x, json_object_get(map, key), key) : name;
    if (!assigned) {
      status = -1;
      break;
    }
    if (strcmp(assigned, name)) {
      status = bad(x, "%s: wrong shard for %s", name, key);
      break;
    }
    span s;
    int part = classify(x, key);
    if (part < 0 || tensor_span(x, key, value, payload, &s)) {
      status = -1;
      break;
    }
    spans[count++] = s;
    uint64_t *total = &c->payload[part];
    if (ckd_add(total, *total, s.end - s.begin)) {
      status = bad(x, "payload total overflow");
      break;
    }
    status = add_tensor(x, c, key, shard, 8 + header_size + s.begin,
                        s.end - s.begin, s.rows, part, value);
  }
  if (!status) {
    qsort(spans, count, sizeof *spans, order_spans);
    uint64_t end = 0;
    for (size_t i = 0; i < count && !status; ++i) {
      if (spans[i].begin != end)
        status = bad(x, "%s: gap or overlap in tensor ranges", name);
      end = spans[i].end;
    }
    if (!status && end != payload)
      status = bad(x, "%s: unindexed trailing data", name);
    if (!status && ckd_add(&c->disk_bytes, c->disk_bytes, size))
      status = bad(x, "disk size overflow");
  }
  free(spans);
  if (!status && !map && !x->draft && c->shard_count == 1)
    status = text_banks(x, c, header);
  json_decref(header);
  return status;
}

static int index_shards(context *x, qd_checkpoint *c, json_t *map) {
  json_t *files = json_object();
  if (!files)
    return bad(x, "out of memory reading index");
  int status = 0;
  const char *key;
  json_t *value;
  json_object_foreach(map, key, value) {
    const char *name = string_value(x, value, key);
    if (!name) {
      status = -1;
      break;
    }
    if (!*name || strchr(name, '/') || !strcmp(name, ".") || !strcmp(name, "..")) {
      status = bad(x, "%s: shard must be a filename", key);
      break;
    }
    if (json_object_set_new(files, name, json_true()) < 0) {
      status = bad(x, "out of memory indexing shards");
      break;
    }
  }
  size_t n = json_object_size(files);
  if (!status) {
    c->shards = calloc(n + 1, sizeof *c->shards);
    if (!c->shards)
      status = bad(x, "out of memory indexing shards");
  }
  json_object_foreach(files, key, value) {
    if (status)
      break;
    char *copy = strdup(key);
    if (!copy) {
      status = bad(x, "out of memory indexing shards");
      break;
    }
    c->shards[c->shard_count++] = copy;
  }
  json_decref(files);
  for (uint32_t i = 0; i < c->shard_count && !status; ++i)
    status = read_shard(x, c, i, map);
  if (!status && c->count != json_object_size(map))
    status = bad(x, "missing indexed tensors");
  // The Qwen4 EXL3 index omits the separately published PLE tables. Only
  // accept the n-gram namespace from that file, after checking the full map.
  if (!status && !x->draft && json_object_get(map, "model.language_model.embed_tokens.signs") &&
      json_object_get(map, "model.language_model.embed_tokens.trellis")) {
    const char *file = "ngram_embedding.safetensors";
    const char *prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    uint32_t first = c->count;
    if (!json_object_get(map, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis")) {
      uint32_t shard = c->shard_count;
      if (!(c->shards[shard] = strdup(file)))
        return bad(x, "out of memory indexing %s", file);
      ++c->shard_count;
      if (read_shard(x, c, shard, NULL))
        return -1;
    }
    for (uint32_t i = 0; i < c->count; ++i) {
      qd_tensor *t = &c->tensors[i];
      if (strncmp(t->name, prefix, strlen(prefix))) {
        if (i >= first)
          return bad(x, "%s: unexpected sidecar tensor %s", file, t->name);
        continue;
      }
      if (!strncmp(t->name + strlen(prefix), "shard_", 6)) {
        c->payload[t->component] -= t->bytes;
        t->component = QD_PLE;
        c->payload[QD_PLE] += t->bytes;
      }
    }
    status = qd_exl3_banks(c->tensors, &c->count, QD_EXL3_Q4, x->error, x->size);
  } else if (!status && !x->draft) {
    status = text_banks(x, c, map);
  }
  return status;
}

static int read_gguf(context *x, qd_checkpoint *c, const char *directory) {
  qd_gguf_listing l;
  int status = qd_gguf_list(directory, &l, x->error, x->size);
  c->shards = l.files, c->shard_count = l.file_count;
  c->tensors = l.tensors, c->count = c->capacity = l.count;
  c->disk_bytes = l.file_bytes;
  x->consolidated = l.consolidated;
  for (uint32_t i = 0; i < c->count && !status; ++i) {
    qd_tensor *t = &c->tensors[i];
    int part = classify(x, t->name);
    if (part < 0)
      return -1;
    t->component = (uint8_t)part;
    c->payload[part] += t->bytes;
  }
  return status;
}

static qd_checkpoint *open_index(const char *directory, char *error,
                                 size_t error_size, int draft) {
  context x = {.error = error, .size = error_size, .draft = draft};
  if (error_size)
    error[0] = 0;
  qd_checkpoint *c = calloc(1, sizeof *c);
  if (!c) {
    bad(&x, "out of memory");
    return NULL;
  }
  c->directory = open(directory, O_RDONLY | O_DIRECTORY);
  if (c->directory < 0) {
    bad(&x, "%s: %s", directory, strerror(errno));
    qd_checkpoint_close(c);
    return NULL;
  }
  const char *index_name = "model.safetensors.index.json";
  uint64_t index_size;
  // Hugging Face omits the index for a single shard. Never ignore an
  // existing index, even if it is unreadable or malformed. A Mistral
  // consolidated checkpoint has consolidated.safetensors.index.json instead.
  struct stat st;
  if (fstatat(c->directory, index_name, &st, AT_SYMLINK_NOFOLLOW) < 0 && errno == ENOENT &&
      (fstatat(c->directory, "consolidated.safetensors.index.json", &st, 0) == 0 ||
       errno != ENOENT)) {
    index_name = "consolidated.safetensors.index.json";
    x.consolidated = 1;
  } else if (fstatat(c->directory, "quench_nemochonk.json", &st, 0) == 0) {
    // A converted NemoChonk checkpoint (tools/nemochonk_convert.py): a
    // Hugging Face style index over Mistral's consolidated names. The reader
    // (src/mistral5_config.c) checks its format.
    x.consolidated = 1;
  } else if (fstatat(c->directory, index_name, &st, AT_SYMLINK_NOFOLLOW) < 0 &&
             errno == ENOENT) {
    char file[NAME_MAX + 1];
    if (!draft && fstatat(c->directory, "model.safetensors", &st, 0) < 0 && errno == ENOENT &&
        qd_gguf_find(directory, file, x.error, x.size)) {
      if (read_gguf(&x, c, directory)) {
        qd_checkpoint_close(c);
        return NULL;
      }
      return c;
    }
    c->shards = calloc(1, sizeof *c->shards);
    if (!c->shards || !(c->shards[0] = strdup("model.safetensors"))) {
      bad(&x, "out of memory indexing single shard");
    } else {
      c->shard_count = 1;
      if (!read_shard(&x, c, 0, NULL)) {
        if (c->count)
          return c;
        bad(&x, "model.safetensors: no tensors");
      }
    }
    qd_checkpoint_close(c);
    return NULL;
  }
  int fd = open_file(&x, c->directory, index_name, &index_size);
  json_t *index = fd < 0 ? NULL : read_object(&x, fd, index_size, index_name);
  if (fd >= 0)
    close(fd);
  int status = index ? 0 : -1;
  json_t *map = index ? json_object_get(index, "weight_map") : NULL;
  if (!status && (!json_is_object(map) || !json_object_size(map)))
    status = bad(&x, "%s: expected nonempty weight_map", index_name);
  if (!status)
    status = index_shards(&x, c, map);
  json_decref(index);
  if (status) {
    qd_checkpoint_close(c);
    return NULL;
  }
  return c;
}

qd_checkpoint *qd_checkpoint_open(const char *directory, char *error,
                                  size_t error_size) {
  return open_index(directory, error, error_size, 0);
}

qd_checkpoint *qd_checkpoint_open_draft(const char *directory, char *error,
                                        size_t error_size) {
  return open_index(directory, error, error_size, 1);
}

qd_checkpoint *qd_checkpoint_open_single(const char *directory, char *error,
                                         size_t error_size) {
  context x = {.error = error, .size = error_size};
  if (error_size)
    error[0] = 0;
  const char *name = "model.safetensors";
  qd_checkpoint *c = calloc(1, sizeof *c);
  if (!c) {
    bad(&x, "out of memory");
    return NULL;
  }
  c->directory = open(directory, O_RDONLY | O_DIRECTORY);
  if (c->directory < 0) {
    bad(&x, "%s: %s", directory, strerror(errno));
    qd_checkpoint_close(c);
    return NULL;
  }
  uint64_t size, header_size = 0;
  unsigned char prefix[8];
  int fd = open_file(&x, c->directory, name, &size);
  json_t *header = NULL;
  if (fd >= 0 && size >= sizeof prefix && !read_exact(&x, fd, prefix, sizeof prefix, name)) {
    for (unsigned i = 0; i < 8; ++i)
      header_size |= (uint64_t)prefix[i] << (i * 8);
    header = header_size <= size - sizeof prefix ? read_object(&x, fd, header_size, name)
                                                 : NULL;
  }
  if (fd >= 0)
    close(fd);
  json_t *map = header ? json_object() : NULL;
  const char *key;
  json_t *value;
  json_object_foreach(header, key, value) {
    if (map && strcmp(key, "__metadata__") &&
        json_object_set_new(map, key, json_string(name)) < 0) {
      json_decref(map);
      map = NULL;
    }
  }
  json_decref(header);
  int status = map && json_object_size(map)
                   ? index_shards(&x, c, map)
                   : bad(&x, "%s: no readable tensors", name);
  json_decref(map);
  if (status) {
    qd_checkpoint_close(c);
    return NULL;
  }
  return c;
}

void qd_checkpoint_close(qd_checkpoint *c) {
  if (!c)
    return;
  for (uint32_t i = 0; i < c->count; ++i) {
    free(c->tensors[i].name);
    free(c->tensors[i].stored);
  }
  free(c->tensors);
  for (uint32_t i = 0; i < c->shard_count; ++i)
    free(c->shards[i]);
  free(c->shards);
  if (c->directory >= 0)
    close(c->directory);
  free(c);
}

int qd_checkpoint_runnable(const qd_checkpoint *c, char *error, size_t error_size) {
  char types[128] = "";
  uint64_t seen = 0;
  for (uint32_t i = 0; i < c->count; ++i) {
    uint32_t type = c->tensors[i].dtype - (uint32_t)QD_TYPE_GGML;
    if (c->tensors[i].dtype < QD_TYPE_GGML || c->tensors[i].in_place || seen >> type & 1 ||
        (c->tensors[i].component == QD_PLE && type == QG_TYPE_Q8_0)) // src/qwen4_ple.c reads it
      continue;
    seen |= 1ull << type;
    size_t n = strlen(types);
    snprintf(types + n, sizeof types - n, "%s%s", n ? ", " : "", qg_type_name(type));
  }
  if (!seen)
    return 0;
  context x = {.error = error, .size = error_size};
  if (error_size)
    error[0] = 0;
  return bad(&x, "the weights are packed as %s, which Quench can read but not run yet", types);
}

uint32_t qd_checkpoint_count(const qd_checkpoint *c) { return c->count; }
const qd_tensor *qd_checkpoint_tensor(const qd_checkpoint *c, uint32_t i) {
  return i < c->count ? &c->tensors[i] : NULL;
}
const char *qd_checkpoint_shard(const qd_checkpoint *c, uint32_t i) {
  return i < c->shard_count ? c->shards[i] : NULL;
}
uint32_t qd_checkpoint_shards(const qd_checkpoint *c) { return c->shard_count; }
int qd_checkpoint_directory(const qd_checkpoint *c) { return c->directory; }
uint64_t qd_checkpoint_payload(const qd_checkpoint *c, uint32_t component) {
  return component < QD_COMPONENTS ? c->payload[component] : 0;
}
uint64_t qd_checkpoint_disk_bytes(const qd_checkpoint *c) { return c->disk_bytes; }
