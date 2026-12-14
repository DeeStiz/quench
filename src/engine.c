// A greedy request in C: tools/native_generate.py's native paths (C prefill,
// then the C decode or MTP loop) with the checkpoint bound and the state
// created in C.
#include "engine.h"

#include "adapter.h"
#include "checkpoint.h"
#include "ple_layout.h"
#include "decode_graph.h"
#include "vision.h"
#include "dflash.h"

#include <dispatch/dispatch.h>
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
void *stage_data(uint32_t handle);

enum { VOCAB_IDS = 248320, LAYERS = 40, LIMIT = QD_POSITION_LIMIT, MAX_CHUNKS = LIMIT + 1,
       SNAPSHOTS = 4, MAX_PARKED = 16, PARK_SLOTS = MAX_PARKED + 1,
       STATE_PARTS = 2 * LAYERS + 1 + 2 * QD_DFLASH_LAYERS,
       // Save points: the rolling state every MARK_EVERY positions of a
       // prefill, so a prompt that shares only part of a conversation
       // restarts from the last point it shares.
       // Besides those, a save point is taken where a prompt leaves the
       // conversation it shares most with (a fork: a rewritten history, or a
       // subagent with the same system prompt), so the next prompt sharing
       // that much restarts there.
       MARK_EVERY = 8192, FORK_MARKS = 4, FORK_MIN = 1024,
       MARKS = QD_POSITION_LIMIT / MARK_EVERY + FORK_MARKS, CACHE_PARTS = 7 * (LAYERS + 1),
       // A shorter conversation is cheaper to prefill again than to keep.
       PARK_MIN = 1024 };

// A buffer indexed by position: heads blocks of stride bytes, each holding
// unit bytes for every per positions.
typedef struct {
  uint32_t handle, heads, per;
  uint64_t stride, unit;
} cache_part;

// The rolling state after a prompt's prefill, with what continues from it:
// the greedy first ID and the last row's residual.
typedef struct {
  uint32_t *ids, len, bank, first;
  uint8_t *data;
  uint8_t *tail; // trailing <= 4 rows of index & positions for unpark_to
  uint16_t *logits; // the last row's, for sampling an exact repeat
  int has_logits;
  uint16_t hidden[8192];
  uint64_t tick;
  int valid;
} snapshot;

// Only complete pages can be shared. The page boundary must align with
// pooled index rows (four positions). References change on the engine thread.
enum { PAGE_IDS = 2048, PARK_PAGES = QD_POSITION_LIMIT / PAGE_IDS };
typedef struct {
  uint32_t refs;
  uint8_t data[];
} cache_page;

// Rolling state and the last incomplete page stay private. A saved page
// contains all heads of every position-indexed part, including the MTP head.
typedef struct {
  uint32_t *ids, len, bank;
  uint8_t *data;
  uint8_t *tail;
  cache_page *pages[PARK_PAGES];
  uint32_t host_pages; // complete pages copied or shared, starting at zero
  uint64_t bytes, tick; // logical size before sharing
  uint16_t carry[8192];
  int valid;
  snapshot prompt; // optional exact retry, charged to bytes and discarded first
  uint32_t greedy_budget; // zero unless this prompt generated the parked suffix
  snapshot marks[MARKS]; // save points inside it (no IDs: a prefix of ids)
} parked;

typedef struct qwen4_engine qwen4_engine;
#define qd_engine qwen4_engine
struct qwen4_engine {
  qd_engine_options options;
  qd_weights *backbone, *mtp;
  qd_dflash *dflash;
  qd_ple_tables ple;
  qd_model *model;
  qd_decoder *decoder;
  int opened, used, failed;
  double bind_s, prewarm_s;
  uint32_t prewarm_variants;
  uint32_t *chunks; // MAX_CHUNKS prefill chunk sizes
  double *seconds;  // and their times
  // Prefix reuse (qd_engine_stream). The rolling state is the DeltaNet
  // convolution and recurrent banks, the PLE convolution window and the
  // DFlash ring. Trunk attention and MTP caches only append by position.
  uint32_t state_count;
  uint32_t state_handles[2][STATE_PARTS]; // per bank
  uint64_t state_sizes[STATE_PARTS], state_bytes;
  uint32_t *live; // IDs the trunk holds, live_len of them
  uint32_t live_len;
  uint32_t greedy_prompt, greedy_budget; // last resident greedy request
  int live_ok; // live_carry is the last fed row's residual
  uint16_t live_carry[8192];
  snapshot snapshots[SNAPSHOTS];
  snapshot marks[MARKS]; // save points in the device's sequence
  uint64_t tick;
  uint32_t live_bank;
  // Parking (qd_engine_stream with park_count).
  cache_part parts[CACHE_PARTS];
  uint32_t part_count;
  cache_part tail_parts[2 * (LAYERS + 1)];
  uint32_t tail_part_count;
  uint64_t tail_bytes;
  // One temporary slot while exchanging a parked and live conversation.
  parked parks[PARK_SLOTS];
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

// ---- Engine ---------------------------------------------------------------

// The graph and shaders specialize these values. Check any declarations
// against the actual implementation, while retaining the implicit defaults
// of checkpoints that omit redundant dimensions.
static int different_string(const json_t *object, const char *key,
                            const char *expected) {
  const json_t *value = json_object_get(object, key);
  return value && (!json_is_string(value) ||
                   strcmp(json_string_value(value), expected));
}

static int different_number(const json_t *object, const char *key, double expected) {
  const json_t *value = json_object_get(object, key);
  return value && (!json_is_number(value) || json_number_value(value) != expected);
}

static const char *unsupported_layout(const json_t *config) {
  static const struct {
    const char *key;
    int value;
  } dims[] = {
      {"num_hidden_layers", LAYERS}, {"hidden_size", 2048},
      {"hc_count", 4}, {"hc_lowrank", 256},
      {"num_attention_heads", 16}, {"num_key_value_heads", 2},
      {"head_dim", 256}, {"linear_conv_kernel_dim", 4},
      {"linear_key_head_dim", 128}, {"linear_value_head_dim", 128},
      {"linear_num_key_heads", 16}, {"linear_num_value_heads", 32},
      {"indexer_budget", 2048}, {"indexer_compress_ratio", 4},
      {"indexer_head_dim", 128}, {"indexer_n_heads", 4},
      {"indexer_kv_heads", 1}, {"num_experts", 256},
      {"num_experts_per_tok", 8}, {"moe_intermediate_size", 512},
      {"shared_expert_intermediate_size", 512}, {"ple_conv_kernel_size", 4},
  };
  for (size_t i = 0; i < sizeof dims / sizeof *dims; ++i) {
    const json_t *v = json_object_get(config, dims[i].key);
    if (v && (!json_is_integer(v) || json_integer_value(v) != dims[i].value))
      return dims[i].key;
  }
  const json_t *bias = json_object_get(config, "attention_bias");
  if (bias && !json_is_false(bias))
    return "attention_bias";
  if (different_string(config, "hidden_act", "silu"))
    return "hidden_act";
  if (different_string(config, "output_gate_type", "sigmoid"))
    return "output_gate_type";
  if (different_number(config, "rms_norm_eps", 1e-6))
    return "rms_norm_eps";
  if (different_number(config, "partial_rotary_factor", 0.25))
    return "partial_rotary_factor";
  if (different_number(config, "rope_theta", 10000000))
    return "rope_theta";
  const char *keys[] = {"rope_parameters", "rope_scaling"};
  for (size_t i = 0; i < sizeof keys / sizeof *keys; ++i) {
    const json_t *rope = json_object_get(config, keys[i]);
    if (rope && !json_is_null(rope) &&
        (!json_is_object(rope) || different_number(rope, "rope_theta", 10000000) ||
         different_number(rope, "partial_rotary_factor", 0.25) ||
         different_string(rope, "type", "default") ||
         different_string(rope, "rope_type", "default") ||
         different_number(rope, "factor", 1)))
      return keys[i];
  }
  return NULL;
}

static int layer_kinds(const char *directory, uint8_t *kinds, uint32_t *ple_layer,
                       char *error, size_t size) {
  json_t *root;
  json_t *config = text_config(directory, &root, error, size);
  if (!config)
    return -1;
  json_t *oqh = json_object_get(root, "omlx_oqh");
  if (oqh && json_integer_value(json_object_get(oqh, "version")) != 2) {
    json_decref(root);
    return fail(error, size, "Qwen4 requires oQh trellis version 2");
  }
  const char *bad = unsupported_layout(config);
  if (bad) {
    json_decref(root);
    return fail(error, size, "unsupported Qwen4 configuration: %s", bad);
  }
  json_t *types = json_object_get(config, "layer_types");
  json_t *ple = json_object_get(config, "ple_layer_ids");
  int status = json_array_size(types) == LAYERS && json_array_size(ple) == 1 &&
                       json_integer_value(json_array_get(ple, 0)) == 2
                   ? 0
                   : -1;
  for (uint32_t i = 0; !status && i < LAYERS; ++i) {
    const char *kind = json_string_value(json_array_get(types, i));
    if (kind && !strcmp(kind, "linear_attention"))
      kinds[i] = QD_LINEAR;
    else if (kind && !strcmp(kind, "full_attention"))
      kinds[i] = QD_ATTENTION;
    else {
      json_decref(root);
      return fail(error, size, "unsupported Qwen4 configuration: layer_types[%u]", i);
    }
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

size_t stage_length(unsigned index);

// The position-indexed caches of each attention layer and the draft head:
// keys and values (two heads of 256 bf16 per position), index keys (128 bf16)
// and positions, and above 2,048 keys the block bank (one row per four
// positions). See attention_append and pool_index.
static int find_parts(qd_engine *e, const uint8_t *kinds) {
  // pooled and block_positions are pure per-step scratch (written by pool_index
  // and consumed immediately by normalize_rope). index and positions are only
  // read for the trailing incomplete 4-token block [len & ~3u .. len - 1], so
  // we park only those <= 3 rows per saved point instead of all len positions.
  uint32_t kv_unit = qd_model_has_quant_kv(e->model) ? 160u : 512u;
  const struct {
    const char *name;
    uint32_t heads, per, unit;
    int optional, tail_only;
  } shapes[] = {{"keys", 2, 1, kv_unit, 0, 0},
                {"values", 2, 1, kv_unit, 0, 0},
                {"index", 1, 1, 256, 0, 1},
                {"positions", 1, 1, 4, 0, 1},
                {"bank", 1, 4, 256, 1, 0}};
  uint64_t capacity = e->options.capacity;
  e->part_count = 0;
  e->tail_part_count = 0;
  e->tail_bytes = 0;
  for (uint32_t i = 0; i <= LAYERS; ++i) {
    char state[32], name[64];
    if (i < LAYERS && !kinds[i])
      continue;
    if (i == LAYERS && !e->options.depth)
      break;
    if (i < LAYERS)
      snprintf(state, sizeof state, "state.layers.%u", i);
    else
      snprintf(state, sizeof state, "state.mtp");
    for (size_t j = 0; j < sizeof shapes / sizeof *shapes; ++j) {
      uint32_t handle;
      snprintf(name, sizeof name, "%s.%s", state, shapes[j].name);
      if (qd_binding(e->model, name, &handle)) {
        if (shapes[j].optional)
          continue;
        return -1;
      }
      cache_part *c = shapes[j].tail_only
                          ? &e->tail_parts[e->tail_part_count++]
                          : &e->parts[e->part_count++];
      c->handle = handle;
      c->heads = shapes[j].heads;
      c->per = shapes[j].per;
      c->unit = shapes[j].unit;
      uint64_t rows = (capacity + c->per - 1) / c->per;
      c->stride = rows * c->unit;
      // The buffer must hold every head at that stride; with two heads its
      // length fixes the stride.
      uint64_t length = stage_length(handle);
      if (c->heads > 1 ? length != c->heads * c->stride : length < c->stride)
        return -1;
      if (shapes[j].tail_only)
        e->tail_bytes += 4 * c->unit;
    }
  }
  return 0;
}

static int setup(qd_engine *e, const char *directory, const char *metallib) {
  const qd_engine_options *o = &e->options;
  char *error = e->error;
  size_t size = sizeof e->error;
  int use_dflash = o->dflash_dir && o->dflash_dir[0];
  int batch = (o->depth && o->batch_verify) || use_dflash;
  if (!o->capacity || o->capacity > LIMIT)
    return fail(error, size, "invalid capacity %u", o->capacity);
  if (o->depth > 3 || !o->chunk || o->chunk > QD_MAX_CHUNK ||
      (o->batch_verify && !o->depth && !use_dflash) ||
      (use_dflash && o->depth))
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
      (use_dflash && !(e->dflash = qd_dflash_open(o->dflash_dir, error, size))) ||
      qd_weights_align(e->backbone, ".mlp.shared_expert.down_proj.", error, size) ||
      qd_ple_tables_read(directory, &e->ple, error, size))
    return -1;
  if (o->vocab_limit > e->ple.vocab)
    return fail(error, size, "draft vocabulary beyond the checkpoint's");
  if (!(e->model = qd_model_new(o->capacity, LAYERS, kinds, ple_layer)))
    return fail(error, size, "invalid capacity %u", o->capacity);
  if (qd_model_bind_weights(e->model, e->backbone) ||
      (e->mtp && qd_model_bind_weights(e->model, e->mtp)) ||
      (e->dflash && qd_dflash_bind(e->model, e->dflash)))
    return model_error(e, "bind weights");
  if (qd_model_max_rows(e->model, o->chunk))
    return model_error(e, "chunk");
  qd_model_scratch_limit(e->model, o->scratch_limit ? o->scratch_limit
                                                     : QD_ENGINE_SCRATCH_LIMIT);
  if (!o->masked_attention) {
    // QUENCH_PICKED_PARTS: partitions of the selected keys (tuning).
    const char *parts = getenv("QUENCH_PICKED_PARTS");
    qd_model_long_attention(e->model, parts ? (uint32_t)atoi(parts) : 32, 1);
    qd_model_fast_decode(e->model, 1);
    if (o->kv_cache_q4)
      qd_model_quant_kv(e->model, 1);
    if (batch)
      qd_model_deferred_delta(e->model, 1);
  }
  qd_model_own_state(e->model, batch);
  if (qd_prepare(e->model))
    return model_error(e, "prepare");
  {
    char name[64];
    uint32_t n = 0;
    for (uint32_t i = 0; i < LAYERS; ++i) {
      if (kinds[i])
        continue;
      static const char *const parts[] = {"conv", "recurrent"};
      for (uint32_t p = 0; p < 2; ++p, ++n) {
        e->state_sizes[n] = p ? 32 * 128 * 128 * 4 : 3 * 8192 * 2;
        for (uint32_t bank = 0; bank < 2; ++bank) {
          snprintf(name, sizeof name, "state.layers.%u.%s.%u", i, parts[p], bank);
          if (qd_binding(e->model, name, &e->state_handles[bank][n]))
            return model_error(e, "state");
        }
      }
    }
    if (qd_binding(e->model, "ple.conv_state", &e->state_handles[0][n]))
      return model_error(e, "state");
    e->state_handles[1][n] = e->state_handles[0][n];
    e->state_sizes[n++] = 9 * 8192 * 2;
    // The drafter wraps independently of the trunk. Each exact repeat,
    // fork, save point and parked conversation needs its own ring image.
    if (e->dflash) {
      for (uint32_t l = 0; l < QD_DFLASH_LAYERS; ++l) {
        for (uint32_t v = 0; v < 2; ++v) {
          snprintf(name, sizeof name, "dflash.layers.%u.%s", l, v ? "values" : "keys");
          uint32_t h;
          if (qd_binding(e->model, name, &h) ||
              stage_length(h) != 2 * QD_DFLASH_WINDOW * 128 * 2)
            return fail(error, size, "invalid DFlash2 ring %s", name);
          e->state_handles[0][n] = e->state_handles[1][n] = h;
          e->state_sizes[n++] = stage_length(h);
        }
      }
    }
    e->state_count = n;
    for (uint32_t i = 0; i < n; ++i)
      e->state_bytes += e->state_sizes[i];
    if (!(e->live = malloc((size_t)o->capacity * sizeof *e->live)))
      return fail(error, size, "out of memory");
  }
  if (o->park_count && find_parts(e, kinds))
    return fail(error, size, "cannot find the attention caches to park");
  if (!(e->decoder = qd_decoder_new(e->model)))
    return fail(error, size, "cannot create the decoder");
  const qd_ple_tables *t = &e->ple;
  if (qd_decoder_ple(e->decoder, t->eos, t->multipliers, t->sizes, t->offsets,
                     t->shards, t->fds, t->starts, t->strides, t->rows))
    return decoder_error(e, "PLE tables");
  uint32_t limit = o->vocab_limit ? o->vocab_limit : (uint32_t)t->vocab;
  if (e->dflash && qd_decoder_dflash(e->decoder, e->dflash, o->dflash_max_rows))
    return decoder_error(e, "DFlash2");
  if (o->depth && qd_decoder_mtp(e->decoder, o->depth, limit, 0, o->batch_verify))
    return decoder_error(e, "MTP");
  qd_decoder_overlap(e->decoder, o->overlap);
  qd_decoder_prime_parts(e->decoder, o->prime_parts);
  if (o->copy_gram && !batch)
    return fail(error, size, "copy drafts require MTP or DFlash2 with batched verification");
  if (o->copy_gram && qd_decoder_copy(e->decoder, o->copy_gram, copy_limit(o), NULL, 0,
                                       o->capacity + 1))
    return decoder_error(e, "copy drafts");
  if (o->variant_limit &&
      qd_decoder_variant_limit(e->decoder, o->variant_limit))
    return decoder_error(e, "variant limit");
  e->bind_s = now() - start;
  if (o->prewarm) {
    start = now();
    if (qd_decoder_prewarm(e->decoder, o->depth, o->depth ? limit : 0, batch))
      return decoder_error(e, "prewarm");
    e->prewarm_s = now() - start;
    e->prewarm_variants = qd_decoder_variants(e->decoder);
  }
  return 0;
}

static void qwen4_close(qd_adapter *a);

static qd_adapter *qwen4_open(const char *directory, const char *metallib,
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
    qwen4_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static void forget(qd_engine *e) {
  e->live_len = 0;
  e->live_ok = 0;
  for (uint32_t i = 0; i < SNAPSHOTS; ++i)
    e->snapshots[i].valid = 0;
  for (uint32_t i = 0; i < MARKS; ++i)
    e->marks[i].valid = 0;
}

double stage_warm_residency(void);

static double qwen4_warm(qd_adapter *a) {
  qd_engine *e = (qd_engine *)a;
  return e && e->decoder ? stage_warm_residency() : -1;
}

// At position zero the only live inputs are the same rolling state
// restored from a snapshot. Start in bank zero. Attention appends new
// positions before reading them, including the MTP prefix and index.
// Keep qd_model_reset_state available for a full clear of owned buffers.
static int reset_request(qd_engine *e) {
  void *buffers[STATE_PARTS];
  for (uint32_t i = 0; i < e->state_count; ++i) {
    void *data = stage_data(e->state_handles[0][i]);
    if (!data)
      return fail(e->error, sizeof e->error, "cannot reset the rolling state");
    buffers[i] = data;
  }
  void *const *ptrs = buffers;
  dispatch_apply(e->state_count, DISPATCH_APPLY_AUTO, ^(size_t i) {
    memset(ptrs[i], 0, e->state_sizes[i]);
  });
  return 0;
}

static int preserve_pages(qd_engine *e, uint32_t end, const parked *consuming);

static int qwen4_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                          uint32_t tokens, uint32_t *out,
                          qd_engine_result *r) {
  qd_engine *e = (qd_engine *)a;
  const qd_engine_options *o = &e->options;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  if (!qd_request_fits(o->capacity, count, tokens))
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
  e->failed = 1; // until the request completes
  if (o->park_count && preserve_pages(e, count + tokens - 1, NULL))
    return -1;
  forget(e); // streamed requests cannot reuse this one's state
  if (e->used) {
    double reset = now();
    if (reset_request(e))
      return -1;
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
  qd_decoder_vision(d, NULL);
  if (qd_decoder_start(d, 0, 0, (uint32_t)e->ple.eos, (uint32_t)e->ple.eos) ||
      qd_decoder_prefill(d, ids, count, chunks, n, &out[0], hidden, seconds))
    return decoder_error(e, "prefill");
  double first = now();
  r->first_id_s = first - start;
  double gpu = qd_decoder_gpu_seconds(d);
  uint32_t overlapped = qd_decoder_overlapped(d);
  if (o->depth || e->dflash) {
    uint32_t ddepth = e->dflash ? QD_DFLASH_SLOTS : o->depth;
    uint32_t *drafts = malloc((size_t)tokens * ddepth * sizeof *drafts);
    uint32_t stats[5];
    int status = !drafts ||
                 (o->depth && qd_decoder_mtp(d, o->depth, limit,
                                             qd_decoder_head_offset(d),
                                             o->batch_verify)) ||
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

static uint32_t qwen4_capacity(const qd_adapter *a) {
  return ((const qd_engine *)a)->options.capacity;
}

// Copy the rolling state of bank out (save) or in, in parallel across layers.
static int state_copy(qd_engine *e, uint32_t bank, uint8_t *data, int save) {
  uint64_t offsets[STATE_PARTS];
  void *bufs[STATE_PARTS];
  uint64_t off = 0;
  for (uint32_t i = 0; i < e->state_count; ++i) {
    bufs[i] = stage_data(e->state_handles[bank][i]);
    if (!bufs[i])
      return -1;
    offsets[i] = off;
    off += e->state_sizes[i];
  }
  const uint64_t *offs = offsets;
  void *const *ptrs = bufs;
  const uint64_t *sizes = e->state_sizes;
  dispatch_apply(e->state_count, DISPATCH_APPLY_AUTO, ^(size_t i) {
    if (save)
      memcpy(data + offs[i], ptrs[i], sizes[i]);
    else
      memcpy(ptrs[i], data + offs[i], sizes[i]);
  });
  return 0;
}

// Record the state after a prompt's prefill (the device is idle).
static void take_into(qd_engine *e, snapshot *pool, uint32_t n,
                      const uint32_t *ids, uint32_t len, uint32_t bank,
                      uint32_t first, const uint16_t *hidden,
                      uint8_t **rolling, int move);

static void take_snapshot(qd_engine *e, const uint32_t *ids, uint32_t len,
                          uint32_t bank, uint32_t first, const uint16_t *hidden) {
  take_into(e, e->snapshots, SNAPSHOTS, ids, len, bank, first, hidden, NULL, 0);
}

// A consuming restore gives us the rolling state. A branch keeps its
// copy. A new snapshot (no host state) reads the device bank.
static void take_into(qd_engine *e, snapshot *pool, uint32_t n,
                      const uint32_t *ids, uint32_t len, uint32_t bank,
                      uint32_t first, const uint16_t *hidden,
                      uint8_t **rolling, int move) {
  // Replace a snapshot of the same length (the same IDs: every valid
  // snapshot agrees with the trunk), else a free one, else the oldest.
  snapshot *s = NULL;
  for (uint32_t i = 0; i < n && !s; ++i)
    if (pool[i].valid && pool[i].len == len)
      s = &pool[i];
  for (uint32_t i = 0; i < n && !s; ++i)
    if (!pool[i].valid)
      s = &pool[i];
  if (!s) {
    s = &pool[0];
    for (uint32_t i = 1; i < n; ++i)
      if (pool[i].tick < s->tick)
        s = &pool[i];
  }
  if (!move && !s->data && !(s->data = malloc(e->state_bytes)))
    return;
  uint32_t *grown = realloc(s->ids, (size_t)len * sizeof *grown);
  if (!grown)
    return;
  s->ids = grown;
  s->valid = 0;
  if (move) {
    free(s->data);
    s->data = *rolling;
    *rolling = NULL;
  } else if (rolling) {
    memcpy(s->data, *rolling, e->state_bytes);
  } else if (state_copy(e, bank, s->data, 1))
    return;
  memcpy(s->ids, ids, (size_t)len * sizeof *ids);
  s->len = len;
  s->bank = bank;
  s->first = first;
  memcpy(s->hidden, hidden, sizeof s->hidden);
  s->has_logits = 0;
  s->tick = ++e->tick;
  s->valid = 1;
}

static int prefix_of(const uint32_t *a, uint32_t len, const uint32_t *ids,
                     uint32_t count) {
  return len <= count && !memcmp(a, ids, (size_t)len * sizeof *a);
}

// A shorter snapshot only supplies state for prefill. An exact sampled
// retry also needs the scores, whose optional allocation can fail.
static int reusable_prompt(const snapshot *s, const uint32_t *ids, uint32_t count,
                           int sampling) {
  return s->valid && (!sampling || s->len < count || s->has_logits) &&
         prefix_of(s->ids, s->len, ids, count);
}

static uint64_t cache_bytes(const qd_engine *e, uint32_t len) {
  uint64_t bytes = 0;
  for (uint32_t i = 0; i < e->part_count; ++i) {
    const cache_part *c = &e->parts[i];
    bytes += c->heads * ((len + c->per - 1) / c->per) * c->unit;
  }
  return bytes;
}

// Compare the actual bytes as well as the IDs. Different prefill chunk
// boundaries can change a cache even when the token prefix is identical.
enum cache_action { COMPARE, SAVE_TAIL, SAVE_PAGES, RESTORE };
static int cache_transfer(qd_engine *e, parked *q, uint32_t len,
                          enum cache_action action, uint32_t *matched) {
  uint32_t full = q->len / PAGE_IDS, tail = q->len % PAGE_IDS;
  uint32_t pages = (len + PAGE_IDS - 1) / PAGE_IDS;
  uint32_t first = action == SAVE_TAIL ? full :
                   action == SAVE_PAGES ? q->host_pages : 0;
  if (action == SAVE_TAIL && !tail)
    return 0;
  uint64_t offsets[2][CACHE_PARTS], sizes[2] = {0};
  uint8_t *buffers[CACHE_PARTS];
  uint32_t equal[CACHE_PARTS];
  for (uint32_t i = 0; i < e->part_count; ++i) {
    const cache_part *c = &e->parts[i];
    buffers[i] = stage_data(c->handle);
    if (!buffers[i])
      return -1;
    equal[i] = pages;
    for (int last = 0; last < 2; ++last) {
      uint32_t n = last ? tail : PAGE_IDS;
      offsets[last][i] = sizes[last];
      sizes[last] += c->heads * ((n + c->per - 1) / c->per) * c->unit;
    }
  }
  const uint64_t (*off)[CACHE_PARTS] = offsets;
  uint8_t *const *ptrs = buffers;
  uint32_t *same = equal;
  dispatch_apply(e->part_count, DISPATCH_APPLY_AUTO, ^(size_t i) {
    const cache_part *c = &e->parts[i];
    uint64_t span = PAGE_IDS / c->per * c->unit;
    for (uint32_t j = first; j < pages; ++j) {
      int last = j == full;
      // A consuming restore already has this suffix in place.
      if (!last && action == RESTORE && j >= q->host_pages)
        continue;
      uint8_t *host = last ? q->data + e->state_bytes : q->pages[j]->data;
      uint64_t step = last ? (tail + c->per - 1) / c->per * c->unit : span;
      uint32_t count = len - j * PAGE_IDS;
      uint64_t bytes = count < PAGE_IDS ? (count + c->per - 1) / c->per * c->unit : span;
      for (uint32_t h = 0; h < c->heads; ++h) {
        uint8_t *a = host + off[last][i] + h * step;
        uint8_t *b = ptrs[i] + h * c->stride + j * span;
        if (action == SAVE_TAIL || action == SAVE_PAGES)
          memcpy(a, b, bytes);
        else if (action == RESTORE)
          memcpy(b, a, bytes);
        else if (memcmp(a, b, bytes)) {
          same[i] = j;
          return;
        }
      }
    }
  });
  if (matched) {
    *matched = pages;
    for (uint32_t i = 0; i < e->part_count; ++i)
      if (equal[i] < *matched)
        *matched = equal[i];
  }
  return 0;
}

// A parked suffix still lives in the device buffer until a request can
// overwrite it. Reserve and charge its full size up front. Copy only the
// complete pages intersecting [0, end) that we have not saved yet.
static int preserve_pages(qd_engine *e, uint32_t end, const parked *consuming) {
  uint32_t needed = (end + PAGE_IDS - 1) / PAGE_IDS;
  for (uint32_t i = 0; i < PARK_SLOTS; ++i) {
    parked *q = &e->parks[i];
    if (!q->valid || q == consuming)
      continue;
    uint32_t pages = q->len / PAGE_IDS;
    if (pages > needed)
      pages = needed;
    if (pages <= q->host_pages)
      continue;
    if (cache_transfer(e, q, pages * PAGE_IDS, SAVE_PAGES, NULL))
      return fail(e->error, sizeof e->error, "cannot save a parked page");
    q->host_pages = pages;
  }
  return 0;
}

// Save or restore the <= 3 trailing rows [len & ~3u .. len - 1] of index and
// positions needed when pool_index next completes block len / 4.
static int tail_copy(qd_engine *e, uint32_t len, uint8_t *tail, int save) {
  uint32_t base = len & ~3u, rem = len - base;
  if (!rem || !e->tail_part_count)
    return 0;
  for (uint32_t i = 0; i < e->tail_part_count; ++i) {
    const cache_part *c = &e->tail_parts[i];
    uint8_t *buffer = stage_data(c->handle);
    if (!buffer)
      return -1;
    uint64_t bytes = (uint64_t)rem * c->unit;
    if (save)
      memcpy(tail, buffer + (uint64_t)base * c->unit, bytes);
    else
      memcpy(buffer + (uint64_t)base * c->unit, tail, bytes);
    tail += 4 * c->unit;
  }
  return 0;
}

static void release_snapshot(snapshot *s) {
  free(s->ids);
  free(s->data);
  free(s->logits);
  free(s->tail);
  memset(s, 0, sizeof *s);
}

static void drop_parked(parked *p) {
  release_snapshot(&p->prompt);
  free(p->ids);
  free(p->data);
  for (uint32_t i = 0; i < p->len / PAGE_IDS; ++i)
    if (p->pages[i] && !--p->pages[i]->refs)
      free(p->pages[i]);
  free(p->tail);
  for (uint32_t i = 0; i < MARKS; ++i) {
    free(p->marks[i].data);
    free(p->marks[i].tail);
  }
  memset(p, 0, sizeof *p);
}

// The save points of the device's sequence up to len whose IDs agree with ids.
static int mark_in(const snapshot *s, const uint32_t *ids, uint32_t len) {
  return s->valid && s->len < len && prefix_of(s->ids, s->len, ids, len);
}

// Give the device's sequence parked q's save points up to len.
static void adopt_marks(qd_engine *e, parked *q, uint32_t len, int consuming) {
  for (uint32_t i = 0; i < MARKS; ++i)
    e->marks[i].valid = 0;
  for (uint32_t i = 0; i < MARKS; ++i) {
    snapshot *m = &q->marks[i];
    if (m->valid && m->len <= len)
      take_into(e, e->marks, MARKS, q->ids, m->len, m->bank, 0, m->hidden,
                &m->data, consuming);
  }
}

// Count each page once at its position. The incoming conversation already
// pays for its pages. A full restore releases skip, a save-point restore
// retains it. Recompute after each eviction as the last owner may change.
static uint64_t parked_total(const qd_engine *e, const parked *skip,
                             const parked *incoming, uint32_t *count) {
  uint64_t bytes = 0, page = cache_bytes(e, PAGE_IDS);
  *count = 0;
  for (uint32_t i = 0; i < PARK_SLOTS; ++i) {
    const parked *p = &e->parks[i];
    if (!p->valid || p == skip)
      continue;
    bytes += p->bytes;
    ++*count;
    for (uint32_t j = 0; j < p->len / PAGE_IDS; ++j) {
      cache_page *v = p->pages[j];
      if (v->refs == 1)
        continue;
      if (incoming && incoming->pages[j] == v) {
        bytes -= page;
        continue;
      }
      for (uint32_t k = 0; k < i; ++k) {
        const parked *prior = &e->parks[k];
        if (prior != skip && prior->valid && prior->pages[j] == v) {
          bytes -= page;
          break;
        }
      }
    }
  }
  return bytes;
}

// The deepest state the device holds: the live sequence or a snapshot.
typedef struct {
  const uint32_t *ids;
  uint32_t len, bank;
  const uint8_t *rolling; // NULL: the device's bank
  const uint16_t *carry;
} point;

static point resident(const qd_engine *e) {
  point p = {0};
  if (e->live_ok)
    p = (point){e->live, e->live_len, e->live_bank, NULL, e->live_carry};
  for (uint32_t i = 0; i < SNAPSHOTS; ++i) {
    const snapshot *s = &e->snapshots[i];
    if (s->valid && s->len > p.len)
      p = (point){s->ids, s->len, s->bank, s->data, s->hidden};
  }
  for (uint32_t i = 0; i < MARKS; ++i) {
    const snapshot *s = &e->marks[i];
    if (s->valid && s->len > p.len)
      p = (point){s->ids, s->len, s->bank, s->data, s->hidden};
  }
  return p;
}

static uint64_t prompt_bytes(const qd_engine *e, const snapshot *s) {
  return e->state_bytes + e->tail_bytes + (uint64_t)s->len * sizeof *s->ids +
         VOCAB_IDS * sizeof *s->logits;
}

// Move the deepest prompt that this switch would invalidate. Leave any
// snapshot needed to start the incoming request on the device. Replaying a
// prompt requires the prefill scores so the new request can sample afresh.
static int park_prompt(qd_engine *e, parked *q, uint32_t retained,
                       uint64_t room) {
  snapshot *s = NULL;
  for (uint32_t i = 0; i < SNAPSHOTS; ++i) {
    snapshot *v = &e->snapshots[i];
    if (v->valid && v->has_logits && v->len >= PARK_MIN && v->len > retained &&
        (!s || v->len > s->len) && prefix_of(v->ids, v->len, q->ids, q->len))
      s = v;
  }
  if (!s || prompt_bytes(e, s) > room)
    return 0;
  uint8_t *tail = e->tail_bytes ? malloc(e->tail_bytes) : NULL;
  if (e->tail_bytes && !tail)
    return 0;
  if (tail_copy(e, s->len, tail, 1)) {
    free(tail);
    return -1;
  }
  q->bytes += prompt_bytes(e, s);
  q->prompt = *s;
  q->prompt.tail = tail;
  if (e->live_ok && e->live_len == q->len && e->greedy_prompt == s->len)
    q->greedy_budget = e->greedy_budget;
  memset(s, 0, sizeof *s);
  return 0;
}

// Reserve host pages and save the resident conversation's private state.
// Skip short or oversized sequences. Return -1 on a device error.
// keep (the copy the request will restore) is never dropped.
static int park(qd_engine *e, const point *p, const parked *keep,
                int consuming, uint32_t retained) {
  const qd_engine_options *o = &e->options;
  if (p->len < PARK_MIN)
    return 0;
  uint32_t marks = 0;
  for (uint32_t i = 0; i < MARKS; ++i)
    marks += mark_in(&e->marks[i], p->ids, p->len);
  uint64_t bytes = e->state_bytes * (1 + marks) + cache_bytes(e, p->len) +
                   e->tail_bytes * (1 + marks);
  if (bytes > o->park_bytes)
    return 0;
  // An earlier copy of the same conversation is superseded.
  for (uint32_t i = 0; i < PARK_SLOTS; ++i) {
    parked *q = &e->parks[i];
    if (q != keep && q->valid && q->len <= p->len &&
        prefix_of(q->ids, q->len, p->ids, p->len))
      drop_parked(q);
  }
  uint32_t limit = o->park_count < MAX_PARKED ? o->park_count : MAX_PARKED, count;
  parked *q = NULL, *peer = NULL;
  uint32_t shared = 0;
  for (uint32_t i = 0; i < PARK_SLOTS; ++i) {
    parked *other = &e->parks[i];
    if (!other->valid) {
      q = other;
      continue;
    }
    uint32_t n = 0;
    // Only pages with a host copy are eligible for sharing.
    while (n + PAGE_IDS <= p->len && n < other->host_pages * PAGE_IDS &&
           !memcmp(p->ids + n, other->ids + n, PAGE_IDS * sizeof *p->ids))
      n += PAGE_IDS;
    if (n > shared)
      peer = other, shared = n;
  }
  if (!q)
    return 0;
  q->len = p->len;
  uint32_t matched = 0;
  if (peer && cache_transfer(e, peer, shared, COMPARE, &matched)) {
    drop_parked(q);
    return -1;
  }
  // Pin before eviction, even if the peer itself is the oldest entry.
  for (uint32_t j = 0; j < matched; ++j) {
    q->pages[j] = peer->pages[j];
    ++q->pages[j]->refs;
  }
  uint64_t existing;
  for (;;) {
    existing = parked_total(e, consuming ? keep : NULL, q, &count);
    if (existing + bytes <= o->park_bytes && count < limit)
      break;
    parked *oldest = NULL, *extra = NULL;
    for (uint32_t i = 0; i < PARK_SLOTS; ++i) {
      parked *v = &e->parks[i];
      if (!v->valid || v == keep)
        continue;
      if (!oldest || v->tick < oldest->tick)
        oldest = v;
      if (v->prompt.valid && (!extra || v->tick < extra->tick))
        extra = v;
    }
    // A continuation takes priority over any optional prompt. Freeing
    // just the prompt cannot help if we need a conversation slot.
    if (extra && count < limit) {
      extra->bytes -= prompt_bytes(e, &extra->prompt);
      release_snapshot(&extra->prompt);
      continue;
    }
    if (!oldest) {
      drop_parked(q);
      return 0;
    }
    drop_parked(oldest);
  }
  for (uint32_t j = matched; j < p->len / PAGE_IDS; ++j) {
    q->pages[j] = malloc(sizeof(cache_page) + cache_bytes(e, PAGE_IDS));
    if (!q->pages[j]) {
      drop_parked(q);
      return 0;
    }
    q->pages[j]->refs = 1;
  }
  q->ids = malloc((size_t)p->len * sizeof *q->ids);
  q->data = malloc(e->state_bytes + cache_bytes(e, p->len % PAGE_IDS));
  q->tail = e->tail_bytes ? malloc(e->tail_bytes) : NULL;
  if (!q->ids || !q->data || (e->tail_bytes && !q->tail)) {
    drop_parked(q);
    return 0;
  }
  if (p->rolling)
    memcpy(q->data, p->rolling, e->state_bytes);
  else if (state_copy(e, p->bank, q->data, 1)) {
    drop_parked(q);
    return -1;
  }
  // The new request will call preserve_pages before writing to the
  // device. Only the last incomplete page needs a private copy now.
  q->host_pages = matched;
  if (cache_transfer(e, q, p->len, SAVE_TAIL, NULL) ||
      tail_copy(e, p->len, q->tail, 1)) {
    drop_parked(q);
    return -1;
  }
  // A prefix shared with the next request still needs its own copy.
  // Defer moves until all allocations and reads have succeeded.
  snapshot *transfer[MARKS] = {0};
  for (uint32_t i = 0, j = 0; i < MARKS; ++i) {
    snapshot *m = &e->marks[i];
    if (!mark_in(m, p->ids, p->len))
      continue;
    snapshot *k = &q->marks[j];
    if (m->len > retained)
      transfer[j] = m;
    else
      k->data = malloc(e->state_bytes);
    k->tail = e->tail_bytes ? malloc(e->tail_bytes) : NULL;
    if ((!transfer[j] && !k->data) || (e->tail_bytes && !k->tail)) {
      drop_parked(q);
      return 0;
    }
    if (k->data)
      memcpy(k->data, m->data, e->state_bytes);
    ++j;
    if (tail_copy(e, m->len, k->tail, 1)) {
      drop_parked(q);
      return -1;
    }
    memcpy(k->hidden, m->hidden, sizeof k->hidden);
    k->len = m->len;
    k->bank = m->bank;
    k->valid = 1;
  }
  memcpy(q->ids, p->ids, (size_t)p->len * sizeof *q->ids);
  memcpy(q->carry, p->carry, sizeof q->carry);
  q->bank = p->bank;
  q->bytes = bytes;
  if (park_prompt(e, q, retained, o->park_bytes - existing - bytes)) {
    drop_parked(q);
    return -1;
  }
  for (uint32_t i = 0; i < marks; ++i)
    if (transfer[i]) {
      q->marks[i].data = transfer[i]->data;
      transfer[i]->data = NULL;
      transfer[i]->valid = 0;
    }
  q->tick = ++e->tick;
  q->valid = 1;
  return 0;
}

// Make a parked conversation the live sequence: its state goes back to the
// device and the decoder continues from its end.
static int unpark(qd_engine *e, parked *q) {
  if (state_copy(e, q->bank, q->data, 0) ||
      cache_transfer(e, q, q->len, RESTORE, NULL) ||
      tail_copy(e, q->len, q->tail, 0))
    return fail(e->error, sizeof e->error, "cannot restore a parked conversation");
  for (uint32_t i = 0; i < MARKS; ++i)
    if (q->marks[i].valid && tail_copy(e, q->marks[i].len, q->marks[i].tail, 0))
      return fail(e->error, sizeof e->error, "cannot restore a parked conversation");
  uint32_t older = q->len >= 2 ? q->ids[q->len - 2] : (uint32_t)e->ple.eos;
  if (qd_decoder_start(e->decoder, q->len, q->bank, older, q->ids[q->len - 1]))
    return decoder_error(e, "unpark");
  for (uint32_t i = 0; i < SNAPSHOTS; ++i)
    e->snapshots[i].valid = 0;
  memcpy(e->live, q->ids, (size_t)q->len * sizeof *q->ids);
  e->live_len = q->len;
  e->greedy_prompt = 0;
  e->live_bank = q->bank;
  memcpy(e->live_carry, q->carry, sizeof e->live_carry);
  e->live_ok = 1;
  adopt_marks(e, q, q->len, 1);
  drop_parked(q);
  return 0;
}

// Restore parked q's caches up to its save point at len; the device then
// holds that prefix with its save points. Move them only when the caller
// will consume the parked slot immediately.
static int unpark_to(qd_engine *e, parked *q, uint32_t len, int consuming) {
  if (cache_transfer(e, q, len, RESTORE, NULL))
    return fail(e->error, sizeof e->error, "cannot restore a parked conversation");
  for (uint32_t i = 0; i < MARKS; ++i)
    if (q->marks[i].valid && q->marks[i].len <= len &&
        tail_copy(e, q->marks[i].len, q->marks[i].tail, 0))
      return fail(e->error, sizeof e->error, "cannot restore a parked conversation");
  e->live_ok = 0;
  e->live_len = 0;
  for (uint32_t i = 0; i < SNAPSHOTS; ++i)
    e->snapshots[i].valid = 0;
  adopt_marks(e, q, len, consuming);
  q->tick = ++e->tick;
  return 0;
}

// Move just the prompt back to the device. A different budget or a sampled
// request may branch, so leave the original continuation parked in that case.
static int unpark_prompt(qd_engine *e, parked *q, int consuming) {
  snapshot *s = &q->prompt;
  if (unpark_to(e, q, s->len, consuming))
    return -1;
  if (tail_copy(e, s->len, s->tail, 0))
    return fail(e->error, sizeof e->error, "cannot restore the parked prompt");
  q->bytes -= prompt_bytes(e, s);
  free(s->tail);
  s->tail = NULL;
  release_snapshot(&e->snapshots[0]);
  e->snapshots[0] = *s;
  memset(s, 0, sizeof *s);
  if (consuming)
    drop_parked(q);
  return 0;
}

static int qwen4_stream(qd_adapter *a, const qd_engine_request *q,
                        qd_engine_result *r) {
  qd_engine *e = (qd_engine *)a;
  const qd_engine_options *o = &e->options;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  const uint32_t *ids = q->ids;
  uint32_t count = q->count, tokens = q->max_tokens;
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  if (!o->depth && !e->dflash)
    return fail(e->error, sizeof e->error, "streaming needs an MTP or DFlash2 engine");
  if (!qd_request_fits(o->capacity, count, tokens))
    return fail(e->error, sizeof e->error,
                "the request must stay below position %u and within the "
                "capacity %u",
                LIMIT, o->capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->ple.vocab)
      return fail(e->error, sizeof e->error, "token ID outside the vocabulary");
  qd_decoder *d = e->decoder;
  uint32_t limit = o->vocab_limit ? o->vocab_limit : (uint32_t)e->ple.vocab;
  if (q->vision && (q->reuse || !qv_valid(q->vision, ids, count, QV_DIM)))
    return fail(e->error, sizeof e->error, "invalid image request");
  qd_decoder_vision(d, q->vision);
  const qd_engine_sampling *qs = q->sampling;
  int sampling = qs && qs->temperature > 0;
  // The deepest reusable state.
  uint32_t start = 0, source = QD_REUSE_NONE;
  snapshot *from = NULL;
  int unparked = 0;
  uint32_t shared = 0;
  // The final ID is returned without being written to the cache.
  uint32_t write_end = count + tokens - 1;
  double park_begin = now();
select:
  start = 0, source = QD_REUSE_NONE, from = NULL;
  if (q->reuse && e->used) {
    if (e->live_ok && e->live_len < count && prefix_of(e->live, e->live_len, ids, count))
      start = e->live_len, source = QD_REUSE_LIVE;
    for (uint32_t i = 0; i < SNAPSHOTS; ++i) {
      snapshot *s = &e->snapshots[i];
      if (!reusable_prompt(s, ids, count, sampling))
        continue;
      if (s->len == count) {
        from = s, start = count, source = QD_REUSE_EXACT;
        break;
      }
      if (s->len > start)
        from = s, start = s->len, source = QD_REUSE_SNAPSHOT;
    }
    if (source != QD_REUSE_EXACT)
      for (uint32_t i = 0; i < MARKS; ++i) {
        snapshot *s = &e->marks[i];
        if (s->len > start && mark_in(s, ids, count))
          from = s, start = s->len, source = QD_REUSE_SNAPSHOT;
      }
    if (source == QD_REUSE_LIVE)
      from = NULL;
  }
  if (q->reuse && e->used && e->options.park_count && !unparked) {
    // A parked conversation this prompt continues further than the device's
    // state, or a request that overwrites the resident conversation.
    // The whole of a parked conversation, or one of its save points.
    parked *best = NULL;
    uint32_t best_len = start;
    for (uint32_t i = 0; i < PARK_SLOTS; ++i) {
      parked *p = &e->parks[i];
      if (!p->valid)
        continue;
      // Only a prompt with its scores can satisfy an exact repeat.
      if (start < count && p->prompt.valid && p->prompt.len == count &&
          prefix_of(p->ids, count, ids, count)) {
        best = p;
        best_len = count;
        break;
      }
      if (p->len < count && p->len > best_len && prefix_of(p->ids, p->len, ids, count)) {
        best = p, best_len = p->len;
        continue;
      }
      for (uint32_t j = 0; j < MARKS; ++j) {
        const snapshot *m = &p->marks[j];
        if (m->valid && m->len < count && m->len > best_len &&
            prefix_of(p->ids, m->len, ids, count))
          best = p, best_len = m->len;
      }
    }
    point here = resident(e);
    // How much of the prompt the resident or a parked conversation shares,
    // for the log: a long share with no reuse means a rewritten history.
    uint32_t share = 0;
    while (share < here.len && share < count && here.ids[share] == ids[share])
      ++share;
    for (uint32_t i = 0; i < PARK_SLOTS; ++i) {
      parked *p = &e->parks[i];
      uint32_t k = 0;
      while (p->valid && k < p->len && k < count && p->ids[k] == ids[k])
        ++k;
      if (k > share)
        share = k;
    }
    r->shared = shared = share;
    e->failed = 1;
    // An immediate greedy retry with the same budget regenerates the
    // resident suffix. Avoid parking an entire duplicate context. Still
    // restore the prompt and run decode, including all stream callbacks.
    int greedy = !q->sampling || q->sampling->temperature == 0;
    int retry = greedy && source == QD_REUSE_EXACT && here.ids == e->live &&
                count == e->greedy_prompt && tokens == e->greedy_budget;
    int exact = best && best_len == count;
    int consuming = best && (best_len == best->len ||
                             (exact && greedy && best->greedy_budget == tokens));
    if (here.len > start && !retry && park(e, &here, best, consuming, start))
      return fail(e->error, sizeof e->error, "cannot park the conversation");
    if (best) {
      // Restoring a prefix can itself overwrite another parked suffix.
      if (preserve_pages(e, write_end, consuming ? best : NULL))
        return -1;
      int rc = exact ? unpark_prompt(e, best, consuming)
                     : consuming ? unpark(e, best) : unpark_to(e, best, best_len, 0);
      if (rc)
        return -1;
      unparked = 1;
      e->failed = 0;
      goto select;
    }
    e->failed = 0;
  }
  e->failed = 1; // until the request completes
  // Even a request with reuse disabled can overwrite parked state.
  // Prefill and speculative verification stay within the request budget.
  if (!unparked && o->park_count && preserve_pages(e, write_end, NULL))
    return -1;
  r->park_s = now() - park_begin;
  double reset = now();
  if (!q->reuse || !e->used) {
    forget(e);
  } else {
    // State past the start will be rewritten.
    for (uint32_t i = 0; i < SNAPSHOTS; ++i)
      if (e->snapshots[i].len > start)
        e->snapshots[i].valid = 0;
    for (uint32_t i = 0; i < MARKS; ++i)
      if (e->marks[i].len > start)
        e->marks[i].valid = 0;
  }
  e->live_ok = 0;
  if (source == QD_REUSE_NONE) {
    if (e->used && reset_request(e))
      return -1;
    if (qd_decoder_start(d, 0, 0, (uint32_t)e->ple.eos, (uint32_t)e->ple.eos) ||
        (o->depth && qd_decoder_mtp(d, o->depth, limit, 0, o->batch_verify)))
      return decoder_error(e, "start");
    qd_decoder_carry(d, NULL);
  } else if (from) {
    uint32_t p = from->len;
    if (state_copy(e, from->bank, from->data, 0))
      return fail(e->error, sizeof e->error, "cannot restore the state");
    uint32_t older = p >= 2 ? ids[p - 2] : (uint32_t)e->ple.eos;
    if (qd_decoder_start(d, p, from->bank, older, ids[p - 1]) ||
        (o->depth && qd_decoder_mtp(d, o->depth, limit, p - 1, o->batch_verify)))
      return decoder_error(e, "restore");
    qd_decoder_carry(d, o->depth ? from->hidden : NULL);
  } else {
    qd_decoder_carry(d, o->depth ? e->live_carry : NULL);
    if (o->depth && qd_decoder_mtp(d, o->depth, limit, start - 1, o->batch_verify))
      return decoder_error(e, "continue");
  }
  r->reset_s = now() - reset;
  r->reused = start;
  if (qd_decoder_sampling(d, qs)) {
    qd_decoder_sampling(d, NULL);
    return decoder_error(e, "sampling");
  }
  r->reuse_source = unparked && source != QD_REUSE_NONE ? QD_REUSE_PARKED : source;
  e->used = 1;
  uint32_t *out = malloc((size_t)tokens * sizeof *out);
  if (!out)
    return fail(e->error, sizeof e->error, "out of memory");
  uint16_t hidden[8192];
  double begin = now();
  uint32_t first;
  if (source == QD_REUSE_EXACT) {
    first = sampling ? qd_decoder_draw(d, from->logits, 0) : from->first;
    memcpy(hidden, from->hidden, sizeof hidden);
    qd_decoder_carry(d, NULL);
  } else {
    // Chunks of up to o->chunk rows from start, broken at the splits. With
    // parking the prefill also stops at every MARK_EVERY positions to keep
    // a save point.
    uint32_t chunk = o->short_chunk && o->short_chunk < o->chunk && count <= 4096
                         ? o->short_chunk : o->chunk;
    int marking = q->reuse && o->park_count;
    uint32_t fork = marking && shared >= start + FORK_MIN && shared < count &&
                            shared % MARK_EVERY
                        ? shared
                        : 0;
    // Keep the last whole cold chunk below the normal mark interval.
    // Do not repartition chunks or add marks during a continuation.
    uint32_t early = marking && q->early_mark && !start && !fork && !q->split_count &&
                             count < MARK_EVERY && count > 4096 && chunk
                         ? ((count - 1) / chunk) * chunk : 0;
    r->fork = fork;
    uint32_t total = 0, position, bank, older, last;
    for (uint32_t from_at = start; from_at < count;) {
      uint32_t stop = count;
      if (marking && (from_at / MARK_EVERY + 1) * MARK_EVERY < count)
        stop = (from_at / MARK_EVERY + 1) * MARK_EVERY;
      if (early > from_at && early < stop)
        stop = early;
      if (fork > from_at && fork < stop)
        stop = fork;
      uint32_t *chunks = e->chunks + total, n = 0;
      for (uint32_t at = from_at; at < stop;) {
        uint32_t end = at + chunk < stop ? at + chunk : stop;
        for (uint32_t i = 0; i < q->split_count; ++i)
          if (q->splits[i] > at && q->splits[i] < end)
            end = q->splits[i];
        chunks[n++] = end - at;
        at = end;
      }
      if (qd_decoder_prefill(d, ids + from_at, stop - from_at, chunks, n, &first,
                             hidden, e->seconds + total)) {
        free(out);
        return decoder_error(e, "prefill");
      }
      total += n;
      qd_decoder_state(d, &position, &bank, &older, &last);
      if (stop < count) {
        // The head learns this last row with the next segment's first ID.
        take_into(e, e->marks, MARKS, ids, stop, bank, 0, hidden, NULL, 0);
        qd_decoder_carry(d, hidden);
      }
      from_at = stop;
    }
    r->chunks = total;
    r->chunk_seconds = e->seconds;
    const uint16_t *logits = qd_decoder_prefill_logits(d);
    if (q->reuse) {
      take_snapshot(e, ids, count, bank, first, hidden);
      // Keep the logits with it so an exact repeat can be sampled again.
      for (uint32_t i = 0; i < SNAPSHOTS && logits; ++i) {
        snapshot *s = &e->snapshots[i];
        if (s->valid && s->len == count && prefix_of(s->ids, count, ids, count) &&
            (s->logits || (s->logits = malloc(VOCAB_IDS * 2)))) {
          memcpy(s->logits, logits, VOCAB_IDS * 2);
          s->has_logits = 1;
        }
      }
    }
    if (sampling && logits)
      first = qd_decoder_draw(d, logits, 0);
  }
  if (first >= VOCAB_IDS) {
    qd_decoder_sampling(d, NULL);
    free(out);
    forget(e);
    return fail(e->error, sizeof e->error, "invalid first token");
  }
  double first_at = now();
  r->first_id_s = first_at - begin;
  double gpu = qd_decoder_gpu_seconds(d);
  uint32_t overlapped = qd_decoder_overlapped(d);
  uint32_t stats[5];
  if (sampling)
    qd_decoder_seen(d, first);
  if (qd_decoder_stream(d, q->emit, q->context, q->stops, q->stop_count) ||
      qd_decoder_copy(d, o->copy_gram, copy_limit(o), ids, count,
                      count + tokens) ||
      qd_decoder_speculate(d, first, hidden, tokens, out, NULL, stats)) {
    qd_decoder_stream(d, NULL, NULL, NULL, 0);
    qd_decoder_sampling(d, NULL);
    free(out);
    forget(e);
    return decoder_error(e, "speculate");
  }
  qd_decoder_stream(d, NULL, NULL, NULL, 0);
  qd_decoder_sampling(d, NULL);
  uint32_t n = qd_decoder_generated(d);
  memcpy(r->mtp, stats, sizeof r->mtp);
  qd_decoder_copy_stats(d, r->copy);
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = qd_decoder_gpu_seconds(d) - gpu;
  r->overlapped = qd_decoder_overlapped(d) - overlapped;
  r->variants = qd_decoder_variants(d);
  r->evictions = qd_decoder_evictions(d);
  r->scratch_bytes = qd_model_scratch_bytes(e->model);
  // The trunk now holds the prompt and every output ID but the last.
  uint32_t position, bank, older, last;
  qd_decoder_state(d, &position, &bank, &older, &last);
  if (n && position == count + n - 1 &&
      (e->dflash || qd_decoder_head_offset(d) + 1 == position)) {
    memcpy(e->live, ids, (size_t)count * sizeof *ids);
    memcpy(e->live + count, out, (size_t)(n - 1) * sizeof *out);
    e->live_len = position;
    e->greedy_prompt = sampling ? 0 : count;
    e->greedy_budget = tokens;
    e->live_bank = bank;
    memcpy(e->live_carry, qd_decoder_last_hidden(d), sizeof e->live_carry);
    e->live_ok = 1;
  } else {
    e->live_len = 0;
  }
  if (q->vision) {
    forget(e);
    qd_decoder_vision(d, NULL);
  }
  free(out);
  r->parked_bytes = parked_total(e, NULL, NULL, &r->parked);
  e->failed = 0;
  return 0;
}

static const char *qwen4_error(const qd_adapter *a) {
  return ((const qd_engine *)a)->error;
}

static const char *qwen4_draft_mode(const qd_adapter *a) {
  const qd_engine *e = (const qd_engine *)a;
  if (e->dflash)
    return "dflash2";
  if (e->options.depth)
    return "mtp";
  return "plain";
}

static void qwen4_close(qd_adapter *a) {
  qd_engine *e = (qd_engine *)a;
  if (!e)
    return;
  qd_decoder_free(e->decoder);
  qd_model_free(e->model);
  qd_dflash_free(e->dflash);
  qd_weights_free(e->mtp);
  qd_weights_free(e->backbone);
  qd_ple_tables_free(&e->ple);
  if (e->opened)
    stage_close();
  free(e->chunks);
  free(e->seconds);
  free(e->live);
  for (uint32_t i = 0; i < SNAPSHOTS; ++i)
    release_snapshot(&e->snapshots[i]);
  for (uint32_t i = 0; i < MARKS; ++i) {
    free(e->marks[i].ids);
    free(e->marks[i].data);
  }
  for (uint32_t i = 0; i < PARK_SLOTS; ++i)
    drop_parked(&e->parks[i]);
  free(e);
}

#undef qd_engine

const qd_adapter_ops qd_qwen4_adapter_ops = {
    .arch = QD_ARCH_QWEN4,
    .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_NVFP4 | QD_CAP_COPIES | QD_CAP_MTP | QD_CAP_DFLASH | QD_CAP_IMAGE,
    .name = "qwen4",
    .open = qwen4_open,
    .close = qwen4_close,
    .generate = qwen4_generate,
    .stream = qwen4_stream,
    .capacity = qwen4_capacity,
    .warm = qwen4_warm,
    .error = qwen4_error,
    .draft_mode = qwen4_draft_mode,
};
