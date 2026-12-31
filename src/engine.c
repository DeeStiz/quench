// A greedy request in C: tools/native_generate.py's native paths (C prefill,
// then the C decode or MTP loop) with the checkpoint bound and the state
// created in C.
#include "engine.h"
#include "qwen4_park.h"
#include "qwen4_config.h"
#include "q4_kv_store.h"

#include "adapter.h"
#include "checkpoint.h"
#include "decode_graph.h"
#include "dflash.h"
#include "growing_kv.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "ple_layout.h"
#include "stage_device.h"
#include "turn_state.h"
#include "verify_width.h"
#include "vision.h"

#include <dispatch/dispatch.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "optimization_runtime.h"

static uint32_t copy_limit(const qd_engine_options *o) {
  return o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT;
}

enum {
  VOCAB_IDS = Q4_VOCAB_IDS,
  LIMIT = QD_ENGINE_MAX_CAPACITY,
  MAX_CHUNKS = LIMIT + 1,
};

typedef struct qwen4_engine qwen4_engine;
#define qd_engine qwen4_engine
struct qwen4_engine {
  qd_engine_options options;
  qwen4_config config; // the checkpoint's layers (src/qwen4_config.c)
  qd_weights *backbone, *mtp;
  qd_dflash *dflash;
  qd_ple_tables ple;
  qd_model *model;
  qd_decoder *decoder;
  int opened, used, failed, plain_scores;
  double bind_s, prewarm_s;
  uint32_t prewarm_variants;
  uint32_t *chunks; // MAX_CHUNKS prefill chunk sizes
  double *seconds;  // and their times
  qwen4_park_state park;
  qd_growing_kv kv; // keys, values and index keys of every attention layer
  q4_kv_store *kv_store;
  q4_kv_options *backing;
  uint32_t kv_layers;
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

// ---- Engine ---------------------------------------------------------------


static int model_error(qd_engine *e, const char *what) {
  return fail(e->error, sizeof e->error, "%s: %s", what, qd_error(e->model));
}

static int decoder_error(qd_engine *e, const char *what) {
  return fail(e->error, sizeof e->error, "%s: %s", what,
              qd_decoder_error(e->decoder));
}

size_t stage_length(unsigned index);

// Bytes of a position in one head of the keys or values.
static uint32_t kv_k_row(const qd_engine *e) {
  return qd_kv_k_row_bytes(qd_model_has_quant_kv(e->model), 256u);
}
static uint32_t kv_v_row(const qd_engine *e) {
  return qd_kv_v_row_bytes(qd_model_has_quant_kv(e->model), 256u);
}

// The state name of layer i, or of the draft head after the last layer.
// Returns 0 when it has no attention caches.
static int attention_state(const qd_engine *e, uint32_t i, char *name, size_t size) {
  uint32_t layers = e->config.layers;
  if (i < layers ? !e->config.kinds[i] : !e->options.depth)
    return 0;
  if (i < layers)
    snprintf(name, size, "state.layers.%u", i);
  else
    snprintf(name, size, "state.mtp");
  return 1;
}

// Keep the index on the GPU, sharing just one pair of BF16 attention
// buffers across layers. Each append uses the original absolute positions.
static int backed_caches(qd_engine *e) {
  const q4_kv_options *b = e->backing;
  uint32_t capacity = e->options.capacity;
  size_t bytes = (size_t)capacity * Q4_KV_HEADS * Q4_HEAD_DIM * 2;
  int keys = stage_buffer(bytes), values = stage_buffer(bytes);
  if (keys < 0 || values < 0)
    return -1;
  for (uint32_t i = 0; i < e->config.layers; ++i) {
    if (!e->config.kinds[i])
      continue;
    char name[64];
    snprintf(name, sizeof name, "state.layers.%u.keys", i);
    if (qd_bind(e->model, name, (uint32_t)keys, bytes))
      return -1;
    snprintf(name, sizeof name, "state.layers.%u.values", i);
    if (qd_bind(e->model, name, (uint32_t)values, bytes))
      return -1;
    ++e->kv_layers;
  }
  e->kv_store = q4_kv_open(e->kv_layers, capacity, b->int8, b->disk, b->cache_blocks);
  return e->kv_store ? 0 : -1;
}

// Bind keys, values and index keys that grow with the conversation. The builder
// creates every other cache itself, and these too at a small capacity.
static int grow_caches(qd_engine *e) {
  uint32_t capacity = e->options.capacity, count = 0;
  char state[32], name[64];
  if (capacity <= QD_KV_START)
    return 0;
  for (uint32_t i = 0; i <= e->config.layers; ++i)
    count += (uint32_t)attention_state(e, i, state, sizeof state);
  e->kv.name = "Qwen4";
  e->kv.capacity = capacity;
  uint32_t k_row = kv_k_row(e), v_row = kv_v_row(e);
  int kv_k, kv_v;
  if (k_row == v_row) {
    kv_k = qd_kv_add(&e->kv, k_row, 2, 2u * count);
    kv_v = kv_k < 0 ? -1 : kv_k + (int)count;
  } else {
    kv_k = qd_kv_add(&e->kv, k_row, 2, count);
    kv_v = kv_k < 0 ? -1 : qd_kv_add(&e->kv, v_row, 2, count);
  }
  int index = kv_v < 0 ? -1 : qd_kv_add(&e->kv, 256, 1, count);
  if (index < 0 || qd_kv_reserve(&e->kv, QD_KV_START))
    return -1;
  static const char *const parts[] = {"keys", "values", "index"};
  for (uint32_t i = 0; i <= e->config.layers; ++i)
    for (uint32_t j = 0; j < 3 && attention_state(e, i, state, sizeof state); ++j) {
      uint32_t handle = (uint32_t)(j == 0 ? kv_k++ : j == 1 ? kv_v++ : index++);
      snprintf(name, sizeof name, "%s.%s", state, parts[j]);
      if (qd_bind(e->model, name, handle, stage_length(handle)))
        return -1;
    }
  qd_model_reserve(e->model, qd_kv_reserve, &e->kv);
  e->park.reserve = qd_kv_reserve;
  e->park.reserve_ctx = &e->kv;
  return 0;
}

// The position-indexed caches of each attention layer and the draft head:
// keys and values (two heads of 256 bf16 per position), index keys (128 bf16)
// and positions, and above 2,048 keys the block bank (one row per four
// positions). See attention_append and pool_index.
static int find_parts(qd_engine *e) {
  // pooled and block_positions are pure per-step scratch (written by pool_index
  // and consumed immediately by normalize_rope). index and positions are only
  // read for the trailing incomplete 4-token block [len & ~3u .. len - 1], so
  // we park only those <= 3 rows per saved point instead of all len positions.
  const struct {
    const char *name;
    uint32_t heads, per, unit;
    int optional, tail_only;
  } shapes[] = {{"keys", 2, 1, kv_k_row(e), 0, 0},
                {"values", 2, 1, kv_v_row(e), 0, 0},
                {"index", 1, 1, 256, 0, 1},
                {"positions", 1, 1, 4, 0, 1},
                {"bank", 1, 4, 256, 1, 0}};
  uint64_t capacity = e->options.capacity;
  e->park.part_count = 0;
  e->park.tail_part_count = 0;
  e->park.tail_bytes = 0;
  for (uint32_t i = 0; i <= e->config.layers; ++i) {
    char state[32], name[64];
    if (!attention_state(e, i, state, sizeof state))
      continue;
    for (size_t j = 0; j < sizeof shapes / sizeof *shapes; ++j) {
      uint32_t handle;
      snprintf(name, sizeof name, "%s.%s", state, shapes[j].name);
      if (qd_binding(e->model, name, &handle)) {
        if (shapes[j].optional)
          continue;
        return -1;
      }
      q4_cache_part *c = shapes[j].tail_only
                             ? &e->park.tail_parts[e->park.tail_part_count++]
                             : &e->park.parts[e->park.part_count++];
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
        e->park.tail_bytes += 4 * c->unit;
    }
  }
  return 0;
}

static int setup(qd_engine *e, const char *directory, const char *metallib) {
  const qd_engine_options *o = &e->options;
  e->park.disk.lock_fd = -1;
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
  int disk = o->prefix_dir && *o->prefix_dir;
  if (disk != !!o->prefix_bytes ||
      (disk && (!o->park_count || !o->park_bytes)))
    return fail(error, size,
                "Qwen4 disk prefix reuse requires a directory, a disk budget and host parking");
  const qd_qwen4_options *policy = o->ext_arch == QD_ARCH_QWEN4 ? o->arch_ext : NULL;
  if (policy && policy->park_tokens) {
    if (!disk || policy->park_tokens > LIMIT || policy->park_tokens % Q4_MARK_EVERY)
      return fail(error, size, "Qwen4 incremental prefixes need disk parking and 8192-token steps");
    e->park.disk_tokens = policy->park_tokens;
  }
  e->backing = policy ? policy->kv_backing : NULL;
  if (e->backing && (o->depth || use_dflash || o->kv_cache_q4 || o->masked_attention ||
                     o->park_count || disk))
    return fail(error, size, "KV backing requires plain fixed-token Qwen4 with BF16 attention");
  qd_hardware hw;
  const qd_hardware *device = qd_hardware_probe(&hw) ? NULL : &hw;
  qd_optimization choice = qd_resolve_optimization(
      QD_ARCH_QWEN4, o, device, !policy || !policy->nonauto, directory, metallib);
  // Recheck eligibility at graph construction. Calibration can select
  // strict rows or corrected MTP, never opt a row path into matrix rounding.
  if (policy && !policy->nonauto && !getenv("QUENCH_QWEN4_VERIFY") &&
      qd_optimization_device(device) && qd_rows_mtp_compatible(o)) {
    if (policy->calibrated_verifier == QD_VERIFY_ROWS_ONLY)
      choice = (qd_optimization){QD_VERIFY_ROWS_ONLY, "local exact-ID comparison"};
    else if (policy->calibrated_verifier == QD_VERIFY_ROWS_MTP &&
             choice.selected != QD_VERIFY_ROWS_MTP && qd_rows_mtp_settings(o) &&
             qd_optimization_qualified(directory, metallib))
      choice = (qd_optimization){QD_VERIFY_ROWS_MTP, "local exact-ID comparison"};
  }
  const char *route = qd_verify_name(choice.selected);
  if (policy && policy->explain)
    fprintf(stderr, "quench: Qwen4, verifier %s (%s), depth %u, chunk %u, KV %s\n",
            route, choice.reason, o->depth, o->chunk, qd_kv_name(o->kv_cache_q4));
  const int int8 = !o->masked_attention && device &&
                   qd_int8_prefill((qd_prefill)o->prefill, device, NULL, 0);
  uint8_t disk_key[32] = {0};
  if (disk && q4_park_disk_key(directory, o->dflash_dir, metallib,
                               o->kv_cache_q4, o->depth, o->batch_verify,
                               o->vocab_limit, o->masked_attention,
                               o->prime_parts, o->short_chunk, o->capacity,
                               o->chunk, route, int8, disk_key))
    return fail(error, size, "cannot identify files for Qwen4 disk prefix reuse");
  qwen4_config *c = &e->config;
  if (qwen4_config_read(directory, c, error, size))
    return -1;
#ifdef QD_DRAFT_ROUTER
  // The fixed-token experiment uses ordinary DFlash2 verifier settings.
  // Also bind the MTP weights and allocate and prime their KV history.
  if (!use_dflash || !o->batch_verify || o->kv_cache_q4 || o->park_count ||
      (o->dflash_max_rows && o->dflash_max_rows != QD_DFLASH_BLOCK))
    return fail(error, size, "router needs eight-row DFlash2 and BF16 KV");
  e->options.depth = 2;
  e->options.vocab_limit = 32768;
#endif
  const uint8_t *kinds = c->kinds;
  if (stage_open(metallib))
    return fail(error, size, "%s", stage_open_error());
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
  // A tap past the last layer would never be captured (build_trunk).
  if (e->dflash && qwen4_config_taps(c->layers, qd_dflash_tap_layers(e->dflash),
                                     QD_DFLASH_TAPS, error, size))
    return -1;
  if (!(e->model = qd_model_new(o->capacity, c->layers, kinds, c->ple_layer)))
    return fail(error, size, "invalid capacity %u", o->capacity);
  if (qd_model_set_ple_row(e->model, e->ple.row) ||
      qd_model_bind_weights(e->model, e->backbone) ||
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
    qd_model_int8_prefill(e->model, int8);
    if (!qd_model_rows_mtp(e->model, route, o->depth, batch, o->kv_cache_q4))
      qd_model_matrix_verify(e->model, choice.selected == QD_VERIFY_MATRIX);
    if (o->kv_cache_q4)
      qd_model_quant_kv(e->model, o->kv_cache_q4);
    if (batch)
      qd_model_deferred_delta(e->model, 1);
  }
  qd_model_own_state(e->model, batch);
  if (e->backing ? backed_caches(e) : grow_caches(e))
    return fail(error, size, "cannot allocate the attention caches");
  if (qd_prepare(e->model))
    return model_error(e, "prepare");
  {
    char name[64];
    uint32_t n = 0;
    e->park.park_count = o->park_count;
    e->park.park_bytes = o->park_bytes;
    for (uint32_t i = 0; i < c->layers; ++i) {
      if (kinds[i])
        continue;
      static const char *const parts[] = {"conv", "recurrent"};
      for (uint32_t p = 0; p < 2; ++p, ++n) {
        e->park.state_sizes[n] = p ? Q4_DELTA_RECURRENT_STATE * 4 : Q4_DELTA_CONV_STATE * 2;
        for (uint32_t bank = 0; bank < 2; ++bank) {
          snprintf(name, sizeof name, "state.layers.%u.%s.%u", i, parts[p], bank);
          if (qd_binding(e->model, name, &e->park.state_handles[bank][n]))
            return model_error(e, "state");
        }
      }
    }
    if (qd_binding(e->model, "ple.conv_state", &e->park.state_handles[0][n]))
      return model_error(e, "state");
    e->park.state_handles[1][n] = e->park.state_handles[0][n];
    e->park.state_sizes[n++] = Q4_PLE_CONV_STATE * 2;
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
          e->park.state_handles[0][n] = e->park.state_handles[1][n] = h;
          e->park.state_sizes[n++] = stage_length(h);
        }
      }
    }
    e->park.state_count = n;
    for (uint32_t i = 0; i < n; ++i)
      e->park.state_bytes += e->park.state_sizes[i];
    if (!(e->park.live = malloc((size_t)o->capacity * sizeof *e->park.live)))
      return fail(error, size, "out of memory");
  }
  if (find_parts(e))
    return fail(error, size, "cannot find the attention caches to park");
  if (disk) {
    uint8_t check[32];
    if (q4_park_disk_key(directory, o->dflash_dir, metallib, o->kv_cache_q4,
                         o->depth, o->batch_verify, o->vocab_limit,
                         o->masked_attention, o->prime_parts, o->short_chunk,
                         o->capacity, o->chunk, route, int8, check) ||
        memcmp(check, disk_key, sizeof check))
      return fail(error, size, "cannot establish a stable Qwen4 prefix cache");
    if (e->park.disk_tokens) {
      // Separate from full snapshots. All caps use the same sequence of
      // boundaries and may share segments, but narrow rows change the state.
      uint32_t layout[10] = {[8] = Q4_MARK_EVERY, [9] = o->narrow_below};
      memcpy(layout, disk_key, sizeof disk_key);
      qp_sha256(layout, sizeof layout, disk_key);
    }
    if (q4_park_disk_open(&e->park, o->prefix_dir, o->prefix_bytes, disk_key,
                          error, size))
      return -1;
  }
  if (!(e->decoder = qd_decoder_new(e->model)))
    return fail(error, size, "cannot create the decoder");
  if (e->kv_store)
    qd_decoder_kv_store(e->decoder, e->kv_store, e->kv_layers);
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
  const qd_qwen4_options *own = o->ext_arch == QD_ARCH_QWEN4 ? o->arch_ext : NULL;
  if (own && own->bulk_copy && (!o->copy_gram || !e->dflash))
    return fail(error, size, "bulk copies require DFlash2 and copied drafts");
  qd_decoder_bulk_copy(e->decoder, own && own->bulk_copy);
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

void qd_engine_resolve_mtp(const char *directory, qd_engine_options *o) {
  if (!o->depth || !o->mtp_optional)
    return;
  char error[256];
  qd_checkpoint *c = qd_checkpoint_open(directory, error, sizeof error);
  if (!c)
    return; // The engine will report a checkpoint error.
  o->mtp_optional = 0;
  int found = qd_checkpoint_payload(c, QD_MTP) > 0;
  qd_checkpoint_close(c);
  if (found)
    return;
  // Text-only exports (mlx-lm) leave the MTP head out.
  o->depth = 0;
  o->vocab_limit = 0;
  o->batch_verify = 0;
  o->copy_gram = o->copy_limit = 0;
}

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
  qd_engine_resolve_mtp(directory, &e->options);
  if (setup(e, directory, metallib)) {
    fail(error, error_size, "%s", e->error);
    qwen4_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static int park_error(qd_engine *e) {
  return fail(e->error, sizeof e->error, "%s",
              e->park.error[0] ? e->park.error : "parking error");
}

static void forget(qd_engine *e) { q4_park_forget(&e->park); }

static double qwen4_warm(qd_adapter *a) {
  qd_engine *e = (qd_engine *)a;
  return e && e->decoder ? stage_warm_residency() : -1;
}

// At position zero the only live inputs are the same rolling state
// restored from a snapshot. Start in bank zero. Attention appends new
// positions before reading them, including the MTP prefix and index.
// Keep qd_model_reset_state available for a full clear of owned buffers.
static int reset_request(qd_engine *e) {
  void *buffers[Q4_STATE_PARTS];
  for (uint32_t i = 0; i < e->park.state_count; ++i) {
    void *data = stage_data(e->park.state_handles[0][i]);
    if (!data)
      return fail(e->error, sizeof e->error, "cannot reset the rolling state");
    buffers[i] = data;
  }
  void *const *ptrs = buffers;
  const uint64_t *sizes = e->park.state_sizes;
  dispatch_apply(e->park.state_count, DISPATCH_APPLY_AUTO, ^(size_t i) {
    memset(ptrs[i], 0, sizes[i]);
  });
  return 0;
}

static int preserve_pages(qd_engine *e, uint32_t end, const q4_parked *consuming) {
  return q4_preserve_pages(&e->park, end, consuming) ? park_error(e) : 0;
}

static int qwen4_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                          uint32_t tokens, uint32_t *out,
                          qd_engine_result *r) {
  qd_engine *e = (qd_engine *)a;
  e->plain_scores = 0;
  const qd_engine_options *o = &e->options;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  if (e->kv_store && e->used)
    return fail(e->error, sizeof e->error, "KV backing requires one request per engine");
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
  for (uint32_t i = 0; i < stop; i += chunks[n++])
    chunks[n] = qd_prompt_rows(o->chunk, o->narrow_below, stop - i);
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
  uint16_t hidden[Q4_STREAMS];
  double start = now();
  qd_decoder *d = e->decoder;
  qd_decoder_vision(d, NULL);
  if (qd_decoder_start(d, 0, 0, (uint32_t)e->ple.eos, (uint32_t)e->ple.eos) ||
      (qd_decoder_prefill_ahead(d, NULL, 0, count), 0) ||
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
  if (e->kv_store)
    e->backing->stats = q4_kv_get_stats(e->kv_store);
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

static int unpark(qd_engine *e, q4_parked *q) {
  if (q4_unpark_copy(&e->park, q))
    return park_error(e);
  uint32_t older = q->len >= 2 ? q->ids[q->len - 2] : (uint32_t)e->ple.eos;
  if (qd_decoder_start(e->decoder, q->len, q->bank, older, q->ids[q->len - 1]))
    return decoder_error(e, "unpark");
  q4_unpark_commit(&e->park, q);
  return 0;
}

// Where a prompt stops for save points, and the chunks up to each stop.
typedef struct {
  const qd_engine_request *q;
  uint32_t count, start, chunk, narrow_below;
  uint32_t grid, early, fork, disk_mark; // 0: none
  int marking;
} prompt_plan;

// Fill the chunks from `from` to the next stop, and return that stop.
static uint32_t prompt_segment(const prompt_plan *p, uint32_t from, uint32_t *chunks, uint32_t *n) {
  const uint32_t regular = (from / Q4_MARK_EVERY + 1) * Q4_MARK_EVERY;
  const uint32_t stops[] = {p->marking ? regular : 0, p->early, p->disk_mark, p->fork};
  uint32_t stop = p->count;
  for (size_t i = 0; i < sizeof stops / sizeof *stops; ++i)
    if (stops[i] > from && stops[i] < stop)
      stop = stops[i];
  *n = 0;
  for (uint32_t at = from; at < stop;) {
    uint32_t end = at + qd_prompt_rows(p->chunk, p->narrow_below, stop - at);
    // Finish the interrupted chunk, then return to cold boundaries.
    if (at == p->start && p->grid && at % p->grid)
      end = at + p->grid - at % p->grid;
    for (uint32_t i = 0; i < p->q->split_count; ++i)
      if (p->q->splits[i] > at && p->q->splits[i] < end)
        end = p->q->splits[i];
    chunks[(*n)++] = end - at;
    at = end;
  }
  return stop;
}

// Forwards the decoder's per-segment chunk boundaries to the request's
// prefill callback in prompt positions, counting the chunks it completed.
typedef struct {
  const qd_engine_request *q;
  uint32_t offset, completed;
} q4_progress;

static int q4_on_progress(void *context, uint32_t done, uint32_t total) {
  q4_progress *p = context;
  (void)total;
  ++p->completed;
  return p->q->prefill_progress(p->q->context, p->offset + done, p->q->count);
}

typedef struct {
  const qd_engine_request *q;
  qwen4_park_state *pk;
  uint32_t prompt_count;
  int plain;
} q4_preempt_ctx;

static int q4_check_preempt(void *ctx, uint32_t generated) {
  q4_preempt_ctx *pc = ctx;
  if (!pc->q->preempt_check || !pc->q->turn_out ||
      pc->q->stop_count > QD_TURN_MAX_STOPS ||
      !pc->q->preempt_check(pc->q->context, generated))
    return 0;
  if (!pc->q->turn_max_bytes)
    return 1;
  uint32_t pos = pc->prompt_count + generated - 1u;
  uint64_t dev = q4_park_turn_bytes(pc->pk, pos);
  uint64_t carry = pc->plain ? 0 : (uint64_t)Q4_STREAMS * sizeof(uint16_t);
  return qd_turn_fits(pc->q->turn_max_bytes, pc->prompt_count, generated, dev, carry);
}

static int save_q4_turn(qd_engine *e, const qd_engine_request *q,
                        const uint32_t *prompt_ids, uint32_t prompt_count,
                        const uint32_t *gen_ids, uint32_t gen_count,
                        uint32_t max_tokens, const uint32_t *stops,
                        uint32_t stop_count, int sampling,
                        const qd_engine_sampling *samp, int plain,
                        const qd_engine_result *r) {
  if (!q->turn_out || stop_count > QD_TURN_MAX_STOPS)
    return 0;
  qd_decoder *d = e->decoder;
  qwen4_park_state *pk = &e->park;
  uint32_t position, bank, older, last;
  qd_decoder_state(d, &position, &bank, &older, &last);
  uint32_t last_df_rows = 0, copy_state[5] = {0};
  qd_decoder_get_turn_meta(d, &last_df_rows, copy_state);
  uint64_t dev_bytes = q4_park_turn_bytes(pk, position);
  if (dev_bytes > SIZE_MAX)
    return -1;
  const qd_turn_source source = {
      .arch = QD_ARCH_QWEN4, .capacity = e->options.capacity, .pos = position,
      .prompt = prompt_ids, .prompt_count = prompt_count,
      .generated = gen_ids, .gen_count = gen_count,
      .max_tokens = max_tokens, .stops = stops, .stop_count = stop_count,
      .sampling = sampling ? samp : NULL,
      .copy_misses = copy_state[0], .copy_pause = copy_state[1],
      .reuse = (uint32_t)q->reuse, .mtp = r->mtp, .copy = copy_state + 2,
      .first_id_s = r->first_id_s, .decode_gpu_s = r->decode_gpu_s,
  };
  qd_turn_state *ts = qd_turn_capture(&source, dev_bytes);
  if (!ts || (!plain && qd_turn_state_set_bytes(&ts->carry, &ts->carry_bytes,
                                               qd_decoder_last_hidden(d),
                                               (size_t)Q4_STREAMS * sizeof(uint16_t))) ||
      q4_park_turn_transfer(pk, position, bank, ts->device_state, 1)) {
    qd_turn_state_free(ts);
    return -1;
  }
  ts->bank = bank;
  ts->sample_cursor = gen_count;
  ts->draft_head_offset = e->options.depth ? qd_decoder_head_offset(d) : 0;
  ts->draft_last_rows = last_df_rows;
  ts->extra_history[0] = older;
  ts->extra_history[1] = last;
  q4_pause_prompt(pk, ts, q->turn_max_bytes);
  *q->turn_out = ts;
  return 1;
}

// Record what the device holds after a finished reply of n IDs: the prompt and
// every ID but the last. greedy_prompt: the prompt length when a greedy retry
// of the request can reuse its snapshot, else 0.
static void record_live(qd_engine *e, const uint32_t *ids, uint32_t count,
                        const uint32_t *out, uint32_t n, uint32_t greedy_prompt,
                        uint32_t tokens) {
  qwen4_park_state *pk = &e->park;
  qd_decoder *d = e->decoder;
  uint32_t position, bank, older, last, depth = e->options.depth;
  qd_decoder_state(d, &position, &bank, &older, &last);
  pk->live_len = 0;
  pk->live_ok = 0;
  if (!n || position != count + n - 1 ||
      (depth && qd_decoder_head_offset(d) + 1 != position))
    return;
  memcpy(pk->live, ids, (size_t)count * sizeof *ids);
  memcpy(pk->live + count, out, (size_t)(n - 1) * sizeof *out);
  pk->live_len = position;
  pk->greedy_prompt = greedy_prompt;
  pk->greedy_budget = tokens;
  pk->live_bank = bank;
  if (depth)
    memcpy(pk->live_carry, qd_decoder_last_hidden(d), sizeof pk->live_carry);
  pk->live_ok = 1;
}

static int qwen4_stream(qd_adapter *a, const qd_engine_request *q,
                        qd_engine_result *r) {
  qd_engine *e = (qd_engine *)a;
  e->plain_scores = 0;
  qwen4_park_state *pk = &e->park;
  const qd_engine_options *o = &e->options;
  memset(r, 0, sizeof *r);
  if (q->turn_out)
    *q->turn_out = NULL;
  if (e->kv_store)
    return fail(e->error, sizeof e->error, "KV backing only supports fixed-token generation");
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  int plain = !o->depth && !e->dflash;
  qd_decoder *d = e->decoder;
  uint32_t limit = o->vocab_limit ? o->vocab_limit : (uint32_t)e->ple.vocab;
  const qd_turn_state *ts = q->resume_turn;
  if (ts) {
    if (qd_turn_state_validate(ts, QD_ARCH_QWEN4, o->capacity,
                               (uint32_t)e->ple.vocab))
      return fail(e->error, sizeof e->error, "invalid Qwen4 turn state");
    uint64_t need_dev = q4_park_turn_bytes(pk, ts->pos);
    size_t need_carry = plain ? 0 : (size_t)Q4_STREAMS * sizeof(uint16_t);
    if (ts->bank > 1 || ts->device_bytes != need_dev ||
        ts->carry_bytes != need_carry)
      return fail(e->error, sizeof e->error, "Qwen4 turn state size mismatch");
    qd_decoder_vision(d, NULL);
    e->failed = 1;
    e->used = 1;
    if (q4_park_turn_restore(pk, ts->pos, ts->prompt_count + ts->max_tokens - 1u,
                             ts->bank, ts->device_state, q->reuse && ts->reuse))
      return fail(e->error, sizeof e->error, "cannot restore Qwen4 turn state");
    int prompt = q->reuse && ts->reuse && q4_resume_prompt(pk, q->resume_turn);
    if (qd_decoder_start(d, ts->pos, ts->bank, ts->extra_history[0],
                         ts->extra_history[1]) ||
        (o->depth &&
         qd_decoder_mtp(d, o->depth, limit, ts->draft_head_offset,
                        o->batch_verify)))
      return decoder_error(e, "restore turn");
    qd_decoder_carry(d, NULL);
    const qd_engine_sampling *qs = ts->has_sampling ? &ts->sampling : NULL;
    if (qd_decoder_sampling(d, qs, ts->ids, ts->prompt_count) ||
        qd_decoder_constrain(d, q->constraint)) {
      qd_decoder_sampling_end(d);
      return decoder_error(e, "sampling");
    }
    if (ts->has_sampling)
      for (uint32_t i = 0; i < ts->generated; ++i)
        qd_decoder_seen(d, ts->ids[ts->prompt_count + i]);
    uint32_t *out = malloc((size_t)ts->max_tokens * sizeof *out);
    if (!out) {
      qd_decoder_sampling_end(d);
      return fail(e->error, sizeof e->error, "out of memory");
    }
    memcpy(out, ts->ids + ts->prompt_count, (size_t)ts->generated * sizeof *out);
    uint32_t copy_state[5] = {ts->copy_misses, ts->copy_pause,
                              ts->stats_copy[0], ts->stats_copy[1],
                              ts->stats_copy[2]};
    q4_preempt_ctx pctx = {q, pk, ts->prompt_count, plain};
    qd_decoder_resume_state(d, ts->generated, ts->draft_last_rows, copy_state,
                            ts->stats_mtp);
    qd_decoder_preempt(d, (q->preempt_check && q->turn_out) ? q4_check_preempt : NULL,
                       &pctx);
    double first_at = now(), gpu = qd_decoder_gpu_seconds(d);
    uint32_t overlapped = qd_decoder_overlapped(d), stats[5] = {0};
    if (qd_decoder_stream(d, q->emit, q->context, ts->stops, ts->stop_count) ||
        qd_decoder_copy(d, o->copy_gram, copy_limit(o), ts->ids,
                        ts->prompt_count + ts->generated,
                        ts->prompt_count + ts->max_tokens) ||
        (plain ? qd_decoder_plain_stream(d, ts->pending_id, ts->max_tokens, out)
               : qd_decoder_speculate(d, ts->pending_id,
                                      (const uint16_t *)ts->carry,
                                      ts->max_tokens, out, NULL, stats))) {
      qd_decoder_preempt(d, NULL, NULL);
      qd_decoder_stream(d, NULL, NULL, NULL, 0);
      qd_decoder_sampling_end(d);
      free(out);
      forget(e);
      return decoder_error(e, plain ? "decode" : "speculate");
    }
    int paused = qd_decoder_was_paused(d);
    qd_decoder_preempt(d, NULL, NULL);
    qd_decoder_stream(d, NULL, NULL, NULL, 0);
    qd_decoder_sampling_end(d);
    uint32_t n = qd_decoder_generated(d);
    if (plain && n)
      stats[2] = n - 1;
    memcpy(r->mtp, stats, sizeof r->mtp);
    qd_decoder_copy_stats(d, r->copy);
    r->generated = n;
    r->first_id_s = ts->first_id_s;
    r->decode_wall_s = now() - first_at;
    r->decode_gpu_s = ts->decode_gpu_s + (qd_decoder_gpu_seconds(d) - gpu);
    r->overlapped = qd_decoder_overlapped(d) - overlapped;
    r->variants = qd_decoder_variants(d);
    r->evictions = qd_decoder_evictions(d);
    r->scratch_bytes = qd_model_scratch_bytes(e->model);
    if (paused && save_q4_turn(e, q, ts->ids, ts->prompt_count, out, n,
                               ts->max_tokens, ts->stops, ts->stop_count,
                               ts->has_sampling, &ts->sampling, plain, r) < 0) {
      free(out);
      forget(e);
      return fail(e->error, sizeof e->error, "cannot save Qwen4 turn state");
    }
    if (paused) {
      pk->live_len = 0;
      pk->live_ok = 0;
    } else {
      uint32_t greedy = prompt && !ts->has_sampling && !q->constraint ? ts->prompt_count : 0;
      record_live(e, ts->ids, ts->prompt_count, out, n, greedy, ts->max_tokens);
    }
    free(out);
    r->parked_bytes = q4_parked_total(pk, NULL, NULL, &r->parked);
    e->failed = 0;
    return 0;
  }
  const uint32_t *ids = q->ids;
  uint32_t count = q->count, tokens = q->max_tokens;
  if (!qd_request_fits(o->capacity, count, tokens))
    return fail(e->error, sizeof e->error,
                "the request must stay below position %u and within the "
                "capacity %u",
                LIMIT, o->capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->ple.vocab)
      return fail(e->error, sizeof e->error, "token ID outside the vocabulary");
  if (q->vision && (q->reuse || !qv_valid(q->vision, ids, count, QV_DIM)))
    return fail(e->error, sizeof e->error, "invalid image request");
  qd_decoder_vision(d, q->vision);
  const qd_engine_sampling *qs = q->sampling;
  int sampling = qs && qs->temperature > 0;
  // Greedy DFlash requests with early checkpoints can replay the same
  // chunk schedule as cold prefill. Live decode rows and arbitrary splits
  // follow different reduction paths, even when their input IDs match.
  uint32_t req_chunk = o->short_chunk && o->short_chunk < o->chunk && count <= 4096
                           ? o->short_chunk : o->chunk;
  uint32_t grid = e->dflash && !sampling && q->reuse && q->early_mark && o->park_count &&
                          !pk->disk.store && !q->split_count && !o->kv_cache_q4 &&
                          req_chunk == o->chunk && req_chunk >= Q4_FORK_MIN &&
                          o->narrow_below <= req_chunk && Q4_MARK_EVERY % req_chunk == 0
                      ? req_chunk : 0;
  // The deepest reusable state.
  uint32_t start = 0, source = QD_REUSE_NONE;
  q4_snapshot *from = NULL;
  int unparked = 0;
  uint32_t shared = 0;
  // The final ID is returned without being written to the cache.
  uint32_t write_end = count + tokens - 1;
  double park_begin = now();
select:
  start = 0, source = QD_REUSE_NONE, from = NULL;
  if (q->reuse && e->used) {
    if (!grid && pk->live_ok && pk->live_len < count &&
        q4_prefix_of(pk->live, pk->live_len, ids, count))
      start = pk->live_len, source = QD_REUSE_LIVE;
    for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i) {
      q4_snapshot *s = &pk->snapshots[i];
      if (!q4_reusable_prompt(s, ids, count, sampling || q->constraint))
        continue;
      if (!q4_schedule_matches(s, count, grid) &&
          !(q4_can_finish_chunk(s, count, grid, o->narrow_below) &&
            qd_model_can_resume_q8(e->model)))
        continue;
      if (s->len == count) {
        from = s, start = count, source = QD_REUSE_EXACT;
        break;
      }
      if (s->len > start)
        from = s, start = s->len, source = QD_REUSE_SNAPSHOT;
    }
    if (source != QD_REUSE_EXACT)
      for (uint32_t i = 0; i < Q4_MARKS; ++i) {
        q4_snapshot *s = &pk->marks[i];
        if (s->len > start && q4_schedule_matches(s, count, grid) && q4_mark_in(s, ids, count))
          from = s, start = s->len, source = QD_REUSE_SNAPSHOT;
      }
    if (source == QD_REUSE_LIVE)
      from = NULL;
  }
  if (q->reuse && e->used && o->park_count && !unparked) {
    q4_parked *best = NULL;
    uint32_t best_len = start;
    for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
      q4_parked *p = &pk->parks[i];
      if (!p->valid)
        continue;
      if (start < count && p->prompt.valid && p->prompt.len == count &&
          q4_schedule_matches(&p->prompt, count, grid) &&
          q4_prefix_of(p->ids, count, ids, count)) {
        best = p;
        best_len = count;
        break;
      }
      if (!grid && p->len < count && p->len > best_len &&
          q4_prefix_of(p->ids, p->len, ids, count)) {
        best = p, best_len = p->len;
        continue;
      }
      for (uint32_t j = 0; j < Q4_MARKS; ++j) {
        const q4_snapshot *m = &p->marks[j];
        if (m->valid && m->len < count && m->len > best_len &&
            q4_schedule_matches(m, count, grid) &&
            q4_prefix_of(p->ids, m->len, ids, count))
          best = p, best_len = m->len;
      }
    }
    q4_point here = q4_resident(pk);
    uint32_t share = 0;
    while (share < here.len && share < count && here.ids[share] == ids[share])
      ++share;
    for (uint32_t i = 0; i < Q4_PARK_SLOTS; ++i) {
      q4_parked *p = &pk->parks[i];
      uint32_t k = 0;
      while (p->valid && k < p->len && k < count && p->ids[k] == ids[k])
        ++k;
      if (k > share)
        share = k;
    }
    r->shared = shared = share;
    e->failed = 1;
    int greedy = !sampling && !q->constraint;
    int retry = greedy && source == QD_REUSE_EXACT && here.ids == pk->live &&
                count == pk->greedy_prompt && tokens == pk->greedy_budget;
    int exact = best && best_len == count;
    int consuming = best && (best_len == best->len ||
                             (exact && greedy && best->greedy_budget == tokens));
    if (here.len > start && !retry && q4_park(pk, &here, best, consuming, start))
      return fail(e->error, sizeof e->error, "cannot park the conversation");
    if (best) {
      if (preserve_pages(e, write_end, consuming ? best : NULL))
        return -1;
      int rc = exact ? (q4_unpark_prompt(pk, best, consuming) ? park_error(e) : 0)
                     : consuming ? unpark(e, best)
                                 : (q4_unpark_to(pk, best, best_len, 0) ? park_error(e) : 0);
      if (rc)
        return -1;
      unparked = 1;
      e->failed = 0;
      goto select;
    }
    e->failed = 0;
  }
  e->failed = 1; // until the request completes
  if (!unparked && o->park_count &&
      q4_preserve_range(pk, grid ? start : 0, write_end, NULL))
    return park_error(e);
  r->park_s = now() - park_begin;
  double reset = now();
  if (!q->reuse || !e->used) {
    forget(e);
  } else {
    for (uint32_t i = 0; i < Q4_SNAPSHOTS; ++i)
      if (pk->snapshots[i].len > start)
        pk->snapshots[i].valid = 0;
    for (uint32_t i = 0; i < Q4_MARKS; ++i)
      if (pk->marks[i].len > start)
        pk->marks[i].valid = 0;
  }
  pk->live_ok = 0;
  if (qd_kv_trim(&e->kv, count, q4_park_needs(pk)))
    return fail(e->error, sizeof e->error, "cannot release conversation memory");
  uint32_t disk_mark = 0;
  int use_disk = 0;
  if (source == QD_REUSE_NONE && q->reuse && !q->vision && q->early_mark &&
      !q->split_count && pk->disk.store && count > req_chunk &&
      req_chunk == o->chunk) {
    uint32_t cap = pk->disk_tokens ? pk->disk_tokens : 12288u;
    uint32_t step = pk->disk_tokens ? Q4_MARK_EVERY : req_chunk;
    uint32_t d_limit = count - 1u < cap ? count - 1u : cap;
    disk_mark = (d_limit / step) * step;
    use_disk = disk_mark > 0;
  }
  uint32_t disk_bank = 0;
  uint16_t disk_hidden[Q4_STREAMS];
  if (source == QD_REUSE_NONE && use_disk) {
    double tp = now();
    uint32_t got = q4_park_disk_resume(pk, ids, disk_mark, req_chunk,
                                       &disk_bank, disk_hidden);
    if (got) {
      start = got;
      source = QD_REUSE_PREFIX_DISK;
      if (got > shared)
        r->shared = shared = got;
    }
    r->park_s += now() - tp;
  }
  if (source == QD_REUSE_NONE) {
    // A failed device copy can have touched earlier increments even
    // on the very first request. Start the rolling state from zero.
    if ((e->used || (use_disk && pk->disk_tokens)) && reset_request(e))
      return -1;
    if (qd_decoder_start(d, 0, 0, (uint32_t)e->ple.eos, (uint32_t)e->ple.eos) ||
        (o->depth && qd_decoder_mtp(d, o->depth, limit, 0, o->batch_verify)))
      return decoder_error(e, "start");
    qd_decoder_carry(d, NULL);
  } else if (source == QD_REUSE_PREFIX_DISK) {
    uint32_t older = start >= 2 ? ids[start - 2] : (uint32_t)e->ple.eos;
    if (qd_decoder_start(d, start, disk_bank, older, ids[start - 1]) ||
        (o->depth && qd_decoder_mtp(d, o->depth, limit, start - 1, o->batch_verify)))
      return decoder_error(e, "restore");
    qd_decoder_carry(d, o->depth ? disk_hidden : NULL);
  } else if (from) {
    uint32_t p = from->len;
    if (q4_state_copy(pk, from->bank, from->data, 0))
      return fail(e->error, sizeof e->error, "cannot restore the state");
    uint32_t older = p >= 2 ? ids[p - 2] : (uint32_t)e->ple.eos;
    if (qd_decoder_start(d, p, from->bank, older, ids[p - 1]) ||
        (o->depth && qd_decoder_mtp(d, o->depth, limit, p - 1, o->batch_verify)))
      return decoder_error(e, "restore");
    qd_decoder_carry(d, o->depth ? from->hidden : NULL);
  } else {
    qd_decoder_carry(d, o->depth ? pk->live_carry : NULL);
    if (o->depth && qd_decoder_mtp(d, o->depth, limit, start - 1, o->batch_verify))
      return decoder_error(e, "continue");
  }
  r->reset_s = now() - reset;
  r->reused = start;
  if (qd_decoder_sampling(d, qs, ids, count) || qd_decoder_constrain(d, q->constraint)) {
    qd_decoder_sampling_end(d);
    return decoder_error(e, "sampling");
  }
  r->reuse_source = unparked && source != QD_REUSE_NONE ? QD_REUSE_PARKED : source;
  e->used = 1;
  uint32_t *out = malloc((size_t)tokens * sizeof *out);
  if (!out)
    return fail(e->error, sizeof e->error, "out of memory");
  uint16_t hidden[Q4_STREAMS] = {0};
  double begin = now();
  uint32_t first;
  if (source == QD_REUSE_EXACT) {
    first = sampling ? qd_decoder_draw(d, from->logits, 0) : from->first;
    first = qd_decoder_hold(d, first, from->logits, 0);
    memcpy(hidden, from->hidden, sizeof hidden);
    qd_decoder_carry(d, NULL);
  } else {
    uint32_t chunk = req_chunk;
    int marking = q->reuse && o->park_count;
    uint32_t fork = marking && !grid && shared >= start + Q4_FORK_MIN && shared < count &&
                            shared % Q4_MARK_EVERY
                        ? shared
                        : 0;
    uint32_t early = marking && q->early_mark && !start && !fork && !q->split_count &&
                             count < Q4_MARK_EVERY && count > 4096 && chunk
                         ? ((count - 1) / chunk) * chunk : 0;
    // Keep the last full chunk for the next turn, even past the first
    // regular mark. No fork split inside a chunk on this path.
    if (grid)
      early = ((count - 1) / grid) * grid;
    r->fork = fork;
    uint32_t total = 0, position, bank, older, last;
    q4_progress progress = {q, 0, 0};
    int cancelled = 0;
    prompt_plan plan = {q, count, start, chunk, o->narrow_below, grid, early, fork, 0, marking};
    for (uint32_t from_at = start; from_at < count && !cancelled;) {
      plan.disk_mark = use_disk ? disk_mark : 0;
      uint32_t *chunks = e->chunks + total, n, after = 0;
      uint32_t stop = prompt_segment(&plan, from_at, chunks, &n);
      if (stop < count)
        prompt_segment(&plan, stop, chunks + n, &after);
      qd_decoder_prefill_ahead(d, ids + stop, after ? chunks[n] : 0, count);
      progress.offset = from_at;
      progress.completed = 0;
      qd_decoder_prefill_progress(d, q->prefill_progress ? q4_on_progress : NULL,
                                  &progress);
      // A save point needs the draft model's state but no scores.
      int checkpoint = e->dflash && !o->depth && stop < count;
      int resume = grid && from_at % grid;
      if (resume)
        qd_model_resume_at(e->model, from_at);
      int status = qd_decoder_prefill(d, ids + from_at, stop - from_at, chunks, n,
                                     checkpoint ? NULL : &first, checkpoint ? NULL : hidden,
                                     e->seconds + total);
      if (resume)
        qd_model_resume_at(e->model, 0);
      qd_decoder_prefill_progress(d, NULL, NULL);
      if (status) {
        free(out);
        status = decoder_error(e, "prefill");
        qd_decoder_prefill_drop(d);
        return status;
      }
      if (qd_decoder_was_cancelled(d)) {
        total += progress.completed;
        cancelled = 1;
        break;
      }
      total += n;
      qd_decoder_state(d, &position, &bank, &older, &last);
      if (stop < count) {
        q4_take_into(pk, pk->marks, Q4_MARKS, ids, stop, bank, 0, hidden, NULL, 0, grid != 0);
        qd_decoder_carry(d, checkpoint ? NULL : hidden);
        cancelled = q->prefill_progress && q->prefill_progress(q->context, stop, count);
        // A fork can change chunk boundaries. Do not mix such a prefix
        // into a chain that assumes the regular prompt schedule.
        if (pk->disk_tokens && stop == fork)
          use_disk = 0;
        if (!cancelled && use_disk &&
            (pk->disk_tokens ? stop <= disk_mark : stop == disk_mark)) {
          double tp = now();
          use_disk = q4_park_disk_save(pk, ids, stop, bank, hidden, req_chunk);
          r->park_s += now() - tp;
        }
      }
      from_at = stop;
    }
    qd_decoder_prefill_drop(d);
    r->chunks = total;
    r->chunk_seconds = e->seconds;
    if (cancelled) {
      // The live state stops at a chunk boundary and is discarded. Snapshots
      // and save points at or below it stay valid, as do parked pages.
      qd_decoder_carry(d, NULL);
      qd_decoder_sampling_end(d);
      free(out);
      pk->live_len = 0;
      if (q->vision) {
        forget(e);
        qd_decoder_vision(d, NULL);
      }
      r->parked_bytes = q4_parked_total(pk, NULL, NULL, &r->parked);
      e->failed = 0;
      return 0;
    }
    const uint16_t *logits = qd_decoder_prefill_logits(d);
    if (q->reuse) {
      q4_take_into(pk, pk->snapshots, Q4_SNAPSHOTS, ids, count, bank, first, hidden,
                   NULL, 0, grid != 0);
      for (uint32_t i = 0; i < Q4_SNAPSHOTS && logits; ++i) {
        q4_snapshot *s = &pk->snapshots[i];
        if (s->valid && s->len == count && q4_prefix_of(s->ids, count, ids, count) &&
            (s->logits || (s->logits = malloc(VOCAB_IDS * 2)))) {
          memcpy(s->logits, logits, VOCAB_IDS * 2);
          s->has_logits = 1;
        }
      }
    }
    if (sampling && logits)
      first = qd_decoder_draw(d, logits, 0);
    first = qd_decoder_hold(d, first, logits, 0);
  }
  if (first >= VOCAB_IDS) {
    qd_decoder_sampling_end(d);
    free(out);
    forget(e);
    return fail(e->error, sizeof e->error, "invalid first token");
  }
  double first_at = now();
  r->first_id_s = first_at - begin;
  double gpu = qd_decoder_gpu_seconds(d);
  uint32_t overlapped = qd_decoder_overlapped(d);
  uint32_t stats[5] = {0};
  if (sampling && !plain)
    qd_decoder_seen(d, first);
  // All plain heads write vocab.scores before emitting. An exact prefix
  // hit can emit from saved host logits without writing that buffer.
  e->plain_scores = plain && source != QD_REUSE_EXACT;
  q4_preempt_ctx pctx = {q, pk, count, plain};
  qd_decoder_preempt(d, (!q->vision && q->preempt_check && q->turn_out)
                            ? q4_check_preempt
                            : NULL,
                     &pctx);
  if (qd_decoder_stream(d, q->emit, q->context, q->stops, q->stop_count) ||
      qd_decoder_copy(d, o->copy_gram, copy_limit(o), ids, count,
                      count + tokens) ||
      (plain ? qd_decoder_plain_stream(d, first, tokens, out)
             : qd_decoder_speculate(d, first, hidden, tokens, out, NULL, stats))) {
    qd_decoder_preempt(d, NULL, NULL);
    qd_decoder_stream(d, NULL, NULL, NULL, 0);
    qd_decoder_sampling_end(d);
    free(out);
    forget(e);
    return decoder_error(e, plain ? "decode" : "speculate");
  }
  int paused = qd_decoder_was_paused(d);
  qd_decoder_preempt(d, NULL, NULL);
  qd_decoder_stream(d, NULL, NULL, NULL, 0);
  qd_decoder_sampling_end(d);
  uint32_t n = qd_decoder_generated(d);
  if (plain && n)
    stats[2] = n - 1;
  memcpy(r->mtp, stats, sizeof r->mtp);
  qd_decoder_copy_stats(d, r->copy);
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = qd_decoder_gpu_seconds(d) - gpu;
  r->overlapped = qd_decoder_overlapped(d) - overlapped;
  r->variants = qd_decoder_variants(d);
  r->evictions = qd_decoder_evictions(d);
  r->scratch_bytes = qd_model_scratch_bytes(e->model);
  if (paused) {
    if (save_q4_turn(e, q, ids, count, out, n, tokens, q->stops, q->stop_count,
                     sampling, qs, plain, r) < 0) {
      free(out);
      forget(e);
      return fail(e->error, sizeof e->error, "cannot save Qwen4 turn state");
    }
    pk->live_len = 0;
    pk->live_ok = 0;
  } else {
    record_live(e, ids, count, out, n, sampling || q->constraint ? 0 : count, tokens);
  }
  if (q->vision) {
    forget(e);
    qd_decoder_vision(d, NULL);
  }
  free(out);
  r->parked_bytes = q4_parked_total(pk, NULL, NULL, &r->parked);
  e->failed = 0;
  return 0;
}

static const uint16_t *qwen4_logits(const qd_adapter *a, uint32_t *count) {
  const qd_engine *e = (const qd_engine *)a;
  if (!e->plain_scores)
    return NULL;
  *count = VOCAB_IDS;
  return qd_decoder_prefill_logits(e->decoder);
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
  q4_kv_close(e->kv_store);
  qd_model_free(e->model);
  qd_dflash_free(e->dflash);
  qd_weights_free(e->mtp);
  qd_weights_free(e->backbone);
  qd_ple_tables_free(&e->ple);
  if (e->opened)
    stage_close();
  free(e->chunks);
  free(e->seconds);
  q4_park_free(&e->park);
  free(e);
}

static uint32_t qwen4_shed(qd_adapter *a, int level, uint64_t *freed) {
  qd_engine *e = (qd_engine *)a;
  return e->options.park_count ? q4_park_shed(&e->park, level, freed) : 0;
}

#undef qd_engine

static const char *qwen4_prefill(const qd_adapter *a) {
  return qd_model_has_int8_prefill(((const qwen4_engine *)a)->model) ? "int8" : "bf16";
}

const qd_adapter_ops qd_qwen4_adapter_ops = {
    .arch = QD_ARCH_QWEN4,
    .name = "qwen4",
    .open = qwen4_open,
    .close = qwen4_close,
    .generate = qwen4_generate,
    .stream = qwen4_stream,
    .logits = qwen4_logits,
    .prefill = qwen4_prefill,
    .capacity = qwen4_capacity,
    .warm = qwen4_warm,
    .error = qwen4_error,
    .draft_mode = qwen4_draft_mode,
    .shed_parked = qwen4_shed,
};
