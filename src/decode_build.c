// One-row decode graph for Qwen4: the same dispatches, scratch aliasing and
// barrier plan as the Python runner's rows == 1 path (tools/native_forward.py,
// tools/native_stages.py, tools/native_ple.py, tools/native_vocabulary.py).
#include "decode_graph.h"
#include "affine_widen.h"
#include "checkpoint.h"
#include "target_sampling.h"
#include "tuning.h"
#include "dflash.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
const void *stage_mapped_data(unsigned index);
int stage_seal_buffer(unsigned index);
const char *stage_architecture(void);
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params, uint32_t gx,
                            uint32_t gy, uint32_t gz, uint32_t width,
                            uint32_t readMask);
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier);
void stage_truncate_ops(uint32_t count);

enum {
  HIDDEN = 2048,
  STREAMS = 4 * HIDDEN,
  PADDED = 32, // one row padded to a 32-row tile
  LOW = 256,
  VOCAB = 248320,
  MAX_LAYERS = 64,
  TABLE = 8192, // binding hash slots, a power of two
};

typedef struct {
  char *name;
  uint32_t handle;
  uint32_t rank;
  uint64_t size;
  uint64_t rows, columns;
  uint8_t dtype;
} binding;

typedef struct {
  uint32_t w, s, b;
  uint32_t k, n, bits, group;
  uint32_t code, isign, osign, skip; // trellis words per tile, signs and output offset
} affine;

typedef struct {
  uint32_t norm;
  affine down, up, inject;
  uint8_t has_inject; // the final mixer has no block injection
} hyper;

typedef struct {
  affine qkv, z, a, b, out;
  uint32_t conv1d, a_log, dt_bias, norm;
  uint32_t conv[2], state[2];
  uint32_t conv_snapshots, state_snapshots; // batched verification only
  uint32_t verify_conv[2], verify_gb[2];    // deferred DeltaNet rollback
} delta;

typedef struct {
  affine q, k, v, index, o;
  affine index_full; // all 640 columns: index queries and keys (sparse)
  uint32_t q_norm, k_norm, index_norm, index_q_norm;
  uint32_t keys, values, index_cache, positions;
  uint32_t bank, pooled, block_positions;
  uint8_t has_bank; // a block index exists when capacity / 4 > 512
} attention;

typedef struct {
  uint32_t gate;              // BF16 router
  uint32_t glu[12], down[6];  // switch then shared expert, (w, s, b) each
  affine shared_gate;
  // Prefill: gate, up and down of the routed (switch) and shared experts,
  // and the aligned shared down projection for the 8-row staged kernel.
  affine expert[3], shared[3];
  uint32_t shared_down_aligned[3];
} moe;

typedef struct {
  hyper attn_hyper, mlp_hyper;
  delta delta;
  attention attention;
  moe moe;
} layer;

typedef struct {
  uint32_t packed, packed_alt, scale, conv_state, conv1d;
  affine key, value;
  uint32_t norm_key, norm_query, norm_conv;
} ple;

typedef struct {
  uint32_t input_norm, post_norm;
  uint32_t attn_conv_base, attn_conv_proj;
  uint32_t q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
  uint32_t mlp_conv_base, mlp_conv_proj;
  uint32_t gate_proj, up_proj, down_proj;
  uint32_t keys, values; // [2, QD_DFLASH_WINDOW, 128] BF16
} dflash_layer;

typedef struct {
  uint64_t size;
  uint32_t *handles;
  uint32_t count, capacity, cursor;
} pool;

struct qd_model {
  uint32_t capacity, layers, ple_layer;
  uint8_t kinds[MAX_LAYERS];
  uint32_t layer_start[MAX_LAYERS + 1];
  binding table[TABLE];
  uint32_t bound;
  int prepared, trellis;
  layer layer[MAX_LAYERS];
  hyper mixer;
  ple ple;
  uint32_t embed[3], head[3];
  uint32_t dummy, ids, embedded, positions, boundary, output, gate, mixed;
  uint32_t residual[2], scores, winners, token;
  // Checkpoint draft head (optional): one attention layer, its own cache.
  int has_head;
  layer draft;
  hyper head_mixer;
  uint32_t head_norm[2]; // pre-FC norms: embedding, hidden
  affine head_fc[2];     // fc_embedding, fc_hidden
  uint32_t head_ids, head_embedded, head_hidden, head_positions, row_token;
  // Chained drafts in one submission: draft i reads draft_ids (i = 0) or
  // draft_token[i - 1], draft_hidden[i] and draft_positions[i], and writes
  // draft_token[i]; its residual is copied to draft_hidden[i + 1].
  uint32_t draft_ids, draft_hidden[3], draft_positions[3], draft_token[3];
  // Batched verification (optional): per-row states and outputs.
  int has_batch;
  // batch_scores[r - 3] holds the logits of an r-row verification, 3 <= r <= 8.
  uint32_t verify_normed, accepted, batch_scores[QD_VERIFY_ROWS - 2],
      row_tokens[QD_VERIFY_ROWS];
  // Scratch pools by exact size, as ForwardDevice keeps them: sparse
  // attention adds sizes as the index grows, so the table grows too.
  pool *pools;
  uint32_t pool_count, pool_capacity;
  uint32_t *pool_slots, pool_slot_count; // size hash -> pool index + 1
  uint32_t *touched, touched_count;      // pools used since the last scope
  // Per build.
  int max_class; // the GPU architecture name ends in "s" (Max class)
  int verify_rows; // NativeTarget.verify: per-row projections for 2-8 rows
  uint32_t ple_rows; // rows of packed PLE n-grams the bound buffer holds
  uint32_t max_rows; // largest prefill chunk (qd_model_max_rows), 8 by default
  // qd_model_long_attention: partitions over the selected keys for up to
  // QD_VERIFY_ROWS sparse rows (0: the masked plan), and wider block selection.
  uint32_t picked_parts;
  int wide_select;
  // qd_model_deferred_delta: replay accepted DeltaNet rows on the next verify
  // instead of writing per-row state_snapshots (516 MiB).
  int deferred_delta;
  uint32_t pending_delta;
  // qd_model_fast_decode: fused HC down+inject, simd_sum up+mix, router-overlapped MoE.
  int fast_decode;
  // qd_model_quant_kv: QAT-native NVFP4 KV cache (160 B/row, 3.2x smaller).
  int quant_kv;
  uint32_t ple_slot;
  // DFlash2 block-diffusion draft model (optional).
  int has_dflash;
  uint32_t dflash_mask_token;
  uint32_t dflash_tap_layers[5];
  uint32_t dflash_fc, dflash_hidden_norm, dflash_norm, dflash_hidden_proj;
  dflash_layer dflash_layer[5];
  uint32_t dflash_taps, dflash_ids, dflash_proj_h;
  uint32_t dflash_topk_p1_vals, dflash_topk_p1_ids, dflash_topk_p1_bad;
  uint32_t dflash_topk_vals, dflash_topk_ids, dflash_topk_meta;
  // GPU top-64 and stochastic draft sampling (own_state + has_batch).
  int has_topk, sampling_mode;
  qd_sampling sample;
  uint32_t vocab_seen, topk_p1_vals, topk_p1_ids, topk_p1_bad;
  uint32_t topk_vals, topk_ids, topk_meta;
  uint32_t draft_dist_ids[3], draft_dist_probs[3], draft_dist_n[3];
  // Scratch buffers created so far, and the most allowed (0: no limit).
  uint64_t scratch_bytes, scratch_limit;
  int capture;     // keep each verified row's recurrent and PLE state
  qd_op *ops;
  uint32_t op_count, op_max;
  // Handles of byte-aligned weight views, one bit each.
  uint8_t *byte_aligned;
  uint32_t byte_aligned_size;
  // qd_model_own_state: create unbound roles (and the batch roles).
  int own_state, own_batch;
  // Buffers created here, zeroed again by qd_model_reset_state.
  struct created {
    uint32_t handle;
    uint64_t size;
  } *created;
  uint32_t created_count, created_capacity;
  char error[256];
};

static int fail(qd_model *m, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(m->error, sizeof m->error, format, args);
  va_end(args);
  return -1;
}

static uint32_t hash(const char *s) {
  uint32_t h = 2166136261u;
  for (; *s; ++s)
    h = (h ^ (uint8_t)*s) * 16777619u;
  return h;
}

static binding *slot(qd_model *m, const char *name) {
  for (uint32_t i = hash(name) & (TABLE - 1);; i = (i + 1) & (TABLE - 1))
    if (!m->table[i].name || !strcmp(m->table[i].name, name))
      return &m->table[i];
}

qd_model *qd_model_new(uint32_t capacity, uint32_t layers, const uint8_t *kinds,
                       uint32_t ple_layer) {
  if (!capacity || capacity > QD_POSITION_LIMIT || !layers ||
      layers > MAX_LAYERS || ple_layer >= layers)
    return NULL;
  qd_model *m = calloc(1, sizeof *m);
  if (!m)
    return NULL;
  m->capacity = capacity;
  m->layers = layers;
  m->ple_layer = ple_layer;
  memcpy(m->kinds, kinds, layers);
  return m;
}

void qd_model_free(qd_model *m) {
  if (!m)
    return;
  for (uint32_t i = 0; i < TABLE; ++i)
    free(m->table[i].name);
  for (uint32_t i = 0; i < m->pool_count; ++i)
    free(m->pools[i].handles);
  free(m->pools);
  free(m->pool_slots);
  free(m->touched);
  free(m->byte_aligned);
  free(m->created);
  free(m);
}

const char *qd_error(const qd_model *m) { return m->error; }

int qd_bind(qd_model *m, const char *name, uint32_t handle, uint64_t size) {
  if (!size)
    return fail(m, "empty binding %s", name);
  binding *b = slot(m, name);
  if (b->name)
    return fail(m, "%s is already bound", name);
  if (m->bound + 1 >= TABLE / 2)
    return fail(m, "too many bindings");
  if (!(b->name = strdup(name)))
    return fail(m, "out of memory");
  b->handle = handle;
  b->size = size;
  m->bound++;
  m->prepared = 0;
  return 0;
}

int qd_bind_weight(qd_model *m, const char *name, uint32_t handle,
                   uint64_t size, uint32_t remainder) {
  if (remainder % 16) {
    uint32_t byte = handle / 8;
    if (byte >= m->byte_aligned_size) {
      uint32_t size = 2 * byte + 64;
      uint8_t *grown = realloc(m->byte_aligned, size);
      if (!grown)
        return fail(m, "out of memory");
      memset(grown + m->byte_aligned_size, 0, size - m->byte_aligned_size);
      m->byte_aligned = grown;
      m->byte_aligned_size = size;
    }
    m->byte_aligned[byte] |= (uint8_t)(1u << (handle % 8));
  }
  return qd_bind(m, name, handle, size);
}

// ---- mlx-lm text exports -------------------------------------------------
// mlx-community's Qwen4 MoE text exports (mlx-lm) name the trunk model.* and
// the head lm_head.*, quantize every matrix to 4 bits in groups of 64, merge
// each hyper connection's block inject into the last four rows of its mix
// down, store the folded norms as 1 + w and drop the n-gram weight scale.
// The binder renames, splits and zero-extends them into the oQ layout the
// graphs read. Every conversion keeps the dequantized values exact.

// A new sealed buffer bound as `name` with the given layout.
static uint8_t *new_weight(qd_model *m, uint64_t bytes, int *handle) {
  *handle = stage_buffer(bytes);
  uint8_t *data = *handle < 0 ? NULL : stage_data((unsigned)*handle);
  if (!data)
    fail(m, "cannot create a converted weight");
  return data;
}

static int bind_new(qd_model *m, const char *name, int handle, uint64_t bytes,
                    uint8_t dtype, uint32_t rank, uint64_t rows, uint64_t columns) {
  if (stage_seal_buffer((unsigned)handle))
    return fail(m, "cannot seal %s", name);
  if (qd_bind_weight(m, name, (uint32_t)handle, bytes, 0))
    return -1;
  binding *b = slot(m, name);
  b->rows = rows;
  b->columns = columns;
  b->rank = rank;
  b->dtype = dtype;
  return 0;
}

// Rows [first, first + rows) of a 4-bit matrix with k columns, as 8-bit
// (one byte per value) or 6-bit (four values in three bytes) codes.
static int bind_widened(qd_model *m, const char *name, const uint8_t *src,
                        uint64_t first, uint64_t rows, uint32_t k, uint32_t bits) {
  uint64_t row_bytes = (uint64_t)k * bits / 8, bytes = rows * row_bytes;
  int h;
  uint8_t *dst = new_weight(m, bytes, &h);
  if (!dst)
    return -1;
  qd_widen_q4((const uint32_t *)(src + first * (k / 2)), rows, k, bits, dst);
  return bind_new(m, name, h, bytes, QD_TYPE_U32, 2, rows, row_bytes / 4);
}

// Rows [first, first + rows) of a BF16 or packed matrix, copied.
static int bind_rows(qd_model *m, const char *name, const uint8_t *src,
                     uint64_t first, uint64_t rows, uint64_t row_bytes,
                     uint8_t dtype, uint64_t columns) {
  int h;
  uint8_t *dst = new_weight(m, rows * row_bytes, &h);
  if (!dst)
    return -1;
  memcpy(dst, src + first * row_bytes, rows * row_bytes);
  return bind_new(m, name, h, rows * row_bytes, dtype, 2, rows, columns);
}

static int ends_with(const char *s, const char *suffix) {
  size_t n = strlen(s), k = strlen(suffix);
  return n >= k && !strcmp(s + n - k, suffix);
}

// A folded norm (1 + w) bound as the w the kernels add 1 to. BF16 holds
// v - 1 exactly for every v the export can store; the check guards it.
static int bind_unfolded(qd_model *m, const char *name, const qd_bound_tensor *t,
                         const uint8_t *src) {
  int h;
  uint8_t *dst = new_weight(m, t->bytes, &h);
  if (!dst)
    return -1;
  for (uint64_t i = 0; i < t->bytes / 2; ++i) {
    uint16_t v;
    memcpy(&v, src + 2 * i, 2);
    uint16_t w;
    if (qd_bf16_unfold(v, &w))
      return fail(m, "%s: cannot recover w from 1 + w exactly", name);
    memcpy(dst + 2 * i, &w, 2);
  }
  return bind_new(m, name, h, t->bytes, t->dtype, t->rank, t->rows, t->columns);
}

static const char *const folded_norms[] = {
    ".q_norm.weight",    ".k_norm.weight",       ".hc_norm.weight",
    ".norm_key.weight",  ".norm_query.weight",   ".norm_conv.weight",
    ".q_layernorm.weight", ".k_layernorm.weight",
};

// A bound tensor's bytes: its file mapping, or the copy the binder made.
static const uint8_t *host_bytes(uint32_t handle) {
  const void *p = stage_mapped_data(handle);
  return p ? p : stage_data(handle);
}

// Binds an mlx-lm tensor under its oQ name; 1 when it needs no conversion.
static int bind_mlx(qd_model *m, const qd_bound_tensor *t, const char *name) {
  const uint8_t *src = NULL;
  for (size_t i = 0; i < sizeof folded_norms / sizeof *folded_norms; ++i)
    if (ends_with(name, folded_norms[i]) && t->dtype == QD_TYPE_BF16) {
      if (!(src = host_bytes(t->handle)))
        return fail(m, "cannot read %s", name);
      return bind_unfolded(m, name, t, src);
    }
  // Matrices the graphs read at fixed widths, by input width k: hyper
  // connection mixes (8-bit), PLE projections (8-bit), the embedding
  // (8-bit) and the head (6-bit).
  static const struct {
    const char *suffix;
    uint32_t k, bits;
  } fixed[] = {
      {"_hyper_connection.input_mix_weight_down", STREAMS, 8},
      {"hyper_connection_mixer.input_mix_weight_down", STREAMS, 8},
      {".input_mix_weight_up", LOW, 8},
      {".ple.key_proj", HIDDEN, 8},
      {".ple.value_proj", HIDDEN, 8},
      {"language_model.model.embed_tokens", HIDDEN, 8},
      {"language_model.lm_head", HIDDEN, 6},
  };
  char base[256];
  const char *dot = strrchr(name, '.');
  if (!dot || (size_t)(dot - name) >= sizeof base)
    return 1;
  memcpy(base, name, (size_t)(dot - name));
  base[dot - name] = 0;
  const char *field = dot + 1;
  for (size_t i = 0; i < sizeof fixed / sizeof *fixed; ++i) {
    if (!ends_with(base, fixed[i].suffix))
      continue;
    int weight = !strcmp(field, "weight");
    uint32_t k = fixed[i].k;
    uint64_t row_bytes = weight ? k / 2 : (uint64_t)k / 64 * 2;
    if (t->rank != 2 || (weight ? t->dtype != QD_TYPE_U32 : t->dtype != QD_TYPE_BF16) ||
        t->bytes != t->rows * row_bytes)
      return 1; // not 4-bit in groups of 64: resolve_affine reports it
    if (!(src = host_bytes(t->handle)))
      return fail(m, "cannot read %s", name);
    // A layer's mix down holds 256 rows, then its 4 block inject rows.
    uint64_t rows = t->rows, inject = 0;
    if (ends_with(base, "_hyper_connection.input_mix_weight_down") && rows == LOW + 4)
      rows = LOW, inject = 4;
    if (!weight && !inject)
      return 1; // scales and biases keep their 64-value groups
    char other[300];
    snprintf(other, sizeof other, "%.*sblock_inject_weight.%s",
             (int)(strlen(base) - strlen("input_mix_weight_down")), base, field);
    if (weight) {
      if (bind_widened(m, name, src, 0, rows, k, fixed[i].bits) ||
          (inject && bind_widened(m, other, src, rows, inject, k, fixed[i].bits)))
        return -1;
    } else if (bind_rows(m, name, src, 0, rows, row_bytes, t->dtype, k / 64) ||
               (inject && bind_rows(m, other, src, rows, inject, row_bytes, t->dtype, k / 64)))
      return -1;
    return 0;
  }
  return 1;
}

int qd_model_bind_weights(qd_model *m, const qd_weights *w) {
  int mlx = 0;
  for (uint32_t i = 0, n = qd_weights_count(w); i < n; ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(w, i);
    uint32_t handle = t->handle, columns = t->columns, remainder = t->remainder;
    uint64_t bytes = t->bytes;
    char renamed[256];
    const char *name = t->name;
    if (!strncmp(name, "model.", 6) || !strncmp(name, "lm_head.", 8)) {
      snprintf(renamed, sizeof renamed, "language_model.%s", name);
      name = renamed;
      mlx = 1;
      int status = bind_mlx(m, t, name);
      if (status <= 0) {
        if (status)
          return -1;
        continue;
      }
    }
    // oQ3h uses affine Q6 for a few narrow delta gates. Zero-extend
    // their codes once at bind, keeping the exact BF16 scales and biases.
    if (t->rank == 2 && t->rows == 32 && columns == 384 &&
        t->dtype == QD_TYPE_U32 && bytes == 32 * 384 * 4 &&
        (strstr(name, ".linear_attn.in_proj_a.weight") ||
         strstr(name, ".linear_attn.in_proj_b.weight"))) {
      const uint8_t *src = stage_mapped_data(handle);
      int h = stage_buffer(32 * HIDDEN);
      uint8_t *dst = h < 0 ? NULL : stage_data((unsigned)h);
      if (!src || !dst)
        return fail(m, "cannot widen %s", name);
      for (uint32_t i = 0; i < 32 * HIDDEN; i += 4, src += 3) {
        uint32_t pack = src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16);
        for (uint32_t j = 0; j < 4; ++j)
          dst[i + j] = (pack >> (6 * j)) & 63;
      }
      handle = (uint32_t)h;
      if (stage_seal_buffer(handle))
        return fail(m, "cannot seal %s", name);
      columns = HIDDEN / 4;
      bytes = 32 * HIDDEN;
      remainder = 0;
    }
    if (qd_bind_weight(m, name, handle, bytes, remainder))
      return -1;
    binding *b = slot(m, name);
    b->rows = t->rows;
    b->columns = columns;
    b->rank = t->rank;
    b->dtype = t->dtype;
  }
  // The mlx-lm export folds the n-gram weight scale into the tables.
  char scale[128];
  snprintf(scale, sizeof scale,
           "language_model.model.layers.%u.ple.ple_embedding.ngram_embedding.weight_scale",
           m->ple_layer);
  if (mlx && !slot(m, scale)->name) {
    int h;
    uint8_t *one = new_weight(m, 2, &h);
    if (!one)
      return -1;
    uint16_t bits = qd_bf16_bits(1.0f);
    memcpy(one, &bits, 2);
    if (bind_new(m, scale, h, 2, QD_TYPE_BF16, 1, 1, 0))
      return -1;
  }
  return 0;
}

static int byte_aligned(const qd_model *m, uint32_t handle) {
  return handle / 8 < m->byte_aligned_size &&
         m->byte_aligned[handle / 8] >> (handle % 8) & 1;
}

int qd_check_ops(qd_model *m, const qd_op *ops, uint32_t count) {
  if (!m->byte_aligned)
    return 0;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_signature *sig = NULL;
    for (uint32_t s = 0; s < ops[i].count; ++s) {
      if (!byte_aligned(m, ops[i].buffers[s]))
        continue;
      if (!sig)
        sig = qd_lookup(ops[i].kernel);
      if (!sig || !(sig->byte_reads >> s & 1))
        return fail(m, "%s needs an aligned weight in slot %u", ops[i].kernel,
                    s);
    }
  }
  return 0;
}

int qd_binding(qd_model *m, const char *name, uint32_t *handle) {
  binding *b = slot(m, name);
  if (!b->name)
    return fail(m, "missing binding %s", name);
  *handle = b->handle;
  return 0;
}

// Resolution. Each helper records the first missing name in m->error.

static const binding *find(qd_model *m, const char *format, ...) {
  char name[256];
  va_list args;
  va_start(args, format);
  vsnprintf(name, sizeof name, format, args);
  va_end(args);
  binding *b = slot(m, name);
  if (!b->name) {
    if (!m->error[0])
      fail(m, "missing binding %s", name);
    return NULL;
  }
  return b;
}

static uint32_t need(qd_model *m, uint64_t size, const char *format, ...) {
  char name[256];
  va_list args;
  va_start(args, format);
  vsnprintf(name, sizeof name, format, args);
  va_end(args);
  const binding *b = find(m, "%s", name);
  if (!b)
    return 0;
  if (size && b->size < size && !m->error[0])
    fail(m, "%s holds %llu bytes, needs %llu", name,
         (unsigned long long)b->size, (unsigned long long)size);
  return b->handle;
}

// Checkpoint tensors have a validated element count. For rank three the
// leading two axes and exact byte count therefore determine the third.
// Low-level qd_bind callers supply raw storage without shape metadata.
static void check_weight(qd_model *m, const binding *b, uint8_t dtype,
                         uint32_t rows, uint32_t columns, uint32_t depth) {
  if (!b || m->error[0])
    return;
  uint64_t bytes = (uint64_t)rows * (columns ? columns : 1) *
                   (depth ? depth : 1) * ((dtype == QD_TYPE_U32 || dtype == QD_TYPE_F32) ? 4 : 2);
  uint32_t rank = depth ? 3 : columns ? 2 : 1;
  if (b->size < bytes)
    fail(m, "%s holds %llu bytes, needs %llu", b->name,
         (unsigned long long)b->size, (unsigned long long)bytes);
  else if (b->rows && (b->dtype != dtype || b->rank != rank ||
                       b->rows != rows || b->columns != columns || b->size != bytes))
    fail(m, "unexpected tensor layout %s", b->name);
}

static uint32_t weight(qd_model *m, uint8_t dtype, uint32_t rows,
                       uint32_t columns, uint32_t depth, const char *format, ...) {
  char name[256];
  va_list args;
  va_start(args, format);
  vsnprintf(name, sizeof name, format, args);
  va_end(args);
  const binding *b = find(m, "%s", name);
  check_weight(m, b, dtype, rows, columns, depth);
  return b ? b->handle : 0;
}

static int remember(qd_model *m, uint32_t handle, uint64_t size) {
  if (m->created_count == m->created_capacity) {
    uint32_t capacity = m->created_capacity ? 2 * m->created_capacity : 64;
    struct created *grown = realloc(m->created, capacity * sizeof *grown);
    if (!grown)
      return -1;
    m->created = grown;
    m->created_capacity = capacity;
  }
  m->created[m->created_count++] = (struct created){handle, size};
  return 0;
}

// Rows padded to 32-row tiles.
static uint32_t tile_rows(uint32_t n) { return (n + 31) / 32 * 32; }

// A state or I/O role: bound by the caller, or with qd_model_own_state a
// zero-filled buffer of size bytes created here.
static uint32_t role(qd_model *m, uint64_t size, const char *format, ...) {
  char name[256];
  va_list args;
  va_start(args, format);
  vsnprintf(name, sizeof name, format, args);
  va_end(args);
  if (m->own_state && !slot(m, name)->name && !m->error[0]) {
    // Metal zero-fills newBufferWithLength:options: in stage_buffer.
    // Reused buffers still need the explicit clear in qd_model_reset_state.
    int created = stage_buffer(size);
    void *data = created < 0 ? NULL : stage_data((unsigned)created);
    if (!data || qd_bind(m, name, (uint32_t)created, size) ||
        remember(m, (uint32_t)created, size)) {
      fail(m, "cannot create %s", name);
      return 0;
    }
  }
  return need(m, size, "%s", name);
}

int qd_model_reset_state(qd_model *m) {
  if (!m->own_state)
    return fail(m, "the model does not own its state");
  for (uint32_t i = 0; i < m->created_count; ++i) {
    void *data = stage_data(m->created[i].handle);
    if (!data)
      return fail(m, "cannot reset a created buffer");
    memset(data, 0, m->created[i].size);
  }
  return 0;
}

void qd_model_own_state(qd_model *m, int batch) {
  m->own_state = 1;
  m->own_batch = batch;
  m->prepared = 0;
}

// oQh v2 stores the scale (including the code unit) in FP32. Only
// routed down projections have separate input rotations per expert.
static int trellis_present(qd_model *m, const char *base) {
  char name[256];
  snprintf(name, sizeof name, "%s.tq_words", base);
  return slot(m, name)->name != NULL;
}

static void resolve_trellis(qd_model *m, affine *a, const char *base,
                            uint32_t experts, uint32_t k, uint32_t n,
                            uint32_t skip) {
  const binding *w = find(m, "%s.tq_words", base);
  if (!w || m->error[0])
    return;
  int routed = experts > 1;
  uint32_t full = n + skip;
  uint64_t tiles = (uint64_t)experts * full * k / 256;
  uint64_t code = w->size / (4 * tiles);
  if ((k != 512 && k != 2048 && k != 4096) || (n % 128) ||
      (code != 16 && code != 20 && code != 24 && code != 28 &&
       code != 32 && code != 40 && code != 48) || code * tiles * 4 != w->size) {
    fail(m, "unsupported trellis layout %s", base);
    return;
  }
  uint32_t stride = k * code / 256;
  check_weight(m, w, QD_TYPE_U32, routed ? experts : full,
               routed ? full : stride, routed ? stride : 0);
  uint32_t s = weight(m, QD_TYPE_F32, routed ? experts : full,
                      routed ? full : 0, 0, "%s.tq_rscale", base);
  uint32_t is = routed && k == 512
      ? weight(m, QD_TYPE_U32, experts, 1, k / 32, "%s.tq_isign", base)
      : weight(m, QD_TYPE_U32, 1, k / 32, 0, "%s.tq_isign", base);
  uint32_t os = routed
      ? weight(m, QD_TYPE_U32, experts, full / 128, 4, "%s.tq_osign", base)
      : weight(m, QD_TYPE_U32, full / 128, 4, 0, "%s.tq_osign", base);
  m->trellis = 1;
  *a = (affine){.w = w->handle, .s = s, .k = k, .n = n, .code = code,
                .isign = is, .osign = os, .skip = skip};
}

// An affine family `base`.{weight,scales,biases} of `experts` stacked [n, k]
// matrices. Bits and group size come from the tensor sizes; when `bits` or
// `group` is nonzero the checkpoint must match it.
static void resolve_affine(qd_model *m, affine *a, const char *base,
                           const char *suffix, uint32_t experts, uint32_t k,
                           uint32_t n, uint32_t bits, uint32_t group) {
  if (experts == 1 && (strstr(base, ".ple.") || strstr(base, ".linear_attn.") ||
                       strstr(base, ".self_attn.")) && trellis_present(m, base)) {
    resolve_trellis(m, a, base, 1, k, n, *suffix ? 512 : 0);
    return;
  }
  const binding *w = find(m, "%s.weight%s", base, suffix);
  const binding *s = find(m, "%s.scales%s", base, suffix);
  const binding *b = find(m, "%s.biases%s", base, suffix);
  if (!w || !s || !b)
    return;
  uint64_t values = (uint64_t)experts * n * k;
  uint64_t found_bits = w->size * 8 / values;
  uint64_t groups = s->size / 2 / ((uint64_t)experts * n);
  uint64_t found_group = groups ? k / groups : 0;
  if (found_bits * values != w->size * 8 || (found_bits != 4 && found_bits != 8) ||
      (bits && found_bits != bits) || !groups || found_group * groups != k ||
      (found_group != 32 && found_group != 64 && found_group != 128) ||
      (group && found_group != group) ||
      s->size != (uint64_t)experts * n * groups * 2 || b->size != s->size) {
    if (!m->error[0])
      fail(m, "unexpected affine layout %s%s", base, suffix);
    return;
  }
  uint32_t words = k * (uint32_t)found_bits / 32;
  uint32_t rows = experts == 1 ? n : experts;
  check_weight(m, w, QD_TYPE_U32, rows, experts == 1 ? words : n,
               experts == 1 ? 0 : words);
  check_weight(m, s, QD_TYPE_BF16, rows, experts == 1 ? groups : n,
               experts == 1 ? 0 : groups);
  check_weight(m, b, QD_TYPE_BF16, rows, experts == 1 ? groups : n,
               experts == 1 ? 0 : groups);
  *a = (affine){w->handle, s->handle, b->handle, k, n, (uint32_t)found_bits,
                (uint32_t)found_group, 0, 0, 0, 0};
}

static void resolve_hyper(qd_model *m, hyper *h, const char *base, int inject) {
  char name[200];
  h->norm = weight(m, QD_TYPE_BF16, STREAMS, 0, 0, "%s.hc_norm.weight", base);
  snprintf(name, sizeof name, "%s.input_mix_weight_down", base);
  resolve_affine(m, &h->down, name, "", 1, STREAMS, LOW, 8, 0);
  snprintf(name, sizeof name, "%s.input_mix_weight_up", base);
  resolve_affine(m, &h->up, name, "", 1, LOW, STREAMS, 8, 0);
  h->has_inject = (uint8_t)inject;
  if (inject) {
    snprintf(name, sizeof name, "%s.block_inject_weight", base);
    resolve_affine(m, &h->inject, name, "", 1, STREAMS, 4, 8, 0);
  }
}

// A layer named `base` of the given kind whose state roles start with
// `state` (such as "state.layers.3").
static void resolve_layer(qd_model *m, layer *l, uint32_t kind,
                          const char *base, const char *state) {
  char name[200];
  snprintf(name, sizeof name, "%s.attn_hyper_connection", base);
  resolve_hyper(m, &l->attn_hyper, name, 1);
  snprintf(name, sizeof name, "%s.mlp_hyper_connection", base);
  resolve_hyper(m, &l->mlp_hyper, name, 1);
  if (kind == QD_LINEAR) {
    delta *d = &l->delta;
    const char *p = "linear_attn";
    struct { affine *a; const char *name; uint32_t k, n; } projections[] = {
        {&d->qkv, "in_proj_qkv", HIDDEN, 8192}, {&d->z, "in_proj_z", HIDDEN, 4096},
        {&d->a, "in_proj_a", HIDDEN, 32},       {&d->b, "in_proj_b", HIDDEN, 32},
        {&d->out, "out_proj", 4096, HIDDEN},
    };
    for (size_t j = 0; j < sizeof projections / sizeof *projections; ++j) {
      snprintf(name, sizeof name, "%s.%s.%s", base, p, projections[j].name);
      resolve_affine(m, projections[j].a, name, "", 1, projections[j].k,
                     projections[j].n, 0, 0);
    }
    d->conv1d = weight(m, QD_TYPE_BF16, STREAMS, 4, 1, "%s.%s.conv1d.weight", base, p);
    d->a_log = weight(m, QD_TYPE_BF16, 32, 0, 0, "%s.%s.A_log", base, p);
    d->dt_bias = weight(m, QD_TYPE_BF16, 32, 0, 0, "%s.%s.dt_bias", base, p);
    d->norm = weight(m, QD_TYPE_BF16, 128, 0, 0, "%s.%s.norm.weight", base, p);
    for (uint32_t bank = 0; bank < 2; ++bank) {
      d->conv[bank] = role(m, 3 * 8192 * 2, "%s.conv.%u", state, bank);
      d->state[bank] = role(m, 32 * 128 * 128 * 4, "%s.recurrent.%u", state, bank);
    }
  } else {
    attention *a = &l->attention;
    const char *p = "self_attn";
    struct { affine *a; const char *name; const char *suffix; uint32_t k, n; } projections[] = {
        {&a->q, "q_proj", "", HIDDEN, 8192},
        {&a->k, "k_proj", "", HIDDEN, 512},
        {&a->v, "v_proj", "", HIDDEN, 512},
        // Dense attention reads only the index keys, columns 512..640.
        {&a->index, "indexer.index_qk_proj", "[512:640]", HIDDEN, 128},
        {&a->o, "o_proj", "", 4096, HIDDEN},
    };
    for (size_t j = 0; j < sizeof projections / sizeof *projections; ++j) {
      snprintf(name, sizeof name, "%s.%s.%s", base, p, projections[j].name);
      resolve_affine(m, projections[j].a, name, projections[j].suffix, 1,
                     projections[j].k, projections[j].n, 0, 0);
    }
    a->q_norm = weight(m, QD_TYPE_BF16, 256, 0, 0, "%s.%s.q_norm.weight", base, p);
    a->k_norm = weight(m, QD_TYPE_BF16, 256, 0, 0, "%s.%s.k_norm.weight", base, p);
    uint64_t c = m->capacity;
    uint64_t kv_unit = m->quant_kv ? 160u : 256u * 2u;
    a->keys = role(m, 2 * c * kv_unit, "%s.keys", state);
    a->values = role(m, 2 * c * kv_unit, "%s.values", state);
    a->index_cache = role(m, c * 128 * 2, "%s.index", state);
    a->positions = role(m, c * 4, "%s.positions", state);
    a->has_bank = c / 4 > 512;
    if (a->has_bank) {
      uint64_t width = (c / 4 + 31) / 32 * 32;
      a->index_norm = weight(m, QD_TYPE_BF16, 128, 0, 0, "%s.%s.indexer.k_layernorm.weight", base, p);
      // From 2,052 keys attention selects index blocks with the full
      // projection's index queries.
      a->index_q_norm =
          weight(m, QD_TYPE_BF16, 128, 0, 0, "%s.%s.indexer.q_layernorm.weight", base, p);
      snprintf(name, sizeof name, "%s.%s.indexer.index_qk_proj", base, p);
      resolve_affine(m, &a->index_full, name, "", 1, HIDDEN, 640, 0, 0);
      a->bank = role(m, width * 128 * 2, "%s.bank", state);
      a->pooled = role(m, width * 128 * 2, "%s.pooled", state);
      a->block_positions = role(m, width * 4, "%s.block_positions", state);
    }
  }
  moe *e = &l->moe;
  e->gate = weight(m, QD_TYPE_BF16, 256, HIDDEN, 0, "%s.mlp.gate.weight", base);
  snprintf(name, sizeof name, "%s.mlp.switch_mlp.gate_up_proj", base);
  if (trellis_present(m, name)) {
    for (unsigned shared = 0; shared < 2; ++shared) {
      const char *family = shared ? "shared_expert" : "switch_mlp";
      affine *a = shared ? e->shared : e->expert;
      snprintf(name, sizeof name, "%s.mlp.%s.gate_up_proj", base, family);
      resolve_trellis(m, &a[0], name, shared ? 1 : 256, HIDDEN, 1024, 0);
      snprintf(name, sizeof name, "%s.mlp.%s.down_proj", base, family);
      resolve_trellis(m, &a[2], name, shared ? 1 : 256, 512, HIDDEN, 0);
    }
    snprintf(name, sizeof name, "%s.mlp.shared_expert_gate", base);
    resolve_affine(m, &e->shared_gate, name, "", 1, HIDDEN, 1, 0, 0);
    return;
  }
  static const char *const parts[] = {"gate_proj", "up_proj", "down_proj"};
  for (uint32_t family = 0; family < 2; ++family) {
    for (uint32_t j = 0; j < 3; ++j) {
      affine a = {0};
      int down = j == 2;
      snprintf(name, sizeof name, "%s.mlp.%s.%s", base,
               family ? "shared_expert" : "switch_mlp", parts[j]);
      // The shared expert is Q8 g128 in oQ exports and Q4 g64 in mlx-lm's;
      // moe_block sends any other format through the generic grouped path.
      resolve_affine(m, &a, name, "", family ? 1 : 256, down ? 512 : HIDDEN,
                     down ? HIDDEN : 512, family ? 0 : 4, family ? 0 : 64);
      uint32_t *out = down ? e->down + 3 * family : e->glu + 6 * family + 3 * j;
      out[0] = a.w, out[1] = a.s, out[2] = a.b;
      (family ? e->shared : e->expert)[j] = a;
    }
  }
  // ForwardDevice.aligned_weight copies of the shared down projection, bound
  // as "<name>@aligned" when the file-backed tensor is byte aligned.
  static const char *const suffixes[] = {"weight", "scales", "biases"};
  for (uint32_t j = 0; j < 3; ++j) {
    snprintf(name, sizeof name, "%s.mlp.shared_expert.down_proj.%s@aligned",
             base, suffixes[j]);
    e->shared_down_aligned[j] = e->down[3 + j];
    if (slot(m, name)->name) {
      const binding *source = find(m, "%s.mlp.shared_expert.down_proj.%s",
                                   base, suffixes[j]);
      if (source)
        e->shared_down_aligned[j] = need(m, source->size, "%s", name);
    }
  }
  snprintf(name, sizeof name, "%s.mlp.shared_expert_gate", base);
  resolve_affine(m, &e->shared_gate, name, "", 1, HIDDEN, 1, 0, 0);
}

int qd_prepare(qd_model *m) {
  m->error[0] = 0;
  m->prepared = 0;
  const char *architecture = stage_architecture();
  size_t length = architecture ? strlen(architecture) : 0;
  m->max_class = length && architecture[length - 1] == 's';
  for (uint32_t i = 0; i < m->layers; ++i) {
    if (m->kinds[i] != QD_LINEAR && m->kinds[i] != QD_ATTENTION)
      return fail(m, "unsupported layer type at %u", i);
    char base[64], state[64];
    snprintf(base, sizeof base, "language_model.model.layers.%u", i);
    snprintf(state, sizeof state, "state.layers.%u", i);
    resolve_layer(m, &m->layer[i], m->kinds[i], base, state);
  }
  resolve_hyper(m, &m->mixer, "language_model.model.hyper_connection_mixer", 0);
  ple *p = &m->ple;
  char base[96];
  snprintf(base, sizeof base, "language_model.model.layers.%u.ple", m->ple_layer);
  // The largest prefill chunk's rows of 16 packed n-gram rows.
  uint32_t chunk = m->max_rows > 8 ? m->max_rows : 8;
  if (m->own_state && !slot(m, "ple.packed")->name)
    role(m, (uint64_t)chunk * 16 * 80, "ple.packed");
  p->packed = need(m, 16 * 80, "ple.packed");
  p->packed_alt = m->own_state
                      ? role(m, (uint64_t)chunk * 16 * 80, "ple.packed.1")
                      : p->packed;
  {
    const binding *packed = find(m, "ple.packed");
    m->ple_rows = packed ? (uint32_t)(packed->size / (16 * 80)) : 0;
  }
  p->conv_state = role(m, 9 * 8192 * 2, "ple.conv_state");
  p->scale = weight(m, QD_TYPE_BF16, 1, 0, 0, "%s.ple_embedding.ngram_embedding.weight_scale", base);
  p->conv1d = weight(m, QD_TYPE_BF16, STREAMS, 4, 1, "%s.conv1d.weight", base);
  char name[160];
  snprintf(name, sizeof name, "%s.key_proj", base);
  resolve_affine(m, &p->key, name, "", 1, HIDDEN, 8192, 8, 64);
  snprintf(name, sizeof name, "%s.value_proj", base);
  resolve_affine(m, &p->value, name, "", 1, HIDDEN, HIDDEN, 8, 64);
  p->norm_key = weight(m, QD_TYPE_BF16, STREAMS, 0, 0, "%s.norm_key.weight", base);
  p->norm_query = weight(m, QD_TYPE_BF16, STREAMS, 0, 0, "%s.norm_query.weight", base);
  p->norm_conv = weight(m, QD_TYPE_BF16, STREAMS, 0, 0, "%s.norm_conv.weight", base);
  static const char *const suffixes[] = {"weight", "scales", "biases"};
  // Q8 embedding and Q6 head rows, BF16 scales and biases per 64 columns.
  for (uint32_t j = 0; j < 3; ++j) {
    uint8_t dtype = j ? QD_TYPE_BF16 : QD_TYPE_U32;
    m->embed[j] = weight(m, dtype, VOCAB, j ? 32 : 512, 0,
                       "language_model.model.embed_tokens.%s", suffixes[j]);
    m->head[j] = weight(m, dtype, VOCAB, j ? 32 : 384, 0,
                      "language_model.lm_head.%s", suffixes[j]);
  }
  m->dummy = role(m, 4, "dummy");
  // Owned I/O roles hold the largest chunk in 32-row tiles; bound ones are
  // checked against each chunk in build_trunk.
  uint64_t io = m->own_state ? tile_rows(chunk) : PADDED;
  m->ids = role(m, io * 4, "io.ids");
  m->embedded = role(m, io * STREAMS * 2, "io.embedded");
  m->positions = role(m, io * 4, "io.positions");
  m->boundary = role(m, io * STREAMS * 2, "io.boundary");
  m->output = role(m, io * HIDDEN * 2, "io.output");
  m->gate = role(m, io * 4 * 2, "io.gate");
  m->mixed = role(m, io * HIDDEN * 2, "io.mixed");
  m->residual[0] = role(m, io * STREAMS * 2, "io.residual.0");
  m->residual[1] = role(m, io * STREAMS * 2, "io.residual.1");
  m->scores = role(m, (uint64_t)VOCAB * 2, "vocab.scores");
  m->winners = role(m, (VOCAB + 255) / 256 * 4, "vocab.winners");
  m->token = role(m, 4, "vocab.token");
  if (m->error[0])
    return -1;
  // Optional lookups must never clear a required binding error.
  m->has_head = slot(m, "mtp.fc_hidden.weight")->name != NULL;
  if (m->has_head) {
    resolve_layer(m, &m->draft, QD_ATTENTION, "mtp.layers.0", "state.mtp");
    resolve_hyper(m, &m->head_mixer, "mtp.hyper_connection_mixer", 0);
    static const char *const inputs[] = {"embedding", "hidden"};
    for (uint32_t j = 0; j < 2; ++j) {
      char name[64];
      m->head_norm[j] = weight(m, QD_TYPE_BF16, j ? STREAMS : HIDDEN, 0, 0, "mtp.pre_fc_norm_%s.weight", inputs[j]);
      snprintf(name, sizeof name, "mtp.fc_%s", inputs[j]);
      resolve_affine(m, &m->head_fc[j], name, "", 1, HIDDEN, HIDDEN, 0, 64);
    }
    // A prefill chunk above eight rows primes the head in one fold
    // (qd_build_prime), with an ID and position for each row.
    uint32_t prime = m->max_rows > 8 ? tile_rows(m->max_rows) : 0;
    m->head_ids = role(m, (uint64_t)(prime > PADDED ? prime : PADDED) * 4, "mtp.ids");
    m->head_embedded = role(m, PADDED * HIDDEN * 2, "mtp.embedded");
    m->head_hidden = role(m, 8 * STREAMS * 2, "mtp.hidden");
    m->head_positions = role(m, (uint64_t)(prime ? prime : 8) * 4, "mtp.positions");
    m->row_token = role(m, 4, "vocab.row_token.0");
    // Builder-owned draft inputs, readable through qd_binding.
    static const char *const kinds[4] = {"hidden", "positions", "token", "ids"};
    for (uint32_t kind = 0; kind < 4 && !m->error[0]; ++kind)
      for (uint32_t i = 0; i < (kind == 3 ? 1u : 3u); ++i) {
        uint64_t size = kind ? PADDED * 4 : STREAMS * 2;
        char name[48];
        snprintf(name, sizeof name, "mtp.draft.%s.%u", kinds[kind], i);
        uint32_t handle;
        if (slot(m, name)->name) {
          handle = need(m, size, "%s", name);
          if (m->error[0])
            return -1;
        } else {
          int created = stage_buffer(size);
          if (created < 0 || qd_bind(m, name, (uint32_t)created, size) ||
              (m->own_state && remember(m, (uint32_t)created, size))) {
            fail(m, "cannot create %s", name);
            break;
          }
          handle = (uint32_t)created;
        }
        uint32_t *slot = kind == 0 ? m->draft_hidden : kind == 1 ? m->draft_positions
                       : kind == 2 ? m->draft_token : &m->draft_ids;
        slot[i] = handle;
      }
  }
  if (m->error[0])
    return -1;
  m->has_batch = (m->has_head || m->has_dflash) &&
                 (m->own_batch || slot(m, "ple.verify_normed")->name);
  if (m->has_batch) {
    for (uint32_t i = 0; i < m->layers; ++i)
      if (m->kinds[i] == QD_LINEAR) {
        delta *d = &m->layer[i].delta;
        d->conv_snapshots = role(m, QD_VERIFY_ROWS * 3 * 8192 * 2,
                                 "state.layers.%u.conv_snapshots", i);
        if (m->deferred_delta) {
          for (uint32_t bank = 0; bank < 2; ++bank) {
            d->verify_conv[bank] = role(m, QD_VERIFY_ROWS * 8192 * 2,
                                        "state.layers.%u.verify_conv.%u", i, bank);
            d->verify_gb[bank] = role(m, QD_VERIFY_ROWS * 32 * 8,
                                      "state.layers.%u.verify_gb.%u", i, bank);
          }
        } else {
          d->state_snapshots = role(m, QD_VERIFY_ROWS * 32 * 128 * 128 * 4,
                                    "state.layers.%u.state_snapshots", i);
        }
      }
    m->verify_normed = role(m, QD_VERIFY_ROWS * 8192 * 2, "ple.verify_normed");
    m->accepted = role(m, 8192 * 2, "io.accepted_residual");
    for (uint32_t r = 3; r <= QD_VERIFY_ROWS; ++r)
      m->batch_scores[r - 3] = role(m, (uint64_t)r * VOCAB * 2, "vocab.batch_scores.%u", r);
    for (uint32_t j = 0; j < QD_VERIFY_ROWS; ++j)
      m->row_tokens[j] = role(m, 4, "vocab.row_token.%u", j);
    m->row_token = m->row_tokens[0];
    if (m->own_state) {
      m->vocab_seen = role(m, ((uint64_t)VOCAB / 32 + 1) * 4, "vocab.seen");
      m->topk_p1_vals =
          role(m, (uint64_t)QD_VERIFY_ROWS * 64 * 64 * 4, "vocab.topk_p1_vals");
      m->topk_p1_ids =
          role(m, (uint64_t)QD_VERIFY_ROWS * 64 * 64 * 4, "vocab.topk_p1_ids");
      m->topk_p1_bad =
          role(m, (uint64_t)QD_VERIFY_ROWS * 64 * 4, "vocab.topk_p1_bad");
      m->topk_vals = role(m, (uint64_t)QD_VERIFY_ROWS * 64 * 4, "vocab.topk_vals");
      m->topk_ids = role(m, (uint64_t)QD_VERIFY_ROWS * 64 * 4, "vocab.topk_ids");
      m->topk_meta = role(m, (uint64_t)QD_VERIFY_ROWS * 4, "vocab.topk_meta");
      for (uint32_t i = 0; i < 3; ++i) {
        m->draft_dist_ids[i] = role(m, 64 * 4, "mtp.draft.dist_ids.%u", i);
        m->draft_dist_probs[i] = role(m, 64 * 4, "mtp.draft.dist_probs.%u", i);
        m->draft_dist_n[i] = role(m, 4, "mtp.draft.dist_n.%u", i);
      }
      m->has_topk = 1;
    }
  }
  if (m->has_dflash) {
    m->dflash_fc = need(m, (uint64_t)HIDDEN * 5 * HIDDEN * 2, "dflash.fc.weight");
    m->dflash_hidden_norm = need(m, HIDDEN * 2, "dflash.hidden_norm.weight");
    m->dflash_norm = need(m, HIDDEN * 2, "dflash.norm.weight");
    m->dflash_hidden_proj = need(
        m, 256ull * HIDDEN * 2,
        "dflash.candidate_selector.hidden_projection.weight");
    for (uint32_t l = 0; l < 5; ++l) {
      dflash_layer *dl = &m->dflash_layer[l];
      dl->input_norm =
          need(m, HIDDEN * 2, "dflash.layers.%u.input_layernorm.weight", l);
      dl->post_norm = need(m, HIDDEN * 2,
                           "dflash.layers.%u.post_attention_layernorm.weight", l);
      dl->attn_conv_base =
          need(m, 4ull * HIDDEN * 2, "dflash.layers.%u.attention_conv.base_kernel", l);
      dl->attn_conv_proj =
          need(m, 512ull * HIDDEN * 2,
               "dflash.layers.%u.attention_conv.kernel_projection.weight", l);
      dl->q_proj = need(m, (uint64_t)HIDDEN * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.q_proj.weight", l);
      dl->k_proj = need(m, 256ull * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.k_proj.weight", l);
      dl->v_proj = need(m, 256ull * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.v_proj.weight", l);
      dl->o_proj = need(m, (uint64_t)HIDDEN * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.o_proj.weight", l);
      dl->q_norm = need(m, 128 * 2, "dflash.layers.%u.self_attn.q_norm.weight", l);
      dl->k_norm = need(m, 128 * 2, "dflash.layers.%u.self_attn.k_norm.weight", l);
      dl->mlp_conv_base =
          need(m, 4ull * HIDDEN * 2, "dflash.layers.%u.mlp_conv.base_kernel", l);
      dl->mlp_conv_proj =
          need(m, 512ull * HIDDEN * 2,
               "dflash.layers.%u.mlp_conv.kernel_projection.weight", l);
      dl->gate_proj = need(m, 6144ull * HIDDEN * 2,
                           "dflash.layers.%u.mlp.gate_proj.weight", l);
      dl->up_proj = need(m, 6144ull * HIDDEN * 2,
                         "dflash.layers.%u.mlp.up_proj.weight", l);
      dl->down_proj = need(m, (uint64_t)HIDDEN * 6144 * 2,
                           "dflash.layers.%u.mlp.down_proj.weight", l);
      uint64_t kv_bytes = 2ull * QD_DFLASH_WINDOW * 128 * 2;
      dl->keys = role(m, kv_bytes, "dflash.layers.%u.keys", l);
      dl->values = role(m, kv_bytes, "dflash.layers.%u.values", l);
    }
    uint64_t tap_rows = ((uint64_t)chunk + 63u) / 64u * 64u;
    if (tap_rows < 64u)
      tap_rows = 64u;
    m->dflash_taps = role(m, tap_rows * 5 * HIDDEN * 2, "dflash.taps");
    m->dflash_ids = role(m, 16 * 4, "dflash.ids");
    m->dflash_proj_h = role(m, 16 * 256 * 2, "dflash.proj_h");
    m->dflash_topk_p1_vals =
        role(m, 7ull * 64 * QD_DFLASH_TOPK * 4, "dflash.topk_p1_vals");
    m->dflash_topk_p1_ids =
        role(m, 7ull * 64 * QD_DFLASH_TOPK * 4, "dflash.topk_p1_ids");
    m->dflash_topk_p1_bad = role(m, 7ull * 64 * 4, "dflash.topk_p1_bad");
    m->dflash_topk_vals = role(m, 7ull * QD_DFLASH_TOPK * 4, "dflash.topk_vals");
    m->dflash_topk_ids = role(m, 7ull * QD_DFLASH_TOPK * 4, "dflash.topk_ids");
    m->dflash_topk_meta = role(m, 7ull * 4, "dflash.topk_meta");
  }
  if (m->error[0])
    return -1;
  m->prepared = 1;
  return 0;
}

// Emission.

// Scratch stays valid until the next scope, as in ForwardDevice.scratch_scope.
static void scope(qd_model *m) {
  for (uint32_t i = 0; i < m->touched_count; ++i)
    m->pools[m->touched[i]].cursor = 0;
  m->touched_count = 0;
}

static uint32_t size_hash(uint64_t size) {
  size *= 0x9e3779b97f4a7c15ull;
  return (uint32_t)(size >> 32);
}

// The pool for size, created if new; NULL when out of memory.
static pool *find_pool(qd_model *m, uint64_t size) {
  uint32_t mask = m->pool_slot_count - 1;
  if (m->pool_slot_count)
    for (uint32_t i = size_hash(size) & mask; m->pool_slots[i]; i = (i + 1) & mask)
      if (m->pools[m->pool_slots[i] - 1].size == size)
        return &m->pools[m->pool_slots[i] - 1];
  if (m->pool_count == m->pool_capacity) {
    uint32_t capacity = m->pool_capacity ? 2 * m->pool_capacity : 256;
    pool *pools = realloc(m->pools, capacity * sizeof *pools);
    if (!pools)
      return NULL;
    m->pools = pools;
    uint32_t *touched = realloc(m->touched, capacity * sizeof *touched);
    if (!touched)
      return NULL;
    m->touched = touched;
    m->pool_capacity = capacity;
  }
  if (2 * (m->pool_count + 1) > m->pool_slot_count) {
    uint32_t count = m->pool_slot_count ? 2 * m->pool_slot_count : 512;
    uint32_t *slots = calloc(count, sizeof *slots);
    if (!slots)
      return NULL;
    for (uint32_t j = 0; j < m->pool_count; ++j) {
      uint32_t i = size_hash(m->pools[j].size) & (count - 1);
      while (slots[i])
        i = (i + 1) & (count - 1);
      slots[i] = j + 1;
    }
    free(m->pool_slots);
    m->pool_slots = slots;
    m->pool_slot_count = count;
    mask = count - 1;
  }
  uint32_t i = size_hash(size) & mask;
  while (m->pool_slots[i])
    i = (i + 1) & mask;
  m->pool_slots[i] = m->pool_count + 1;
  pool *p = &m->pools[m->pool_count++];
  memset(p, 0, sizeof *p);
  p->size = size;
  return p;
}

// Scratch sizes are rounded up to a power of two (at least 16 KiB). Graphs
// for different row counts and positions then share buffers instead of each
// keeping its own: a served conversation prefills a different number of rows
// every turn, and exact sizes grew scratch without bound.
static uint64_t size_class(uint64_t size) {
  uint64_t c = 16384;
  while (c < size)
    c <<= 1;
  return c;
}

static uint32_t alloc(qd_model *m, uint64_t size) {
  size = size_class(size);
  pool *p = find_pool(m, size);
  if (!p) {
    fail(m, "out of memory");
    return 0;
  }
  if (!p->cursor)
    m->touched[m->touched_count++] = (uint32_t)(p - m->pools);
  if (p->cursor == p->count) {
    if (p->count == p->capacity) {
      uint32_t capacity = p->capacity ? 2 * p->capacity : 8;
      uint32_t *grown = realloc(p->handles, capacity * sizeof *grown);
      if (!grown) {
        fail(m, "out of memory");
        return 0;
      }
      p->handles = grown;
      p->capacity = capacity;
    }
    // The memory guard: a graph that would pass the scratch limit fails to
    // build, so nothing of it is submitted.
    if (m->scratch_limit && m->scratch_bytes + size > m->scratch_limit) {
      fail(m, "scratch would reach %.2f GiB, above the %.2f GiB limit",
           (double)(m->scratch_bytes + size) / (1u << 30),
           (double)m->scratch_limit / (1u << 30));
      return 0;
    }
    int handle = stage_buffer(size);
    if (handle < 0) {
      fail(m, "Metal buffer of %llu bytes", (unsigned long long)size);
      return 0;
    }
    m->scratch_bytes += size;
    p->handles[p->count++] = (uint32_t)handle;
  }
  return p->handles[p->cursor++];
}


static void emit(qd_model *m, const char *kernel, const uint32_t *buffers,
                 uint32_t count, const uint32_t *params, uint32_t param_count,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (m->error[0])
    return;
  if (m->op_count == m->op_max) {
    fail(m, "op buffer full at %u", m->op_max);
    return;
  }
  qd_op *op = &m->ops[m->op_count++];
  memset(op, 0, sizeof *op);
  op->kernel = kernel;
  op->count = (uint8_t)count;
  memcpy(op->buffers, buffers, count * sizeof *buffers);
  memcpy(op->params, params, param_count * sizeof *params);
  op->groups[0] = gx, op->groups[1] = gy, op->groups[2] = gz;
  op->width = width;
}

#define LIST(...) ((const uint32_t[]){__VA_ARGS__})
#define LEN(...) (sizeof((uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t))
#define B(...) LIST(__VA_ARGS__), LEN(__VA_ARGS__)
#define P(...) LIST(__VA_ARGS__), LEN(__VA_ARGS__)
#define NONE LIST(0), 0
#define OP(m, kernel, buffers, params, gx, gy, gz, width)                      \
  emit(m, kernel, buffers, params, gx, gy, gz, width)
// Device.flat: one thread per element in 128-wide groups.
#define FLAT(m, kernel, buffers, count, params)                                 \
  emit(m, kernel, buffers, params, ((count) + 127) / 128, 1, 1, 128)

typedef struct {
  uint32_t ids, slots, owner, total, tiles;
} trellis_routes;

// mode 0: dense, 1: routed gate/up (one rotation per token),
// 2: routed down (one rotation per token/expert pair).
static uint32_t trellis_linear(qd_model *m, uint32_t x, const affine *a,
                               uint32_t rows, uint32_t mode,
                               const trellis_routes *routes) {
  uint32_t ids = mode ? routes->ids : m->dummy;
  static const char *const batch[] = {
      [16] = "tq_batch_16", [20] = "tq_batch_20", [24] = "tq_batch_24",
      [28] = "tq_batch_28", [32] = "tq_batch_32", [40] = "tq_batch_40",
      [48] = "tq_batch_48"};
  static const char *const kernel[] = {
      [16] = "tq_product_16", [20] = "tq_product_20", [24] = "tq_product_24",
      [28] = "tq_product_28", [32] = "tq_product_32", [40] = "tq_product_40",
      [48] = "tq_product_48"};
  uint32_t input = mode == 2 ? rows * 8 : rows;
  uint32_t output = mode ? rows * 8 : rows;
  uint32_t rotated = alloc(m, (uint64_t)input * a->k * 4);
  uint32_t dots = alloc(m, (uint64_t)output * a->n * 4);
  uint32_t y = alloc(m, (uint64_t)tile_rows(output) * a->n * 2);
  uint32_t batched = mode ? routes->tiles != 0 : rows > 8;
  OP(m, "tq_rotate", B(x, a->isign, ids, rotated), P(a->k, mode == 2, batched),
     input, 1, 1, 256);
  if (batched) {
    uint32_t slots = mode ? routes->slots : m->dummy;
    uint32_t owner = mode ? routes->owner : m->dummy;
    uint32_t total = mode ? routes->total : m->dummy;
    uint32_t tiles = mode ? routes->tiles : (rows + 7) / 8;
    OP(m, batch[a->code], B(rotated, a->w, a->s, slots, owner, total, dots),
       P(a->k, a->n, mode, a->skip, output), a->n / 16, tiles, 1, 128);
  } else {
    OP(m, kernel[a->code], B(rotated, a->w, a->s, ids, dots),
       P(a->k, a->n, mode, a->skip), a->n / 16, output, 1, 128);
  }
  OP(m, "tq_finish", B(dots, a->osign, ids, y), P(a->n, mode, a->skip),
     a->n / 128, output, 1, 32);
  return y;
}

// Stage.linear for up to eight rows outside verification: window
// projections in hyper blocks; for one row, row kernels or affine_vector;
// for more, the short batched kernels (attention projections only here).
static uint32_t linear_rows_nax(qd_model *m, uint32_t x, const affine *a,
                                int window, uint32_t rows, int nax);

// The batched verifier's projection of 3 to 8 rows, each row with the same
// arithmetic.
static const char *multi_row_kernel(uint32_t rows) {
  static const char *const names[QD_VERIFY_ROWS + 1] = {
      [3] = "affine_vector_three", [4] = "affine_vector_four",
      [5] = "affine_vector_n_5",    [6] = "affine_vector_n_6",
      [7] = "affine_vector_n_7",    [8] = "affine_vector_n_8"};
  return names[rows];
}

// The verifier's projection of 2 to 8 rows with the bit width a compile-time
// constant and two output rows a simdgroup sharing the activation loads: the
// same arithmetic as affine_vector_three, affine_vector_four and
// affine_vector_n_*. NULL when it does not apply.
static const char *three_rows_kernel(uint32_t rows, uint32_t n, uint32_t bits) {
  static const char *const names[2][QD_VERIFY_ROWS + 1] = {
      {[2] = "affine_vector_n_2_q4_r2",
       [3] = "affine_vector_three_q4_r2", [4] = "affine_vector_four_q4_r2",
       [5] = "affine_vector_n_5_q4_r2", [6] = "affine_vector_n_6_q4_r2",
       [7] = "affine_vector_n_7_q4_r2", [8] = "affine_vector_n_8_q4_r2"},
      {[2] = "affine_vector_n_2_q8_r2",
       [3] = "affine_vector_three_q8_r2", [4] = "affine_vector_four_q8_r2",
       [5] = "affine_vector_n_5_q8_r2", [6] = "affine_vector_n_6_q8_r2",
       [7] = "affine_vector_n_7_q8_r2", [8] = "affine_vector_n_8_q8_r2"}};
  if (rows < 2 || rows > QD_VERIFY_ROWS || n % 4 || (bits != 4 && bits != 8))
    return NULL;
  return names[bits == 8][rows];
}

// One SIMD group per output for wide verify blocks. Accumulate each row
// in affine_vector order. NAX's group reduction can change the next ID.
static const char *wide_verify(const affine *a, uint32_t rows) {
  static const char *const names[2][QD_VERIFY_ROWS + 1] = {
      {[5] = "affine_vector_fast_q4_r5", [6] = "affine_vector_fast_q4_r6",
       [7] = "affine_vector_fast_q4_r7", [8] = "affine_vector_fast_q4_r8"},
      {[5] = "affine_vector_fast_q8_r5", [6] = "affine_vector_fast_q8_r6",
       [7] = "affine_vector_fast_q8_r7", [8] = "affine_vector_fast_q8_r8"}};
  if (rows < 5 || rows > QD_VERIFY_ROWS || a->k % 512 || a->n % 8 ||
      (a->bits != 4 && !(a->bits == 8 && a->group == 64)))
    return NULL;
  return names[a->bits == 8][rows];
}

static uint32_t linear_rows(qd_model *m, uint32_t x, const affine *a,
                            int window, uint32_t rows) {
  return linear_rows_nax(m, x, a, window, rows, 1);
}

// nax: Stage.linear may pick affine_short_nax for 6-8 rows. Python allows it
// only for the delta qkv, z and out projections, the shared expert and
// attention; callers pass 0 for the delta a and b projections.
static uint32_t linear_rows_nax(qd_model *m, uint32_t x, const affine *a,
                                int window, uint32_t rows, int nax) {
  if (a->code)
    return trellis_linear(m, x, a, rows, 0, NULL);
  uint32_t y = alloc(m, (uint64_t)PADDED * a->n * (window ? 4 : 2));
  uint32_t k = a->k, n = a->n;
  if (window) {
    if (k == STREAMS && n == LOW)
      OP(m, "hc_window_down8_grouped", B(x, a->w, a->s, a->b, y),
         P(k, n, a->group), n / 4, rows, 1, 512);
    else if (k == LOW)
      OP(m, "hc_window_up8", B(x, a->w, a->s, a->b, y), P(k, n, a->group),
         (n + 3) / 4, rows, 1, 128);
    else
      OP(m, "hc_window_inject8_wide", B(x, a->w, a->s, a->b, y),
         P(k, n, a->group), n, rows, 1, 1024);
    return y;
  }
  int shape = tune_shape(k, n);
  int choice = qd_plan.active && a->bits == 8 && shape >= 0 && rows <= 4
                   ? qd_plan.projection[shape][rows] : 0;
  if (rows > 1 && m->verify_rows) {
    const char *wide = m->fast_decode ? wide_verify(a, rows) : NULL;
    if (wide) {
      OP(m, wide, B(x, a->w, a->s, a->b, y), P(k, n, a->bits, a->group),
         n / 4, 1, 1, 128);
      return y;
    }
    const char *three = three_rows_kernel(rows, n, a->bits);
    if (k % 512 == 0 && n % 8 == 0 && three) {
      unsigned groups = choice ? choice : 2;
      OP(m, three, B(x, a->w, a->s, a->b, y), P(k, n, a->bits, a->group),
         n / (2 * groups), 1, 1, 32 * groups);
    } else if (rows >= 3 && k % 512 == 0 && n % 8 == 0)
      OP(m, multi_row_kernel(rows), B(x, a->w, a->s, a->b, y),
         P(k, n, a->bits, a->group), n, 1, 1, 32);
    else
      OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
         P(k, n, a->bits, a->group, 0), n, rows, 1, 32);
    return y;
  }
  if (rows > 1 && nax && rows >= 6 && n % 32 == 0 && k >= 1024 &&
      k % 128 == 0) {
    const char *kn = (m->fast_decode && (a->bits == 4 || a->bits == 8))
                         ? (a->bits == 8 ? "affine_short_nax_fast_q8"
                                         : "affine_short_nax_fast_q4")
                         : "affine_short_nax";
    OP(m, kn, B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group, rows), n / 32, 1, 1, 256);
    return y;
  }
  if (rows > 1 && n >= 4) {
    OP(m, "affine_short_batch", B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group, rows), (n + 3) / 4, (rows + 3) / 4, 1, 32);
    return y;
  }
  if (rows > 1) {
    OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
       P(k, n, a->bits, a->group, 0), n, rows, 1, 32);
    return y;
  }
  if ((!choice || choice == 8) && a->bits == 8 && (k == 2048 || k == 4096) && n >= 2048) {
    OP(m, "affine_split_q8", B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group), n, 1, 1, 128);
    return y;
  }
  uint32_t per = k >= 4096 ? 4 : 2;
  if (k % 512 == 0 && n % (2 * per) == 0) {
    static const char *const kernels[2][2] = {
        {"affine_vector_rows_q4_r2", "affine_vector_rows_q4_r4"},
        {"affine_vector_rows_q8_r2", "affine_vector_rows_q8_r4"}};
    unsigned groups = choice ? choice : 2;
    OP(m, kernels[a->bits == 8][per == 4], B(x, a->w, a->s, a->b, y),
       P(k, n, a->bits, a->group), n / (groups * per), 1, 1, groups * 32);
    return y;
  }
  OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
     P(k, n, a->bits, a->group, 0), n, 1, 1, 32);
  return y;
}

// Where Stage.linear runs a projection above eight rows: the stage, and
// within it the projections that take their own kernels.
enum {
  IN_HYPER,     // hyper-connection mix projections
  IN_MIX_DOWN,  // the hyper-connection's input_mix_weight_down
  IN_DELTA,     // DeltaNet qkv, z and out projections
  IN_DELTA_AB,  // DeltaNet a and b gate projections
  IN_ATTENTION, // self-attention projections
  IN_MLP,       // shared expert and router
};

// Split-K sums: partial products in FP32, added by sum_partitions into y.
static void sum_parts(qd_model *m, uint32_t partials, uint32_t y,
                      uint32_t count, uint32_t parts) {
  FLAT(m, "sum_partitions", B(partials, y), count, P(count, parts));
}

// The fast DeltaNet gates have 32 columns and the mixer and router have
// 256. Increase tile size as the grid fills. All three keep the full K.
static void narrow_projection(qd_model *m, uint32_t x, uint32_t w, uint32_t y,
                              uint32_t k, uint32_t n, uint32_t padded) {
  if (n == 32 || padded <= 384)
    OP(m, "projection_16x16", B(x, w, y), P(k, n, padded), n / 16, padded / 16,
       1, 32);
  else if (padded <= 1280)
    OP(m, "projection_16x32", B(x, w, y), P(k, n, padded), n / 32, padded / 16,
       1, 32);
  else
    OP(m, "projection_32x64", B(x, w, y), P(k, n, padded), n / 64, padded / 32,
       1, 64);
}

// Stage.linear for an ungrouped projection of more than eight rows outside
// verification, padded to 32-row tiles.
static uint32_t linear_large(qd_model *m, uint32_t x, const affine *a,
                             uint32_t rows, int where) {
  if (a->code)
    return trellis_linear(m, x, a, rows, 0, NULL);
  uint32_t padded = tile_rows(rows), k = a->k, n = a->n;
  uint64_t count = (uint64_t)padded * n;
  uint32_t y = alloc(m, count * 2);
  if (where == IN_DELTA_AB && rows >= 64 && a->bits == 8) {
    if (m->fast_decode && n == 32) {
      uint32_t words = n * k / 4;
      uint32_t unpacked = alloc(m, (uint64_t)n * k * 2);
      FLAT(m, "affine_q8_vec", B(a->w, a->s, a->b, unpacked), words,
           P(words, a->group));
      narrow_projection(m, x, unpacked, y, k, n, padded);
      return y;
    }
    // MLX's split for the original 32-column gate projection.
    uint32_t span = a->group > 32 ? a->group : 32;
    uint32_t parts = 512 / (padded / 32);
    parts = parts ? parts : 1;
    if (k / span < parts)
      parts = k / span;
    while (k % (parts * span))
      --parts;
    uint32_t partial = alloc(m, (uint64_t)parts * count * 4);
    OP(m, "delta_gate_partials", B(x, a->w, a->s, a->b, partial),
       P(k, n, padded, a->group, parts), n / 16, padded / 16, parts, 32);
    sum_parts(m, partial, y, (uint32_t)count, parts);
    return y;
  }
  // For large dense Q8 projections (rows >= 256), dequantizing once via
  // affine_q8_vec and running Apple MPP matmul2d avoids staging weights
  // repeatedly and eliminates the IN_MIX_DOWN K-partition sum.
  if (m->fast_decode && a->bits == 8 && rows >= 256 && n % 64 == 0 &&
      padded % 64 == 0) {
    uint32_t words = n * k / 4;
    uint32_t unpacked = alloc(m, (uint64_t)n * k * 2);
    FLAT(m, "affine_q8_vec", B(a->w, a->s, a->b, unpacked), words,
         P(words, a->group));
    if (where == IN_MIX_DOWN && n == 256)
      narrow_projection(m, x, unpacked, y, k, n, padded);
    else if (padded % 128 == 0 && n >= 2048)
      OP(m, "projection_128x64", B(x, unpacked, y), P(k, n, padded), n / 64,
         padded / 128, 1, 128);
    else
      OP(m, "projection_wide", B(x, unpacked, y), P(k, n, padded), n / 64,
         padded / 64, 1, 128);
    return y;
  }
  if (n >= 32 && where != IN_ATTENTION) {
    if (n % 32 || k % 64)
      return fail(m, "no large-row kernel for a %u x %u projection", k, n), y;
    uint32_t parts = 1;
    if (where == IN_MIX_DOWN) {
      uint32_t output_tiles = (rows + 63) / 64 * (n / 64);
      while (parts < 4 && 2 * parts * output_tiles <= 256)
        parts *= 2;
    }
    uint32_t partials =
        parts > 1 ? alloc(m, (uint64_t)parts * count * 4) : y;
    if (n % 64 == 0 && k % (64 * parts) == 0) {
      static const char *const staged[9] = {[4] = "affine_staged_q4",
                                            [6] = "affine_staged_q6",
                                            [8] = "affine_staged_q8"};
      OP(m, staged[a->bits], B(x, a->w, a->s, a->b, partials, m->dummy, m->dummy),
         P(k, n, padded, a->group, 0, parts), n / 64, (padded + 63) / 64, parts,
         128);
    } else {
      OP(m, "affine_projection",
         B(x, a->w, a->s, a->b, partials, m->dummy, m->dummy),
         P(k, n, padded, 0, a->bits, a->group, parts), n / 32, padded / 32,
         parts, 128);
    }
    if (parts > 1)
      sum_parts(m, partials, y, (uint32_t)count, parts);
    return y;
  }
  // Dequantize the whole projection, then a BF16 product.
  uint32_t words = n * k / 32 * a->bits;
  uint32_t unpacked = alloc(m, (uint64_t)n * k * 2);
  if (m->fast_decode && a->bits == 8)
    FLAT(m, "affine_q8_vec", B(a->w, a->s, a->b, unpacked), words,
         P(words, a->group));
  else
    FLAT(m, "affine", B(a->w, a->s, a->b, unpacked), words,
         P(words, a->bits, a->group));
  if (where == IN_ATTENTION && rows >= 32 && n % 64 == 0 && padded % 64 == 0)
    OP(m, "projection_wide", B(x, unpacked, y), P(k, n, padded), n / 64,
       padded / 64, 1, 128);
  else if (n < 32)
    OP(m, "skinny", B(x, unpacked, y), P(k, n), n, rows, 1, 32);
  else
    OP(m, "projection", B(x, unpacked, y, m->dummy, m->dummy),
       P(k, n, padded, 0), n / 32, padded / 32, 1, 128);
  return y;
}

typedef struct {
  uint32_t mixed, residual, injection;
} hyper_out;

// Stage.hyper above eight rows: full-width norm, staged down projection, and
// the Q8 block injection kernel for the checkpoint's 4 x 8,192 layout.
static hyper_out hyper_large(qd_model *m, const hyper *h, uint32_t x,
                             const uint32_t *write, uint32_t residual_to,
                             uint32_t mixed_to, uint32_t injection_to,
                             uint32_t rows) {
  hyper_out out = {0};
  uint64_t padded = tile_rows(rows);
  // hc_merge_norm and hc_up_combine repeat residual_write + hc_norm and the
  // up projection + hc_combine exactly, without the intermediate buffers.
  uint32_t norm;
  if (write) {
    uint32_t merged = residual_to ? residual_to : alloc(m, padded * STREAMS * 2);
    norm = alloc(m, padded * STREAMS * 2);
    OP(m, "hc_merge_norm", B(x, write[0], write[1], h->norm, merged, norm), NONE,
       rows * 4, 1, 1, 256);
    x = merged;
  } else {
    norm = alloc(m, padded * STREAMS * 2);
    OP(m, "hc_norm", B(x, h->norm, norm), NONE, rows * 4, 1, 1, 256);
  }
  uint32_t low = linear_large(m, norm, &h->down, rows, IN_MIX_DOWN);
  FLAT(m, "hc_low", B(low, low), rows * LOW, P(rows * LOW));
  uint32_t mixed = mixed_to ? mixed_to : alloc(m, padded * HIDDEN * 2);
  const affine *up = &h->up;
  if (up->bits == 8 && up->k == LOW && up->n == STREAMS) {
    OP(m, "hc_up_combine", B(low, up->w, up->s, up->b, norm, mixed),
       P(up->k, (uint32_t)padded, up->group, rows), HIDDEN / 16,
       (uint32_t)(padded + 63) / 64, 1, 128);
  } else {
    uint32_t mix = linear_large(m, low, up, rows, IN_HYPER);
    FLAT(m, "hc_combine", B(mix, norm, mixed), rows * HIDDEN, P(rows));
  }
  out.mixed = mixed;
  out.residual = x;
  if (h->has_inject) {
    const affine *a = &h->inject;
    uint32_t injection;
    if (a->bits == 8 && a->n == 4 && a->k == STREAMS && a->group == 64) {
      injection = injection_to ? injection_to : alloc(m, rows * 4 * 2);
      OP(m, "hc_prefill_inject_q8", B(norm, a->w, a->s, a->b, injection), NONE,
         4, rows, 1, 256);
    } else {
      uint32_t inject = alloc(m, padded * a->n * 2);
      OP(m, "affine_short_batch", B(norm, a->w, a->s, a->b, inject),
         P(a->k, a->n, a->bits, a->group, rows), (a->n + 3) / 4, (rows + 3) / 4,
         1, 32);
      injection = injection_to ? injection_to : inject;
      FLAT(m, "hc_injection", B(inject, injection), rows * 4, P(rows * 4));
    }
    out.injection = injection;
  }
  return out;
}

// Stage.hyper for `rows` rows with incoming write (output, gate) when write
// is not NULL. Nonzero *_to handles are the caller's destinations.
static hyper_out hyper_rows(qd_model *m, const hyper *h, uint32_t x,
                            const uint32_t *write, uint32_t residual_to,
                            uint32_t mixed_to, uint32_t injection_to,
                            uint32_t rows) {
  if (rows > 8)
    return hyper_large(m, h, x, write, residual_to, mixed_to, injection_to,
                       rows);
  hyper_out out = {0};
  // The fused kernels repeat the unfused chain's arithmetic exactly
  // (residual_write + hc_window_norm, the down projection + hc_window_low,
  // the up projection + hc_window_mix), one dispatch fewer each.
  uint32_t norm;
  if (write) {
    uint32_t merged = residual_to ? residual_to : alloc(m, PADDED * STREAMS * 2);
    norm = alloc(m, PADDED * STREAMS * 2);
    OP(m, "hc_window_merge_norm", B(x, write[0], write[1], h->norm, merged, norm),
       NONE, rows * 4, 1, 1, 256);
    x = merged;
  } else {
    norm = alloc(m, PADDED * STREAMS * 2);
    OP(m, "hc_window_norm", B(x, h->norm, norm), NONE, rows * 4, 1, 1, 256);
  }
  const affine *down = &h->down, *up = &h->up;
  uint32_t active = alloc(m, PADDED * LOW * 2);
  if (m->fast_decode && down->k == STREAMS && down->n == LOW &&
      up->k == LOW && up->n == STREAMS &&
      (!h->has_inject || (h->inject.k == STREAMS && h->inject.n == 4 && h->inject.bits == 8))) {
    static const char *const down_inj[9] = {
        [1] = "hc_window_down8_inject_r1", [2] = "hc_window_down8_inject_r2",
        [3] = "hc_window_down8_inject_r3", [4] = "hc_window_down8_inject_r4",
        [5] = "hc_window_down8_inject_r5", [6] = "hc_window_down8_inject_r6",
        [7] = "hc_window_down8_inject_r7", [8] = "hc_window_down8_inject_r8"};
    static const char *const up_fast[9] = {
        [1] = "hc_window_up8_mix_fast_r1", [2] = "hc_window_up8_mix_fast_r2",
        [3] = "hc_window_up8_mix_fast_r3", [4] = "hc_window_up8_mix_fast_r4",
        [5] = "hc_window_up8_mix_fast_r5", [6] = "hc_window_up8_mix_fast_r6",
        [7] = "hc_window_up8_mix_fast_r7", [8] = "hc_window_up8_mix_fast_r8"};
    const affine *inj = h->has_inject ? &h->inject : down;
    uint32_t injection = h->has_inject ? (injection_to ? injection_to : alloc(m, rows * 4 * 2)) : active;
    OP(m, down_inj[rows],
       B(norm, down->w, down->s, down->b, inj->w, inj->s, inj->b, active, injection),
       P(down->k, down->n, down->group, inj->group),
       h->has_inject ? 65 : 64, 1, 1, 512);
    uint32_t mixed = mixed_to ? mixed_to : alloc(m, PADDED * HIDDEN * 2);
    uint32_t up_cols = rows <= 4 ? 2 : 1;
    OP(m, up_fast[rows], B(active, up->w, up->s, up->b, norm, mixed),
       P(up->k, up->n, up->group), HIDDEN / up_cols, 1, 1, 128);
    out.mixed = mixed;
    out.residual = x;
    if (h->has_inject)
      out.injection = injection;
    return out;
  }
  // Two to eight rows: one threadgroup reads each code byte once for every
  // row (hc_window_down8_low_r*, hc_window_up8_mix_r*), same arithmetic.
  static const char *const down_rows[9] = {
      [2] = "hc_window_down8_low_r2", [3] = "hc_window_down8_low_r3",
      [4] = "hc_window_down8_low_r4", [5] = "hc_window_down8_low_r5",
      [6] = "hc_window_down8_low_r6", [7] = "hc_window_down8_low_r7",
      [8] = "hc_window_down8_low_r8"};
  static const char *const up_rows[9] = {
      [2] = "hc_window_up8_mix_r2", [3] = "hc_window_up8_mix_r3",
      [4] = "hc_window_up8_mix_r4", [5] = "hc_window_up8_mix_r5",
      [6] = "hc_window_up8_mix_r6", [7] = "hc_window_up8_mix_r7",
      [8] = "hc_window_up8_mix_r8"};
  if (down->k == STREAMS && down->n == LOW && rows >= 2) {
    OP(m, down_rows[rows], B(norm, down->w, down->s, down->b, active),
       P(down->k, down->n, down->group), down->n / 4, 1, 1, 512);
  } else if (down->k == STREAMS && down->n == LOW) {
    OP(m, "hc_window_down8_low", B(norm, down->w, down->s, down->b, active),
       P(down->k, down->n, down->group), down->n / 4, rows, 1, 512);
  } else {
    uint32_t low = linear_rows(m, norm, down, 1, rows);
    FLAT(m, "hc_window_low", B(low, active), rows * LOW, P(rows * LOW));
  }
  uint32_t mixed = mixed_to ? mixed_to : alloc(m, PADDED * HIDDEN * 2);
  if (up->k == LOW && up->n == STREAMS && rows >= 2) {
    OP(m, up_rows[rows], B(active, up->w, up->s, up->b, norm, mixed),
       P(up->k, up->n, up->group), HIDDEN, 1, 1, 128);
  } else if (up->k == LOW && up->n == STREAMS) {
    OP(m, "hc_window_up8_mix", B(active, up->w, up->s, up->b, norm, mixed),
       P(up->k, up->n, up->group), HIDDEN, rows, 1, 128);
  } else {
    uint32_t mix = linear_rows(m, active, up, 1, rows);
    OP(m, "hc_window_mix", B(mix, norm, mixed), NONE, rows * STREAMS / 128, 1, 1,
       128);
  }
  out.mixed = mixed;
  out.residual = x;
  if (h->has_inject) {
    uint32_t inject = linear_rows(m, norm, &h->inject, 1, rows);
    uint32_t injection = injection_to ? injection_to : alloc(m, rows * 4 * 2);
    FLAT(m, "hc_window_inject", B(inject, injection), rows * 4, P(rows * 4));
    out.injection = injection;
  }
  return out;
}

static hyper_out hyper_block(qd_model *m, const hyper *h, uint32_t x,
                             const uint32_t *write, uint32_t residual_to,
                             uint32_t mixed_to, uint32_t injection_to) {
  return hyper_rows(m, h, x, write, residual_to, mixed_to, injection_to, 1);
}

static uint32_t delta_block(qd_model *m, const delta *d, uint32_t x,
                            uint32_t bank, uint32_t rows) {
  uint32_t qkv, z, a, b, padded = tile_rows(rows);
  if (rows <= 8) {
    qkv = linear_rows(m, x, &d->qkv, 0, rows);
    z = linear_rows(m, x, &d->z, 0, rows);
    a = linear_rows_nax(m, x, &d->a, 0, rows, 0);
    b = linear_rows_nax(m, x, &d->b, 0, rows, 0);
  } else {
    // Stage.delta_inputs: one dispatch for both Q8 projections of a 2,043-
    // or 2,048-row chunk.
    if (!m->fast_decode && (rows == 2043 || rows == 2048) && d->qkv.bits == 8 &&
        d->z.bits == 8 && d->qkv.k == HIDDEN && d->z.k == HIDDEN &&
        d->qkv.n == 8192 && d->z.n == 4096 && d->qkv.group == d->z.group) {
      qkv = alloc(m, (uint64_t)padded * 8192 * 2);
      z = alloc(m, (uint64_t)padded * 4096 * 2);
      OP(m, "delta_qkv_z",
         B(x, d->qkv.w, d->qkv.s, d->qkv.b, d->z.w, d->z.s, d->z.b, qkv, z),
         P(HIDDEN, 8192, 4096, padded, d->qkv.group), (8192 + 4096) / 64,
         (padded + 63) / 64, 1, 128);
    } else {
      qkv = linear_large(m, x, &d->qkv, rows, IN_DELTA);
      z = linear_large(m, x, &d->z, rows, IN_DELTA);
    }
    a = linear_large(m, x, &d->a, rows, IN_DELTA_AB);
    b = linear_large(m, x, &d->b, rows, IN_DELTA_AB);
  }
  int deferred = m->deferred_delta && m->verify_rows;
  uint32_t conv = deferred ? d->verify_conv[bank]
                           : alloc(m, (uint64_t)rows * 8192 * 2);
  uint32_t prior = d->conv[bank], prev = d->state[bank];
  uint32_t recent = d->conv[1 - bank], state = d->state[1 - bank];
  int capture = m->capture && rows > 1;
  if (m->fast_decode && rows <= 8) {
    OP(m, "causal_conv_qk",
       B(qkv, prior, d->conv1d, conv, recent,
         capture ? d->conv_snapshots : m->dummy),
       P(rows, capture ? 1u : 0u), 64, 1, 1, 32);
  } else {
    if (capture)
      FLAT(m, "causal_conv_checkpoints",
           B(qkv, prior, d->conv1d, conv, recent, d->conv_snapshots),
           rows * 8192, P(rows));
    else
      FLAT(m, "causal_conv", B(qkv, prior, d->conv1d, conv, recent),
           rows * 8192, P(rows));
    OP(m, "delta_qk", B(conv), NONE, 32, rows, 1, 32);
  }
  uint32_t gb = deferred ? d->verify_gb[bank] : alloc(m, (uint64_t)rows * 32 * 8);
  FLAT(m, "delta_gates", B(a, b, d->a_log, d->dt_bias, gb), rows * 32,
       P(rows, 0));
  uint32_t recur = alloc(m, (uint64_t)(rows > 8 ? padded : PADDED) * 4096 * 2);
  if (rows >= 64 && m->fast_decode)
    OP(m, "delta_scan_prefill_4", B(conv, gb, prev, state, recur), P(rows), 16,
       32, 1, 32);
  else if (rows >= 64)
    OP(m, "delta_scan_prefill", B(conv, gb, prev, state, recur), P(rows), 32,
       32, 1, 32);
  else if (deferred)
    OP(m, "delta_scan_deferred",
       B(d->verify_conv[1 - bank], d->verify_gb[1 - bank], conv, gb, prev,
         state, recur),
       P(rows, m->pending_delta), 128, 32, 1, 32);
  else if (capture)
    OP(m, "delta_scan_checkpoints",
       B(conv, gb, prev, state, recur, d->state_snapshots), P(rows), 128, 32, 1,
       32);
  else
    OP(m, "delta_scan", B(conv, gb, prev, state, recur), P(rows), 128, 32, 1,
       32);
  if (m->fast_decode)
    OP(m, "delta_norm_gate_fast", B(recur, z, d->norm, recur), NONE, rows * 8,
       1, 1, 128);
  else
    OP(m, "delta_norm_gate", B(recur, z, d->norm, recur), NONE, rows * 32, 1, 1,
       32);
  return rows > 8 ? linear_large(m, recur, &d->out, rows, IN_DELTA)
                  : linear_rows(m, recur, &d->out, 0, rows);
}

// out holds `capacity` rows.
static uint32_t normalized_capacity(qd_model *m, uint32_t x, uint32_t weight,
                                    uint32_t positions, uint32_t dim,
                                    uint32_t heads, uint32_t stride,
                                    uint32_t step, uint32_t rows,
                                    uint32_t capacity) {
  uint32_t out = alloc(m, (uint64_t)capacity * heads * dim * 2);
  OP(m, "normalize_rope", B(x, weight, positions, out),
     P(dim, heads, stride, step), heads, rows, 1, dim / 4);
  return out;
}

static uint32_t normalized_rows(qd_model *m, uint32_t x, uint32_t weight,
                                uint32_t positions, uint32_t dim, uint32_t heads,
                                uint32_t stride, uint32_t step, uint32_t rows) {
  uint32_t out = alloc(m, (uint64_t)rows * heads * dim * 2);
  OP(m, "normalize_rope", B(x, weight, positions, out),
     P(dim, heads, stride, step), heads, rows, 1, dim / 4);
  return out;
}

// AttentionCache.append for `rows` new keys, then its block-index update.
// raw holds the index keys alone (stride 128) or after the index queries in
// the full projection (stride 640).
static void append_rows(qd_model *m, const attention *a, uint32_t k,
                        uint32_t value, uint32_t raw, uint32_t pos,
                        uint32_t start, uint32_t rows, uint32_t stride) {
  if (m->quant_kv)
    OP(m, "attention_append_q4",
       B(k, value, raw, pos, a->keys, a->values, a->index_cache, a->positions),
       P(start, rows, m->capacity, stride), rows, 2, 1, 256);
  else
    FLAT(m, "attention_append",
         B(k, value, raw, pos, a->keys, a->values, a->index_cache, a->positions),
         rows * 512, P(start, rows, m->capacity, stride));
  uint32_t first = start / 4, end = (start + rows) / 4;
  if (a->has_bank && end > first) {
    uint32_t count = end - first;
    OP(m, "pool_index",
       B(a->index_cache, a->positions, a->pooled, a->block_positions),
       P(end, first), count, 1, 1, 128);
    OP(m, "normalize_rope",
       B(a->pooled, a->index_norm, a->block_positions, a->bank),
       P(128, 1, 128, 128, first), 1, count, 1, 32);
  }
}

// masked_attention_partitions in tests/reference/native_stages.py: MLX's
// masked vector plan for 1-4 rows on Max-class GPUs once the index is sparse,
// or 0. One row took eight splits until 2026-12; the masked plan cut sparse
// decode by about 0.5-0.8 ms per token.
static uint32_t masked_partitions(const qd_model *m, uint32_t rows,
                                  uint32_t total) {
  // Prefill takes it for up to four rows, batched verification for all.
  if (total / 4 <= 512 || rows < 1 ||
      rows > (m->verify_rows ? QD_VERIFY_ROWS : 4) || !m->max_class)
    return 0;
  return total <= 8192 ? 128 : total <= 32768 ? 256 : total <= 65536 ? 512 : 1024;
}

// The selector scans packed pairs of 16-bit counts, one per complete block.
_Static_assert(QD_POSITION_LIMIT / 4 <= UINT16_MAX, "selector count overflow");

static void select_attention_blocks(qd_model *m, uint32_t combined,
                                    uint32_t picks, uint32_t start,
                                    uint32_t width, uint32_t rows, int fast) {
  uint32_t total = start + rows;
  // Large batches fill the GPU with smaller groups at short lengths.
  // Above 64 blocks per thread, widen to keep the two membership masks.
  if (!fast || !m->wide_select || (rows >= 128 && total <= 32768) ||
      (rows == 1 && qd_plan.active && qd_plan.selector[tune_bucket(total)] == 2))
    OP(m, "select_blocks", B(combined, picks), P(start, width), rows, 1, 1, 256);
  else if (total / 4 <= 512 * 64)
    OP(m, "select_blocks_512", B(combined, picks), P(start, width), rows, 1, 1,
       512);
  else
    OP(m, "select_blocks_wide", B(combined, picks), P(start, width), rows, 1, 1,
       1024);
}

static void partition_gate(qd_model *m, uint32_t partial, uint32_t query,
                           uint32_t gated, uint32_t parts, uint32_t rows) {
  if (m->fast_decode)
    OP(m, "attention_masked_gate4", B(partial, query, gated), P(parts), 8,
       rows * 16, 1, 256);
  else
    OP(m, "attention_masked_gate", B(partial, query, gated), P(parts), 256,
       rows * 16, 1, 32);
}

// Stage.attention once more than 512 index blocks exist: score the blocks
// with the rows' index queries, select up to 512 and attend over them.
static uint32_t sparse_attention(qd_model *m, const attention *a, uint32_t q,
                                 uint32_t query, uint32_t raw, uint32_t pos,
                                 uint32_t start, uint32_t rows) {
  uint32_t total = start + rows;
  uint32_t width = (total / 4 + 31) / 32 * 32;
  uint32_t count = (rows * 4 + 31) / 32 * 32;
  uint32_t picks = alloc(m, (uint64_t)rows * 512 * 4);
  uint32_t iq = normalized_capacity(m, raw, a->index_q_norm, pos, 128, 4, 640,
                                    128, rows, (count + 3) / 4);
  uint32_t combined = alloc(m, (uint64_t)rows * width * 4);
  OP(m, "index_scores_reduced_32x128", B(iq, a->bank, combined),
     P(count, width, rows), (width + 127) / 128, count / 32, 1, 128);
  select_attention_blocks(m, combined, picks, start, width, rows, 1);
  if (m->quant_kv && rows <= QD_VERIFY_ROWS) {
    uint32_t parts = m->picked_parts ? m->picked_parts : 32u;
    uint32_t partial = alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    uint32_t gated = alloc(m, PADDED * 4096 * 2);
    OP(m, "attention_picked_gqa_q4", B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity, parts), 2, rows, parts, 128);
    partition_gate(m, partial, query, gated, parts, rows);
    return gated;
  }
  if (m->picked_parts && rows <= QD_VERIFY_ROWS) {
    uint32_t parts = m->picked_parts;
    uint32_t partial = alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    uint32_t gated = alloc(m, PADDED * 4096 * 2);
    if (m->fast_decode)
      OP(m, "attention_picked_gqa", B(q, a->keys, a->values, picks, partial),
         P(start, rows, m->capacity, parts), 2, rows, parts, 128);
    else
      OP(m, "attention_picked_partition", B(q, a->keys, a->values, picks, partial),
         P(start, rows, m->capacity, parts), 16, rows, parts, 32);
    partition_gate(m, partial, query, gated, parts, rows);
    return gated;
  }
  uint32_t masked = masked_partitions(m, rows, total);
  uint32_t splits = masked ? masked : 8;
  uint32_t partial = alloc(m, (uint64_t)rows * 16 * splits * 258 * 4);
  uint32_t gated = alloc(m, PADDED * 4096 * 2);
  if (masked) {
    uint32_t mask_width = (total + 3) / 4;
    uint32_t padded = (mask_width + 31) / 32 * 32;
    uint32_t mask = alloc(m, (uint64_t)rows * padded);
    OP(m, "attention_mask_blocks", B(picks, mask), P(mask_width, rows, start),
       (rows * padded + 127) / 128, 1, 1, 128);
    OP(m, "attention_masked_partition",
       B(q, a->keys, a->values, mask, partial),
       P(start, rows, m->capacity, splits), 16, rows, splits, 32);
    partition_gate(m, partial, query, gated, splits, rows);
  } else {
    OP(m, "attention_partial", B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity), 16, rows, 8, 32);
    FLAT(m, "attention_gate", B(partial, query, gated), rows * 4096,
         P(rows, splits));
  }
  return gated;
}

// Stage.attention above eight rows: BF16 projections after dequantizing,
// then partial sums over the keys (selected blocks once sparse from 32 rows,
// 64-row tiles from 32 dense rows, else eight splits) and their gate.
static uint32_t attention_large(qd_model *m, const attention *a, uint32_t x,
                                uint32_t start, uint32_t pos, uint32_t rows,
                                int cache_only) {
  uint32_t query = cache_only ? 0 : linear_large(m, x, &a->q, rows, IN_ATTENTION);
  uint32_t key = linear_large(m, x, &a->k, rows, IN_ATTENTION);
  uint32_t value = linear_large(m, x, &a->v, rows, IN_ATTENTION);
  uint32_t total = start + rows;
  int sparse = total / 4 > 512;
  uint32_t raw = linear_large(m, x, sparse ? &a->index_full : &a->index, rows,
                              IN_ATTENTION);
  uint32_t q = cache_only ? 0 : normalized_rows(m, query, a->q_norm, pos,
                                                 256, 16, 8192, 512, rows);
  uint32_t k = normalized_rows(m, key, a->k_norm, pos, 256, 2, 512, 256, rows);
  append_rows(m, a, k, value, raw, pos, start, rows, sparse ? 640 : 128);
  if (cache_only)
    return 0;
  uint32_t picks = m->dummy;
  if (sparse) {
    uint32_t width = (total / 4 + 31) / 32 * 32;
    uint32_t count = (rows * 4 + 31) / 32 * 32;
    picks = alloc(m, (uint64_t)rows * 512 * 4);
    uint32_t iq = normalized_capacity(m, raw, a->index_q_norm, pos, 128, 4, 640,
                                      128, rows, (count + 3) / 4);
    uint32_t combined = alloc(m, (uint64_t)rows * width * 4);
    OP(m, "index_scores_reduced_32x128", B(iq, a->bank, combined),
       P(count, width, rows), (width + 127) / 128, count / 32, 1, 128);
    select_attention_blocks(m, combined, picks, start, width, rows, m->fast_decode);
  }
  uint32_t gated = alloc(m, (uint64_t)tile_rows(rows) * 4096 * 2);
  if (m->quant_kv) {
    if (sparse && rows >= 32) {
      OP(m, "attention_selected_fast_q4",
         B(q, a->keys, a->values, picks, query, gated),
         P(start, rows, m->capacity), rows, 2, 1, 64);
    } else if (rows >= 32) {
      OP(m, "attention_dense_staged_q4",
         B(q, a->keys, a->values, query, gated), P(start, rows, m->capacity),
         16, (rows + 63) / 64, 1, 256);
    } else {
      uint32_t parts = 16u;
      uint32_t partial = alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
      OP(m, "attention_picked_gqa_q4", B(q, a->keys, a->values, picks, partial),
         P(start, rows, m->capacity, parts), 2, rows, parts, 128);
      partition_gate(m, partial, query, gated, parts, rows);
    }
    return linear_large(m, gated, &a->o, rows, IN_ATTENTION);
  }
  if (m->fast_decode && sparse && rows >= 32) {
    OP(m, "attention_selected_fast",
       B(q, a->keys, a->values, picks, query, gated),
       P(start, rows, m->capacity), rows, 2, 1, 64);
    return linear_large(m, gated, &a->o, rows, IN_ATTENTION);
  }
  uint32_t splits = rows >= 32 ? 1 : 8;
  uint32_t partial = alloc(m, (uint64_t)rows * 16 * splits * 258 * 4);
  if (sparse && rows >= 32)
    OP(m, "attention_selected", B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity), 2, rows, 1, 64);
  else if (rows >= 32)
    OP(m, "attention_dense_staged", B(q, a->keys, a->values, partial),
       P(start, rows, m->capacity), 16, (rows + 63) / 64, 1, 256);
  else
    OP(m, "attention_partial", B(q, a->keys, a->values, picks, partial),
       P(start, rows, m->capacity), 16, rows, 8, 32);
  FLAT(m, "attention_gate", B(partial, query, gated), rows * 4096,
       P(rows, splits));
  return linear_large(m, gated, &a->o, rows, IN_ATTENTION);
}

static uint32_t attention_block(qd_model *m, const attention *a, uint32_t x,
                                uint32_t start, uint32_t pos, uint32_t rows) {
  if (rows > 8)
    return attention_large(m, a, x, start, pos, rows, 0);
  uint32_t query = linear_rows(m, x, &a->q, 0, rows);
  uint32_t key = linear_rows(m, x, &a->k, 0, rows);
  uint32_t value = linear_rows(m, x, &a->v, 0, rows);
  uint32_t total = start + rows;
  int sparse = total / 4 > 512;
  uint32_t raw = linear_rows(m, x, sparse ? &a->index_full : &a->index, 0, rows);
  uint32_t q = normalized_rows(m, query, a->q_norm, pos, 256, 16, 8192, 512, rows);
  uint32_t k = normalized_rows(m, key, a->k_norm, pos, 256, 2, 512, 256, rows);
  append_rows(m, a, k, value, raw, pos, start, rows, sparse ? 640 : 128);
  if (sparse)
    return linear_rows(m, sparse_attention(m, a, q, query, raw, pos, start, rows),
                       &a->o, 0, rows);
  // Stage.short_dense_attention.
  uint32_t gated = alloc(m, PADDED * 4096 * 2);
  if (m->quant_kv) {
    if (total >= 1024) {
      uint32_t parts = 32u;
      uint32_t partial = alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
      OP(m, "attention_picked_gqa_q4",
         B(q, a->keys, a->values, m->dummy, partial),
         P(start, rows, m->capacity, parts), 2, rows, parts, 128);
      partition_gate(m, partial, query, gated, parts, rows);
    } else {
      OP(m, "attention_dense_vector_q4",
         B(q, a->keys, a->values, query, gated), P(start, m->capacity), 16,
         rows, 1, 1024);
    }
    return linear_rows(m, gated, &a->o, 0, rows);
  }
  // Verification rows take the one-row plans below.
  if (rows > 4 && total < 128 && !m->verify_rows) {
    uint32_t probs = alloc(m, rows * 16 * 128 * 2);
    OP(m, "attention_bf16_probs", B(q, a->keys, probs), P(start, m->capacity),
       16, rows, 1, 32);
    OP(m, "attention_bf16_value", B(probs, a->values, query, gated),
       P(rows, total, m->capacity), 8, 16, 1, 32);
  } else if (rows > 4 && !m->verify_rows) {
    // Sixteen packed rows per tile; 32-key tiles spread over 320 groups.
    uint32_t key_tiles = (total + 31) / 32, row_groups = (8 * rows + 15) / 16;
    uint32_t target = 320 / (2 * row_groups);
    uint32_t per = (key_tiles + target - 1) / target;
    uint32_t parts = (key_tiles + per - 1) / per;
    uint32_t partial = alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    OP(m, "attention_short_split", B(q, a->keys, a->values, partial),
       P(start, rows, m->capacity, per, parts), 16, 1, parts, 256);
    OP(m, "attention_short_split_gate", B(partial, query, gated), P(parts), 16,
       rows, 1, 32);
  } else if (total >= 1024) {
    // MLX's masked vector plan without a mask, 64 partitions at exactly 1,024
    // keys and 128 after.
    uint32_t parts = total == 1024 ? 64 : 128;
    uint32_t partial = alloc(m, (uint64_t)rows * 16 * parts * 258 * 4);
    OP(m, "attention_masked_partition",
       B(q, a->keys, a->values, m->dummy, partial),
       P(start, rows, m->capacity, parts, 1), 16, rows, parts, 32);
    partition_gate(m, partial, query, gated, parts, rows);
  } else {
    OP(m, "attention_dense_vector", B(q, a->keys, a->values, query, gated),
       P(start, m->capacity), 16, rows, 1, 1024);
  }
  return linear_rows(m, gated, &a->o, 0, rows);
}


// The fused small-batch MoE kernels decode the shared expert as Q8 g128.
static int shared_q8(const moe *e) {
  for (int j = 0; j < 3; ++j)
    if (e->shared[j].bits != 8 || e->shared[j].group != 128)
      return 0;
  return 1;
}

static const char *const routers[9] = {
    [1] = "moe_router_r1", [2] = "moe_router_r2", [3] = "moe_router_r3",
    [4] = "moe_router_r4", [5] = "moe_router_r5", [6] = "moe_router_r6",
    [7] = "moe_router_r7", [8] = "moe_router_r8"};

// Stage.moe for 2-8 prefill rows: route, group the rows by expert in 32-row
// tiles, run the routed GLU per group, the shared expert over all rows, and
// scatter the weighted sum.
static void moe_grouped(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                        uint32_t rows) {
  if (m->fast_decode && rows <= QD_VERIFY_ROWS && shared_q8(e)) {
    static const char *const sh_glu[9] = {
        [1] = "moe_shared_glu_r1", [2] = "moe_shared_glu_r2", [3] = "moe_shared_glu_r3",
        [4] = "moe_shared_glu_r4", [5] = "moe_shared_glu_r5", [6] = "moe_shared_glu_r6",
        [7] = "moe_shared_glu_r7", [8] = "moe_shared_glu_r8"};
    static const char *const sh_down[9] = {
        [1] = "moe_shared_down_r1", [2] = "moe_shared_down_r2", [3] = "moe_shared_down_r3",
        [4] = "moe_shared_down_r4", [5] = "moe_shared_down_r5", [6] = "moe_shared_down_r6",
        [7] = "moe_shared_down_r7", [8] = "moe_shared_down_r8"};
    uint32_t logits = alloc(m, PADDED * 256 * 2);
    uint32_t sh_hidden = alloc(m, rows * 512 * 2);
    uint32_t sh_out = alloc(m, rows * HIDDEN * 2);
    const uint32_t *g = e->glu, *d = e->down;
    // Interval 1: router + shared expert GLU + shared gate (all read x only, zero barriers between them).
    OP(m, routers[rows], B(x, e->gate, logits), P(HIDDEN, 256), 256 / 2, 1, 1, 64);
    unsigned groups = qd_plan.active ? qd_plan.expert[rows] : 2;
    OP(m, sh_glu[rows],
       B(x, g[6], g[7], g[8], g[9], g[10], g[11], sh_hidden),
       NONE, 512 / groups, 1, 1, groups * 32);
    uint32_t gate = linear_rows(m, x, &e->shared_gate, 0, rows);
    // Interval 2: route_rows + shared expert down (shared down hides route_rows latency!).
    uint32_t ids = alloc(m, rows * 8 * 4), probs = alloc(m, rows * 8 * 2);
    OP(m, "route_rows", B(logits, ids, probs), P(rows), rows, 1, 1, 32);
    OP(m, sh_down[rows], B(sh_hidden, d[3], d[4], d[5], gate, sh_out),
       NONE, HIDDEN / 4, 1, 1, 64);
    // Interval 3: pure Q4 routed GLU (fused gate+up sharing x loads).
    uint32_t hidden = alloc(m, rows * 8 * 512 * 2);
    OP(m, "moe_routed_glu",
       B(x, g[0], g[1], g[2], g[3], g[4], g[5], ids, hidden),
       NONE, 512 / 4, 8, rows, 128);
    // Interval 4: pure Q4 routed down fused with weighted combine + shared sum.
    OP(m, "moe_routed_down_combine",
       B(hidden, d[0], d[1], d[2], ids, probs, sh_out, out),
       NONE, HIDDEN / 4, rows, 1, 128);
    return;
  }
  uint32_t logits = alloc(m, PADDED * 256 * 2);
  OP(m, "moe_router_vector", B(x, e->gate, logits), P(HIDDEN, 256), 256, rows,
     1, 32);
  uint32_t ids = alloc(m, rows * 8 * 4), ordinal = alloc(m, rows * 8 * 4);
  uint32_t inverse = alloc(m, rows * 8 * 4), probs = alloc(m, rows * 8 * 2);
  uint32_t counts = alloc(m, 256 * 4), base = alloc(m, 256 * 4);
  uint32_t active = rows * 8 < 256 ? rows * 8 : 256;
  uint32_t capacity = tile_rows(rows * 8 + active * 31), bound = capacity / 32;
  uint32_t owner = alloc(m, bound * 4), total = alloc(m, 4);
  FLAT(m, "clear_counts", B(counts), 256, NONE);
  OP(m, "route", B(logits, ids, probs, ordinal, counts), P(rows), rows, 1, 1,
     32);
  uint32_t runs = alloc(m, (bound + 1) * 4);
  OP(m, "expert_offsets32_parallel", B(counts, base, owner, total, runs), NONE,
     1, 1, 1, 256);
  uint32_t packed = alloc(m, (uint64_t)capacity * HIDDEN * 2);
  OP(m, "pack_tokens", B(x, ids, ordinal, base, packed, inverse), NONE,
     rows * 8, 1, 1, 32);
  // Routed GLU over the grouped rows (Stage.linear with grouped).
  uint32_t act[2];
  for (uint32_t j = 0; j < 2; ++j) {
    const affine *a = &e->expert[j];
    act[j] = alloc(m, (uint64_t)capacity * a->n * 2);
    OP(m, "affine_vector", B(packed, a->w, a->s, a->b, act[j], ids, inverse),
       P(a->k, a->n, a->bits, a->group, 1), a->n, rows * 8, 1, 32);
  }
  FLAT(m, "swiglu", B(act[0], act[1], act[0]), capacity * 512,
       P(capacity * 512));
  const affine *down = &e->expert[2];
  uint32_t experts = alloc(m, (uint64_t)capacity * down->n * 2);
  OP(m, "affine_vector", B(act[0], down->w, down->s, down->b, experts, ids,
                           inverse),
     P(down->k, down->n, down->bits, down->group, 1), down->n, rows * 8, 1, 32);
  // Shared expert over the padded rows.
  uint32_t gate = linear_rows(m, x, &e->shared[0], 0, rows);
  uint32_t up = linear_rows(m, x, &e->shared[1], 0, rows);
  FLAT(m, "swiglu", B(gate, up, gate), PADDED * 512, P(PADDED * 512));
  const affine *sd = &e->shared[2];
  uint32_t shared;
  if (rows == 8 && sd->k == 512 && sd->n == HIDDEN && sd->bits == 8 &&
      sd->group == 128) {
    const uint32_t *w = e->shared_down_aligned;
    shared = alloc(m, PADDED * HIDDEN * 2);
    uint32_t partials = alloc(m, 2ull * PADDED * HIDDEN * 4);
    OP(m, "affine_staged_q8",
       B(gate, w[0], w[1], w[2], partials, m->dummy, m->dummy),
       P(512, HIDDEN, PADDED, 128, 0, 2), HIDDEN / 64, 1, 2, 128);
    FLAT(m, "sum_partitions", B(partials, shared), PADDED * HIDDEN,
         P(PADDED * HIDDEN, 2));
  } else {
    shared = linear_rows(m, gate, sd, 0, rows);
  }
  uint32_t shared_gate = linear_rows(m, x, &e->shared_gate, 0, rows);
  FLAT(m, "moe_scatter", B(experts, inverse, probs, shared, shared_gate, out),
       rows * HIDDEN, P(rows));
}

// Stage.linear for a routed projection of a chunk above eight rows over the
// grouped rows: per-expert runs of `tile` rows (bound runs).
static uint32_t linear_grouped(qd_model *m, uint32_t x, const affine *a,
                               uint32_t capacity, uint32_t owner,
                               uint32_t runs, uint32_t total, uint32_t tile,
                               uint32_t bound) {
  uint32_t k = a->k, n = a->n;
  uint32_t y = alloc(m, (uint64_t)capacity * n * 2);
  if (n % 32 || k % 64)
    return fail(m, "no grouped kernel for a %u x %u projection", k, n), y;
  if (n % 64 == 0) {
    static const char *const staged[9] = {[4] = "affine_staged_q4",
                                          [6] = "affine_staged_q6",
                                          [8] = "affine_staged_q8"};
    OP(m, staged[a->bits], B(x, a->w, a->s, a->b, y, owner, runs),
       P(k, n, capacity, a->group, 32 / tile, 1), n / 64, bound, 1, 128);
  } else {
    OP(m, "affine_projection", B(x, a->w, a->s, a->b, y, owner, total),
       P(k, n, capacity, 1, a->bits, a->group, 1), n / 32, capacity / 32, 1,
       128);
  }
  return y;
}

// Stage.moe above eight rows. The fused Q4 gate/up path can use 16-row
// expert tiles when the down projection also handles half tiles.
static void moe_large(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                      uint32_t rows) {
  uint32_t padded = tile_rows(rows);
  uint32_t logits = alloc(m, (uint64_t)padded * 256 * 2);
  if (m->fast_decode && padded % 64 == 0)
    narrow_projection(m, x, e->gate, logits, HIDDEN, 256, padded);
  else
    OP(m, "projection", B(x, e->gate, logits, m->dummy, m->dummy),
       P(HIDDEN, 256, padded, 0), 256 / 32, padded / 32, 1, 128);
  uint32_t ids = alloc(m, rows * 8 * 4), ordinal = alloc(m, rows * 8 * 4);
  uint32_t inverse = alloc(m, rows * 8 * 4), probs = alloc(m, rows * 8 * 2);
  uint32_t counts = alloc(m, 256 * 4), base = alloc(m, 256 * 4);
  const affine *down = &e->expert[2];
  int tune = rows >= 64;
  uint32_t tile = tune && down->k == 512 && down->n == HIDDEN &&
                          (down->bits == 4 || down->bits == 8)
                      ? 16
                      : 32;
  uint32_t active = rows * 8 < 256 ? rows * 8 : 256;
  uint32_t capacity = tile_rows(rows * 8 + active * (tile - 1));
  uint32_t bound = capacity / tile;
  if (tile == 16 && active + (rows * 8 - 1) / 64 < bound)
    bound = active + (rows * 8 - 1) / 64;
  uint32_t owner = alloc(m, capacity / tile * 4), total = alloc(m, 4);
  FLAT(m, "clear_counts", B(counts), 256, NONE);
  OP(m, "route", B(logits, ids, probs, ordinal, counts), P(rows), rows, 1, 1,
     32);
  uint32_t runs = alloc(m, (bound + 1) * 4);
  OP(m, tile == 16 ? "expert_offsets16_parallel" : "expert_offsets32_parallel",
     B(counts, base, owner, total, runs), NONE, 1, 1, 1, 256);
  uint32_t packed = 0, source = 0;
  if (tune && m->fast_decode) {
    source = alloc(m, capacity * 4);
    FLAT(m, "expert_row_map", B(ids, ordinal, base, counts, source, inverse),
         rows * 8, P(rows * 8, tile));
  } else {
    packed = alloc(m, (uint64_t)capacity * HIDDEN * 2);
    OP(m, "pack_tokens", B(x, ids, ordinal, base, packed, inverse), NONE,
       rows * 8, 1, 1, 32);
  }
  const affine *g = &e->expert[0], *u = &e->expert[1];
  uint32_t act;
  if (tune) {
    if (g->bits != 4 || u->bits != 4 || g->group != u->group)
      return (void)fail(m, "the routed gate/up projections are not Q4");
    act = alloc(m, (uint64_t)capacity * g->n * 2);
    if (m->fast_decode)
      OP(m, "affine_staged_q4_glu_dual32",
         B(x, g->w, g->s, g->b, act, owner, runs, u->w, u->s, u->b, source),
         P(g->k, g->n, capacity, g->group, 32 / tile, 1), g->n / 32, bound, 1, 128);
    else
      OP(m, "affine_staged_q4_glu",
         B(packed, g->w, g->s, g->b, act, owner, runs, u->w, u->s, u->b),
         P(g->k, g->n, capacity, g->group, 32 / tile, 1), g->n / 64, bound, 1, 128);
  } else {
    act = linear_grouped(m, packed, g, capacity, owner, runs, total, tile, bound);
    uint32_t up =
        linear_grouped(m, packed, u, capacity, owner, runs, total, tile, bound);
    FLAT(m, "swiglu", B(act, up, act), capacity * g->n, P(capacity * g->n));
  }
  uint32_t experts =
      linear_grouped(m, act, down, capacity, owner, runs, total, tile, bound);
  uint32_t gate = linear_large(m, x, &e->shared[0], rows, IN_MLP);
  uint32_t up = linear_large(m, x, &e->shared[1], rows, IN_MLP);
  FLAT(m, "swiglu", B(gate, up, gate), padded * e->shared[0].n,
       P(padded * e->shared[0].n));
  uint32_t shared = linear_large(m, gate, &e->shared[2], rows, IN_MLP);
  uint32_t shared_gate = linear_large(m, x, &e->shared_gate, rows, IN_MLP);
  FLAT(m, "moe_scatter", B(experts, inverse, probs, shared, shared_gate, out),
       rows * HIDDEN, P(rows));
}

static void trellis_moe(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                        uint32_t rows) {
  uint32_t logits = alloc(m, (uint64_t)rows * 256 * 2);
  uint32_t ids = alloc(m, rows * 8 * 4), probs = alloc(m, rows * 8 * 2);
  // Match the single-row reduction order even during speculative verification.
  if (rows <= 8)
    OP(m, routers[rows], B(x, e->gate, logits), P(HIDDEN, 256), 128, 1, 1, 64);
  else
    OP(m, "moe_router_vector", B(x, e->gate, logits), P(HIDDEN, 256),
       256, rows, 1, 32);
  trellis_routes routes = {.ids = ids};
  // Amortize the sort and partial expert tiles on longer prompts. Reuse
  // the same slot permutation for both projections, with no activation copy.
  if (rows >= 128) {
    uint32_t ordinal = alloc(m, rows * 8 * 4), counts = alloc(m, 256 * 4);
    uint32_t base = alloc(m, 256 * 4);
    // Each of 256 experts needs at most seven padding slots.
    routes.tiles = (rows * 8 + 256 * 7) / 8;
    routes.slots = alloc(m, routes.tiles * 8 * 4);
    routes.owner = alloc(m, routes.tiles * 4);
    routes.total = alloc(m, 4);
    uint32_t runs = alloc(m, (routes.tiles + 1) * 4);
    FLAT(m, "clear_counts", B(counts), 256, NONE);
    OP(m, "route", B(logits, ids, probs, ordinal, counts), P(rows), rows, 1, 1, 32);
    OP(m, "tq_expert_offsets", B(counts, base, routes.owner, routes.total, runs),
       NONE, 1, 1, 1, 256);
    FLAT(m, "tq_slots", B(ids, ordinal, base, counts, routes.slots),
         rows * 8, P(rows * 8));
  } else {
    OP(m, "route_rows", B(logits, ids, probs), P(rows <= 8 ? 1 : rows), rows, 1, 1, 32);
  }
  uint32_t gate = rows <= 8 ? linear_rows(m, x, &e->shared_gate, 0, rows)
                            : linear_large(m, x, &e->shared_gate, rows, IN_MLP);
  uint32_t result[2];
  for (unsigned shared = 0; shared < 2; ++shared) {
    const affine *a = shared ? e->shared : e->expert;
    uint32_t both = trellis_linear(m, x, &a[0], rows, shared ? 0 : 1, &routes);
    uint32_t count = rows * (shared ? 1 : 8) * 512;
    uint32_t hidden = alloc(m, count * 2);
    FLAT(m, "tq_glu", B(both, hidden), count, P(count));
    result[shared] = trellis_linear(m, hidden, &a[2], rows, shared ? 0 : 2, &routes);
  }
  FLAT(m, "tq_combine", B(result[0], probs, result[1], gate, out),
       rows * HIDDEN, P(rows));
}

static void moe_block(qd_model *m, const moe *e, uint32_t x, uint32_t out,
                      uint32_t rows) {
  if (e->expert[0].code) {
    trellis_moe(m, e, x, out, rows);
    return;
  }
  if (rows > 8) {
    moe_large(m, e, x, out, rows);
    return;
  }
  // The fused shared-expert kernels read Q8 g128 only.
  if ((rows > 1 && !m->verify_rows) || !shared_q8(e)) {
    moe_grouped(m, e, x, out, rows);
    return;
  }
  // Here rows are either a single token or independent verification
  // positions. P(1) selects single-token softmax arithmetic for every
  // grid row. The grouped prefill above keeps its original reduction.
  if (m->fast_decode && rows <= QD_VERIFY_ROWS) {
    static const char *const sh_glu[9] = {
        [1] = "moe_shared_glu_r1", [2] = "moe_shared_glu_r2", [3] = "moe_shared_glu_r3",
        [4] = "moe_shared_glu_r4", [5] = "moe_shared_glu_r5", [6] = "moe_shared_glu_r6",
        [7] = "moe_shared_glu_r7", [8] = "moe_shared_glu_r8"};
    static const char *const sh_down[9] = {
        [1] = "moe_shared_down_r1", [2] = "moe_shared_down_r2", [3] = "moe_shared_down_r3",
        [4] = "moe_shared_down_r4", [5] = "moe_shared_down_r5", [6] = "moe_shared_down_r6",
        [7] = "moe_shared_down_r7", [8] = "moe_shared_down_r8"};
    uint32_t logits = alloc(m, PADDED * 256 * 2);
    uint32_t sh_hidden = alloc(m, rows * 512 * 2);
    uint32_t sh_out = alloc(m, rows * HIDDEN * 2);
    const uint32_t *g = e->glu, *d = e->down;
    // Interval 1: router + shared expert GLU + shared gate (all read x only, zero barriers between them).
    OP(m, routers[rows], B(x, e->gate, logits), P(HIDDEN, 256), 256 / 2, 1, 1, 64);
    unsigned groups = qd_plan.active ? qd_plan.expert[rows] : 2;
    OP(m, sh_glu[rows],
       B(x, g[6], g[7], g[8], g[9], g[10], g[11], sh_hidden),
       NONE, 512 / groups, 1, 1, groups * 32);
    uint32_t gate = linear_rows(m, x, &e->shared_gate, 0, rows);
    // Interval 2: route_rows + shared expert down (shared down hides route_rows latency!).
    uint32_t ids = alloc(m, rows * 8 * 4), probs = alloc(m, rows * 8 * 2);
    OP(m, "route_rows", B(logits, ids, probs), P(1), rows, 1, 1, 32);
    OP(m, sh_down[rows], B(sh_hidden, d[3], d[4], d[5], gate, sh_out),
       NONE, HIDDEN / 4, 1, 1, 64);
    // Interval 3: pure Q4 routed GLU (fused gate+up sharing x loads).
    uint32_t hidden = alloc(m, rows * 8 * 512 * 2);
    OP(m, "moe_routed_glu",
       B(x, g[0], g[1], g[2], g[3], g[4], g[5], ids, hidden),
       NONE, 512 / 4, 8, rows, 128);
    // Interval 4: pure Q4 routed down fused with weighted combine + shared sum.
    OP(m, "moe_routed_down_combine",
       B(hidden, d[0], d[1], d[2], ids, probs, sh_out, out),
       NONE, HIDDEN / 4, rows, 1, 128);
    return;
  }
  uint32_t logits = alloc(m, PADDED * 256 * 2);
  OP(m, "moe_router_vector", B(x, e->gate, logits), P(HIDDEN, 256), 256, rows,
     1, 32);
  uint32_t ids = alloc(m, rows * 8 * 4), probs = alloc(m, rows * 8 * 2);
  OP(m, "route_rows", B(logits, ids, probs), P(1), rows, 1, 1, 32);
  // Groups 0-7 are the routed experts; group 8 is the shared expert.
  uint32_t hidden = alloc(m, rows * 9 * 512 * 2);
  uint32_t projected = alloc(m, rows * 9 * 2048 * 2);
  const uint32_t *g = e->glu, *d = e->down;
  OP(m, "moe_one_glu",
     B(x, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10],
       g[11], ids, hidden),
     NONE, 512 / 4, 9, rows, 128);
  OP(m, "moe_one_down",
     B(hidden, d[0], d[1], d[2], d[3], d[4], d[5], ids, projected), NONE,
     2048 / 4, 9, rows, 128);
  uint32_t gate = linear_rows(m, x, &e->shared_gate, 0, rows);
  FLAT(m, "moe_one_combine", B(projected, probs, gate, out), rows * HIDDEN,
       P(rows));
}

// NativePLE._project.
static uint32_t ple_project(qd_model *m, uint32_t x, const affine *a,
                            uint32_t rows) {
  if (a->code)
    return trellis_linear(m, x, a, rows, 0, NULL);
  if (rows > 8) {
    if (m->fast_decode && rows >= 256)
      return linear_large(m, x, a, rows, IN_MLP);
    // The staged Q8 projection over 32-row tiles.
    uint32_t padded = tile_rows(rows);
    uint32_t y = alloc(m, (uint64_t)padded * a->n * 2);
    OP(m, "affine_staged_q8", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
       P(HIDDEN, a->n, padded, 64, 0, 1), a->n / 64, (padded + 63) / 64, 1, 128);
    return y;
  }
  uint32_t y = alloc(m, (uint64_t)rows * a->n * 2);
  const char *wide = m->fast_decode && m->verify_rows ? wide_verify(a, rows) : NULL;
  if (wide)
    OP(m, wide, B(x, a->w, a->s, a->b, y), P(HIDDEN, a->n, 8, 64),
       a->n / 4, 1, 1, 128);
  else if (m->fast_decode && !m->verify_rows && rows >= 5 && a->n % 32 == 0)
    OP(m, "affine_short_nax_fast_q8", B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64, rows), a->n / 32, 1, 1, 256);
  else if (rows >= 3 && m->verify_rows && three_rows_kernel(rows, a->n, 8))
    OP(m, three_rows_kernel(rows, a->n, 8), B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64), a->n / 4, 1, 1, 64);
  else if (rows >= 3 && m->verify_rows)
    OP(m, multi_row_kernel(rows), B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64), a->n, 1, 1, 32);
  else if (rows >= 6 && !m->verify_rows)
    OP(m, "affine_short_nax", B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64, rows), a->n / 32, 1, 1, 256);
  else if (rows > 1 && !m->verify_rows)
    OP(m, "affine_short_batch", B(x, a->w, a->s, a->b, y),
       P(HIDDEN, a->n, 8, 64, rows), a->n / 4, (rows + 3) / 4, 1, 32);
  else
    OP(m, "affine_vector", B(x, a->w, a->s, a->b, y, m->dummy, m->dummy),
       P(HIDDEN, a->n, 8, 64, 0), a->n, rows, 1, 32);
  return y;
}

static uint32_t ple_block(qd_model *m, uint32_t hidden, uint32_t start,
                          uint32_t rows) {
  const ple *p = &m->ple;
  uint64_t padded = rows > 8 ? tile_rows(rows) : PADDED;
  uint32_t embedding = alloc(m, (rows > 8 ? padded : rows) * HIDDEN * 2);
  uint32_t packed = m->ple_slot ? p->packed_alt : p->packed;
  FLAT(m, "ple_dequantize", B(packed, p->scale, embedding), rows * HIDDEN,
       P(rows));
  uint32_t key = ple_project(m, embedding, &p->key, rows);
  uint32_t values = ple_project(m, embedding, &p->value, rows);
  uint32_t keys = alloc(m, rows * 8192 * 2);
  OP(m, "ple_norm", B(key, p->norm_key, keys), NONE, rows * 4, 1, 1, 512);
  uint32_t queries = alloc(m, rows * 8192 * 2);
  OP(m, "ple_norm", B(hidden, p->norm_query, queries), NONE, rows * 4, 1, 1, 512);
  uint32_t gated = alloc(m, rows * 8192 * 2);
  OP(m, "ple_gate", B(keys, queries, values, gated), NONE, rows * 4, 1, 1, 512);
  uint32_t normed = alloc(m, rows * 8192 * 2);
  OP(m, "ple_norm", B(gated, p->norm_conv, normed), NONE, rows * 4, 1, 1, 512);
  if (m->capture && rows > 1)
    FLAT(m, "forward_copy_bf16", B(normed, m->verify_normed), rows * 8192,
         P(rows * 8192));
  uint32_t output = alloc(m, padded * STREAMS * 2);
  FLAT(m, "ple_conv",
       B(hidden, gated, normed, p->conv_state, p->conv1d, output),
       padded * STREAMS, P(rows, start));
  FLAT(m, "ple_save_conv", B(normed, p->conv_state), rows * STREAMS,
       P(rows, start));
  return output;
}

// Precompute each row's 32 activation sums once for all vocabulary IDs.
// The one-token and batched targets then share the same Q6 arithmetic.
static void fast_head(qd_model *m, uint32_t x, uint32_t out, uint32_t limit,
                      uint32_t start, uint32_t rows) {
  static const char *const heads[QD_VERIFY_ROWS + 1] = {
      [1] = "vocab_project_q6_fast_r1", [2] = "vocab_project_q6_fast_r2",
      [3] = "vocab_project_q6_fast_r3", [4] = "vocab_project_q6_fast_r4",
      [5] = "vocab_project_q6_fast_r5", [6] = "vocab_project_q6_fast_r6",
      [7] = "vocab_project_q6_fast_r7", [8] = "vocab_project_q6_fast_r8"};
  uint32_t sums = alloc(m, QD_VERIFY_ROWS * 32 * sizeof(float));
  OP(m, "vocab_group_sums", B(x, sums), P(start), rows, 1, 1, 32);
  OP(m, heads[rows], B(x, m->head[0], m->head[1], m->head[2], out, sums),
     P(limit, start), (limit + 7) / 8, 1, 1, 64);
}

// Prefill projects only the final row. Single-row verification and the
// masked two-row plan use this same one-row interface.
static void head_project(qd_model *m, uint32_t rows, uint32_t row) {
  if (m->fast_decode && rows < 6)
    fast_head(m, m->mixed, m->scores, VOCAB, row, 1);
  else if (rows >= 6)
    OP(m, "vocab_project_q6_nax",
       B(m->mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(row, VOCAB), VOCAB / 32, 1, 1, 256);
  else if (rows >= 2)
    OP(m, "vocab_project_q6_wide",
       B(m->mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(row, VOCAB), (VOCAB + 7) / 8, 1, 1, 64);
  else
    OP(m, "vocab_project_q6",
       B(m->mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(row, VOCAB), (VOCAB + 7) / 8, 1, 1, 64);
}

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

// Build a prefill chunk or verify one through eight tokens from position.
static int build_trunk(qd_model *m, uint32_t position, uint32_t bank,
                       uint32_t rows, int verify, int logits, int capture,
                       int cache_tail, qd_op *ops,
                       uint32_t max, uint32_t *count) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared)
    return fail(m, "qd_prepare has not succeeded");
  if (bank > 1)
    return fail(m, "invalid bank %u", bank);
  if (verify && (!rows || rows > QD_VERIFY_ROWS || (rows > 1 && !m->has_batch)))
    return fail(m, "unsupported verify rows %u", rows);
  if (!verify && (!rows || rows > (m->max_rows > 8 ? m->max_rows : 8)))
    return fail(m, "unsupported prefill rows %u", rows);
  if (rows > 8) {
    // The I/O roles hold the chunk's rows padded to 32-row tiles.
    uint64_t padded = tile_rows(rows);
    need(m, padded * 4, "io.ids");
    need(m, padded * STREAMS * 2, "io.embedded");
    need(m, padded * 4, "io.positions");
    need(m, padded * STREAMS * 2, "io.boundary");
    need(m, padded * HIDDEN * 2, "io.output");
    need(m, padded * 4 * 2, "io.gate");
    need(m, padded * HIDDEN * 2, "io.mixed");
    need(m, padded * STREAMS * 2, "io.residual.%u", 1 - bank);
    if (m->error[0])
      return -1;
  }
  if (rows > m->ple_rows)
    return fail(m, "ple.packed holds %u rows, not %u", m->ple_rows, rows);
  if (!qd_positions_fit(m->capacity, position, rows))
    return fail(m, "position %u is outside the decode graph",
                position);
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  m->verify_rows = verify;
  m->capture = verify && rows > 1;
  FLAT(m, "vocab_embed_q8", B(m->ids, m->embed[0], m->embed[1], m->embed[2],
                              m->embedded),
       rows * HIDDEN, P(rows, 4));
  uint32_t streams = m->embedded;
  const uint32_t write[2] = {m->output, m->gate};
  const uint32_t *incoming = NULL;
  for (uint32_t i = 0; i < m->layers && !m->error[0]; ++i) {
    const layer *l = &m->layer[i];
    scope(m);
    m->layer_start[i] = m->op_count;
    if (i == m->ple_layer) {
      if (incoming) {
        uint32_t full =
            alloc(m, (uint64_t)(rows > 8 ? tile_rows(rows) : PADDED) * STREAMS * 2);
        FLAT(m, "residual_write",
             B(streams, incoming[0], incoming[1], full), rows * STREAMS,
             P(rows));
        streams = full;
        incoming = NULL;
      }
      streams = ple_block(m, streams, position, rows);
    }
    hyper_out h = hyper_rows(m, &l->attn_hyper, streams, incoming, 0, 0, 0, rows);
    if (capture && m->has_dflash) {
      for (uint32_t t = 0; t < 5; ++t) {
        if (m->dflash_tap_layers[t] == i) {
          OP(m, "dflash_capture_tap", B(h.mixed, m->dflash_taps),
             P(rows, t, 5), 1, rows, 1, 256);
          break;
        }
      }
    }
    // No following layer consumes this chunk's last attention output. DFlash
    // has already captured any input tap. Keep K, V and the full sparse index
    // projection identical, including the append at a partial block boundary.
    if (cache_tail && i + 1 == m->layers && m->kinds[i] == QD_ATTENTION) {
      attention_large(m, &l->attention, h.mixed, position, m->positions, rows, 1);
      m->layer_start[m->layers] = m->op_count;
      goto finish;
    }
    uint32_t branch = m->kinds[i] == QD_LINEAR
                          ? delta_block(m, &l->delta, h.mixed, bank, rows)
                          : attention_block(m, &l->attention, h.mixed, position,
                                            m->positions, rows);
    const uint32_t attn_write[2] = {branch, h.injection};
    hyper_out mlp = hyper_rows(m, &l->mlp_hyper, h.residual, attn_write,
                               m->boundary, 0, m->gate, rows);
    moe_block(m, &l->moe, mlp.mixed, m->output, rows);
    streams = m->boundary;
    incoming = write;
  }
  m->layer_start[m->layers] = m->op_count;
  scope(m);
  hyper_rows(m, &m->mixer, streams, incoming, m->residual[1 - bank], m->mixed,
             0, rows);
  uint32_t blocks = (VOCAB + 255) / 256;
  if (!verify && logits) {
    // NativeVocabulary.project of the last row, then greedy.
    head_project(m, rows, rows - 1);
    OP(m, "vocab_argmax", B(m->scores, m->dummy, m->winners),
       P(VOCAB, blocks, 0), blocks, 1, 1, 256);
    OP(m, "vocab_argmax", B(m->scores, m->winners, m->token), P(blocks, 1, 1),
       1, 1, 1, 256);
  } else if (verify) {
    // NativeVocabulary.encode_greedy_rows (or GPU top-64 when sampling).
    uint32_t batch = rows >= 3 ? m->batch_scores[rows - 3] : 0;
    // Only one width runs at a time. Reuse the three-row output for two
    // greedy rows so we read the Q6 weights once without another allocation.
    if (rows == 2 && m->fast_decode)
      batch = m->batch_scores[0];
    static const char *const heads[QD_VERIFY_ROWS + 1] = {
        [3] = "vocab_project_q6_three", [4] = "vocab_project_q6_four",
        [5] = "vocab_project_q6_n_5", [6] = "vocab_project_q6_n_6",
        [7] = "vocab_project_q6_n_7", [8] = "vocab_project_q6_n_8"};
    if (batch && m->fast_decode)
      fast_head(m, m->mixed, batch, VOCAB, 0, rows);
    else if (batch)
      OP(m, heads[rows], B(m->mixed, m->head[0], m->head[1], m->head[2], batch),
         P(VOCAB), (VOCAB + 7) / 8, 1, 1, 64);
    if (m->sampling_mode && qd_use_shortlist(&m->sample) &&
        m->fast_decode && m->has_topk) {
      if (!batch)
        head_project(m, 1, 0);
      uint32_t logits_buf = batch ? batch : m->scores;
      uint32_t apply_seen = m->sample.presence != 0.f ? 1u : 0u;
      uint32_t pres_bits = apply_seen ? f32_bits(m->sample.presence) : 0u;
      OP(m, "vocab_topk_pass1",
         B(logits_buf, m->vocab_seen, m->topk_p1_vals, m->topk_p1_ids,
           m->topk_p1_bad),
         P(VOCAB, 64, pres_bits, apply_seen), 64, rows, 1, 256);
      OP(m, "vocab_topk_pass2",
         B(m->topk_p1_vals, m->topk_p1_ids, m->topk_p1_bad, m->topk_vals,
           m->topk_ids, m->topk_meta),
         P(64, apply_seen), 1, rows, 1, 256);
    } else if (m->fast_decode && m->has_topk) {
      if (!batch)
        head_project(m, 1, 0);
      uint32_t logits_buf = batch ? batch : m->scores;
      OP(m, "vocab_argmax_rows_p1",
         B(logits_buf, m->topk_p1_vals, m->topk_p1_ids),
         P(VOCAB, 64), 64, rows, 1, 256);
      OP(m, "vocab_argmax_rows_p2",
         B(m->topk_p1_vals, m->topk_p1_ids, m->topk_meta),
         P(64), 1, rows, 1, 64);
    } else {
      for (uint32_t row = 0; row < rows; ++row) {
        uint32_t logits = batch ? batch : m->scores;
        uint32_t offset = batch ? row * VOCAB : 0;
        uint32_t out = row ? m->row_tokens[row] : m->row_token;
        if (!batch) // Verify rows follow pinned oMLX's row-exact one-row order.
          head_project(m, 1, row);
        OP(m, "vocab_argmax", B(logits, m->dummy, m->winners),
           P(VOCAB, blocks, 0, offset), blocks, 1, 1, 256);
        OP(m, "vocab_argmax", B(logits, m->winners, out), P(blocks, 1, 1, offset),
           1, 1, 1, 256);
      }
    }
  }
finish:
  m->ops = NULL;
  m->verify_rows = m->capture = 0;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

void qd_model_long_attention(qd_model *m, uint32_t parts, int wide_select) {
  m->picked_parts = parts;
  m->wide_select = wide_select;
}

void qd_model_deferred_delta(qd_model *m, int on) {
  m->deferred_delta = on;
  m->prepared = 0;
}

int qd_model_has_deferred_delta(const qd_model *m) {
  return m->deferred_delta;
}

void qd_model_pending_delta(qd_model *m, uint32_t count) {
  m->pending_delta = count;
}

void qd_model_ple_slot(qd_model *m, uint32_t slot) {
  m->ple_slot = slot ? 1u : 0u;
}

void qd_model_fast_decode(qd_model *m, int on) {
  m->fast_decode = on;
}

int qd_model_has_trellis(const qd_model *m) { return m->trellis; }

int qd_model_has_fast_decode(const qd_model *m) {
  return m->fast_decode;
}

void qd_model_quant_kv(qd_model *m, int on) {
  m->quant_kv = on;
}

int qd_model_has_quant_kv(const qd_model *m) {
  return m->quant_kv;
}

void qd_model_dflash(qd_model *m, uint32_t mask_token_id,
                     const uint32_t tap_layers[5]) {
  _Static_assert(QD_MAX_CHUNK <= QD_DFLASH_WINDOW, "concurrent ring writes must be unique");
  _Static_assert((QD_DFLASH_WINDOW & (QD_DFLASH_WINDOW - 1)) == 0, "power-of-two ring");
  m->has_dflash = 1;
  m->dflash_mask_token = mask_token_id;
  memcpy(m->dflash_tap_layers, tap_layers, sizeof m->dflash_tap_layers);
  m->prepared = 0;
}

int qd_model_has_dflash(const qd_model *m) {
  return m->has_dflash;
}

void qd_model_sampling_mode(qd_model *m, int on, const qd_sampling *s) {
  m->sampling_mode = on && s && s->temperature > 0.f && m->has_topk;
  if (m->sampling_mode)
    m->sample = *s;
}

int qd_model_max_rows(qd_model *m, uint32_t rows) {
  if (!rows || rows > QD_MAX_CHUNK)
    return fail(m, "prefill chunks take 1 to %u rows", QD_MAX_CHUNK);
  m->max_rows = rows;
  m->prepared = 0;
  return 0;
}

uint32_t qd_model_capacity(const qd_model *m) { return m->capacity; }

uint32_t qd_model_rows(const qd_model *m) {
  return m->max_rows > 8 ? m->max_rows : 8;
}

void qd_model_scratch_limit(qd_model *m, uint64_t bytes) {
  m->scratch_limit = bytes;
}

uint64_t qd_model_scratch_bytes(const qd_model *m) { return m->scratch_bytes; }

int qd_build(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
             uint32_t max, uint32_t *count) {
  return build_trunk(m, position, bank, 1, 0, 1, 1, 0, ops, max, count);
}

int qd_build_prefill(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t rows, int logits, qd_op *ops, uint32_t max,
                     uint32_t *count) {
  return build_trunk(m, position, bank, rows, 0, logits, 1, 0, ops, max, count);
}

int qd_prefill_layer(const qd_model *m, uint32_t op) {
  int i = (int)m->layers;
  while (i >= 0 && op < m->layer_start[i])
    --i;
  return i;
}

int qd_build_prefill_chunk(qd_model *m, uint32_t position, uint32_t bank,
                           uint32_t rows, uint32_t remaining, qd_op *ops,
                           uint32_t max, uint32_t *count) {
  return build_trunk(m, position, bank, rows, 0, remaining == 0,
                     remaining < QD_DFLASH_WINDOW,
                     remaining && rows > 8 && m->has_dflash && !m->has_head &&
                         m->fast_decode,
                     ops, max, count);
}

int qd_build_verify(qd_model *m, uint32_t position, uint32_t bank, qd_op *ops,
                    uint32_t max, uint32_t *count) {
  return qd_build_verify_rows(m, position, bank, 1, ops, max, count);
}

int qd_build_verify_rows(qd_model *m, uint32_t position, uint32_t bank,
                         uint32_t rows, qd_op *ops, uint32_t max,
                         uint32_t *count) {
  *count = 0;
  if (!m->prepared || (!m->has_head && !m->has_dflash))
    return fail(m, "no prepared draft head");
  return build_trunk(m, position, bank, rows, 1, 0, 1, 0, ops, max, count);
}

// fuse_inputs: centered norms, the two Q8 FCs and their BF16 sum. The hidden
// FC treats each four-stream row as four 2,048-wide rows.
static uint32_t head_inputs(qd_model *m, uint32_t rows, uint32_t embedded,
                            uint32_t hidden) {
  const uint32_t sources[2] = {embedded, hidden};
  uint32_t fused[2], padded = rows > 8 ? tile_rows(rows) : PADDED;
  for (uint32_t j = 0; j < 2; ++j) {
    uint32_t width = j ? STREAMS : HIDDEN, fc_rows = rows * (width / HIDDEN);
    uint32_t normalized = alloc(m, (uint64_t)padded * width * 2);
    OP(m, "mtp_input_norm", B(sources[j], m->head_norm[j], normalized),
       P(width), rows, 1, 1, 256);
    const affine *a = &m->head_fc[j];
    if (rows > 8) {
      // A large prime: staged tiles over the 2,048-wide rows.
      fused[j] = linear_large(m, normalized, a, fc_rows, IN_MLP);
      continue;
    }
    uint32_t out = alloc(m, (uint64_t)(fc_rows + 31) / 32 * 32 * HIDDEN * 2);
    if (fc_rows == 1)
      OP(m, "affine_vector", B(normalized, a->w, a->s, a->b, out, m->dummy, m->dummy),
         P(HIDDEN, HIDDEN, a->bits, 64, 0), HIDDEN, 1, 1, 32);
    else if (fc_rows <= 5)
      OP(m, "affine_short_batch", B(normalized, a->w, a->s, a->b, out),
         P(HIDDEN, HIDDEN, a->bits, 64, fc_rows), HIDDEN / 4, (fc_rows + 3) / 4, 1, 32);
    else
      OP(m, !m->fast_decode ? "affine_short_nax" :
            a->bits == 8 ? "affine_short_nax_fast_q8" : "affine_short_nax_fast_q4",
         B(normalized, a->w, a->s, a->b, out),
         P(HIDDEN, HIDDEN, a->bits, 64, fc_rows), HIDDEN / 32, (fc_rows + 15) / 16, 1,
         256);
    fused[j] = out;
  }
  uint32_t out = alloc(m, (uint64_t)padded * STREAMS * 2);
  FLAT(m, "mtp_add_embedding", B(fused[0], fused[1], out), rows * STREAMS,
       P(rows));
  return out;
}

// One head advance appended to m->ops: a fold of `rows` confirmed rows, or a
// one-row prediction writing its greedy ID to token_out. Returns the mixer
// residual handle (scratch) for a prediction.
static uint32_t emit_head(qd_model *m, uint32_t offset, uint32_t rows,
                          int predict, uint32_t vocab_limit, uint32_t ids,
                          uint32_t hidden, uint32_t pos, uint32_t token_out,
                          int draft_idx, uint32_t rng_u_bits) {
  // A fold takes up to eight rows (NativeMTP.prime with a prefill chunk),
  // or with qd_build_prime a whole chunk.
  uint32_t most = predict ? 1 : m->max_rows > 8 ? m->max_rows : 8;
  if (!rows || rows > most || !vocab_limit || vocab_limit > VOCAB) {
    fail(m, "unsupported draft head rows or vocabulary");
    return 0;
  }
  if (!qd_positions_fit(m->capacity, offset, rows)) {
    fail(m, "head offset %u is outside the decode graph", offset);
    return 0;
  }
  scope(m);
  uint32_t embedded = rows > 8 ? alloc(m, (uint64_t)tile_rows(rows) * HIDDEN * 2)
                               : m->head_embedded;
  FLAT(m, "vocab_embed_q8", B(ids, m->embed[0], m->embed[1], m->embed[2],
                              embedded),
       rows * HIDDEN, P(rows, 1));
  uint32_t fused = head_inputs(m, rows, embedded, hidden);
  const layer *l = &m->draft;
  hyper_out h = hyper_rows(m, &l->attn_hyper, fused, NULL, 0, 0, 0, rows);
  const attention *a = &l->attention;
  if (!predict) {
    // Only the K/V and index history of a confirmed token survives a fold.
    uint32_t key, value, raw;
    if (rows > 8) {
      key = linear_large(m, h.mixed, &a->k, rows, IN_ATTENTION);
      value = linear_large(m, h.mixed, &a->v, rows, IN_ATTENTION);
      raw = linear_large(m, h.mixed, &a->index, rows, IN_ATTENTION);
    } else {
      key = linear_rows(m, h.mixed, &a->k, 0, rows);
      value = linear_rows(m, h.mixed, &a->v, 0, rows);
      raw = linear_rows(m, h.mixed, &a->index, 0, rows);
    }
    uint32_t k = normalized_rows(m, key, a->k_norm, pos, 256, 2, 512, 256, rows);
    append_rows(m, a, k, value, raw, pos, offset, rows, 128);
    return 0;
  }
  uint32_t branch = attention_block(m, a, h.mixed, offset, pos, 1);
  const uint32_t attn_write[2] = {branch, h.injection};
  hyper_out mlp = hyper_block(m, &l->mlp_hyper, h.residual, attn_write, 0, 0, 0);
  uint32_t out = alloc(m, HIDDEN * 2);
  moe_block(m, &l->moe, mlp.mixed, out, 1);
  const uint32_t mix_write[2] = {out, mlp.injection};
  hyper_out mixer = hyper_block(m, &m->head_mixer, mlp.residual, mix_write, 0, 0, 0);
  if (m->fast_decode)
    fast_head(m, mixer.mixed, m->scores, vocab_limit, 0, 1);
  else
    OP(m, "vocab_project_q6",
       B(mixer.mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(0, vocab_limit), (vocab_limit + 7) / 8, 1, 1, 64);
  if (draft_idx >= 0 && m->sampling_mode && m->fast_decode && m->has_topk) {
    uint32_t dblocks = vocab_limit <= 65536 ? 32u : 64u;
    uint32_t apply_seen = m->sample.presence > 0.f ? 1u : 0u;
    uint32_t pres_bits = apply_seen ? f32_bits(m->sample.presence) : 0u;
    OP(m, "vocab_topk_pass1",
       B(m->scores, m->vocab_seen, m->topk_p1_vals, m->topk_p1_ids,
         m->topk_p1_bad),
       P(vocab_limit, dblocks, pres_bits, apply_seen), dblocks, 1, 1, 256);
    uint32_t prev0 = draft_idx >= 1 ? m->draft_token[0] : m->dummy;
    uint32_t prev1 = draft_idx >= 2 ? m->draft_token[1] : m->dummy;
    OP(m, "vocab_topk_sample",
       B(m->topk_p1_vals, m->topk_p1_ids, m->topk_p1_bad, m->vocab_seen, prev0,
         prev1, token_out, m->draft_dist_ids[draft_idx],
         m->draft_dist_probs[draft_idx], m->draft_dist_n[draft_idx]),
       P(dblocks | ((uint32_t)draft_idx << 16), vocab_limit,
         f32_bits(m->sample.temperature), f32_bits(m->sample.top_p),
         f32_bits(m->sample.min_p), m->sample.top_k, pres_bits, rng_u_bits),
       1, 1, 1, 256);
  } else {
    uint32_t blocks = (vocab_limit + 255) / 256;
    OP(m, "vocab_argmax", B(m->scores, m->dummy, m->winners),
       P(vocab_limit, blocks, 0), blocks, 1, 1, 256);
    OP(m, "vocab_argmax", B(m->scores, m->winners, token_out), P(blocks, 1, 1),
       1, 1, 1, 256);
  }
  return mixer.residual;
}

int qd_build_head(qd_model *m, uint32_t offset, uint32_t rows, int predict,
                  uint32_t vocab_limit, qd_op *ops, uint32_t max,
                  uint32_t *count, uint32_t *residual) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_head)
    return fail(m, "no prepared draft head");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  uint32_t r = emit_head(m, offset, rows, predict, vocab_limit, m->head_ids,
                         m->head_hidden, m->head_positions, m->token, -1, 0);
  if (residual)
    *residual = r;
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

int qd_build_prime(qd_model *m, uint32_t offset, uint32_t rows, uint32_t bank,
                   qd_op *ops, uint32_t max, uint32_t *count) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_head)
    return fail(m, "no prepared draft head");
  if (bank > 1 || rows <= 8)
    return fail(m, "a prime folds more than eight rows of bank 0 or 1");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  emit_head(m, offset, rows, 0, VOCAB, m->head_ids, m->residual[bank],
            m->head_positions, m->token, -1, 0);
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

static void emit_restore(qd_model *m, uint32_t position, uint32_t bank,
                         uint32_t count) {
  if (!m->has_batch) {
    fail(m, "no prepared batched verifier");
    return;
  }
  if (bank > 1 || !count || count >= QD_VERIFY_ROWS ||
      !qd_positions_fit(m->capacity, position, count)) {
    fail(m, "invalid verifier prefix");
    return;
  }
  scope(m);
  FLAT(m, "ple_save_conv", B(m->verify_normed, m->ple.conv_state),
       count * 8192, P(count, position));
  for (uint32_t i = 0; i < m->layers; ++i) {
    if (m->kinds[i] != QD_LINEAR)
      continue;
    const delta *d = &m->layer[i].delta;
    FLAT(m, "checkpoint_select_u16", B(d->conv_snapshots, d->conv[bank]),
         3 * 8192, P(3 * 8192, count - 1));
    if (!m->deferred_delta)
      FLAT(m, "checkpoint_select_f32", B(d->state_snapshots, d->state[bank]),
           32 * 128 * 128, P(32 * 128 * 128, count - 1));
  }
  FLAT(m, "checkpoint_select_u16", B(m->residual[bank], m->accepted), 8192,
       P(8192, count - 1));
}

static void emit_flush_delta(qd_model *m, uint32_t bank, uint32_t count) {
  if (!m->deferred_delta || bank > 1 || !count || count >= QD_VERIFY_ROWS) {
    fail(m, "invalid deferred DeltaNet flush");
    return;
  }
  scope(m);
  for (uint32_t i = 0; i < m->layers; ++i) {
    if (m->kinds[i] != QD_LINEAR)
      continue;
    const delta *d = &m->layer[i].delta;
    OP(m, "delta_scan_deferred",
       B(d->verify_conv[1 - bank], d->verify_gb[1 - bank],
         d->verify_conv[bank], d->verify_gb[bank], d->state[bank],
         d->state[1 - bank], m->dummy),
       P(0, count), 128, 32, 1, 32);
  }
}

int qd_build_restore(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t count, qd_op *ops, uint32_t max,
                     uint32_t *out_count) {
  *out_count = 0;
  m->error[0] = 0;
  if (!m->prepared)
    return fail(m, "qd_prepare has not succeeded");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  emit_restore(m, position, bank, count);
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *out_count = m->op_count;
  return 0;
}

int qd_build_block(qd_model *m, const qd_block *b, qd_op *ops, uint32_t max,
                   uint32_t *count, uint32_t *starts, uint32_t *segments) {
  *count = *segments = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_head)
    return fail(m, "no prepared draft head");
  if (b->predicts > 3)
    return fail(m, "at most three chained drafts");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  if (b->restore_count) {
    starts[(*segments)++] = m->op_count;
    emit_restore(m, b->restore_position, b->restore_bank, b->restore_count);
  }
  if (b->flush_delta) {
    starts[(*segments)++] = m->op_count;
    emit_flush_delta(m, b->flush_bank, b->flush_delta);
  }
  if (b->fold_rows) {
    starts[(*segments)++] = m->op_count;
    emit_head(m, b->fold_offset, b->fold_rows, 0, VOCAB, m->head_ids,
              m->head_hidden, m->head_positions, m->token, -1, 0);
  }
  for (uint32_t i = 0; i < b->predicts && !m->error[0]; ++i) {
    starts[(*segments)++] = m->op_count;
    uint32_t residual = emit_head(
        m, b->predict_offset + i, 1, 1, b->vocab_limit,
        i ? m->draft_token[i - 1] : m->draft_ids, m->draft_hidden[i],
        m->draft_positions[i], m->draft_token[i], (int)i, b->draft_rng_u[i]);
    if (i + 1 < b->predicts)
      FLAT(m, "forward_copy_bf16", B(residual, m->draft_hidden[i + 1]), STREAMS,
           P(STREAMS));
  }
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

static void emit_dflash_commit(qd_model *m, uint32_t position, uint32_t rows) {
  if (!m->has_dflash) {
    fail(m, "no prepared DFlash2 draft model");
    return;
  }
  uint32_t most = m->max_rows > 8 ? m->max_rows : 8;
  if (!rows || rows > most || !qd_positions_fit(m->capacity, position, rows)) {
    fail(m, "invalid DFlash2 commit range (%u + %u)", position, rows);
    return;
  }
  scope(m);
  if (rows <= 16) {
    uint32_t padded = 16;
    // Fixed grid.y = 1 (and 8 for norms) on 1..8 verify commits so all commit lengths share 1 variant.
    uint32_t gy_lin = rows <= 8 ? 1u : 2u;
    uint32_t gy_norm = rows <= 8 ? 8u : rows;
    uint32_t proj = alloc(m, (uint64_t)padded * HIDDEN * 2);
    uint32_t ctx = alloc(m, (uint64_t)padded * HIDDEN * 2);
    OP(m, "dflash_bf16_linear_small", B(m->dflash_taps, m->dflash_fc, proj),
       P(5 * HIDDEN, HIDDEN, rows), HIDDEN / 8, gy_lin, 1, 128);
    OP(m, "dflash_rmsnorm", B(proj, m->dflash_hidden_norm, ctx), P(rows),
       1, gy_norm, 1, 256);
    // Per-layer K/V scratch (80 KiB total) so all 10 projections run in parallel.
    uint32_t k_tmp[5], v_tmp[5];
    for (uint32_t l = 0; l < 5; ++l) {
      k_tmp[l] = alloc(m, (uint64_t)padded * 256 * 2);
      v_tmp[l] = alloc(m, (uint64_t)padded * 256 * 2);
      const dflash_layer *dl = &m->dflash_layer[l];
      OP(m, "dflash_bf16_linear_small", B(ctx, dl->k_proj, k_tmp[l]),
         P(HIDDEN, 256, rows), 256 / 8, gy_lin, 1, 128);
      OP(m, "dflash_bf16_linear_small", B(ctx, dl->v_proj, v_tmp[l]),
         P(HIDDEN, 256, rows), 256 / 8, gy_lin, 1, 128);
    }
    for (uint32_t l = 0; l < 5; ++l) {
      const dflash_layer *dl = &m->dflash_layer[l];
      OP(m, "dflash_k_norm_rope_append",
         B(k_tmp[l], v_tmp[l], dl->k_norm, dl->keys, dl->values),
         P(rows, position, QD_DFLASH_WINDOW), 2, gy_norm, 1, 32);
    }
  } else {
    uint32_t padded = (rows + 63u) / 64u * 64u;
    uint32_t proj = alloc(m, (uint64_t)padded * HIDDEN * 2);
    uint32_t ctx = alloc(m, (uint64_t)padded * HIDDEN * 2);
    OP(m, "dflash_bf16_linear_large", B(m->dflash_taps, m->dflash_fc, proj),
       P(5 * HIDDEN, HIDDEN, padded), HIDDEN / 64, padded / 64, 1, 128);
    OP(m, "dflash_rmsnorm", B(proj, m->dflash_hidden_norm, ctx), P(rows),
       1, rows, 1, 256);
    uint32_t k_tmp = alloc(m, (uint64_t)padded * 256 * 2);
    uint32_t v_tmp = alloc(m, (uint64_t)padded * 256 * 2);
    for (uint32_t l = 0; l < 5; ++l) {
      const dflash_layer *dl = &m->dflash_layer[l];
      OP(m, "dflash_bf16_linear_large", B(ctx, dl->k_proj, k_tmp),
         P(HIDDEN, 256, padded), 256 / 64, padded / 64, 1, 128);
      OP(m, "dflash_bf16_linear_large", B(ctx, dl->v_proj, v_tmp),
         P(HIDDEN, 256, padded), 256 / 64, padded / 64, 1, 128);
      OP(m, "dflash_k_norm_rope_append",
         B(k_tmp, v_tmp, dl->k_norm, dl->keys, dl->values),
         P(rows, position, QD_DFLASH_WINDOW), 2, rows, 1, 32);
    }
  }
}

static void emit_dflash_draft(qd_model *m, uint32_t prefix_len) {
  if (!m->has_dflash || !m->has_batch) {
    fail(m, "no prepared DFlash2 draft model");
    return;
  }
  // Mask slots past the request end only use block-local K/V. Absolute
  // positions for RoPE need no entries in the target's context buffers.
  if (prefix_len >= m->capacity || prefix_len >= QD_POSITION_LIMIT) {
    fail(m, "DFlash2 draft prefix %u is outside the decode graph", prefix_len);
    return;
  }
  scope(m);
  uint32_t h_a = alloc(m, 16 * HIDDEN * 2);
  uint32_t h_b = alloc(m, 16 * HIDDEN * 2);
  uint32_t h_c = alloc(m, 16 * HIDDEN * 2);
  uint32_t res_a = alloc(m, 16 * HIDDEN * 2);
  uint32_t res_b = alloc(m, 16 * HIDDEN * 2);
  uint32_t delta = alloc(m, 16 * 512 * 2);
  uint32_t q_raw = alloc(m, 16 * HIDDEN * 2);
  uint32_t k_raw = alloc(m, 16 * 256 * 2);
  uint32_t v_blk = alloc(m, 16 * 256 * 2);
  uint32_t q_rot = alloc(m, 16 * HIDDEN * 2);
  uint32_t k_rot = alloc(m, 16 * 256 * 2);
  uint32_t attn_out = alloc(m, 16 * HIDDEN * 2);
  uint32_t mlp_mid = alloc(m, 16 * 6144 * 2);

  FLAT(m, "vocab_embed_q8",
       B(m->dflash_ids, m->embed[0], m->embed[1], m->embed[2], res_a),
       8 * HIDDEN, P(8, 1));

  uint32_t cur_res = res_a;
  uint32_t cur_x = 0;
  for (uint32_t l = 0; l < 5; ++l) {
    const dflash_layer *dl = &m->dflash_layer[l];
    if (l == 0) {
      OP(m, "dflash_rmsnorm", B(res_a, dl->input_norm, h_a), P(8), 1, 8, 1, 256);
    } else {
      uint32_t next_res = cur_res == res_a ? res_b : res_a;
      OP(m, "dflash_add_rmsnorm",
         B(cur_x, cur_res, dl->input_norm, h_a, next_res), P(8), 1, 8, 1, 256);
      cur_res = next_res;
    }
    OP(m, "dflash_bf16_linear_small", B(h_a, dl->attn_conv_proj, delta),
       P(HIDDEN, 512, 8), 512 / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_a, delta, dl->attn_conv_base, h_b),
       P(8, 0), 8, 8, 1, 256);
    OP(m, "dflash_bf16_linear_small", B(h_b, dl->q_proj, q_raw),
       P(HIDDEN, HIDDEN, 8), HIDDEN / 8, 1, 1, 128);
    OP(m, "dflash_bf16_linear_small", B(h_b, dl->k_proj, k_raw),
       P(HIDDEN, 256, 8), 256 / 8, 1, 1, 128);
    OP(m, "dflash_bf16_linear_small", B(h_b, dl->v_proj, v_blk),
       P(HIDDEN, 256, 8), 256 / 8, 1, 1, 128);
    OP(m, "dflash_qk_norm_rope",
       B(q_raw, k_raw, dl->q_norm, dl->k_norm, q_rot, k_rot),
       P(8, prefix_len), 18, 8, 1, 32);
    OP(m, "dflash_attn_sliding",
       B(q_rot, k_rot, v_blk, dl->keys, dl->values, attn_out),
       P(prefix_len, QD_DFLASH_WINDOW, 8), 16, 8, 1, 256);
    OP(m, "dflash_bf16_linear_small", B(attn_out, dl->o_proj, h_b),
       P(HIDDEN, HIDDEN, 8), HIDDEN / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_b, delta, dl->attn_conv_base, h_c),
       P(8, 1), 8, 8, 1, 256);
    uint32_t next_res = cur_res == res_a ? res_b : res_a;
    OP(m, "dflash_add_rmsnorm", B(h_c, cur_res, dl->post_norm, h_a, next_res),
       P(8), 1, 8, 1, 256);
    cur_res = next_res;
    OP(m, "dflash_bf16_linear_small", B(h_a, dl->mlp_conv_proj, delta),
       P(HIDDEN, 512, 8), 512 / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_a, delta, dl->mlp_conv_base, h_b),
       P(8, 0), 8, 8, 1, 256);
    OP(m, "dflash_bf16_glu_small", B(h_b, dl->gate_proj, dl->up_proj, mlp_mid),
       P(HIDDEN, 6144, 8), 6144 / 4, 1, 1, 128);
    OP(m, "dflash_bf16_linear_small", B(mlp_mid, dl->down_proj, h_b),
       P(6144, HIDDEN, 8), HIDDEN / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_b, delta, dl->mlp_conv_base, h_c),
       P(8, 1), 8, 8, 1, 256);
    cur_x = h_c;
  }

  OP(m, "dflash_final_norm_pred", B(cur_x, cur_res, m->dflash_norm, h_a),
     P(7), 1, 7, 1, 256);

  uint32_t scores7 = m->batch_scores[7 - 3];
  if (m->fast_decode)
    OP(m, "vocab_project_q6_nax_batch_r7",
       B(h_a, m->head[0], m->head[1], m->head[2], scores7), P(VOCAB),
       (VOCAB + 31) / 32, 1, 1, 256);
  else
    OP(m, "vocab_project_q6_n_7",
       B(h_a, m->head[0], m->head[1], m->head[2], scores7), P(VOCAB),
       (VOCAB + 7) / 8, 1, 1, 64);
  OP(m, "dflash_bf16_linear_small",
     B(h_a, m->dflash_hidden_proj, m->dflash_proj_h),
     P(HIDDEN, 256, 7), 256 / 8, 1, 1, 128);
  OP(m, "vocab_topk_pass1_16",
     B(scores7, m->dummy, m->dflash_topk_p1_vals, m->dflash_topk_p1_ids,
       m->dflash_topk_p1_bad),
     P(VOCAB, 64, 0, 0), 64, 7, 1, 256);
  OP(m, "vocab_topk_pass2_16",
     B(m->dflash_topk_p1_vals, m->dflash_topk_p1_ids, m->dflash_topk_p1_bad,
       m->dflash_topk_vals, m->dflash_topk_ids, m->dflash_topk_meta),
     P(64, 0), 1, 7, 1, 256);
}

int qd_build_dflash_commit(qd_model *m, uint32_t position, uint32_t rows,
                           qd_op *ops, uint32_t max, uint32_t *count) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_dflash)
    return fail(m, "no prepared DFlash2 draft model");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  emit_dflash_commit(m, position, rows);
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

int qd_build_dflash_block(qd_model *m, const qd_dflash_block *b, qd_op *ops,
                          uint32_t max, uint32_t *count, uint32_t *starts,
                          uint32_t *segments) {
  *count = *segments = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_dflash)
    return fail(m, "no prepared DFlash2 draft model");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  if (b->restore_count) {
    starts[(*segments)++] = m->op_count;
    emit_restore(m, b->restore_position, b->restore_bank, b->restore_count);
  }
  if (b->flush_delta) {
    starts[(*segments)++] = m->op_count;
    emit_flush_delta(m, b->flush_bank, b->flush_delta);
  }
  if (b->commit_rows) {
    starts[(*segments)++] = m->op_count;
    emit_dflash_commit(m, b->commit_position, b->commit_rows);
  }
  if (b->do_draft) {
    starts[(*segments)++] = m->op_count;
    emit_dflash_draft(m, b->draft_prefix);
  }
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

double qd_submit(const qd_op *ops, uint32_t count) {
  uint8_t *plan = malloc(count ? count : 1);
  if (!plan || qd_plan_ops(ops, count, plan)) {
    free(plan);
    return -1;
  }
  double seconds = -1;
  uint32_t i = 0;
  for (; i < count; ++i) {
    const qd_signature *sig = qd_lookup(ops[i].kernel);
    if (!sig || sig->count != ops[i].count)
      break;
    uint32_t reads = ((1u << ops[i].count) - 1) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(ops[i].kernel, ops[i].buffers, ops[i].count,
                                ops[i].params, ops[i].groups[0],
                                ops[i].groups[1], ops[i].groups[2],
                                ops[i].width, reads))
      break;
  }
  if (i == count)
    seconds = stage_run_mask(0, count, plan);
  stage_truncate_ops(0);
  free(plan);
  return seconds;
}
