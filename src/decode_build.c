// One-row decode graph for Qwen4: the same dispatches, scratch aliasing and
// barrier plan as the Python runner's rows == 1 path (tools/native_forward.py,
// tools/native_stages.py, tools/native_ple.py, tools/native_vocabulary.py).
#include "decode_build_internal.h"
#include "exl3_banks.h"
#include "ggml_types.h"
#include "gguf.h"

tune_plan qd_plan;

int qd_db_fail(qd_model *m, const char *format, ...) {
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

qd_model *qd_model_new_hooks(uint32_t capacity, uint32_t layers,
                             const uint8_t *kinds, uint32_t ple_layer,
                             const qd_stage_hooks *hooks) {
  if (!capacity || capacity > QD_ENGINE_MAX_CAPACITY || !layers ||
      layers > MAX_LAYERS || ple_layer >= layers || !hooks || !hooks->buffer ||
      !hooks->data || !hooks->architecture)
    return NULL;
  qd_model *m = calloc(1, sizeof *m);
  if (!m)
    return NULL;
  m->hooks = *hooks;
  m->capacity = capacity;
  m->layers = layers;
  m->ple_layer = ple_layer;
  m->ple_row = QD_PLE_ROW_Q4;
  memcpy(m->kinds, kinds, layers);
  return m;
}

int qd_model_set_ple_row(qd_model *m, uint64_t bytes) {
  if (bytes != QD_PLE_ROW_Q4 && bytes != QD_PLE_ROW_Q8_0 && bytes != QD_PLE_ROW_BF16 &&
      !q4_exl3_ple_bits(bytes))
    return qd_db_fail(m, "n-gram rows of %llu bytes", (unsigned long long)bytes);
  m->ple_row = (uint32_t)bytes;
  return 0;
}

uint32_t qd_model_ple_row(const qd_model *m) { return m->ple_row; }

void qd_db_set_meta(qd_model *m, const char *name, uint8_t dtype, uint32_t rank,
                    uint64_t rows, uint64_t columns) {
  binding *b = slot(m, name);
  b->dtype = dtype;
  b->rank = rank;
  b->rows = rows;
  b->columns = columns;
}

int qd_db_has_binding(qd_model *m, const char *name) {
  return slot(m, name)->name != NULL;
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
    return qd_db_fail(m, "empty binding %s", name);
  binding *b = slot(m, name);
  if (b->name)
    return qd_db_fail(m, "%s is already bound", name);
  if (m->bound + 1 >= TABLE / 2)
    return qd_db_fail(m, "too many bindings");
  if (!(b->name = strdup(name)))
    return qd_db_fail(m, "out of memory");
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
        return qd_db_fail(m, "out of memory");
      memset(grown + m->byte_aligned_size, 0, size - m->byte_aligned_size);
      m->byte_aligned = grown;
      m->byte_aligned_size = size;
    }
    m->byte_aligned[byte] |= (uint8_t)(1u << (handle % 8));
  }
  return qd_bind(m, name, handle, size);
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
        return qd_db_fail(m, "%s needs an aligned weight in slot %u", ops[i].kernel,
                    s);
    }
  }
  return 0;
}

int qd_binding(qd_model *m, const char *name, uint32_t *handle) {
  binding *b = slot(m, name);
  if (!b->name)
    return qd_db_fail(m, "missing binding %s", name);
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
      qd_db_fail(m, "missing binding %s", name);
    return NULL;
  }
  return b;
}

uint32_t qd_db_need(qd_model *m, uint64_t size, const char *format, ...) {
  char name[256];
  va_list args;
  va_start(args, format);
  vsnprintf(name, sizeof name, format, args);
  va_end(args);
  const binding *b = find(m, "%s", name);
  if (!b)
    return 0;
  if (size && b->size < size && !m->error[0])
    qd_db_fail(m, "%s holds %llu bytes, needs %llu", name,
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
    qd_db_fail(m, "%s holds %llu bytes, needs %llu", b->name,
         (unsigned long long)b->size, (unsigned long long)bytes);
  else if (b->rows && (b->dtype != dtype || b->rank != rank ||
                       b->rows != rows || b->columns != columns || b->size != bytes))
    qd_db_fail(m, "unexpected tensor layout %s", b->name);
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
    int created = m->hooks.buffer(m->hooks.ctx, size);
    void *data = created < 0 ? NULL : m->hooks.data(m->hooks.ctx, (unsigned)created);
    if (!data || qd_bind(m, name, (uint32_t)created, size) ||
        remember(m, (uint32_t)created, size)) {
      qd_db_fail(m, "cannot create %s", name);
      return 0;
    }
  }
  return qd_db_need(m, size, "%s", name);
}

int qd_model_reset_state(qd_model *m) {
  if (!m->own_state)
    return qd_db_fail(m, "the model does not own its state");
  for (uint32_t i = 0; i < m->created_count; ++i) {
    void *data = m->hooks.data(m->hooks.ctx, m->created[i].handle);
    if (!data)
      return qd_db_fail(m, "cannot reset a created buffer");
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
    qd_db_fail(m, "unsupported trellis layout %s", base);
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

// Even a checkpoint using the internal names directly must never supply
// arbitrary offsets into the expert bank.
int qd_q4_valid_offsets(const char *name, const qd_stored *stored) {
  return !strstr(name, ".mlp.switch_mlp.") || !qd_mlx_suffix(name, strlen(name), ".offsets") ||
         (stored && stored->change == QD_EXL3_BANK);
}

int qd_q4_exl3_bf16(const char *name, uint8_t dtype) {
  if (dtype != QD_TYPE_F16)
    return 0;
  return strstr(name, "norm.weight") || strstr(name, "norm_key.weight") ||
         strstr(name, "norm_query.weight") || strstr(name, "norm_conv.weight") ||
         strstr(name, "pre_fc_norm_") || strstr(name, ".conv1d.weight") ||
         strstr(name, ".mlp.gate.weight") || strstr(name, ".linear_attn.A_log") ||
         strstr(name, ".linear_attn.dt_bias");
}

// EXL3's projections use packed tiles or a plain matrix. The checkpoint
// reader concatenates the routed experts without changing their bit rates.
// Their offsets table gives each expert's word offset, rate and codebook.
static void resolve_exl3(qd_model *m, affine *a, const char *base, uint32_t experts,
                         uint32_t k, uint32_t n) {
  char name[256];
  snprintf(name, sizeof name, "%s.trellis", base);
  const binding *t = slot(m, name);
  *a = (affine){.k = k, .n = n};
  if (!t->name && experts == 1) {
    const binding *w = find(m, "%s.weight", base);
    if (!w)
      return;
    if (w->dtype != QD_TYPE_BF16 && w->dtype != QD_TYPE_F16) {
      qd_db_fail(m, "unsupported EXL3 projection %s", base);
      return;
    }
    check_weight(m, w, w->dtype, n, k, 0);
    a->plain = w->dtype;
    a->w = w->handle;
    return;
  }
  if (!t->name || t->dtype != QD_TYPE_I16 || k % 128 || n % 128) {
    qd_db_fail(m, "expected EXL3 tiles for %s", base);
    return;
  }
  a->w = t->handle;
  if (experts > 1) {
    if (t->rank != 1 || t->size < (uint64_t)experts * k * n / 8) {
      qd_db_fail(m, "invalid EXL3 expert bank %s", base);
      return;
    }
    a->offsets = weight(m, QD_TYPE_U32, experts, 3, 0, "%s.offsets", base);
    a->s = weight(m, QD_TYPE_F16, experts, k, 0, "%s.suh", base);
    a->b = weight(m, QD_TYPE_F16, experts, n, 0, "%s.svh", base);
    return;
  }
  snprintf(name, sizeof name, "%s.mcg", base);
  const binding *mcg = slot(m, name);
  snprintf(name, sizeof name, "%s.mul1", base);
  const binding *mul1 = slot(m, name);
  const binding *marker = mul1->name ? mul1 : mcg;
  if (marker->name && (marker->dtype != QD_TYPE_I32 || marker->rank > 1 || marker->size != 4)) {
    qd_db_fail(m, "invalid EXL3 codebook marker %s", marker->name);
    return;
  }
  uint64_t unit = (uint64_t)k * n / 16, bits2 = t->size / unit;
  if (bits2 < 2 || bits2 > 16 || t->size % unit || (!mul1->name && bits2 % 2) ||
      (mcg->name && mul1->name)) {
    qd_db_fail(m, "unsupported EXL3 rate or codebook %s", base);
    return;
  }
  check_weight(m, t, QD_TYPE_I16, k / 16, n / 16, (uint32_t)bits2 * 8);
  a->exl3_bits2 = (uint32_t)bits2;
  a->book = mul1->name ? 2 : mcg->name ? 1 : 0;
  a->s = weight(m, QD_TYPE_F16, k, 0, 0, "%s.suh", base);
  a->b = weight(m, QD_TYPE_F16, n, 0, 0, "%s.svh", base);
}

// An affine family `base`.{weight,scales,biases} of `experts` stacked [n, k]
// matrices. Bits and group size come from the tensor sizes; when `bits` or
// `group` is nonzero the checkpoint must match it.
static void resolve_affine(qd_model *m, affine *a, const char *base,
                           const char *suffix, uint32_t experts, uint32_t k,
                           uint32_t n, uint32_t bits, uint32_t group) {
  if (m->exl3) {
    // The EXL3 indexer always projects the full 640 columns. Its 128 keys
    // share tiles with the queries, so the append op selects them by stride.
    resolve_exl3(m, a, base, experts, k, *suffix ? 640 : n);
    return;
  }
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
      qd_db_fail(m, "unexpected affine layout %s%s", base, suffix);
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
  *a = (affine){.w = w->handle, .s = s->handle, .b = b->handle, .k = k, .n = n,
                .bits = (uint32_t)found_bits, .group = (uint32_t)found_group};
}

#define X(TYPE, NAME)                                                          \
  {TYPE, "moe_routed_glu_" #NAME,                                              \
   {"moe_routed_down_combine_" #NAME, "moe_routed_down_parallel_" #NAME},      \
   "affine_staged_" #NAME "_glu_dual32", "affine_staged_" #NAME},
static const qd_expert_kernels k_packed[] = {QD_GGML_TYPES(X)};
#undef X

// Routed experts [experts, n, k] in ggml's blocks, or 0 when these are MLX's.
static int resolve_packed(qd_model *m, affine *a, const char *base, uint32_t experts,
                          uint32_t k, uint32_t n) {
  const binding *w = find(m, "%s.weight", base);
  if (!w || w->dtype < QD_TYPE_GGML)
    return 0;
  uint64_t values = 0, bytes = 0, shape[] = {k, n, experts};
  for (size_t i = 0; i < sizeof k_packed / sizeof *k_packed; ++i)
    if (w->dtype == QD_TYPE_GGML + k_packed[i].type &&
        !qg_tensor_bytes(k_packed[i].type, 3, shape, &values, &bytes) && w->size == bytes &&
        w->rows == experts && w->columns == n && w->rank == 3) {
      *a = (affine){.w = w->handle, .s = w->handle, .b = w->handle, .k = k, .n = n,
                    .bits = 4, .group = 64, .packed = &k_packed[i]};
      return 1;
    }
  if (!m->error[0])
    qd_db_fail(m, "unexpected packed layout %s", base);
  return 1;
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
    resolve_affine(m, &h->inject, name, "", 1, STREAMS, Q4_HC_COUNT, 8, 0);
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
        {&d->qkv, "in_proj_qkv", HIDDEN, Q4_DELTA_QKV},
        {&d->z, "in_proj_z", HIDDEN, Q4_DELTA_VALUES},
        {&d->a, "in_proj_a", HIDDEN, Q4_LINEAR_VALUE_HEADS},
        {&d->b, "in_proj_b", HIDDEN, Q4_LINEAR_VALUE_HEADS},
        {&d->out, "out_proj", Q4_DELTA_VALUES, HIDDEN},
    };
    for (size_t j = 0; j < sizeof projections / sizeof *projections; ++j) {
      snprintf(name, sizeof name, "%s.%s.%s", base, p, projections[j].name);
      resolve_affine(m, projections[j].a, name, "", 1, projections[j].k,
                     projections[j].n, 0, 0);
    }
    d->conv1d = weight(m, QD_TYPE_BF16, Q4_DELTA_QKV, m->exl3 ? 1 : Q4_LINEAR_CONV_KERNEL,
                       m->exl3 ? Q4_LINEAR_CONV_KERNEL : 1,
                       "%s.%s.conv1d.weight", base, p);
    d->a_log = weight(m, QD_TYPE_BF16, Q4_LINEAR_VALUE_HEADS, 0, 0, "%s.%s.A_log", base, p);
    d->dt_bias =
        weight(m, QD_TYPE_BF16, Q4_LINEAR_VALUE_HEADS, 0, 0, "%s.%s.dt_bias", base, p);
    d->norm = weight(m, QD_TYPE_BF16, Q4_LINEAR_VALUE_HEAD_DIM, 0, 0, "%s.%s.norm.weight",
                     base, p);
    for (uint32_t bank = 0; bank < 2; ++bank) {
      d->conv[bank] = role(m, Q4_DELTA_CONV_STATE * 2, "%s.conv.%u", state, bank);
      d->state[bank] =
          role(m, Q4_DELTA_RECURRENT_STATE * 4, "%s.recurrent.%u", state, bank);
    }
  } else {
    attention *a = &l->attention;
    const char *p = "self_attn";
    struct { affine *a; const char *name; const char *suffix; uint32_t k, n; } projections[] = {
        // Queries and as many output-gate columns.
        {&a->q, "q_proj", "", HIDDEN, 2 * Q4_ATTENTION_WIDTH},
        {&a->k, "k_proj", "", HIDDEN, Q4_KV_WIDTH},
        {&a->v, "v_proj", "", HIDDEN, Q4_KV_WIDTH},
        // Dense attention reads only the index keys, columns 512..640.
        {&a->index, "indexer.index_qk_proj", "[512:640]", HIDDEN,
         Q4_INDEXER_KV_HEADS * Q4_INDEXER_HEAD_DIM},
        {&a->o, "o_proj", "", Q4_ATTENTION_WIDTH, HIDDEN},
    };
    for (size_t j = 0; j < sizeof projections / sizeof *projections; ++j) {
      snprintf(name, sizeof name, "%s.%s.%s", base, p, projections[j].name);
      resolve_affine(m, projections[j].a, name, projections[j].suffix, 1,
                     projections[j].k, projections[j].n, 0, 0);
    }
    a->q_norm = weight(m, QD_TYPE_BF16, Q4_HEAD_DIM, 0, 0, "%s.%s.q_norm.weight", base, p);
    a->k_norm = weight(m, QD_TYPE_BF16, Q4_HEAD_DIM, 0, 0, "%s.%s.k_norm.weight", base, p);
    uint64_t c = m->capacity;
    uint64_t kv_k = qd_kv_k_row_bytes(m->quant_kv, 256u);
    uint64_t kv_v = qd_kv_v_row_bytes(m->quant_kv, 256u);
    a->keys = role(m, 2 * c * kv_k, "%s.keys", state);
    a->values = role(m, 2 * c * kv_v, "%s.values", state);
    a->index_cache = role(m, c * 128 * 2, "%s.index", state);
    a->positions = role(m, c * 4, "%s.positions", state);
    a->has_bank = c / 4 > 512;
    if (a->has_bank) {
      uint64_t width = m->own_state ? ((c + 3) / 4 + 31) / 32 * 32
                                    : (c / 4 + 31) / 32 * 32;
      a->index_norm = weight(m, QD_TYPE_BF16, 128, 0, 0, "%s.%s.indexer.k_layernorm.weight", base, p);
      // From 2,052 keys attention selects index blocks with the full
      // projection's index queries.
      a->index_q_norm =
          weight(m, QD_TYPE_BF16, 128, 0, 0, "%s.%s.indexer.q_layernorm.weight", base, p);
      snprintf(name, sizeof name, "%s.%s.indexer.index_qk_proj", base, p);
      resolve_affine(m, &a->index_full, name, "", 1, HIDDEN, 640, 0, 0);
      a->bank = role(m, width * 128 * 2, "%s.bank", state);
      if (!m->own_state) {
        a->pooled = role(m, width * 128 * 2, "%s.pooled", state);
        a->block_positions = role(m, width * 4, "%s.block_positions", state);
      }
    }
  }
  moe *e = &l->moe;
  e->gate = weight(m, QD_TYPE_BF16, Q4_EXPERTS, HIDDEN, 0, "%s.mlp.gate.weight", base);
  snprintf(name, sizeof name, "%s.mlp.switch_mlp.gate_up_proj", base);
  if (!m->exl3 && trellis_present(m, name)) {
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
      uint32_t k = down ? 512 : HIDDEN, n = down ? HIDDEN : 512;
      if (m->exl3 || family || !resolve_packed(m, &a, name, 256, k, n))
        resolve_affine(m, &a, name, "", family ? 1 : 256, k, n, family ? 0 : 4,
                       family ? 0 : 64);
      uint32_t *out = down ? e->down + 3 * family : e->glu + 6 * family + 3 * j;
      out[0] = a.w, out[1] = a.s, out[2] = a.b;
      (family ? e->shared : e->expert)[j] = a;
    }
  }
  if (e->expert[0].packed != e->expert[1].packed && !m->error[0])
    qd_db_fail(m, "%s: gate_proj and up_proj have different types", base);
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
        e->shared_down_aligned[j] = qd_db_need(m, source->size, "%s", name);
    }
  }
  snprintf(name, sizeof name, "%s.mlp.shared_expert_gate", base);
  resolve_affine(m, &e->shared_gate, name, "", 1, HIDDEN, 1, 0, 0);
}

int qd_prepare(qd_model *m) {
  m->error[0] = 0;
  m->prepared = 0;
  const char *architecture = m->hooks.architecture(m->hooks.ctx);
  size_t length = architecture ? strlen(architecture) : 0;
  m->exl3 = qd_db_has_binding(m, "language_model.lm_head.trellis");
  m->max_class = length && architecture[length - 1] == 's';
  for (uint32_t i = 0; i < m->layers; ++i) {
    if (m->kinds[i] != QD_LINEAR && m->kinds[i] != QD_ATTENTION)
      return qd_db_fail(m, "unsupported layer type at %u", i);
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
  uint32_t chunk = m->max_rows > 8 ? m->max_rows : 8, row = 16 * m->ple_row;
  if (m->own_state && !slot(m, "ple.packed")->name)
    role(m, (uint64_t)chunk * row, "ple.packed");
  p->packed = qd_db_need(m, row, "ple.packed");
  p->packed_alt = m->own_state
                      ? role(m, (uint64_t)chunk * row, "ple.packed.1")
                      : p->packed;
  {
    const binding *packed = find(m, "ple.packed");
    m->ple_rows = packed ? (uint32_t)(packed->size / row) : 0;
  }
  p->conv_state = role(m, Q4_PLE_CONV_STATE * 2, "ple.conv_state");
  // GGUF's rows have the scale folded in.
  if (m->ple_row == QD_PLE_ROW_Q4)
    p->scale = weight(m, QD_TYPE_BF16, 1, 0, 0, "%s.ple_embedding.ngram_embedding.weight_scale", base);
  if (q4_exl3_ple_bits(m->ple_row))
    p->scale = weight(m, QD_TYPE_F16, 16, 128, 0, "%s.ple_embedding.ngram_embedding.head_bias", base);
  p->conv1d = weight(m, QD_TYPE_BF16, STREAMS, m->exl3 ? 1 : Q4_PLE_CONV_KERNEL,
                     m->exl3 ? Q4_PLE_CONV_KERNEL : 1, "%s.conv1d.weight", base);
  char name[160];
  snprintf(name, sizeof name, "%s.key_proj", base);
  resolve_affine(m, &p->key, name, "", 1, HIDDEN, 8192, 8, 64);
  snprintf(name, sizeof name, "%s.value_proj", base);
  resolve_affine(m, &p->value, name, "", 1, HIDDEN, HIDDEN, 8, 64);
  p->norm_key = weight(m, QD_TYPE_BF16, STREAMS, 0, 0, "%s.norm_key.weight", base);
  p->norm_query = weight(m, QD_TYPE_BF16, STREAMS, 0, 0, "%s.norm_query.weight", base);
  p->norm_conv = weight(m, QD_TYPE_BF16, STREAMS, 0, 0, "%s.norm_conv.weight", base);
  static const char *const suffixes[] = {"weight", "scales", "biases"};
  if (m->exl3) {
    const binding *t = find(m, "language_model.model.embed_tokens.trellis");
    if (!t)
      return -1;
    // Each 256-element group has a scale followed by 16 words per bit.
    uint64_t groups = HIDDEN / 256, bits = t->columns / groups / 16;
    if (bits < 1 || bits > 8 || t->columns != groups * (1 + bits * 16))
      return qd_db_fail(m, "unsupported EXL3 embedding width");
    check_weight(m, t, QD_TYPE_I16, VOCAB, (uint32_t)t->columns, 0);
    m->embed[0] = t->handle;
    m->embed[1] = weight(m, QD_TYPE_F16, (uint32_t)groups, 256, 0,
                         "language_model.model.embed_tokens.signs");
    m->embed[2] = (uint32_t)bits;
    resolve_exl3(m, &m->exl3_head, "language_model.lm_head", 1, HIDDEN, VOCAB);
  } else {
    // Q8 embedding and Q6 head rows, BF16 scales and biases per 64 columns.
    for (uint32_t j = 0; j < 3; ++j) {
      uint8_t dtype = j ? QD_TYPE_BF16 : QD_TYPE_U32;
      m->embed[j] = weight(m, dtype, VOCAB, j ? 32 : 512, 0,
                           "language_model.model.embed_tokens.%s", suffixes[j]);
      m->head[j] = weight(m, dtype, VOCAB, j ? 32 : 384, 0,
                          "language_model.lm_head.%s", suffixes[j]);
    }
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
  m->has_head = qd_db_has_binding(m, "mtp.fc_hidden.weight") ||
                (m->exl3 && qd_db_has_binding(m, "mtp.fc_hidden.trellis"));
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
          handle = qd_db_need(m, size, "%s", name);
          if (m->error[0])
            return -1;
        } else {
          int created = m->hooks.buffer(m->hooks.ctx, size);
          if (created < 0 || qd_bind(m, name, (uint32_t)created, size) ||
              (m->own_state && remember(m, (uint32_t)created, size))) {
            qd_db_fail(m, "cannot create %s", name);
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
        d->conv_snapshots = role(m, QD_VERIFY_ROWS * Q4_DELTA_CONV_STATE * 2,
                                 "state.layers.%u.conv_snapshots", i);
        if (m->deferred_delta) {
          for (uint32_t bank = 0; bank < 2; ++bank) {
            d->verify_conv[bank] = role(m, QD_VERIFY_ROWS * Q4_DELTA_QKV * 2,
                                        "state.layers.%u.verify_conv.%u", i, bank);
            d->verify_gb[bank] = role(m, QD_VERIFY_ROWS * Q4_LINEAR_VALUE_HEADS * 8,
                                      "state.layers.%u.verify_gb.%u", i, bank);
          }
        } else {
          d->state_snapshots = role(m, QD_VERIFY_ROWS * Q4_DELTA_RECURRENT_STATE * 4,
                                    "state.layers.%u.state_snapshots", i);
        }
      }
    m->verify_normed = role(m, QD_VERIFY_ROWS * STREAMS * 2, "ple.verify_normed");
    m->accepted = role(m, STREAMS * 2, "io.accepted_residual");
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
    m->dflash_fc = qd_db_need(m, (uint64_t)HIDDEN * 5 * HIDDEN * 2, "dflash.fc.weight");
    m->dflash_hidden_norm = qd_db_need(m, HIDDEN * 2, "dflash.hidden_norm.weight");
    m->dflash_norm = qd_db_need(m, HIDDEN * 2, "dflash.norm.weight");
    m->dflash_hidden_proj = qd_db_need(
        m, 256ull * HIDDEN * 2,
        "dflash.candidate_selector.hidden_projection.weight");
    for (uint32_t l = 0; l < 5; ++l) {
      dflash_layer *dl = &m->dflash_layer[l];
      dl->input_norm =
          qd_db_need(m, HIDDEN * 2, "dflash.layers.%u.input_layernorm.weight", l);
      dl->post_norm = qd_db_need(m, HIDDEN * 2,
                           "dflash.layers.%u.post_attention_layernorm.weight", l);
      dl->attn_conv_base =
          qd_db_need(m, 4ull * HIDDEN * 2, "dflash.layers.%u.attention_conv.base_kernel", l);
      dl->attn_conv_proj =
          qd_db_need(m, 512ull * HIDDEN * 2,
               "dflash.layers.%u.attention_conv.kernel_projection.weight", l);
      dl->q_proj = qd_db_need(m, (uint64_t)HIDDEN * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.q_proj.weight", l);
      dl->k_proj = qd_db_need(m, 256ull * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.k_proj.weight", l);
      dl->v_proj = qd_db_need(m, 256ull * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.v_proj.weight", l);
      dl->o_proj = qd_db_need(m, (uint64_t)HIDDEN * HIDDEN * 2,
                        "dflash.layers.%u.self_attn.o_proj.weight", l);
      dl->q_norm = qd_db_need(m, 128 * 2, "dflash.layers.%u.self_attn.q_norm.weight", l);
      dl->k_norm = qd_db_need(m, 128 * 2, "dflash.layers.%u.self_attn.k_norm.weight", l);
      dl->mlp_conv_base =
          qd_db_need(m, 4ull * HIDDEN * 2, "dflash.layers.%u.mlp_conv.base_kernel", l);
      dl->mlp_conv_proj =
          qd_db_need(m, 512ull * HIDDEN * 2,
               "dflash.layers.%u.mlp_conv.kernel_projection.weight", l);
      dl->gate_proj = qd_db_need(m, 6144ull * HIDDEN * 2,
                           "dflash.layers.%u.mlp.gate_proj.weight", l);
      dl->up_proj = qd_db_need(m, 6144ull * HIDDEN * 2,
                         "dflash.layers.%u.mlp.up_proj.weight", l);
      dl->down_proj = qd_db_need(m, (uint64_t)HIDDEN * 6144 * 2,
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
  qd_db_int8_weights(m);
  m->prepared = 1;
  return 0;
}

// Emission.

// Scratch stays valid until the next scope, as in ForwardDevice.scratch_scope.
