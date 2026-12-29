// See dory2_weights.h.
#include "dory2_weights.h"
#include "microscaled.h"
#include "weight_read.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  const dory2_config *c;
  const qd_checkpoint *ck;
  const dory2_host *host;
  int reading; // the host wants values
  uint32_t found;
  char *error;
  size_t size;
} loader;

static int fail(loader *l, const char *format, ...) {
  if (l->size) {
    va_list args;
    va_start(args, format);
    vsnprintf(l->error, l->size, format, args);
    va_end(args);
  }
  return -1;
}

// ---- Tensors ----------------------------------------------------------------

static const qd_tensor *find(loader *l, const char *stem, const char *name) {
  char full[256];
  snprintf(full, sizeof full, "%s%s", stem, name);
  for (uint32_t i = 0; i < qd_checkpoint_count(l->ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(l->ck, i);
    if (!strcmp(t->name, full)) {
      ++l->found;
      return t;
    }
  }
  return NULL;
}

static const qd_tensor *need(loader *l, const char *stem, const char *name, uint8_t dtype,
                             uint64_t bytes) {
  const qd_tensor *t = find(l, stem, name);
  if (!t)
    fail(l, "missing tensor %s%s", stem, name);
  else if (t->stored || t->dtype != dtype || t->bytes != bytes)
    fail(l, "%s: unexpected type or shape", t->name);
  else
    return t;
  return NULL;
}

static int read_tensor(loader *l, const qd_tensor *t, void *data) {
  const int fd = openat(qd_checkpoint_directory(l->ck), qd_checkpoint_shard(l->ck, t->shard),
                        O_RDONLY | O_CLOEXEC);
  const int status = fd < 0 ? -1 : qd_weight_read_one(fd, data, t->offset, t->bytes);
  const int why = errno;
  if (fd >= 0)
    close(fd);
  return status ? fail(l, "cannot read %s: %s", t->name, strerror(why)) : 0;
}

static int buffer(loader *l, uint64_t bytes, uint32_t *handle, void **data) {
  if (l->host->buffer(l->host->context, bytes, handle, data))
    return fail(l, "cannot allocate a %llu-byte buffer", (unsigned long long)bytes);
  l->reading = *data != NULL;
  return 0;
}

static int vector(loader *l, uint32_t *out, const char *stem, const char *name, uint64_t values) {
  const qd_tensor *t = need(l, stem, name, QD_TYPE_BF16, values * 2);
  void *data;
  return !t || buffer(l, t->bytes, out, &data) || (data && read_tensor(l, t, data)) ? -1 : 0;
}

// A matrix as the file has it: one BF16 tensor, or microscaled codes and scales.
typedef struct {
  const qd_tensor *weight, *scales, *global;
  uint8_t *bytes; // what was read: codes or BF16, then scales
  qd_microscaled packed;
} source;

// BF16 when packed.codes stays NULL. NVFP4 when global is set.
static int open_matrix(loader *l, source *s, const char *stem, const char *name, uint32_t N,
                       uint32_t K) {
  char at[256];
  *s = (source){0};
  snprintf(at, sizeof at, "%s%s", stem, name);
  s->scales = find(l, at, ".weight_scale");
  s->global = s->scales ? find(l, at, ".weight_scale_2") : NULL;
  const uint64_t values = (uint64_t)N * K;
  s->weight = need(l, at, ".weight", !s->scales ? QD_TYPE_BF16 : s->global ? QD_TYPE_U8 : QD_TYPE_E4M3,
                   !s->scales ? values * 2 : s->global ? values / 2 : values);
  if (!s->weight)
    return -1;
  if (s->weight->rows != N ||
      (s->scales && (s->scales->rows != N || s->scales->bytes != values / (s->global ? 16 : 32) ||
                     s->scales->dtype != (s->global ? QD_TYPE_E4M3 : QD_TYPE_U8))) ||
      (s->global && (s->global->dtype != QD_TYPE_F32 || s->global->bytes != 4)))
    return fail(l, "%s: expected [%u, %u] in BF16, NVFP4 or MXFP8", s->weight->name, N, K);
  return 0;
}

static int read_matrix(loader *l, source *s) {
  s->bytes = malloc(s->weight->bytes + (s->scales ? s->scales->bytes : 0));
  if (!s->bytes)
    return fail(l, "out of memory");
  if (read_tensor(l, s->weight, s->bytes))
    return -1;
  if (!s->scales)
    return 0;
  s->packed = (qd_microscaled){.codes = s->bytes, .scales = s->bytes + s->weight->bytes};
  if (read_tensor(l, s->scales, s->bytes + s->weight->bytes) ||
      (s->global && read_tensor(l, s->global, &s->packed.global)))
    return -1;
  return s->global && !(s->packed.global > 0)
             ? fail(l, "%s: the scale must be positive", s->global->name) : 0;
}

// Repacks one matrix for the kernels.
static int matrix(loader *l, qd_matrix *out, const char *stem, const char *name, uint32_t N,
                  uint32_t K) {
  source s;
  void *data;
  *out = (qd_matrix){0};
  if (open_matrix(l, &s, stem, name, N, K))
    return -1;
  const int nvfp4 = s.global != NULL;
  const uint64_t values = (uint64_t)N * K;
  if (buffer(l, s.scales ? qd_microscaled_bytes(nvfp4, values) : s.weight->bytes, &out->weight,
             &data))
    return -1;
  if (s.scales) {
    out->scales = out->biases = out->weight;
    out->bits = QD_TYPE_GGML + qd_microscaled_type(nvfp4);
    out->group = 64;
  } else if (data) {
    return read_tensor(l, s.weight, data);
  }
  if (!data)
    return 0;
  int status = read_matrix(l, &s);
  if (!status && qd_microscaled_pack(&s.packed, values, data))
    status = fail(l, "%s: its scales are too large", s.weight->name);
  free(s.bytes);
  return status;
}

static void widen(const uint16_t *in, size_t count, float *out) {
  for (size_t i = 0; i < count; ++i) {
    const uint32_t bits = (uint32_t)in[i] << 16;
    memcpy(&out[i], &bits, sizeof bits);
  }
}

// The matrix in float32, or NULL with the error set.
static float *floats(loader *l, const char *stem, const char *name, uint32_t N, uint32_t K) {
  source s;
  if (open_matrix(l, &s, stem, name, N, K))
    return NULL;
  const size_t values = (size_t)N * K;
  float *out = malloc(values * sizeof *out);
  if (!out)
    fail(l, "out of memory");
  if (!out || (l->reading && read_matrix(l, &s))) {
    free(s.bytes);
    free(out);
    return NULL;
  }
  if (l->reading && s.scales)
    qd_microscaled_floats(&s.packed, values, out);
  else if (l->reading)
    widen((const uint16_t *)s.bytes, values, out);
  free(s.bytes);
  return out;
}

static int float_vector(loader *l, const char *stem, const char *name, uint32_t n, float *out) {
  const qd_tensor *t = need(l, stem, name, QD_TYPE_BF16, n * 2ull);
  if (!t || !l->reading)
    return t ? 0 : -1;
  uint16_t *raw = malloc(t->bytes);
  const int status = raw ? read_tensor(l, t, raw) : fail(l, "out of memory");
  if (!status)
    widen(raw, n, out);
  free(raw);
  return status;
}

// The decay and beta logits are too narrow for the packed kernels alone, so both
// matrices become one in BF16.
static int merge_logits(loader *l, qd_matrix *out, const char *stem) {
  const uint32_t H = l->c->hidden, first = l->c->value_heads;
  void *data;
  *out = (qd_matrix){0};
  if (buffer(l, 2ull * dory2_gates(l->c) * H, &out->weight, &data))
    return -1;
  for (int second = 0; second < 2; ++second) {
    const uint32_t rows = second ? DORY2_STEPS * first : first;
    float *w = floats(l, stem, second ? "b_proj" : "a_proj", rows, H);
    if (!w)
      return -1;
    uint16_t *to = data ? (uint16_t *)data + (second ? (size_t)first * H : 0) : NULL;
    for (size_t i = 0; to && i < (size_t)rows * H; ++i)
      to[i] = qd_bf16_nearest(w[i]);
    free(w);
  }
  return 0;
}

// ---- Conditioning -----------------------------------------------------------

typedef struct {
  float at[DORY2_MAX_LOOPS + 1][4096]; // of each loop, then of the output block
} conditions;

// out[i] = bias[i] + weight[i] . in, for each condition from `from` on.
static int head(loader *l, const char *stem, const char *name, uint32_t n, const conditions *in,
                uint32_t from, uint32_t count, float *const *out) {
  const uint32_t K = l->c->condition;
  char at[256];
  snprintf(at, sizeof at, "%s%s", stem, name);
  float *w = floats(l, stem, name, n, K), *bias = malloc(n * sizeof *bias);
  int status = !w ? -1 : !bias ? fail(l, "out of memory") : float_vector(l, at, ".bias", n, bias);
  for (uint32_t s = 0; !status && l->reading && s < count; ++s)
    for (uint32_t i = 0; i < n; ++i) {
      float sum = 0;
      for (uint32_t k = 0; k < K; ++k)
        sum += w[(size_t)i * K + k] * in->at[from + s][k];
      out[s][i] = sum + bias[i];
    }
  free(w);
  free(bias);
  return status;
}

// How far the loops are, and their number, as sines and cosines through a small MLP.
static int make_conditions(loader *l, conditions *out) {
  const dory2_config *c = l->c;
  const uint32_t C = c->condition, half = C / 2, steps = c->loops + 1u;
  const char *stem = "model.loop_conditioner.";
  float *w0 = floats(l, stem, "mlp.0", C, 2u * C), *w2 = floats(l, stem, "mlp.2", C, C);
  float *work = calloc(5u * (size_t)C, sizeof *work);
  float *in = work, *mid = work + 2u * C, *b0 = mid + C, *b2 = b0 + C;
  int status = !w0 || !w2 ? -1 : !work ? fail(l, "out of memory")
               : float_vector(l, stem, "mlp.0.bias", C, b0) ||
                         float_vector(l, stem, "mlp.2.bias", C, b2) ? -1 : 0;
  for (uint32_t s = 0; !status && l->reading && s < steps; ++s) {
    const double value[2] = {s < c->loops ? (double)(s + 1u) / c->loops : 1.0,
                             (double)c->loops / c->max_loops};
    for (uint32_t v = 0; v < 2; ++v)
      for (uint32_t i = 0; i < half; ++i) {
        const double angle = value[v] * exp(-log(100.0) * i / half) * 100.0;
        in[v * C + i] = (float)cos(angle);
        in[v * C + half + i] = (float)sin(angle);
      }
    for (uint32_t i = 0; i < C; ++i) {
      float sum = b0[i];
      for (uint32_t k = 0; k < 2u * C; ++k)
        sum += w0[(size_t)i * 2u * C + k] * in[k];
      mid[i] = sum / (1 + expf(-sum));
    }
    for (uint32_t i = 0; i < C; ++i) {
      float sum = b2[i];
      for (uint32_t k = 0; k < C; ++k)
        sum += w2[(size_t)i * C + k] * mid[k];
      out->at[s][i] = sum;
    }
  }
  free(w0);
  free(w2);
  free(work);
  return status;
}

static void add_one(float *v, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i)
    v[i] += 1;
}

static int layer_table(loader *l, const char *stem, uint32_t layer, const conditions *in,
                       float *table) {
  const dory2_config *c = l->c;
  const uint32_t H = c->hidden, count = dory2_loops_of(c, layer);
  const uint32_t from = layer < c->first + c->middle ? 0 : c->loops;
  float *scale[DORY2_MAX_LOOPS] = {0}, *shift[DORY2_MAX_LOOPS] = {0}, *gate[DORY2_MAX_LOOPS] = {0},
        *adapter[DORY2_MAX_LOOPS] = {0};
  for (uint32_t s = 0; table && s < count; ++s) {
    scale[s] = table + dory2_block_at(c, layer, s);
    shift[s] = scale[s] + H, gate[s] = shift[s] + H, adapter[s] = gate[s] + H;
  }
  if (head(l, stem, "gamma_head", H, in, from, count, scale) ||
      head(l, stem, "beta_head", H, in, from, count, shift) ||
      head(l, stem, "gate_head", H, in, from, count, gate) ||
      head(l, stem, "adapter_gate", c->rank, in, from, count, adapter))
    return -1;
  for (uint32_t s = 0; table && s < count; ++s)
    add_one(scale[s], H), add_one(gate[s], H);
  return 0;
}

static int seam_table(loader *l, const conditions *in, float *table) {
  const dory2_config *c = l->c;
  const uint32_t H = c->hidden;
  const char *stem = "model.loop_seam.";
  float *scale[DORY2_MAX_LOOPS] = {0}, *shift[DORY2_MAX_LOOPS] = {0}, *mix[DORY2_MAX_LOOPS] = {0},
        *step[DORY2_MAX_LOOPS] = {0};
  for (uint32_t t = 0; table && t < c->loops; ++t) {
    scale[t] = table + dory2_seam_at(c, t);
    shift[t] = scale[t] + H, mix[t] = shift[t] + H, step[t] = mix[t] + H;
  }
  float *alpha = calloc(H, sizeof *alpha), unused[1];
  int status = !alpha ? fail(l, "out of memory")
               : head(l, stem, "entry_gamma", H, in, 0, c->loops, scale) ||
                         head(l, stem, "entry_beta", H, in, 0, c->loops, shift) ||
                         head(l, stem, "input_mix", H, in, 0, c->loops, mix) ||
                         head(l, stem, "exit_gate", H, in, 0, c->loops, step) ||
                         float_vector(l, "model.state_update.", "base_alpha_raw", H, alpha) ||
                         float_vector(l, "model.state_update.", "proj.bias", H,
                                      table ? table + dory2_bias_at(c) : unused)
                   ? -1 : 0;
  for (uint32_t t = 0; table && !status && t < c->loops; ++t) {
    add_one(scale[t], H);
    for (uint32_t i = 0; i < H; ++i) {
      const float soft = fmaxf(alpha[i], 0) + log1pf(expf(-fabsf(alpha[i])));
      step[t][i] = (step[t][i] + (t == 0)) * soft;
    }
  }
  free(alpha);
  return status;
}

// ---- Model ------------------------------------------------------------------

static int mixer(loader *l, dory2_layer *out, const char *stem, char kind) {
  const dory2_config *c = l->c;
  const uint32_t H = c->hidden, KV = dory2_kv_dim(c), K = c->key_heads * DORY2_KEY_DIM;
  if (kind == DORY2_MLP)
    return matrix(l, &out->up, stem, "up_proj", c->inter, H) ||
           matrix(l, &out->down, stem, "down_proj", H, c->inter);
  if (kind == DORY2_ATTENTION)
    return matrix(l, &out->q, stem, "q_proj", H, H) || matrix(l, &out->k, stem, "k_proj", KV, H) ||
           matrix(l, &out->v, stem, "v_proj", KV, H) || matrix(l, &out->out, stem, "o_proj", H, H);
  return matrix(l, &out->v, stem, "v_proj", DORY2_STEPS * H, H) ||
         matrix(l, &out->k, stem, "k_proj", DORY2_STEPS * K, H) ||
         matrix(l, &out->q, stem, "q_proj", K, H) || matrix(l, &out->gate, stem, "z_proj", H, H) ||
         matrix(l, &out->out, stem, "out_proj", H, H) || merge_logits(l, &out->logits, stem) ||
         vector(l, &out->conv, stem, "conv1d.weight", (uint64_t)dory2_channels(c) * DORY2_CONV) ||
         vector(l, &out->a_log, stem, "A_log", c->value_heads) ||
         vector(l, &out->dt_bias, stem, "dt_bias", c->value_heads) ||
         vector(l, &out->out_norm, stem, "norm.weight", H);
}

static int load(loader *l, dory2_weights *w, conditions *in) {
  const dory2_config *c = l->c;
  const uint32_t H = c->hidden;
  void *data;
  if (buffer(l, dory2_table_floats(c) * 4ull, &w->table, &data) || make_conditions(l, in))
    return -1;
  float *table = data;
  for (uint32_t i = 0; table && i < 3u * H; ++i)
    table[i] = i / H == 1u ? 0.f : 1.f;
  if (seam_table(l, in, table) || vector(l, &w->embed, "model.", "embed_tokens.weight", (uint64_t)c->vocab * H) ||
      vector(l, &w->norm, "model.", "norm_f.weight", H) ||
      vector(l, &w->entry_norm, "model.", "loop_seam.entry_norm.weight", H) ||
      matrix(l, &w->update, "model.", "state_update.proj", H, H) ||
      matrix(l, &w->head, "", "lm_head", c->vocab, H))
    return -1;
  for (uint32_t i = 0; i < c->layers; ++i) {
    char stem[64], part[96];
    snprintf(stem, sizeof stem, "model.layers.%u.", i);
    snprintf(part, sizeof part, "%smixer.", stem);
    if (vector(l, &w->layer[i].norm, stem, "norm.weight", H) ||
        mixer(l, &w->layer[i], part, c->kind[i]))
      return -1;
    if (i < c->first)
      continue;
    snprintf(part, sizeof part, "%sloop_conditioning.", stem);
    if (matrix(l, &w->layer[i].adapter_down, part, "down_proj", c->rank, H) ||
        matrix(l, &w->layer[i].adapter_up, part, "up_proj", H, c->rank) ||
        layer_table(l, part, i, in, table))
      return -1;
  }
  // Names are unique, so any other tensor is one that this decoder doesn't know.
  if (l->found != qd_checkpoint_count(l->ck))
    return fail(l, "%u tensors, but Dory2.0 has %u", qd_checkpoint_count(l->ck), l->found);
  return 0;
}

int dory2_weights_load(const dory2_config *c, const qd_checkpoint *ck, const dory2_host *host,
                       dory2_weights *w, char *error, size_t size) {
  loader l = {.c = c, .ck = ck, .host = host, .error = error, .size = size};
  conditions *in = calloc(1, sizeof *in);
  const int status = in ? load(&l, w, in) : fail(&l, "out of memory");
  free(in);
  return status ? -1 : 0;
}

static int no_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  (void)context, (void)bytes;
  *handle = 1;
  *data = NULL;
  return 0;
}

int dory2_validate_checkpoint(const char *directory, char *error, size_t size) {
  dory2_config c;
  if (dory2_config_load(directory, &c, error, size))
    return -1;
  qd_checkpoint *ck = qd_checkpoint_open(directory, error, size);
  dory2_weights *w = calloc(1, sizeof *w);
  const dory2_host host = {.buffer = no_buffer};
  const int status = ck && w ? dory2_weights_load(&c, ck, &host, w, error, size) : -1;
  if (ck && !w)
    snprintf(error, size, "out of memory");
  free(w);
  qd_checkpoint_close(ck);
  return status;
}
