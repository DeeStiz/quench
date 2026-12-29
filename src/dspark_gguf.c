// See dspark_gguf.h. The tensors are those of mtp.safetensors under other names,
// with two differences: ctx_mix is already the softmax of fuse_weight, and
// markov_w2 is the target's head times hidden_out, which the loader for
// safetensors computes itself.
#include "dspark_gguf.h"
#include "checkpoint.h"
#include "gguf_model.h"
#include "weight_read.h"

#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

typedef struct {
  const char *from, *to;
  qd_dspark_use use;
} name;

static const name k_top[] = {
    {"joint_proj.weight", "markov_head.rnn_proj.weight", QD_DSPARK_IN_PLACE},
    {"joint_proj.bias", "markov_head.rnn_proj.bias", QD_DSPARK_COPY},
    {"markov_w1.weight", "markov_head.markov_w1.weight", QD_DSPARK_IN_PLACE},
    {"markov_w2.weight", "", QD_DSPARK_HEAD},
    {"markov_w2.bias", "", QD_DSPARK_HEAD_BIAS},
    {"markov_ctx_norm.weight", "markov_head.dflare_norm.weight", QD_DSPARK_COPY},
    {"markov_ctx_mix.weight", "", QD_DSPARK_CHECKED},
    {"mask_embd.weight", "mask_embed", QD_DSPARK_MASK},
    {"output_norm.weight", "norm.weight", QD_DSPARK_COPY},
    {"token_embd_norm.weight", "", QD_DSPARK_CHECKED},
};
static const name k_layer[] = {
    {"ctx_mix.weight", "", QD_DSPARK_CHECKED},
    {"ctx_norm.weight", "dflare_norm.weight", QD_DSPARK_COPY},
    {"attn_norm.weight", "input_layernorm.weight", QD_DSPARK_COPY},
    {"ffn_norm.weight", "post_attention_layernorm.weight", QD_DSPARK_COPY},
    {"attn_q_norm.weight", "self_attn.q_norm.weight", QD_DSPARK_COPY},
    {"attn_k_norm.weight", "self_attn.k_norm.weight", QD_DSPARK_COPY},
    {"attn_k_ctx_norm.weight", "self_attn.k_norm_ctx.weight", QD_DSPARK_COPY},
    {"attn_q.weight", "self_attn.q_proj.weight", QD_DSPARK_PROJECTION},
    {"attn_k.weight", "self_attn.k_proj.weight", QD_DSPARK_PROJECTION},
    {"attn_v.weight", "self_attn.v_proj.weight", QD_DSPARK_PROJECTION},
    {"attn_k_ctx.weight", "self_attn.k_proj_ctx.weight", QD_DSPARK_PROJECTION},
    {"attn_v_ctx.weight", "self_attn.v_proj_ctx.weight", QD_DSPARK_PROJECTION},
    {"attn_output.weight", "self_attn.o_proj.weight", QD_DSPARK_PROJECTION},
    {"ffn_gate.weight", "mlp.gate_proj.weight", QD_DSPARK_PROJECTION},
    {"ffn_up.weight", "mlp.up_proj.weight", QD_DSPARK_PROJECTION},
    {"ffn_down.weight", "mlp.down_proj.weight", QD_DSPARK_PROJECTION},
};
enum { TOP = sizeof k_top / sizeof *k_top, PER_LAYER = sizeof k_layer / sizeof *k_layer };

int qd_dspark_gguf_name(const char *from, char out[64], qd_dspark_use *use) {
  const name *names = k_top;
  size_t count = TOP;
  unsigned layer = 0;
  int at = 0;
  if (sscanf(from, "blk.%1u.%n", &layer, &at) == 1 && at) {
    from += at;
    names = k_layer;
    count = PER_LAYER;
  }
  for (size_t i = 0; i < count; ++i)
    if (!strcmp(names[i].from, from)) {
      if (names == k_layer && *names[i].to)
        snprintf(out, 64, "layers.%u.%s", layer, names[i].to);
      else
        snprintf(out, 64, "%s", names[i].to);
      *use = names[i].use;
      return 0;
    }
  return -1;
}

// ---- Files ------------------------------------------------------------------

int qd_dspark_wants_gguf(const char *directory) {
  char file[NAME_MAX + 1], ignored[1];
  return directory && qd_gguf_find(directory, file, ignored, 0);
}

// Q8_0 drafts as well as BF16 in half the memory.
static const char *const k_preferred[] = {"-Q8_0.gguf", "-BF16.gguf", NULL};

// ---- Settings ---------------------------------------------------------------

static uint32_t whole(const qg_file *g, const char *key) {
  const qg_kv *v = qg_find_kv(g, key);
  return v && v->type == QG_META_UINT32 ? (uint32_t)v->val.u64 : 0;
}

static float real(const qg_file *g, const char *key) {
  const qg_kv *v = qg_find_kv(g, key);
  return v && v->type == QG_META_FLOAT32 ? (float)v->val.f64 : 0;
}

static int is(const qg_file *g, const char *key, uint64_t value) {
  const qg_kv *v = qg_find_kv(g, key);
  return v && v->type == QG_META_BOOL && v->val.u64 == value;
}

static int take_local(void *context, uint64_t i, const qg_kv *v) {
  ((uint8_t *)context)[i] = v->val.u64 != 0;
  return 0;
}

static int take_tap(void *context, uint64_t i, const qg_kv *v) {
  uint64_t tap = v->val.u64;
  if (tap > UINT32_MAX)
    return 1;
  ((uint32_t *)context)[i] = (uint32_t)tap;
  return 0;
}

static int settings(const qg_file *g, const qd_dspark_lm *lm, qd_dspark_config *c) {
  *c = (qd_dspark_config){
      .hidden = whole(g, "dflash.embedding_length"),
      .inter = whole(g, "dflash.feed_forward_length"),
      .num_layers = whole(g, "dflash.block_count"),
      .n_heads = whole(g, "dflash.attention.head_count"),
      .n_kv = whole(g, "dflash.attention.head_count_kv"),
      .head_dim = whole(g, "dflash.attention.key_length"),
      .block_size = whole(g, "dflash.block_size"),
      .rank = 256, // the shapes of markov_w1 and markov_w2 are checked for it
      .eps = real(g, "dflash.attention.layer_norm_rms_epsilon"),
      .rope_theta = real(g, "dflash.rope.freq_base"),
      .vocab_size = lm->vocab,
      .unpadded_vocab = lm->vocab,
  };
  // llama.cpp counts the block's own row too.
  uint32_t window = whole(g, "dflash.attention.sliding_window");
  c->window = window ? window - 1 : 0;
  const qg_kv *taps = qg_find_kv(g, "dflash.target_layers");
  const qg_kv *local = qg_find_kv(g, "dflash.attention.sliding_window_pattern");
  if (!taps || taps->type != QG_META_ARRAY ||
      (taps->array_type != QG_META_UINT32 && taps->array_type != QG_META_INT32) ||
      taps->array_len != QD_DSPARK_MAX_TAPS || qg_each(g, taps, take_tap, c->tap_ids) || !local ||
      local->type != QG_META_ARRAY || local->array_type != QG_META_BOOL ||
      local->array_len != c->num_layers || c->num_layers > QD_DSPARK_MAX_LAYERS ||
      qg_each(g, local, take_local, c->is_local))
    return -1;
  c->num_taps = QD_DSPARK_MAX_TAPS;
  for (uint32_t i = 0; i < c->num_taps; ++i)
    if (c->tap_ids[i] > lm->last_tap)
      return -1;
  return whole(g, "dflash.attention.value_length") == c->head_dim &&
                 is(g, "dflash.sample_from_anchor", 0) && is(g, "dflash.has_confidence_head", 0) &&
                 is(g, "dflash.has_markov_context", 1) && c->hidden == lm->k
             ? qd_dspark_config_supported(c)
             : -1;
}

// ---- Tensors ----------------------------------------------------------------

static const qg_tensor *lookup(const qg_file *g, const char *tensor) {
  for (uint64_t i = 0; i < qg_tensor_count(g); ++i)
    if (!strcmp(qg_tensor_at(g, i)->name, tensor))
      return qg_tensor_at(g, i);
  return NULL;
}

static int is_shape(const qg_tensor *t, uint64_t columns, uint64_t rows) {
  return rows ? t->dims == 2 && t->shape[0] == columns && t->shape[1] == rows
              : t->dims == 1 && t->shape[0] == columns;
}

// GGUF names the columns first.
static int fits(const qd_dspark_config *c, const char *to, const qg_tensor *t) {
  json_t *shape = json_array();
  for (uint32_t i = t->dims; i-- > 0;)
    json_array_append_new(shape, json_integer((json_int_t)t->shape[i]));
  json_t *tensor = json_pack("{s:o}", "shape", shape);
  int ok = tensor && qd_dspark_layout(c, to, tensor);
  json_decref(tensor);
  return ok;
}

static int check_tensor(qd_dspark_gguf *f, const qg_tensor *t) {
  const qd_dspark_config *c = &f->config;
  char to[64];
  qd_dspark_use use;
  if (qd_dspark_gguf_name(t->name, to, &use))
    return -1;
  int plain = t->type == QG_TYPE_F32 || t->type == QG_TYPE_BF16;
  switch (use) {
  case QD_DSPARK_COPY:
    return plain && fits(c, to, t) ? 0 : -1;
  case QD_DSPARK_MASK:
    return plain && is_shape(t, c->hidden, c->block_size - 1u) ? 0 : -1;
  case QD_DSPARK_IN_PLACE:
    return t->type == QG_TYPE_BF16 && fits(c, to, t) ? 0 : -1;
  case QD_DSPARK_PROJECTION:
    if (!f->type)
      f->type = t->type;
    return t->type == f->type && (t->type == QG_TYPE_Q8_0 || t->type == QG_TYPE_BF16) &&
                   fits(c, to, t) ? 0 : -1;
  case QD_DSPARK_HEAD:
    return t->type == QG_TYPE_BF16 && is_shape(t, c->rank, c->unpadded_vocab) ? 0 : -1;
  case QD_DSPARK_HEAD_BIAS:
    return plain && is_shape(t, c->unpadded_vocab, 0) ? 0 : -1;
  case QD_DSPARK_CHECKED:
    return t->type == QG_TYPE_F32 &&
                   is_shape(t, strstr(t->name, "ctx_mix") ? c->num_taps : c->hidden, 0) ? 0 : -1;
  }
  return -1;
}

static float round_bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
  memcpy(&v, &u, sizeof v);
  return v;
}

static int take_mix(const qg_file *g, const char *tensor, float alpha[QD_DSPARK_MAX_TAPS]) {
  float sum = 0;
  if (qd_gguf_floats(g, tensor, alpha, QD_DSPARK_MAX_TAPS) != QD_DSPARK_MAX_TAPS)
    return -1;
  for (int i = 0; i < QD_DSPARK_MAX_TAPS; ++i) {
    if (!(alpha[i] >= 0))
      return -1;
    sum += alpha[i];
    alpha[i] = round_bf16(alpha[i]);
  }
  return fabsf(sum - 1.0f) < 1e-3f ? 0 : -1; // a softmax
}

// The draft has a copy of the target's norm after the embeddings, which another
// model with the same shapes doesn't share.
static int same_target(const qg_file *g, const char *directory, uint32_t hidden) {
  static const char norm[] = "token_embd_norm.weight";
  char ignored[1];
  qg_file *target = qd_gguf_open(directory, ignored, 0);
  float *a = malloc((size_t)hidden * 2 * sizeof *a), *b = a ? a + hidden : NULL;
  int same = target && a && qd_gguf_floats(g, norm, a, hidden) == hidden &&
             qd_gguf_floats(target, norm, b, hidden) == hidden &&
             !memcmp(a, b, hidden * sizeof *a);
  free(a);
  qg_close(target);
  return same;
}

static int check(qd_dspark_gguf *f, const char *directory, const char *path,
                 const qd_dspark_lm *lm, char *error, size_t size) {
  const qg_file *g = f->gguf;
  if (!qg_architecture(g) || strcmp(qg_architecture(g), "dflash"))
    return fail(error, size, "%s isn't a DSpark draft", path);
  if (lookup(g, "dspark_fuse.weight") || qg_find_kv(g, "dflash.dspark.markov_rank"))
    return fail(error, size,
                "%s has the older DSpark layout; Quench reads the newer one, which has markov_w2",
                path);
  if (settings(g, lm, &f->config) || qg_alignment(g) < 16)
    return fail(error, size, "%s: unsupported DSpark settings, or a draft of another model", path);
  // Every name is known and none is there twice, so the count says none is missing.
  if (qg_tensor_count(g) != TOP + (uint64_t)PER_LAYER * f->config.num_layers)
    return fail(error, size, "%s: not the tensors of a DSpark draft", path);
  for (uint64_t i = 0; i < qg_tensor_count(g); ++i) {
    const qg_tensor *t = qg_tensor_at(g, i);
    if (lookup(g, t->name) != t || check_tensor(f, t) ||
        (!strncmp(t->name, "blk.", 4) && t->name[4] - '0' >= (int)f->config.num_layers))
      return fail(error, size, "%s: unexpected DSpark tensor %s", path, t->name);
  }
  for (uint32_t l = 0; l <= f->config.num_layers; ++l) {
    char mix[32];
    snprintf(mix, sizeof mix, "blk.%u.ctx_mix.weight", l);
    if (take_mix(g, l < f->config.num_layers ? mix : "markov_ctx_mix.weight", f->alpha[l]))
      return fail(error, size, "%s: invalid weights of the target layers", path);
  }
  if (!same_target(g, directory, f->config.hidden))
    return fail(error, size, "%s is a draft of another model", path);
  return 0;
}

int qd_dspark_gguf_open(qd_dspark_gguf *f, const char *directory, const qd_dspark_lm *lm,
                        char *error, size_t size) {
  char path[PATH_MAX];
  *f = (qd_dspark_gguf){0};
  if (size)
    error[0] = 0;
  if (!qd_gguf_companion(directory, "dspark-", k_preferred, path))
    return 1;
  f->gguf = qg_open(path, error, size);
  if (!f->gguf || check(f, directory, path, lm, error, size)) {
    qd_dspark_gguf_close(f);
    return -1;
  }
  return 0;
}

void qd_dspark_gguf_close(qd_dspark_gguf *f) {
  qg_close(f->gguf);
  f->gguf = NULL;
}

uint64_t qd_dspark_gguf_bytes(const qd_dspark_gguf *f, uint64_t *largest) {
  enum { PAGE = 16384 };
  uint64_t total = 0;
  *largest = 0;
  for (uint64_t i = 0; i < qg_tensor_count(f->gguf); ++i) {
    const qg_tensor *t = qg_tensor_at(f->gguf, i);
    char to[64];
    qd_dspark_use use;
    if (qd_dspark_gguf_name(t->name, to, &use) || !*to)
      continue;
    uint64_t bytes = use == QD_DSPARK_COPY || use == QD_DSPARK_MASK
                         ? t->elements * 2
                         : t->bytes + (qg_data_offset(f->gguf) + t->offset) % PAGE;
    bytes = (bytes + PAGE - 1) / PAGE * PAGE;
    total += bytes;
    *largest = bytes > *largest ? bytes : *largest;
  }
  return total;
}

int qd_dspark_gguf_read(int fd, const qg_file *g, const qg_tensor *t, uint64_t first,
                        uint64_t count, uint16_t *out) {
  uint64_t width = t->type == QG_TYPE_F32 ? 4 : 2, at = qg_data_offset(g) + t->offset;
  if ((width == 2 && t->type != QG_TYPE_BF16) || first > t->elements || count > t->elements - first)
    return -1;
  if (width == 2)
    return qd_weight_read_one(fd, out, at + first * 2, count * 2);
  float *wide = malloc(count * sizeof *wide);
  int status = !wide || qd_weight_read_one(fd, wide, at + first * 4, count * 4) ? -1 : 0;
  for (uint64_t i = 0; !status && i < count; ++i) {
    uint32_t bits;
    float v = round_bf16(wide[i]);
    memcpy(&bits, &v, sizeof bits);
    out[i] = (uint16_t)(bits >> 16);
  }
  free(wide);
  return status;
}

void qd_dspark_fold_row(const uint16_t row[256], uint8_t out[QD_DSPARK_FOLD_BYTES]) {
  for (int group = 0; group < 8; ++group) {
    float v[32], most = 0;
    for (int i = 0; i < 32; ++i) {
      uint32_t bits = (uint32_t)row[group * 32 + i] << 16;
      memcpy(&v[i], &bits, sizeof bits);
      most = fmaxf(most, fabsf(v[i]));
    }
    for (int i = 0; i < 32; ++i)
      ((int8_t *)out)[group * 32 + i] = (int8_t)(most > 0 ? rintf(v[i] * (127.0f / most)) : 0);
    _Float16 scale = (_Float16)(most / 127.0f);
    memcpy(out + 256 + group * 2, &scale, sizeof scale);
  }
}
