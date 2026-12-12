// ACE-Music-V1-Flash DiT. See ace_dit.h and docs/ace-dit.md.
#include "ace_dit.h"

#include "decode_graph.h"
#include "flow.h"
#include "qwen35_ops.h"
#include "stage_session.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// Upstream array expressions are separate F32 operations; do not fuse them.
#pragma STDC FP_CONTRACT OFF

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
const void *stage_mapped_data(unsigned index);
int stage_map_file(int fd, uint64_t offset, size_t bytes);
int stage_mapped_slice(unsigned source, size_t skip, size_t size);
int stage_seal_buffer(unsigned index);
int stage_read_file(uint32_t index, int fd, uint64_t offset, size_t size);
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params, uint32_t gx,
                            uint32_t gy, uint32_t gz, uint32_t width,
                            uint32_t readMask);
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier);
double stage_gpu_seconds(void);
void stage_truncate_ops(uint32_t count);
uint32_t stage_op_count(void);
int stage_compile_pipelines(const char *const *kernels, uint32_t count);

enum { MAX_OPS = 8192, SPAN_LIMIT = 1u << 30, LATENT = 128, FREQ = 256, MAX_LAYERS = 64 };

// ---- Weights -------------------------------------------------------------------

typedef struct {
  uint32_t in_norm, post_norm, gate, up, down;
  int attention;
  uint32_t q, k, v, o, q_norm, k_norm;                         // attention
  uint32_t qkv, z, b, a, out, conv, a_log, dt_bias, gdn_norm;  // GatedDeltaNet
  int refiner;
  uint32_t rkey, rvalue, rkey_raw, rvalue_raw, rscale_raw; // refiner
  float rscale;
} dit_layer;

typedef struct {
  ace_tower_config c;
  dit_layer *layers;
  uint32_t norm, embed;
} dit_tower;

typedef struct {
  uint32_t w, b;
} linear_w;

// One expected header entry; shape 0 is a wildcard filled from the header.
typedef struct {
  char *name;
  uint8_t f32, dims;
  uint32_t shape[3];
  uint32_t *handle;
  uint64_t offset, bytes;
  int found;
} want;

struct ace_dit {
  int fast_projections;
  ace_dit_config c;
  ace_dit_limits lim;
  dit_tower prompt, lyric, dit;
  linear_w target, src, proj_in, proj_out, prompt_proj, lyric_proj, flow, t0, t2;
  uint32_t mask_embed, time_embed, music_embed, music_proj, null_token;
  uint32_t prompt_null, lyric_null, silence, proj_out_t;
  // Manifest.
  want *wants;
  uint32_t want_count, want_cap;
  // Scratch (stage handles).
  uint32_t x0, x1, xn, u, big1, big2, big3, qb, kb, vb, kn, att, zb, yb, gn, ab, bb;
  uint32_t kc, vc, dummy, ids;
  uint32_t patches, target_in, src_in, music_e, music_h, text_cond, text_null;
  uint32_t null_p, null_l, temb_in, th1, th2, audio, po, vel, prompt_enc, lyric_enc;
  uint32_t taps; // debug residual taps (allocated on first use)
  qd_stage_session *session; // borrowed stage session, or NULL
  // Window and condition state.
  uint32_t P, L, F;
  int have_condition, have_window;
  q35_graph g;
  uint64_t device_bytes;
  double gpu_seconds;
  char error[512];
};

static int fail(char *error, size_t size, const char *format, ...) {
  if (error && size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}
#define FAIL(d, ...) fail((d)->error, sizeof (d)->error, __VA_ARGS__)

// ---- Config --------------------------------------------------------------------

static int get_u32(json_t *o, const char *key, uint32_t *out, int optional, uint32_t def,
                   char *error, size_t size) {
  json_t *v = json_object_get(o, key);
  if (!v && optional) {
    *out = def;
    return 0;
  }
  if (!json_is_integer(v) || json_integer_value(v) <= 0 || json_integer_value(v) > UINT32_MAX)
    return fail(error, size, "config.json: %s missing or not a positive integer", key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

static int get_f32(json_t *o, const char *key, float *out, int optional, float def,
                   char *error, size_t size) {
  json_t *v = json_object_get(o, key);
  if (!v && optional) {
    *out = def;
    return 0;
  }
  if (!json_is_number(v) || !isfinite(json_number_value(v)) || fabs(json_number_value(v)) > FLT_MAX)
    return fail(error, size, "config.json: %s missing or not a number", key);
  *out = (float)json_number_value(v);
  return 0;
}

static int tower_config(json_t *o, const char *name, ace_tower_config *t, char *error,
                        size_t size) {
  if (!json_is_object(o))
    return fail(error, size, "config.json: %s missing", name);
  int st = get_u32(o, "hidden_size", &t->hidden, 0, 0, error, size) ||
           get_u32(o, "intermediate_size", &t->intermediate, 0, 0, error, size) ||
           get_u32(o, "num_hidden_layers", &t->layers, 0, 0, error, size) ||
           get_u32(o, "num_attention_heads", &t->heads, 0, 0, error, size) ||
           get_u32(o, "num_key_value_heads", &t->kv_heads, 0, 0, error, size) ||
           get_u32(o, "linear_num_key_heads", &t->lin_k_heads, 0, 0, error, size) ||
           get_u32(o, "linear_num_value_heads", &t->lin_v_heads, 0, 0, error, size) ||
           get_u32(o, "linear_key_head_dim", &t->lin_k_dim, 0, 0, error, size) ||
           get_u32(o, "linear_value_head_dim", &t->lin_v_dim, 0, 0, error, size) ||
           get_u32(o, "linear_conv_kernel_dim", &t->conv_kernel, 0, 0, error, size) ||
           get_u32(o, "full_attention_interval", &t->interval, 1, 4, error, size) ||
           get_f32(o, "rms_norm_eps", &t->eps, 0, 0, error, size);
  if (st)
    return -1;
  if (get_u32(o, "head_dim", &t->head_dim, 1, t->hidden / t->heads, error, size))
    return -1;
  json_t *rope = json_object_get(o, "rope_parameters");
  float partial = 0.25f;
  t->theta = 100000.0f;
  if (json_is_object(rope) &&
      (get_f32(rope, "rope_theta", &t->theta, 1, 100000.0f, error, size) ||
       get_f32(rope, "partial_rotary_factor", &partial, 1, 0.25f, error, size)))
    return -1;
  if (partial <= 0 || partial > 1 || t->theta <= 0 || t->eps <= 0 ||
      t->layers > MAX_LAYERS || t->hidden > 8192 || t->intermediate > 24576 ||
      t->heads > 64 || t->kv_heads > 64 || t->head_dim > 256 || t->lin_k_heads > 64 ||
      t->lin_v_heads > 64 || t->lin_k_dim > 256 || t->lin_v_dim > 256)
    return fail(error, size, "config.json: %s shape outside the supported range", name);
  t->rot = (uint32_t)((float)t->head_dim * partial);
  // Kernel limits (src/qwen35_ops.metal) and the shapes the upstream code assumes.
  if (t->head_dim % 32 || t->rot % 2 || !t->rot || t->rot > t->head_dim ||
      t->lin_k_dim % 32 || t->lin_v_dim % 8 || t->conv_kernel > 8 ||
      t->lin_v_heads % t->lin_k_heads || t->heads % t->kv_heads || t->hidden % 8 ||
      t->intermediate % 8)
    return fail(error, size, "config.json: %s shape outside the supported range", name);
  json_t *types = json_object_get(o, "layer_types");
  if (types) {
    if (!json_is_array(types) || json_array_size(types) != t->layers)
      return fail(error, size, "config.json: %s.layer_types has the wrong length", name);
    for (uint32_t i = 0; i < t->layers; ++i) {
      const char *kind = json_string_value(json_array_get(types, i));
      int attention = (i + 1) % t->interval == 0;
      if (!kind || strcmp(kind, attention ? "full_attention" : "linear_attention"))
        return fail(error, size,
                    "config.json: %s.layer_types[%u] disagrees with full_attention_interval",
                    name, i);
    }
  }
  return 0;
}

int ace_dit_config_load(const char *dir, ace_dit_config *c, char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_error_t je;
  json_t *root = json_load_file(path, JSON_REJECT_DUPLICATES, &je);
  if (!root)
    return fail(error, size, "%s: %s", path, je.text);
  memset(c, 0, sizeof *c);
  int st = 0;
  uint32_t patch = 0;
  json_t *sampler = json_object_get(root, "sampler");
  st = get_u32(root, "patch_size", &patch, 0, 0, error, size) ||
       tower_config(json_object_get(root, "tower"), "tower", &c->tower, error, size) ||
       tower_config(json_object_get(root, "text_tower"), "text_tower", &c->text, error, size) ||
       get_u32(json_object_get(root, "text_tower"), "vocab_size", &c->vocab, 0, 0, error, size);
  if (!st && patch != 1)
    st = fail(error, size, "config.json: patch_size %u (Flash is a Patch1 DiT)", patch);
  if (!st && !json_is_object(sampler))
    st = fail(error, size, "config.json: sampler missing");
  if (!st)
    st = get_u32(sampler, "num_steps", &c->num_steps, 1, 50, error, size) ||
         get_f32(sampler, "cfg_scale", &c->cfg_scale, 1, 1.0f, error, size) ||
         get_f32(sampler, "shift", &c->shift, 1, 1.0f, error, size) ||
         get_f32(sampler, "apg_momentum", &c->apg_momentum, 1, -0.75f, error, size) ||
         get_f32(sampler, "apg_eta", &c->apg_eta, 1, 0.0f, error, size) ||
         get_f32(sampler, "apg_norm_threshold", &c->apg_threshold, 1, 2.5f, error, size) ||
         get_f32(sampler, "cfg_interval_start", &c->interval_start, 1, 0.0f, error, size) ||
         get_f32(sampler, "cfg_interval_end", &c->interval_end, 1, 1.0f, error, size);
  if (!st) {
    const char *mode = json_string_value(json_object_get(sampler, "guidance_mode"));
    if (mode && strcmp(mode, "apg") && strcmp(mode, "cfg"))
      st = fail(error, size, "config.json: unknown guidance_mode %s", mode);
    c->guidance_cfg = mode && !strcmp(mode, "cfg");
  }
  json_decref(root);
  if (st)
    return -1;
  const ace_tower_config *t = &c->tower;
  // The refiner reshapes [16, hidden] per head: hidden must equal both
  // heads * head_dim and linear key heads * key dim (2048 = 8 * 256 = 16 * 128).
  if (t->layers < ACE_DIT_REFINER_LAYERS || t->heads * t->head_dim != t->hidden ||
      t->lin_k_heads * t->lin_k_dim != t->hidden)
    return fail(error, size, "config.json: tower shape cannot carry the refiner");
  if (c->shift <= 0 || c->cfg_scale < 1 || c->interval_start < 0 ||
      c->interval_start > c->interval_end || c->interval_end > 1)
    return fail(error, size, "config.json: invalid sampler settings");
  c->latent = LATENT;
  return 0;
}

// ---- Manifest --------------------------------------------------------------------

static int add_want(ace_dit *d, int f32, uint32_t *handle, uint32_t dims, uint32_t s0,
                    uint32_t s1, uint32_t s2, const char *format, ...) {
  if (d->want_count == d->want_cap) {
    uint32_t cap = d->want_cap ? 2 * d->want_cap : 1024;
    want *grown = realloc(d->wants, cap * sizeof *grown);
    if (!grown)
      return FAIL(d, "out of memory");
    d->wants = grown;
    d->want_cap = cap;
  }
  want *w = &d->wants[d->want_count];
  memset(w, 0, sizeof *w);
  char name[160];
  va_list ap;
  va_start(ap, format);
  vsnprintf(name, sizeof name, format, ap);
  va_end(ap);
  w->name = strdup(name);
  if (!w->name)
    return FAIL(d, "out of memory");
  w->f32 = (uint8_t)f32;
  w->dims = (uint8_t)dims;
  w->shape[0] = s0, w->shape[1] = s1, w->shape[2] = s2;
  w->handle = handle;
  ++d->want_count;
  return 0;
}

#define BF(d, h, dims, a, b, c, ...) add_want(d, 0, h, dims, a, b, c, __VA_ARGS__)

static int tower_wants(ace_dit *d, dit_tower *t, const char *prefix, int refiner) {
  const ace_tower_config *c = &t->c;
  const uint32_t H = c->hidden, I = c->intermediate, D = c->head_dim;
  const uint32_t Hk = c->lin_k_heads, Hv = c->lin_v_heads, Dk = c->lin_k_dim, Dv = c->lin_v_dim;
  const uint32_t C = 2 * Hk * Dk + Hv * Dv;
  t->layers = calloc(c->layers, sizeof *t->layers);
  if (!t->layers)
    return FAIL(d, "out of memory");
  int st = 0;
  for (uint32_t i = 0; i < c->layers && !st; ++i) {
    dit_layer *l = &t->layers[i];
    l->attention = (i + 1) % c->interval == 0;
    l->refiner = refiner && i >= c->layers - ACE_DIT_REFINER_LAYERS;
    char p[96];
    snprintf(p, sizeof p, "%s.transformer.layers.%u.", prefix, i);
    st = BF(d, &l->in_norm, 1, H, 0, 0, "%sinput_layernorm.weight", p) ||
         BF(d, &l->post_norm, 1, H, 0, 0, "%spost_attention_layernorm.weight", p) ||
         BF(d, &l->gate, 2, I, H, 0, "%smlp.gate_proj.weight", p) ||
         BF(d, &l->up, 2, I, H, 0, "%smlp.up_proj.weight", p) ||
         BF(d, &l->down, 2, H, I, 0, "%smlp.down_proj.weight", p);
    if (st)
      break;
    if (l->attention)
      st = BF(d, &l->q, 2, 2 * c->heads * D, H, 0, "%sself_attn.q_proj.weight", p) ||
           BF(d, &l->k, 2, c->kv_heads * D, H, 0, "%sself_attn.k_proj.weight", p) ||
           BF(d, &l->v, 2, c->kv_heads * D, H, 0, "%sself_attn.v_proj.weight", p) ||
           BF(d, &l->o, 2, H, c->heads * D, 0, "%sself_attn.o_proj.weight", p) ||
           BF(d, &l->q_norm, 1, D, 0, 0, "%sself_attn.q_norm.weight", p) ||
           BF(d, &l->k_norm, 1, D, 0, 0, "%sself_attn.k_norm.weight", p);
    else
      st = BF(d, &l->qkv, 2, C, H, 0, "%slinear_attn.in_proj_qkv.weight", p) ||
           BF(d, &l->z, 2, Hv * Dv, H, 0, "%slinear_attn.in_proj_z.weight", p) ||
           BF(d, &l->b, 2, Hv, H, 0, "%slinear_attn.in_proj_b.weight", p) ||
           BF(d, &l->a, 2, Hv, H, 0, "%slinear_attn.in_proj_a.weight", p) ||
           BF(d, &l->out, 2, H, Hv * Dv, 0, "%slinear_attn.out_proj.weight", p) ||
           BF(d, &l->conv, 3, C, 1, c->conv_kernel, "%slinear_attn.conv1d.weight", p) ||
           BF(d, &l->a_log, 1, Hv, 0, 0, "%slinear_attn.A_log", p) ||
           BF(d, &l->dt_bias, 1, Hv, 0, 0, "%slinear_attn.dt_bias", p) ||
           BF(d, &l->gdn_norm, 1, Dv, 0, 0, "%slinear_attn.norm.weight", p);
    if (!st && l->refiner)
      st = BF(d, &l->rkey_raw, 2, ACE_DIT_REFINER_SLOTS, H, 0, "%srefiner_key", p) ||
           BF(d, &l->rvalue_raw, 2, ACE_DIT_REFINER_SLOTS, H, 0, "%srefiner_value", p) ||
           add_want(d, 1, &l->rscale_raw, 0, 0, 0, 0, "%srefiner_scale", p);
  }
  return st;
}

static int linear_wants(ace_dit *d, linear_w *l, const char *name, uint32_t out, uint32_t in,
                        int bias) {
  return BF(d, &l->w, 2, out, in, 0, "model.%s.weight", name) ||
         (bias && BF(d, &l->b, 1, out, 0, 0, "model.%s.bias", name));
}

static int build_wants(ace_dit *d) {
  ace_dit_config *c = &d->c;
  d->prompt.c = d->lyric.c = c->text;
  d->dit.c = c->tower;
  const uint32_t H = c->tower.hidden, T = c->text.hidden;
  int st = tower_wants(d, &d->prompt, "prompt_encoder", 0) ||
           tower_wants(d, &d->lyric, "lyrics_encoder", 0) ||
           tower_wants(d, &d->dit, "model", 1) ||
           BF(d, &d->prompt.embed, 2, c->vocab, T, 0, "prompt_encoder.embed_tokens.weight") ||
           BF(d, &d->lyric.embed, 2, c->vocab, T, 0, "lyrics_encoder.embed_tokens.weight") ||
           BF(d, &d->prompt.norm, 1, T, 0, 0, "prompt_encoder.norm.weight") ||
           BF(d, &d->lyric.norm, 1, T, 0, 0, "lyrics_encoder.norm.weight") ||
           BF(d, &d->dit.norm, 1, H, 0, 0, "model.final_norm.weight") ||
           BF(d, &d->prompt_null, 2, 1, T, 0, "prompt_null_emb") ||
           BF(d, &d->lyric_null, 2, 1, T, 0, "lyrics_null_emb") ||
           add_want(d, 1, &d->silence, 3, 1, 0, LATENT, "silence_latents") ||
           linear_wants(d, &d->target, "target_proj", H, LATENT, 1) ||
           linear_wants(d, &d->src, "src_proj", H, LATENT, 1) ||
           linear_wants(d, &d->prompt_proj, "prompt_proj", H, T, 1) ||
           linear_wants(d, &d->lyric_proj, "lyric_proj", H, T, 1) ||
           linear_wants(d, &d->flow, "flow_head", LATENT, H, 1) ||
           linear_wants(d, &d->t0, "t_embed.mlp.0", H, FREQ, 1) ||
           linear_wants(d, &d->t2, "t_embed.mlp.2", H, H, 1) ||
           BF(d, &d->proj_in.w, 3, H, 4 * H, 1, "model.proj_in.weight") ||
           BF(d, &d->proj_in.b, 1, H, 0, 0, "model.proj_in.bias") ||
           BF(d, &d->proj_out.w, 3, H, H, 1, "model.proj_out.weight") ||
           BF(d, &d->proj_out.b, 1, H, 0, 0, "model.proj_out.bias") ||
           BF(d, &d->mask_embed, 2, 2, H, 0, "model.embeddings.mask_embed.weight") ||
           BF(d, &d->time_embed, 2, 0, H, 0, "model.embeddings.time_embed.weight") ||
           BF(d, &d->music_embed, 2, 32768, 0, 0,
              "model.embeddings.ace_music_token_embed.weight") ||
           BF(d, &d->music_proj, 2, H, 0, 0, "model.embeddings.ace_music_token_proj.weight") ||
           BF(d, &d->null_token, 3, 1, 1, H, "model.vocal_ref_encoder.null_token");
  return st;
}

static want *find_want(ace_dit *d, const char *name) {
  for (uint32_t i = 0; i < d->want_count; ++i)
    if (!strcmp(d->wants[i].name, name))
      return &d->wants[i];
  return NULL;
}

static int by_offset(const void *a, const void *b) {
  const want *p = *(const want *const *)a, *q = *(const want *const *)b;
  return (p->offset > q->offset) - (p->offset < q->offset);
}

// Checks every header entry; with load, binds every tensor to a stage handle.
static int manifest(ace_dit *d, const char *dir, int load) {
  if (ace_dit_config_load(dir, &d->c, d->error, sizeof d->error) || build_wants(d))
    return -1;
  char path[4096];
  snprintf(path, sizeof path, "%s/weights.safetensors", dir);
  int fd = open(path, O_RDONLY);
  if (fd < 0)
    return FAIL(d, "%s: %s", path, strerror(errno));
  struct stat st;
  unsigned char raw[8];
  int status = -1;
  char *text = NULL;
  json_t *root = NULL;
  want **order = NULL;
  if (fstat(fd, &st) || pread(fd, raw, 8, 0) != 8) {
    FAIL(d, "%s: cannot read header", path);
    goto done;
  }
  uint64_t n = 0;
  for (int i = 7; i >= 0; --i)
    n = n << 8 | raw[i];
  if (n > 100u << 20 || 8 + n > (uint64_t)st.st_size) {
    FAIL(d, "%s: bad header length", path);
    goto done;
  }
  text = malloc(n + 1);
  if (!text || pread(fd, text, n, 8) != (ssize_t)n) {
    FAIL(d, "%s: cannot read header", path);
    goto done;
  }
  text[n] = 0;
  json_error_t je;
  root = json_loadb(text, n, JSON_REJECT_DUPLICATES, &je);
  if (!json_is_object(root)) {
    FAIL(d, "%s: header: %s", path, je.text);
    goto done;
  }
  const uint64_t base = 8 + n;
  const char *key;
  json_t *value;
  uint32_t seen = 0;
  json_object_foreach(root, key, value) {
    if (!strcmp(key, "__metadata__"))
      continue;
    want *w = find_want(d, key);
    if (!w) {
      FAIL(d, "unexpected tensor %s", key);
      goto done;
    }
    if (w->found) {
      FAIL(d, "duplicate tensor %s", key);
      goto done;
    }
    json_t *dtype = json_object_get(value, "dtype");
    json_t *shape = json_object_get(value, "shape");
    json_t *offsets = json_object_get(value, "data_offsets");
    const char *want_type = w->f32 ? "F32" : "BF16";
    if (!json_is_string(dtype) || strcmp(json_string_value(dtype), want_type) ||
        !json_is_array(shape) || json_array_size(shape) != w->dims ||
        !json_is_array(offsets) || json_array_size(offsets) != 2) {
      FAIL(d, "%s: expected %s with %u dimensions", key, want_type, w->dims);
      goto done;
    }
    uint64_t elements = 1;
    for (uint32_t k = 0; k < w->dims; ++k) {
      json_int_t v = json_integer_value(json_array_get(shape, k));
      if (v <= 0 || v > UINT32_MAX || (w->shape[k] && v != (json_int_t)w->shape[k])) {
        FAIL(d, "%s: dimension %u is %lld, expected %u", key, k, (long long)v, w->shape[k]);
        goto done;
      }
      w->shape[k] = (uint32_t)v;
      if (elements > UINT64_MAX / 4 / (uint64_t)v) {
        FAIL(d, "%s: shape too large", key);
        goto done;
      }
      elements *= (uint64_t)v;
    }
    json_int_t a = json_integer_value(json_array_get(offsets, 0));
    json_int_t b = json_integer_value(json_array_get(offsets, 1));
    if (!json_is_integer(json_array_get(offsets, 0)) || !json_is_integer(json_array_get(offsets, 1)) ||
        a < 0 || b < a || (uint64_t)(b - a) != (w->f32 ? 4 : 2) * elements ||
        base + (uint64_t)b > (uint64_t)st.st_size) {
      FAIL(d, "%s: bad data offsets", key);
      goto done;
    }
    w->offset = base + (uint64_t)a;
    w->bytes = (uint64_t)(b - a);
    w->found = 1;
    ++seen;
  }
  if (seen != d->want_count) {
    for (uint32_t i = 0; i < d->want_count; ++i)
      if (!d->wants[i].found) {
        FAIL(d, "missing tensor %s", d->wants[i].name);
        break;
      }
    goto done;
  }
  // Wildcard shapes and the dimensions they set.
  want *t = find_want(d, "model.embeddings.time_embed.weight");
  want *m = find_want(d, "model.embeddings.ace_music_token_embed.weight");
  want *p = find_want(d, "model.embeddings.ace_music_token_proj.weight");
  want *s = find_want(d, "silence_latents");
  d->c.time_rows = t->shape[0];
  d->c.music_codes = m->shape[0];
  d->c.music_width = m->shape[1];
  d->c.silence_rows = s->shape[1];
  if (p->shape[1] != d->c.music_width || d->c.music_width % 8 || d->c.time_rows < 2) {
    FAIL(d, "music embedding width or time table rows inconsistent");
    goto done;
  }
  // Map adjacent payloads in spans of at most SPAN_LIMIT bytes (a tensor
  // larger than that gets its own span); copy tensors whose offset is not
  // 8-byte aligned (the BF16 linear kernels load 8 bytes at a time).
  order = malloc(d->want_count * sizeof *order);
  if (!order) {
    FAIL(d, "out of memory");
    goto done;
  }
  for (uint32_t i = 0; i < d->want_count; ++i)
    order[i] = &d->wants[i];
  qsort(order, d->want_count, sizeof *order, by_offset);
  uint64_t next = base;
  for (uint32_t i = 0; i < d->want_count; ++i) {
    if (order[i]->offset != next) {
      FAIL(d, "%s: noncontiguous or overlapping payload", order[i]->name);
      goto done;
    }
    next += order[i]->bytes;
  }
  if (next != (uint64_t)st.st_size) {
    FAIL(d, "%s: trailing bytes after payload", path);
    goto done;
  }
  if (!load) {
    status = 0;
    goto done;
  }
  for (uint32_t i = 0; i < d->want_count;) {
    uint32_t first = i;
    uint64_t start = order[i]->offset, end = start + order[i]->bytes;
    for (++i; i < d->want_count && order[i]->offset + order[i]->bytes - start <= SPAN_LIMIT; ++i)
      end = order[i]->offset + order[i]->bytes;
    int backing = -1;
    for (uint32_t j = first; j < i; ++j) {
      want *w = order[j];
      int h;
      if (w->offset % 8) {
        h = stage_buffer(w->bytes);
        if (h < 0 || stage_read_file((unsigned)h, fd, w->offset, w->bytes) ||
            stage_seal_buffer((unsigned)h)) {
          FAIL(d, "cannot copy %s", w->name);
          goto done;
        }
        d->device_bytes += w->bytes;
      } else {
        if (backing < 0 && (backing = stage_map_file(fd, start, end - start)) < 0) {
          FAIL(d, "cannot map %s: %s", path, strerror(errno));
          goto done;
        }
        h = stage_mapped_slice((unsigned)backing, w->offset - start, w->bytes);
      }
      if (h < 0) {
        FAIL(d, "cannot bind %s", w->name);
        goto done;
      }
      *w->handle = (uint32_t)h;
    }
  }
  status = 0;
done:
  free(order);
  json_decref(root);
  free(text);
  close(fd);
  return status;
}

static void free_wants(ace_dit *d) {
  for (uint32_t i = 0; i < d->want_count; ++i)
    free(d->wants[i].name);
  free(d->wants);
  d->wants = NULL;
  d->want_count = d->want_cap = 0;
}

int ace_dit_check(const char *dir, ace_dit_config *config, uint32_t *tensors, char *error,
                  size_t size) {
  ace_dit *d = calloc(1, sizeof *d);
  if (!d)
    return fail(error, size, "out of memory");
  int status = manifest(d, dir, 0);
  if (status)
    fail(error, size, "%s", d->error);
  if (!status && tensors)
    *tensors = d->want_count;
  if (!status && config)
    *config = d->c;
  free_wants(d);
  free(d->prompt.layers);
  free(d->lyric.layers);
  free(d->dit.layers);
  free(d);
  return status;
}

// ---- Open ------------------------------------------------------------------------

static const void *host(uint32_t handle) { return stage_mapped_data(handle); }

static int scratch(ace_dit *d, uint32_t *handle, uint64_t bytes) {
  int h = stage_buffer(bytes ? bytes : 16);
  if (h < 0)
    return FAIL(d, "cannot allocate %llu bytes of scratch", (unsigned long long)bytes);
  *handle = (uint32_t)h;
  d->device_bytes += bytes;
  return 0;
}

static uint64_t max64(uint64_t a, uint64_t b) { return a > b ? a : b; }

// [16, heads * dq] -> [heads, 16, dq] (BF16), a new stage buffer.
static int refiner_heads(ace_dit *d, uint32_t raw, uint32_t heads, uint32_t *out) {
  const uint32_t H = d->c.tower.hidden, dq = H / heads, S = ACE_DIT_REFINER_SLOTS;
  if (scratch(d, out, 2ull * S * H))
    return -1;
  const uint16_t *src = host(raw);
  uint16_t *dst = stage_data(*out);
  if (!src || !dst)
    return FAIL(d, "refiner constants not readable");
  for (uint32_t s = 0; s < S; ++s)
    for (uint32_t h = 0; h < heads; ++h)
      memcpy(dst + ((size_t)h * S + s) * dq, src + (size_t)s * H + (size_t)h * dq, 2ull * dq);
  return 0;
}

static ace_dit *open_with(qd_stage_session *session, const char *dir,
                          const ace_dit_limits *limits, char *error, size_t size) {
  ace_dit *d = calloc(1, sizeof *d);
  if (!d) {
    fail(error, size, "out of memory");
    return NULL;
  }
  if (session) {
    if (qd_stage_session_borrow(session)) {
      fail(error, size, "the stage session is not open");
      free(d);
      return NULL;
    }
    d->session = session;
  }
  d->lim.prompt = limits && limits->prompt ? limits->prompt : ACE_DIT_PROMPT_LIMIT;
  d->lim.lyric = limits && limits->lyric ? limits->lyric : ACE_DIT_LYRIC_LIMIT;
  d->lim.frames = limits && limits->frames ? limits->frames : ACE_DIT_WINDOW;
  d->g.ops = calloc(MAX_OPS, sizeof *d->g.ops);
  d->g.max = MAX_OPS;
  d->g.error = d->error;
  d->g.error_size = sizeof d->error;
  if (!d->g.ops) {
    FAIL(d, "out of memory");
    goto failed;
  }
  if (d->lim.prompt > ACE_DIT_PROMPT_LIMIT || d->lim.lyric > ACE_DIT_LYRIC_LIMIT ||
      d->lim.frames > 16384) {
    FAIL(d, "DiT scratch limits out of range");
    goto failed;
  }
  if (q35_ops_register()) {
    FAIL(d, "cannot register the Qwen3.5 op kernels");
    goto failed;
  }
  if (manifest(d, dir, 1))
    goto failed;
  const ace_dit_config *c = &d->c;
  const ace_tower_config *t = &c->tower, *x = &c->text;
  const uint32_t H = t->hidden;
  // Host-side layouts: proj_out [in, out, 1] -> [out, in]; refiner [heads, 16, dq].
  {
    if (scratch(d, &d->proj_out_t, 2ull * H * H))
      goto failed;
    const uint16_t *src = host(d->proj_out.w);
    uint16_t *dst = stage_data(d->proj_out_t);
    if (!src || !dst) {
      FAIL(d, "proj_out not readable");
      goto failed;
    }
    for (uint32_t i = 0; i < H; ++i)
      for (uint32_t o = 0; o < H; ++o)
        dst[(size_t)o * H + i] = src[(size_t)i * H + o];
  }
  for (uint32_t i = 0; i < t->layers; ++i) {
    dit_layer *l = &d->dit.layers[i];
    if (!l->refiner)
      continue;
    uint32_t heads = l->attention ? t->heads : t->lin_k_heads;
    if (refiner_heads(d, l->rkey_raw, heads, &l->rkey) ||
        refiner_heads(d, l->rvalue_raw, heads, &l->rvalue))
      goto failed;
    const float *s = host(l->rscale_raw);
    if (!s || !isfinite(*s)) {
      FAIL(d, "refiner_scale of layer %u not finite", i);
      goto failed;
    }
    l->rscale = *s;
  }
  // Scratch, sized for the larger of the DiT sequence and the text rows.
  {
    const uint64_t R = (uint64_t)d->lim.prompt + d->lim.lyric + 2 + d->lim.frames;
    const uint64_t Rt = d->lim.prompt > d->lim.lyric ? d->lim.prompt : d->lim.lyric;
    const uint64_t F = d->lim.frames, Tc = (uint64_t)d->lim.prompt + d->lim.lyric + 1;
#define BOTH(e) (2 * max64(R * (uint64_t)(e(t)), Rt * (uint64_t)(e(x))))
#define E_H(c) ((c)->hidden)
#define E_C(c) (2 * (c)->lin_k_heads * (c)->lin_k_dim + (c)->lin_v_heads * (c)->lin_v_dim)
#define E_B1(c) (max64(max64(2ull * (c)->heads * (c)->head_dim, E_C(c)), (c)->intermediate))
#define E_B2(c) (max64(E_C(c), (c)->intermediate))
#define E_B3(c) (max64((c)->intermediate, (uint64_t)(c)->heads * (c)->head_dim))
#define E_Q(c) ((c)->heads * (c)->head_dim)
#define E_KV(c) ((c)->kv_heads * (c)->head_dim)
#define E_V(c) ((c)->lin_v_heads * (c)->lin_v_dim)
#define E_HV(c) ((c)->lin_v_heads)
    if (scratch(d, &d->x0, BOTH(E_H)) || scratch(d, &d->x1, BOTH(E_H)) ||
        scratch(d, &d->xn, BOTH(E_H)) || scratch(d, &d->u, BOTH(E_H)) ||
        scratch(d, &d->big1, BOTH(E_B1)) || scratch(d, &d->big2, BOTH(E_B2)) ||
        scratch(d, &d->big3, BOTH(E_B3)) || scratch(d, &d->qb, BOTH(E_Q)) ||
        scratch(d, &d->kb, BOTH(E_KV)) || scratch(d, &d->vb, BOTH(E_KV)) ||
        scratch(d, &d->kn, BOTH(E_KV)) || scratch(d, &d->att, BOTH(E_Q)) ||
        scratch(d, &d->zb, BOTH(E_V)) || scratch(d, &d->yb, BOTH(E_V)) ||
        scratch(d, &d->gn, BOTH(E_V)) || scratch(d, &d->ab, BOTH(E_HV)) ||
        scratch(d, &d->bb, BOTH(E_HV)) || scratch(d, &d->kc, BOTH(E_KV)) ||
        scratch(d, &d->vc, BOTH(E_KV)) || scratch(d, &d->dummy, 64) ||
        scratch(d, &d->ids, 4 * max64(F, Rt)) || scratch(d, &d->patches, 2 * F * 4 * H) ||
        scratch(d, &d->target_in, 2 * F * LATENT) || scratch(d, &d->src_in, 2 * F * LATENT) ||
        scratch(d, &d->music_e, 2 * F * c->music_width) ||
        scratch(d, &d->music_h, 2 * F * H) || scratch(d, &d->text_cond, 2 * Tc * H) ||
        scratch(d, &d->text_null, 2 * Tc * H) ||
        scratch(d, &d->null_p, 2ull * d->lim.prompt * x->hidden) ||
        scratch(d, &d->null_l, 2ull * d->lim.lyric * x->hidden) ||
        scratch(d, &d->temb_in, 2 * FREQ) || scratch(d, &d->th1, 2ull * H) ||
        scratch(d, &d->th2, 2ull * H) || scratch(d, &d->audio, 2 * F * H) ||
        scratch(d, &d->po, 2 * F * H) || scratch(d, &d->vel, 2 * F * LATENT) ||
        scratch(d, &d->prompt_enc, 2ull * d->lim.prompt * x->hidden) ||
        scratch(d, &d->lyric_enc, 2ull * d->lim.lyric * x->hidden))
      goto failed;
#undef BOTH
  }
  uint32_t kcount = 0;
  const char *const *kernels = q35_ops_kernels(&kcount);
  if (stage_compile_pipelines(kernels, kcount)) {
    FAIL(d, "cannot compile the Qwen3.5 op kernels");
    goto failed;
  }
  return d;
failed:
  fail(error, size, "%s", d->error);
  ace_dit_close(d);
  return NULL;
}

ace_dit *ace_dit_open(const char *dir, const ace_dit_limits *limits, char *error,
                      size_t size) {
  if (qd_stage_session_current()) {
    fail(error, size, "a stage session is open: use ace_dit_open_in_session");
    return NULL;
  }
  return open_with(NULL, dir, limits, error, size);
}

ace_dit *ace_dit_open_in_session(qd_stage_session *s, const char *dir,
                                 const ace_dit_limits *limits, char *error, size_t size) {
  if (!s) {
    fail(error, size, "no stage session");
    return NULL;
  }
  return open_with(s, dir, limits, error, size);
}

void ace_dit_close(ace_dit *d) {
  if (!d)
    return;
  if (d->session)
    qd_stage_session_return(d->session);
  free_wants(d);
  free(d->prompt.layers);
  free(d->lyric.layers);
  free(d->dit.layers);
  free(d->g.ops);
  free(d);
}

const ace_dit_config *ace_dit_get_config(const ace_dit *d) { return &d->c; }
const char *ace_dit_error(const ace_dit *d) { return d->error; }
double ace_dit_gpu_seconds(const ace_dit *d) { return d->gpu_seconds; }
uint64_t ace_dit_device_bytes(const ace_dit *d) { return d->device_bytes; }

// ---- Graphs ----------------------------------------------------------------------

static int submit(ace_dit *d) {
  q35_graph *g = &d->g;
  if (g->failed) {
    g->failed = 0;
    g->count = 0;
    return d->error[0] ? -1 : FAIL(d, "graph recording failed");
  }
  if (!g->count)
    return 0;
  uint8_t *plan = malloc(g->count);
  if (!plan || qd_plan_ops(g->ops, g->count, plan)) {
    free(plan);
    g->count = 0;
    return FAIL(d, "cannot plan barriers");
  }
  uint32_t begin = stage_op_count();
  int st = 0;
  for (uint32_t i = 0; i < g->count && !st; ++i) {
    const qd_op *o = &g->ops[i];
    const qd_signature *sig = qd_lookup(o->kernel);
    if (!sig || sig->count != o->count) {
      st = FAIL(d, "unknown kernel %s", o->kernel);
      break;
    }
    uint32_t reads = ((1u << o->count) - 1u) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params, o->groups[0],
                                o->groups[1], o->groups[2], o->width, reads) < 0)
      st = FAIL(d, "cannot encode %s", o->kernel);
  }
  double wall = st ? -1 : stage_run_mask(begin, begin + g->count, plan);
  stage_truncate_ops(begin);
  free(plan);
  g->count = 0;
  if (st)
    return -1;
  if (wall < 0)
    return FAIL(d, "Metal dispatch failed");
  d->gpu_seconds += stage_gpu_seconds();
  return 0;
}

void ace_dit_fast(ace_dit *d, int enabled) {
  d->fast_projections = enabled;
}

// Wide tiles use BF16 tensor products and a different summation order.
// Keep the reference reduction for small projections and by default.
static void dit_linear(ace_dit *d, uint32_t x, uint32_t w, uint32_t y,
                       uint32_t k, uint32_t n, uint32_t rows) {
  if (d->fast_projections && rows >= 32 && n % 64 == 0 && k % 64 == 0) {
    uint32_t buffers[] = {x, w, y}, params[] = {k, n, rows};
    q35_emit(&d->g, "projection_wide", buffers, 3, params, 3,
             n / 64, (rows + 63) / 64, 1, 128);
  } else {
    q35_op_linear(&d->g, x, w, y, k, n, rows);
  }
}

// Attention mixer of layer l over rows rows of xn into u.
static void attention(ace_dit *d, const ace_tower_config *c, const dit_layer *l, uint32_t rows,
                      int bidirectional, uint32_t audio_start, uint32_t audio_rows) {
  q35_graph *g = &d->g;
  const uint32_t H = c->hidden, D = c->head_dim, nh = c->heads, nkv = c->kv_heads;
  dit_linear(d, d->xn, l->q, d->big1, H, 2 * nh * D, rows);
  dit_linear(d, d->xn, l->k, d->kb, H, nkv * D, rows);
  dit_linear(d, d->xn, l->v, d->vb, H, nkv * D, rows);
  q35_op_rmsnorm_f32(g, d->big1, l->q_norm, d->qb, D, c->eps, rows * nh, nh, 2 * nh * D,
                     2 * D, nh * D, D);
  q35_op_rmsnorm_f32(g, d->kb, l->k_norm, d->kn, D, c->eps, rows * nkv, nkv, nkv * D, D,
                     nkv * D, D);
  q35_op_rope(g, d->qb, nh, D, nh * D, c->rot, 0, c->theta, rows);
  q35_op_rope(g, d->kn, nkv, D, nkv * D, c->rot, 0, c->theta, rows);
  q35_op_kv_append(g, d->kn, d->vb, d->kc, d->vc, 0, rows, nkv, D, rows);
  q35_op_attention(g, d->qb, d->kc, d->vc, d->att, 0, rows, rows, nh, nkv, D,
                   (float)pow((double)D, -0.5), bidirectional ? rows : 0);
  q35_op_gate_mul(g, d->att, d->big1, d->big3, nh * D, D, 2 * nh * D, 2 * D, D, rows);
  dit_linear(d, d->big3, l->o, d->u, nh * D, H, rows);
  if (l->refiner)
    q35_op_refiner(g, d->qb, l->rkey, l->rvalue, d->u, audio_rows, nh, ACE_DIT_REFINER_SLOTS,
                   D, nh * D, audio_start * nh * D, H, audio_start * H, l->rscale);
}

// GatedDeltaNet mixer (upstream _gdn) of layer l, forward or reversed scan.
static void gdn(ace_dit *d, const ace_tower_config *c, const dit_layer *l, uint32_t rows,
                int reverse, uint32_t audio_start, uint32_t audio_rows) {
  q35_graph *g = &d->g;
  const uint32_t H = c->hidden, Hk = c->lin_k_heads, Hv = c->lin_v_heads;
  const uint32_t Dk = c->lin_k_dim, Dv = c->lin_v_dim, C = 2 * Hk * Dk + Hv * Dv;
  dit_linear(d, d->xn, l->qkv, d->big1, H, C, rows);
  dit_linear(d, d->xn, l->z, d->zb, H, Hv * Dv, rows);
  dit_linear(d, d->xn, l->b, d->bb, H, Hv, rows);
  dit_linear(d, d->xn, l->a, d->ab, H, Hv, rows);
  q35_op_conv_silu_dir(g, d->big1, l->conv, d->big2, rows, C, c->conv_kernel, C, reverse);
  q35_op_gdn_scan(g, d->big2, d->ab, d->bb, l->a_log, l->dt_bias, d->yb, rows, Hk, Hv, Dk, Dv,
                  C, 1e-6f, reverse);
  q35_op_gated_rmsnorm(g, d->yb, d->zb, l->gdn_norm, d->gn, Dv, c->eps, Hv, Hv * Dv, rows);
  dit_linear(d, d->gn, l->out, d->u, Hv * Dv, H, rows);
  // The refiner reads the post-convolution query before its L2 normalization.
  if (l->refiner)
    q35_op_refiner(g, d->big2, l->rkey, l->rvalue, d->u, audio_rows, Hk, ACE_DIT_REFINER_SLOTS,
                   Dk, C, audio_start * C, H, audio_start * H, l->rscale);
}

// Layers [first, last) of a tower over rows rows of x0 (BF16 [rows, hidden]);
// with last == layers the final normalized hidden states end in xn.
// bidirectional: the DiT (bidirectional attention, reversed scans on odd GDN
// layers, refiner on audio rows). taps (tests; 0 for none) receives the input
// residual and the residual after each layer, rows x hidden apiece.
static void tower_range(ace_dit *d, const dit_tower *t, uint32_t rows, int bidirectional,
                        uint32_t audio_start, uint32_t audio_rows, uint32_t first,
                        uint32_t last, uint32_t taps) {
  q35_graph *g = &d->g;
  const ace_tower_config *c = &t->c;
  const uint32_t H = c->hidden, I = c->intermediate;
  uint32_t cur = d->x0, next = d->x1;
  q35_op_rmsnorm_f32(g, cur, t->layers[first].in_norm, d->xn, H, c->eps, rows, 1, H, 0, H, 0);
  if (taps)
    q35_op_copy(g, cur, taps, rows * H, 0, 0);
  for (uint32_t i = first; i < last; ++i) {
    const dit_layer *l = &t->layers[i];
    if (l->attention)
      attention(d, c, l, rows, bidirectional, audio_start, audio_rows);
    else
      gdn(d, c, l, rows, bidirectional && i % 2 == 1, audio_start, audio_rows);
    q35_op_add_rmsnorm_f32(g, cur, d->u, l->post_norm, next, d->xn, H, c->eps, rows);
    uint32_t swap = cur;
    cur = next, next = swap;
    dit_linear(d, d->xn, l->gate, d->big1, H, I, rows);
    dit_linear(d, d->xn, l->up, d->big2, H, I, rows);
    q35_op_swiglu(g, d->big1, d->big2, d->big3, rows * I);
    dit_linear(d, d->big3, l->down, d->u, I, H, rows);
    uint32_t w = i + 1 < c->layers ? t->layers[i + 1].in_norm : t->norm;
    q35_op_add_rmsnorm_f32(g, cur, d->u, w, next, d->xn, H, c->eps, rows);
    swap = cur;
    cur = next, next = swap;
    if (taps)
      q35_op_copy(g, cur, taps, rows * H, 0, (i - first + 1) * rows * H);
  }
}

static void tower(ace_dit *d, const dit_tower *t, uint32_t rows, int bidirectional,
                  uint32_t audio_start, uint32_t audio_rows) {
  tower_range(d, t, rows, bidirectional, audio_start, audio_rows, 0, t->c.layers, 0);
}

// ---- Text conditions -------------------------------------------------------------

static int encode(ace_dit *d, const dit_tower *t, const uint32_t *ids, uint32_t n,
                  uint32_t out) {
  for (uint32_t i = 0; i < n; ++i)
    if (ids[i] >= d->c.vocab)
      return FAIL(d, "text ID %u outside the vocabulary (%u)", ids[i], d->c.vocab);
  memcpy(stage_data(d->ids), ids, (size_t)n * sizeof *ids);
  q35_op_embed(&d->g, d->ids, t->embed, d->x0, t->c.hidden, n);
  tower(d, t, n, 0, 0, 0);
  q35_op_copy(&d->g, d->xn, out, n * t->c.hidden, 0, 0);
  return submit(d);
}

// text rows [P + L + 1, H]: prompt_proj(prompt), lyric_proj(lyric), null vocal token.
static void text_rows(ace_dit *d, uint32_t prompt, uint32_t lyric, uint32_t out) {
  q35_graph *g = &d->g;
  const uint32_t H = d->c.tower.hidden, T = d->c.text.hidden, P = d->P, L = d->L;
  q35_op_linear_bias_range(g, prompt, d->prompt_proj.w, d->prompt_proj.b, out, T, H, P, H, 0);
  q35_op_linear_bias_range(g, lyric, d->lyric_proj.w, d->lyric_proj.b, out, T, H, L, H, P * H);
  memcpy((uint16_t *)stage_data(out) + (size_t)(P + L) * H, host(d->null_token), 2ull * H);
}

int ace_dit_set_condition(ace_dit *d, const uint32_t *caption, uint32_t captions,
                          const uint32_t *lyric, uint32_t lyrics) {
  d->error[0] = 0;
  d->have_condition = 0;
  if (!captions || !lyrics || captions > d->lim.prompt || lyrics > d->lim.lyric)
    return FAIL(d, "caption (1-%u) or lyric (1-%u) ID count out of range", d->lim.prompt,
                d->lim.lyric);
  d->P = captions, d->L = lyrics;
  if (encode(d, &d->prompt, caption, captions, d->prompt_enc) ||
      encode(d, &d->lyric, lyric, lyrics, d->lyric_enc))
    return -1;
  const uint32_t T = d->c.text.hidden;
  uint16_t *np = stage_data(d->null_p), *nl = stage_data(d->null_l);
  for (uint32_t r = 0; r < captions; ++r)
    memcpy(np + (size_t)r * T, host(d->prompt_null), 2ull * T);
  for (uint32_t r = 0; r < lyrics; ++r)
    memcpy(nl + (size_t)r * T, host(d->lyric_null), 2ull * T);
  text_rows(d, d->prompt_enc, d->lyric_enc, d->text_cond);
  text_rows(d, d->null_p, d->null_l, d->text_null);
  if (submit(d))
    return -1;
  d->have_condition = 1;
  return 0;
}

static float bf16_float(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

int ace_dit_condition(const ace_dit *d, int lyric, float *out, uint32_t *rows) {
  if (!d->have_condition)
    return -1;
  const uint32_t n = lyric ? d->L : d->P, T = d->c.text.hidden;
  const uint16_t *src = stage_data(lyric ? d->lyric_enc : d->prompt_enc);
  for (size_t i = 0; i < (size_t)n * T; ++i)
    out[i] = bf16_float(src[i]);
  *rows = n;
  return 0;
}

// ---- Window ----------------------------------------------------------------------

int ace_dit_prepare(ace_dit *d, const uint32_t *codes, uint32_t frames, uint32_t valid) {
  d->error[0] = 0;
  d->have_window = 0;
  const ace_dit_config *c = &d->c;
  const uint32_t H = c->tower.hidden, W = 4 * H;
  if (!frames || frames > d->lim.frames || valid > frames)
    return FAIL(d, "window of %u frames (1 to %u)", frames, d->lim.frames);
  for (uint32_t i = 0; i < frames; ++i)
    if (codes[i] >= c->music_codes)
      return FAIL(d, "music code %u outside 0..%u", codes[i], c->music_codes - 1);
  memcpy(stage_data(d->ids), codes, (size_t)frames * sizeof *codes);
  // Source rows: silence_latents tiled (F32 -> BF16); mask and time-mark
  // columns copied from their tables. Marks: frame p % 5 == 0 -> p / 5 + 1
  // (clamped to the table, as the PyTorch path does), else 0.
  const float *silence = host(d->silence);
  const uint16_t *mask = host(d->mask_embed), *marks = host(d->time_embed);
  uint16_t *src = stage_data(d->src_in), *patch = stage_data(d->patches);
  for (uint32_t r = 0; r < frames; ++r) {
    const float *s = silence + (size_t)(r % c->silence_rows) * LATENT;
    for (uint32_t k = 0; k < LATENT; ++k)
      src[(size_t)r * LATENT + k] = q35_bf16_bits(s[k]);
    uint32_t m = r % 5 ? 0 : r / 5 + 1;
    if (m >= c->time_rows)
      m = c->time_rows - 1;
    memcpy(patch + (size_t)r * W + 2 * H, mask + (size_t)(r < valid) * H, 2ull * H);
    memcpy(patch + (size_t)r * W + 3 * H, marks + (size_t)m * H, 2ull * H);
  }
  q35_graph *g = &d->g;
  q35_op_linear_bias_range(g, d->src_in, d->src.w, d->src.b, d->patches, LATENT, H, frames, W, H);
  q35_op_embed(g, d->ids, d->music_embed, d->music_e, c->music_width, frames);
  dit_linear(d, d->music_e, d->music_proj, d->music_h, c->music_width, H, frames);
  if (submit(d))
    return -1;
  d->F = frames;
  d->have_window = 1;
  return 0;
}

// Records the DiT input sequence for state x at time t into x0 (not submitted).
static void assemble(ace_dit *d, const float *x, float t, int uncond) {
  const ace_dit_config *c = &d->c;
  const uint32_t H = c->tower.hidden, W = 4 * H, F = d->F;
  const uint32_t text = d->P + d->L + 1, start = text + 1;
  uint16_t *target = stage_data(d->target_in), *temb = stage_data(d->temb_in);
  for (size_t i = 0; i < (size_t)F * LATENT; ++i)
    target[i] = q35_bf16_bits(x[i]);
  // e = [cos(t f), sin(t f)], f_i = exp(-ln(10000) * i / 128), F32 like MLX.
  const float ln = (float)-log(10000.0);
  for (uint32_t i = 0; i < FREQ / 2; ++i) {
    float f = expf(ln * (float)i / (float)(FREQ / 2));
    float theta = t * f;
    temb[i] = q35_bf16_bits(cosf(theta));
    temb[FREQ / 2 + i] = q35_bf16_bits(sinf(theta));
  }
  q35_graph *g = &d->g;
  q35_op_linear_bias_range(g, d->target_in, d->target.w, d->target.b, d->patches, LATENT, H, F, W, 0);
  q35_op_copy(g, uncond ? d->text_null : d->text_cond, d->x0, text * H, 0, 0);
  q35_op_linear_bias_range(g, d->temb_in, d->t0.w, d->t0.b, d->th1, FREQ, H, 1, H, 0);
  q35_op_silu(g, d->th1, d->th2, H);
  q35_op_linear_bias_range(g, d->th2, d->t2.w, d->t2.b, d->x0, H, H, 1, H, text * H);
  q35_op_linear_bias_range(g, d->patches, d->proj_in.w, d->proj_in.b, d->x0, W, H, F, H, start * H);
  q35_op_bias_add(g, d->x0, 0, d->music_h, d->dummy, H, H, start * H, H, F);
}

int ace_dit_forward(ace_dit *d, const float *x, float t, int uncond, float *velocity) {
  if (!d->have_condition || !d->have_window)
    return FAIL(d, "forward needs a condition and a prepared window");
  const ace_dit_config *c = &d->c;
  const uint32_t H = c->tower.hidden, F = d->F;
  const uint32_t start = d->P + d->L + 2, S = start + F;
  q35_graph *g = &d->g;
  assemble(d, x, t, uncond);
  tower(d, &d->dit, S, 1, start, F);
  q35_op_copy(g, d->xn, d->audio, F * H, start * H, 0);
  q35_op_linear_bias_range(g, d->audio, d->proj_out_t, d->proj_out.b, d->po, H, H, F, H, 0);
  q35_op_linear_bias_range(g, d->po, d->flow.w, d->flow.b, d->vel, H, LATENT, F, LATENT, 0);
  if (submit(d))
    return -1;
  const uint16_t *v = stage_data(d->vel);
  for (size_t i = 0; i < (size_t)F * LATENT; ++i)
    velocity[i] = bf16_float(v[i]);
  return 0;
}

uint32_t ace_dit_sequence_rows(const ace_dit *d) {
  return d->have_condition && d->have_window ? d->P + d->L + 2 + d->F : 0;
}

int ace_dit_debug_tower(ace_dit *d, const float *x, float t, int uncond, const float *h,
                        uint32_t first, uint32_t last, float *out) {
  if (!d->have_condition || !d->have_window)
    return FAIL(d, "debug tower needs a condition and a prepared window");
  const uint32_t H = d->c.tower.hidden, start = d->P + d->L + 2, S = start + d->F;
  if (first >= last || last > d->c.tower.layers || (!h && first))
    return FAIL(d, "debug tower: invalid layer range %u-%u", first, last);
  if (!d->taps) {
    const uint64_t rows = (uint64_t)d->lim.prompt + d->lim.lyric + 2 + d->lim.frames;
    if (scratch(d, &d->taps, 2ull * (d->c.tower.layers + 1) * rows * H))
      return -1;
  }
  if (h) {
    uint16_t *dst = stage_data(d->x0);
    for (size_t i = 0; i < (size_t)S * H; ++i)
      dst[i] = q35_bf16_bits(h[i]);
  } else {
    assemble(d, x, t, uncond);
  }
  tower_range(d, &d->dit, S, 1, start, d->F, first, last, d->taps);
  if (submit(d))
    return -1;
  const uint16_t *v = stage_data(d->taps);
  for (size_t i = 0; i < (size_t)(last - first + 1) * S * H; ++i)
    out[i] = bf16_float(v[i]);
  return 0;
}

// ---- Sampler ---------------------------------------------------------------------

int ace_dit_grid(double *grid, uint32_t steps, float shift) {
  if (!grid || !steps || steps == UINT32_MAX || !isfinite(shift) || shift <= 0)
    return -1;
  for (uint32_t i = 0; i <= steps; ++i) {
    // mx.linspace(1, 0, n) on the CPU: fl(fl(i * (0 - 1)) / (n - 1)) + 1.
    float u = -(float)i / (float)steps + 1.0f;
    float t = shift * u / (1.0f + (shift - 1.0f) * u);
    if (!isfinite(t) || (i && grid[i - 1] <= t))
      return -1;
    grid[i] = (double)t;
  }
  return 0;
}

typedef struct {
  ace_dit *d;
  const ace_dit_window *w;
  uint32_t rows, locked;
  const float *noise;
  float *x, *pred, *uncond, *momentum, *mask;
  int have_momentum;
} velocity_ctx;

static int velocity(void *context, void *dst, const void *state, double time, size_t step,
                    bool midpoint) {
  velocity_ctx *v = context;
  ace_dit *d = v->d;
  const ace_dit_window *w = v->w;
  const size_t n = (size_t)v->rows * LATENT;
  memcpy(v->x, state, n * sizeof *v->x);
  if (v->locked) {
    // (1 - time) * reference[:locked] + time * noise[:locked], F32.
    const float a = (float)(1 - time), b = (float)time;
    for (size_t i = 0; i < (size_t)v->locked * LATENT; ++i)
      v->x[i] = a * w->reference[i] + b * v->noise[i];
  }
  const float t = (float)time;
  float *out = dst;
  if (ace_dit_forward(d, v->x, t, 0, v->pred) ||
      (w->trace && w->trace(w->trace_context, v->x, t, v->pred, v->rows, 0)))
    return -1;
  const ace_dit_config *c = &d->c;
  if (!qf_guidance_active(step, w->steps, c->interval_start, c->interval_end, w->cfg_scale)) {
    for (size_t i = 0; i < n; ++i)
      out[i] = v->pred[i] * v->mask[i / LATENT];
    return 0;
  }
  if (ace_dit_forward(d, v->x, t, 1, v->uncond) ||
      (w->trace && w->trace(w->trace_context, v->x, t, v->uncond, v->rows, 1)))
    return -1;
  if (c->guidance_cfg) {
    qf_cfg(out, v->pred, v->uncond, v->mask, v->rows, LATENT, w->cfg_scale);
  } else {
    qf_apg(out, midpoint ? NULL : v->momentum, v->pred, v->uncond,
           v->have_momentum ? v->momentum : NULL, v->mask, v->rows, LATENT, c->apg_momentum,
           c->apg_eta, c->apg_threshold, w->cfg_scale);
    if (!midpoint)
      v->have_momentum = 1;
  }
  return 0;
}

int ace_dit_generate(ace_dit *d, const ace_dit_window *w, float *latent) {
  const ace_dit_config *c = &d->c;
  const uint32_t frames = w->frames, R = w->reference_frames;
  if (!d->have_condition)
    return FAIL(d, "no text condition");
  if (!frames || frames > d->lim.frames || !w->codes || !latent || R >= frames || w->redo > R || (R && !w->reference) || !w->noise ||
      !w->steps || w->steps > 1000 || !isfinite(w->cfg_scale) || w->cfg_scale < 1)
    return FAIL(d, "invalid DiT window");
  if (!w->full_context && frames > ACE_DIT_WINDOW)
    return FAIL(d, "a streaming window holds at most %u frames", ACE_DIT_WINDOW);
  // Whole-song mode: an odd length gets one more row holding silence, the
  // final code repeated and mask id 0; it takes part in attention.
  const uint32_t rows = w->full_context ? frames + frames % 2 : frames;
  uint32_t *codes = malloc(rows * sizeof *codes);
  double *grid = malloc((w->steps + 1) * sizeof *grid);
  const size_t n = (size_t)rows * LATENT;
  float *buf = malloc((n * 10 + rows) * sizeof *buf);
  int status = -1;
  if (!codes || !grid || !buf) {
    FAIL(d, "out of memory");
    goto done;
  }
  memcpy(codes, w->codes, frames * sizeof *codes);
  for (uint32_t i = frames; i < rows; ++i)
    codes[i] = w->codes[frames - 1];
  if (ace_dit_prepare(d, codes, rows, frames))
    goto done;
  if (w->grid)
    memcpy(grid, w->grid, (w->steps + 1) * sizeof *grid);
  else if (ace_dit_grid(grid, w->steps, c->shift)) {
    FAIL(d, "invalid shift");
    goto done;
  }
  float *state = buf;
  void *scratch[5];
  for (int i = 0; i < 5; ++i)
    scratch[i] = buf + (size_t)(1 + i) * n;
  velocity_ctx v = {.d = d, .w = w, .rows = rows, .locked = R - w->redo,
                    .noise = w->noise, .x = buf + 6 * n, .pred = buf + 7 * n,
                    .uncond = buf + 8 * n, .momentum = buf + 9 * n, .mask = buf + 10 * n};
  memcpy(state, w->noise, (size_t)frames * LATENT * sizeof *state);
  const float *silence = host(d->silence);
  for (uint32_t r = frames; r < rows; ++r)
    memcpy(state + (size_t)r * LATENT,
           silence + (size_t)(r % c->silence_rows) * LATENT, LATENT * sizeof *state);
  for (uint32_t r = 0; r < rows; ++r)
    v.mask[r] = r < frames ? 1.0f : 0.0f;
  int rc = qf_solve(w->euler ? QF_EULER : QF_AB3, grid, w->steps, n, state,
                    scratch, velocity, &v, NULL, NULL);
  if (rc) {
    if (!d->error[0])
      FAIL(d, "flow solver failed");
    goto done;
  }
  // [reference[:locked] ; blend ; x[R:frames]], blend = linspace(0, 1, redo).
  const uint32_t locked = R - w->redo;
  if (locked)
    memmove(latent, w->reference, (size_t)locked * LATENT * sizeof *latent);
  for (uint32_t r = locked; r < R; ++r) {
    uint32_t i = r - locked;
    float b = w->redo > 1 ? (float)i / (float)(w->redo - 1) : 0.0f;
    for (uint32_t k = 0; k < LATENT; ++k) {
      size_t j = (size_t)r * LATENT + k;
      latent[j] = w->reference[j] * (1.0f - b) + state[j] * b;
    }
  }
  memcpy(latent + (size_t)R * LATENT, state + (size_t)R * LATENT,
         (size_t)(frames - R) * LATENT * sizeof *latent);
  status = 0;
done:
  free(codes);
  free(grid);
  free(buf);
  return status;
}
