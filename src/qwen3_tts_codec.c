// Qwen3-TTS 12 Hz codec decoder on the CPU (docs/qwen3-tts.md, "How it
// generates", step 5): codebook lookup, causal pre-convolution, the 8-layer
// sliding-window transformer, two ConvNeXt upsamplers and the Snake vocoder.
//
// Activations are time-major rows ([time][channels]) so a causal convolution
// is one sgemm per kernel tap over rows shifted by tap x dilation, and a
// transposed convolution with stride s is a single sgemm whose output rows
// are already the interleaved samples. Every causal layer keeps its last
// dilation x (kernel - 1) input rows and the transformer keeps a key/value
// window, so decoding in blocks of QT_CODEC_BLOCK frames reproduces a single
// pass over the whole utterance while scratch stays fixed.
#include "qwen3_tts_cpu.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, format);
    vsnprintf(error, size, format, ap);
    va_end(ap);
  }
  return -1;
}

enum { UNITS = 3, MAX_HEADS = 64 };
static const uint32_t unit_dilation[UNITS] = {1, 3, 9};

// A causal 1-D convolution: w is [kernel][out][in], hist = dilation *
// (kernel - 1) remembered input rows.
typedef struct {
  uint32_t in, out, kernel, dilation, hist;
  float *w, *b, *state;
} cconv;

// A transposed convolution with stride s and kernel s or 2s, cut to s
// output rows per input row: lo/hi are [s * out][in] (taps j and j + s).
typedef struct {
  uint32_t in, out, stride;
  float *lo, *hi, *b, *state; // b tiled s times; state: previous input row
} tconv;

typedef struct {
  float *a, *ib; // exp(alpha), 1 / (exp(beta) + 1e-9)
  uint32_t channels;
} snake;

typedef struct {
  snake act1, act2;
  cconv conv1, conv2;
} unit;

typedef struct {
  snake act;
  tconv up;
  unit units[UNITS];
} vblock;

typedef struct {
  tconv up;
  float *dw, *dw_b, *dw_state; // depthwise causal kernel 7: dw [7][C]
  float *norm_w, *norm_b, *gamma;
  float *pw1, *pw1_b, *pw2, *pw2_b; // [4C][C], [C][4C]
} convnext;

typedef struct {
  float *attn_norm, *q, *k, *v, *o, *attn_scale;
  float *mlp_norm, *gate, *up, *down, *mlp_scale;
  float *kc, *vc; // [cap][heads * head_dim], rotated keys and values
} layer;

struct qt_codec {
  qt_config c;
  uint32_t groups, half, attn, cap, cached, pos;
  uint64_t weight_bytes, scratch_bytes;
  struct {
    void *p;
    size_t n;
  } *allocs;  // every allocation made by qt_codec_open, for qt_codec_pin
  size_t nallocs, capallocs;
  int pinned;
  float *codebooks; // [groups][codebook_size][half], embedding_sum / usage
  float *proj_first, *proj_rest; // [codebook_dim][half]
  cconv pre;
  float *in_proj, *in_b, *out_proj, *out_b, *final_norm;
  layer layers[QT_MAX_LAYERS];
  convnext up[QT_MAX_RATES];
  cconv first;
  vblock blocks[QT_MAX_RATES];
  snake tail_act;
  cconv tail;
  double *inv_freq;
  // Scratch, sized for QT_CODEC_BLOCK frames.
  float *s[4];
  size_t s_len;
  float *t_x, *t_h, *t_q, *t_k, *t_v, *t_a, *t_g, *t_u, *t_scores;
};

// ---- Weights ---------------------------------------------------------------

static void *track(qt_codec *c, void *p, size_t n) {
  if (!p)
    return NULL;
  if (c->nallocs == c->capallocs) {
    size_t cap = c->capallocs ? 2 * c->capallocs : 256;
    void *grown = realloc(c->allocs, cap * sizeof *c->allocs);
    if (!grown) {
      free(p);
      return NULL;
    }
    c->allocs = grown, c->capallocs = cap;
  }
  c->allocs[c->nallocs].p = p, c->allocs[c->nallocs].n = n;
  ++c->nallocs;
  return p;
}

static void *cmalloc(qt_codec *c, size_t n) { return track(c, malloc(n), n); }
static void *ccalloc(qt_codec *c, size_t n, size_t s) { return track(c, calloc(n, s), n * s); }

// Page-aligned span of one allocation.
static void span(const void *p, size_t n, void **start, size_t *len) {
  uintptr_t page = (uintptr_t)getpagesize(), a = (uintptr_t)p & ~(page - 1);
  uintptr_t b = ((uintptr_t)p + n + page - 1) & ~(page - 1);
  *start = (void *)a, *len = b - a;
}

int qt_codec_pin(qt_codec *c) {
  int rc = 0;
  for (size_t i = 0; i < c->nallocs; ++i) {
    void *start;
    size_t len;
    span(c->allocs[i].p, c->allocs[i].n, &start, &len);
    if (mlock(start, len)) {
      for (size_t j = 0; j < i; ++j) {
        span(c->allocs[j].p, c->allocs[j].n, &start, &len);
        munlock(start, len);
      }
      return -1;
    }
  }
  c->pinned = 1;
  return rc;
}

static const float *tensor(const qt_weights *w, int *bad, const char *fmt, ...) {
  char name[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  const float *p = qt_tensor(w, name, NULL);
  if (!p)
    *bad = 1;
  return p;
}

static float *copy(qt_codec *c, int *bad, const float *src, size_t n) {
  float *p = src ? cmalloc(c, n * sizeof *p) : NULL;
  if (!p) {
    *bad = 1;
    return NULL;
  }
  memcpy(p, src, n * sizeof *p);
  c->weight_bytes += n * sizeof *p;
  return p;
}

static void load_cconv(qt_codec *c, int *bad, cconv *v, const qt_weights *w, uint32_t in,
                       uint32_t out, uint32_t kernel, uint32_t dilation, const char *name) {
  const float *wt = tensor(w, bad, "%s.weight", name), *bt = tensor(w, bad, "%s.bias", name);
  *v = (cconv){in, out, kernel, dilation, dilation * (kernel - 1), NULL, NULL, NULL};
  v->w = cmalloc(c, (size_t)in * out * kernel * sizeof(float));
  v->b = copy(c, bad, bt, out);
  v->state = ccalloc(c, (size_t)(v->hist ? v->hist : 1) * in, sizeof(float));
  if (!v->w || !v->state || !wt) {
    *bad = 1;
    return;
  }
  c->weight_bytes += (size_t)in * out * kernel * sizeof(float);
  for (uint32_t o = 0; o < out; ++o)
    for (uint32_t i = 0; i < in; ++i)
      for (uint32_t k = 0; k < kernel; ++k)
        v->w[((size_t)k * out + o) * in + i] = wt[((size_t)o * in + i) * kernel + k];
}

// ConvTranspose1d weight [in][out][kernel], kernel == stride or 2 * stride.
static void load_tconv(qt_codec *c, int *bad, tconv *v, const qt_weights *w, uint32_t in,
                       uint32_t out, uint32_t stride, uint32_t kernel, const char *name) {
  const float *wt = tensor(w, bad, "%s.weight", name), *bt = tensor(w, bad, "%s.bias", name);
  *v = (tconv){in, out, stride, NULL, NULL, NULL, NULL};
  size_t n = (size_t)stride * out * in;
  v->lo = cmalloc(c, n * sizeof(float));
  v->hi = kernel > stride ? cmalloc(c, n * sizeof(float)) : NULL;
  v->b = cmalloc(c, (size_t)stride * out * sizeof(float));
  v->state = kernel > stride ? ccalloc(c, in, sizeof(float)) : NULL;
  if (!wt || !bt || !v->lo || !v->b || (kernel > stride && (!v->hi || !v->state))) {
    *bad = 1;
    return;
  }
  c->weight_bytes += (n * (kernel > stride ? 2 : 1) + (size_t)stride * out) * sizeof(float);
  for (uint32_t j = 0; j < stride; ++j)
    for (uint32_t o = 0; o < out; ++o) {
      v->b[(size_t)j * out + o] = bt[o];
      for (uint32_t i = 0; i < in; ++i) {
        const float *src = wt + ((size_t)i * out + o) * kernel;
        v->lo[((size_t)j * out + o) * in + i] = src[j];
        if (v->hi)
          v->hi[((size_t)j * out + o) * in + i] = src[j + stride];
      }
    }
}

static void load_snake(qt_codec *c, int *bad, snake *s, const qt_weights *w, uint32_t channels,
                       const char *name) {
  const float *a = tensor(w, bad, "%s.alpha", name), *b = tensor(w, bad, "%s.beta", name);
  s->channels = channels;
  s->a = cmalloc(c, channels * sizeof(float));
  s->ib = cmalloc(c, channels * sizeof(float));
  if (!a || !b || !s->a || !s->ib) {
    *bad = 1;
    return;
  }
  c->weight_bytes += 2ull * channels * sizeof(float);
  for (uint32_t i = 0; i < channels; ++i) {
    s->a[i] = expf(a[i]);
    s->ib[i] = 1.f / (expf(b[i]) + 1e-9f);
  }
}

static void free_cconv(cconv *v) { free(v->w), free(v->b), free(v->state); }
static void free_tconv(tconv *v) { free(v->lo), free(v->hi), free(v->b), free(v->state); }
static void free_snake(snake *s) { free(s->a), free(s->ib); }

void qt_codec_close(qt_codec *c) {
  if (!c)
    return;
  for (size_t i = 0; c->pinned && i < c->nallocs; ++i) {
    void *start;
    size_t len;
    span(c->allocs[i].p, c->allocs[i].n, &start, &len);
    munlock(start, len);
  }
  free(c->allocs);
  free(c->codebooks), free(c->proj_first), free(c->proj_rest);
  free_cconv(&c->pre);
  free(c->in_proj), free(c->in_b), free(c->out_proj), free(c->out_b), free(c->final_norm);
  for (uint32_t i = 0; i < QT_MAX_LAYERS; ++i) {
    layer *l = &c->layers[i];
    free(l->attn_norm), free(l->q), free(l->k), free(l->v), free(l->o), free(l->attn_scale);
    free(l->mlp_norm), free(l->gate), free(l->up), free(l->down), free(l->mlp_scale);
    free(l->kc), free(l->vc);
  }
  for (uint32_t i = 0; i < QT_MAX_RATES; ++i) {
    convnext *u = &c->up[i];
    free_tconv(&u->up);
    free(u->dw), free(u->dw_b), free(u->dw_state), free(u->norm_w), free(u->norm_b), free(u->gamma);
    free(u->pw1), free(u->pw1_b), free(u->pw2), free(u->pw2_b);
    vblock *b = &c->blocks[i];
    free_snake(&b->act), free_tconv(&b->up);
    for (int r = 0; r < UNITS; ++r) {
      free_snake(&b->units[r].act1), free_snake(&b->units[r].act2);
      free_cconv(&b->units[r].conv1), free_cconv(&b->units[r].conv2);
    }
  }
  free_cconv(&c->first), free_snake(&c->tail_act), free_cconv(&c->tail);
  free(c->inv_freq);
  for (int i = 0; i < 4; ++i)
    free(c->s[i]);
  free(c->t_x), free(c->t_h), free(c->t_q), free(c->t_k), free(c->t_v), free(c->t_a), free(c->t_g),
      free(c->t_u), free(c->t_scores);
  free(c);
}

qt_codec *qt_codec_open(const qt_weights *w, char *error, size_t size) {
  const qt_config *cfg = qt_weights_config(w);
  const qt_stack *T = &cfg->codec;
  if (T->layers > QT_MAX_LAYERS || T->heads > MAX_HEADS || T->heads != T->kv_heads ||
      cfg->rate_count > QT_MAX_RATES || cfg->ratio_count > QT_MAX_RATES || cfg->groups < 2 ||
      cfg->quantizers != cfg->groups) {
    fail(error, size, "unsupported codec decoder layout");
    return NULL;
  }
  qt_codec *c = calloc(1, sizeof *c);
  if (!c) {
    fail(error, size, "out of memory");
    return NULL;
  }
  c->c = *cfg;
  int bad = 0;
  char name[160];
  const uint32_t half = cfg->codebook_dim / 2, cb = cfg->codebook_size, lat = cfg->latent;
  const uint32_t hid = T->hidden, attn = T->heads * T->head_dim, inter = T->intermediate;
  c->groups = cfg->groups, c->half = half, c->attn = attn;
  c->codebooks = cmalloc(c, (size_t)c->groups * cb * half * sizeof(float));
  if (!c->codebooks)
    bad = 1;
  else
    c->weight_bytes += (size_t)c->groups * cb * half * sizeof(float);
  for (uint32_t g = 0; !bad && g < c->groups; ++g) {
    const char *q = g ? "rvq_rest" : "rvq_first";
    uint32_t j = g ? g - 1 : 0;
    const float *sum = tensor(w, &bad, "decoder.quantizer.%s.vq.layers.%u._codebook.embedding_sum", q, j);
    const float *use = tensor(w, &bad, "decoder.quantizer.%s.vq.layers.%u._codebook.cluster_usage", q, j);
    if (bad)
      break;
    float *dst = c->codebooks + (size_t)g * cb * half;
    for (uint32_t r = 0; r < cb; ++r) {
      float u = fmaxf(use[r], 1e-5f);
      for (uint32_t i = 0; i < half; ++i)
        dst[(size_t)r * half + i] = sum[(size_t)r * half + i] / u;
    }
  }
  c->proj_first = copy(c, &bad, tensor(w, &bad, "decoder.quantizer.rvq_first.output_proj.weight"),
                       (size_t)cfg->codebook_dim * half);
  c->proj_rest = copy(c, &bad, tensor(w, &bad, "decoder.quantizer.rvq_rest.output_proj.weight"),
                      (size_t)cfg->codebook_dim * half);
  load_cconv(c, &bad, &c->pre, w, cfg->codebook_dim, lat, 3, 1, "decoder.pre_conv.conv");
  c->in_proj = copy(c, &bad, tensor(w, &bad, "decoder.pre_transformer.input_proj.weight"), (size_t)hid * lat);
  c->in_b = copy(c, &bad, tensor(w, &bad, "decoder.pre_transformer.input_proj.bias"), hid);
  c->out_proj = copy(c, &bad, tensor(w, &bad, "decoder.pre_transformer.output_proj.weight"), (size_t)lat * hid);
  c->out_b = copy(c, &bad, tensor(w, &bad, "decoder.pre_transformer.output_proj.bias"), lat);
  c->final_norm = copy(c, &bad, tensor(w, &bad, "decoder.pre_transformer.norm.weight"), hid);
  c->cap = cfg->codec_window - 1 + QT_CODEC_BLOCK;
  for (uint32_t i = 0; i < T->layers; ++i) {
    layer *l = &c->layers[i];
    const char *p = "decoder.pre_transformer.layers";
    l->attn_norm = copy(c, &bad, tensor(w, &bad, "%s.%u.input_layernorm.weight", p, i), hid);
    l->q = copy(c, &bad, tensor(w, &bad, "%s.%u.self_attn.q_proj.weight", p, i), (size_t)attn * hid);
    l->k = copy(c, &bad, tensor(w, &bad, "%s.%u.self_attn.k_proj.weight", p, i), (size_t)attn * hid);
    l->v = copy(c, &bad, tensor(w, &bad, "%s.%u.self_attn.v_proj.weight", p, i), (size_t)attn * hid);
    l->o = copy(c, &bad, tensor(w, &bad, "%s.%u.self_attn.o_proj.weight", p, i), (size_t)hid * attn);
    l->attn_scale = copy(c, &bad, tensor(w, &bad, "%s.%u.self_attn_layer_scale.scale", p, i), hid);
    l->mlp_norm = copy(c, &bad, tensor(w, &bad, "%s.%u.post_attention_layernorm.weight", p, i), hid);
    l->gate = copy(c, &bad, tensor(w, &bad, "%s.%u.mlp.gate_proj.weight", p, i), (size_t)inter * hid);
    l->up = copy(c, &bad, tensor(w, &bad, "%s.%u.mlp.up_proj.weight", p, i), (size_t)inter * hid);
    l->down = copy(c, &bad, tensor(w, &bad, "%s.%u.mlp.down_proj.weight", p, i), (size_t)hid * inter);
    l->mlp_scale = copy(c, &bad, tensor(w, &bad, "%s.%u.mlp_layer_scale.scale", p, i), hid);
    l->kc = cmalloc(c, (size_t)c->cap * attn * sizeof(float));
    l->vc = cmalloc(c, (size_t)c->cap * attn * sizeof(float));
    if (!l->kc || !l->vc)
      bad = 1;
  }
  c->inv_freq = cmalloc(c, T->head_dim / 2 * sizeof(double));
  if (c->inv_freq)
    for (uint32_t i = 0; i < T->head_dim / 2; ++i)
      c->inv_freq[i] = pow((double)T->theta, -2.0 * i / T->head_dim);
  else
    bad = 1;
  for (uint32_t u = 0; u < cfg->ratio_count; ++u) {
    convnext *x = &c->up[u];
    snprintf(name, sizeof name, "decoder.upsample.%u.0.conv", u);
    load_tconv(c, &bad, &x->up, w, lat, lat, cfg->ratios[u], cfg->ratios[u], name);
    const float *dw = tensor(w, &bad, "decoder.upsample.%u.1.dwconv.conv.weight", u);
    x->dw = cmalloc(c, (size_t)7 * lat * sizeof(float));
    x->dw_state = ccalloc(c, (size_t)6 * lat, sizeof(float));
    if (!dw || !x->dw || !x->dw_state)
      bad = 1;
    else {
      c->weight_bytes += 7ull * lat * sizeof(float);
      for (uint32_t ch = 0; ch < lat; ++ch)
        for (uint32_t k = 0; k < 7; ++k)
          x->dw[(size_t)k * lat + ch] = dw[(size_t)ch * 7 + k];
    }
    x->dw_b = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.dwconv.conv.bias", u), lat);
    x->norm_w = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.norm.weight", u), lat);
    x->norm_b = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.norm.bias", u), lat);
    x->gamma = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.gamma", u), lat);
    x->pw1 = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.pwconv1.weight", u), 4ull * lat * lat);
    x->pw1_b = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.pwconv1.bias", u), 4ull * lat);
    x->pw2 = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.pwconv2.weight", u), 4ull * lat * lat);
    x->pw2_b = copy(c, &bad, tensor(w, &bad, "decoder.upsample.%u.1.pwconv2.bias", u), lat);
  }
  load_cconv(c, &bad, &c->first, w, lat, cfg->decoder_dim, 7, 1, "decoder.decoder.0.conv");
  for (uint32_t b = 0; b < cfg->rate_count; ++b) {
    vblock *v = &c->blocks[b];
    uint32_t in = cfg->decoder_dim >> b, out = cfg->decoder_dim >> (b + 1);
    snprintf(name, sizeof name, "decoder.decoder.%u.block.0", b + 1);
    load_snake(c, &bad, &v->act, w, in, name);
    snprintf(name, sizeof name, "decoder.decoder.%u.block.1.conv", b + 1);
    load_tconv(c, &bad, &v->up, w, in, out, cfg->rates[b], 2 * cfg->rates[b], name);
    for (uint32_t r = 0; r < UNITS; ++r) {
      unit *u = &v->units[r];
      snprintf(name, sizeof name, "decoder.decoder.%u.block.%u.act1", b + 1, r + 2);
      load_snake(c, &bad, &u->act1, w, out, name);
      snprintf(name, sizeof name, "decoder.decoder.%u.block.%u.act2", b + 1, r + 2);
      load_snake(c, &bad, &u->act2, w, out, name);
      snprintf(name, sizeof name, "decoder.decoder.%u.block.%u.conv1.conv", b + 1, r + 2);
      load_cconv(c, &bad, &u->conv1, w, out, out, 7, unit_dilation[r], name);
      snprintf(name, sizeof name, "decoder.decoder.%u.block.%u.conv2.conv", b + 1, r + 2);
      load_cconv(c, &bad, &u->conv2, w, out, out, 1, 1, name);
    }
  }
  uint32_t tail = cfg->decoder_dim >> cfg->rate_count;
  snprintf(name, sizeof name, "decoder.decoder.%u", cfg->rate_count + 1);
  load_snake(c, &bad, &c->tail_act, w, tail, name);
  snprintf(name, sizeof name, "decoder.decoder.%u.conv", cfg->rate_count + 2);
  load_cconv(c, &bad, &c->tail, w, tail, 1, 7, 1, name);

  // Scratch: four buffers as wide as the widest stage of a block (plus the
  // largest convolution history), and the transformer rows.
  size_t widest = (size_t)qt_codec_block_floats(cfg);
  c->s_len = widest;
  for (int i = 0; i < 4; ++i)
    if (!(c->s[i] = cmalloc(c, widest * sizeof(float))))
      bad = 1;
  size_t B = QT_CODEC_BLOCK;
  c->t_x = cmalloc(c, B * hid * sizeof(float)), c->t_h = cmalloc(c, B * hid * sizeof(float));
  c->t_q = cmalloc(c, B * attn * sizeof(float)), c->t_k = cmalloc(c, B * attn * sizeof(float));
  c->t_v = cmalloc(c, B * attn * sizeof(float)), c->t_a = cmalloc(c, B * attn * sizeof(float));
  c->t_g = cmalloc(c, B * inter * sizeof(float)), c->t_u = cmalloc(c, B * inter * sizeof(float));
  c->t_scores = cmalloc(c, c->cap * sizeof(float));
  if (!c->t_x || !c->t_h || !c->t_q || !c->t_k || !c->t_v || !c->t_a || !c->t_g || !c->t_u ||
      !c->t_scores)
    bad = 1;
  c->scratch_bytes = qt_codec_scratch_plan(cfg);
  if (bad) {
    fail(error, size, "codec decoder weights missing or out of memory");
    qt_codec_close(c);
    return NULL;
  }
  qt_codec_reset(c);
  return c;
}

uint64_t qt_codec_weight_bytes(const qt_codec *c) { return c->weight_bytes; }
uint64_t qt_codec_scratch_bytes(const qt_codec *c) { return c->scratch_bytes; }

static void reset_cconv(cconv *v) { memset(v->state, 0, (size_t)(v->hist ? v->hist : 1) * v->in * sizeof(float)); }

void qt_codec_reset(qt_codec *c) {
  c->cached = 0, c->pos = 0;
  reset_cconv(&c->pre), reset_cconv(&c->first), reset_cconv(&c->tail);
  for (uint32_t u = 0; u < c->c.ratio_count; ++u)
    memset(c->up[u].dw_state, 0, 6ull * c->c.latent * sizeof(float));
  for (uint32_t b = 0; b < c->c.rate_count; ++b) {
    vblock *v = &c->blocks[b];
    memset(v->up.state, 0, v->up.in * sizeof(float));
    for (int r = 0; r < UNITS; ++r)
      reset_cconv(&v->units[r].conv1), reset_cconv(&v->units[r].conv2);
  }
}

// ---- Layers ------------------------------------------------------------------

static void bias_rows(float *y, const float *b, size_t rows, size_t width) {
  for (size_t t = 0; t < rows; ++t)
    memcpy(y + t * width, b, width * sizeof *y);
}

// y[rows x out] (+)= x[rows x in] W^T (+ b), W [out][in].
static void linear(const float *x, size_t rows, uint32_t in, const float *W, const float *b,
                   uint32_t out, float *y, int accumulate) {
  float beta = 1;
  if (!accumulate) {
    if (b)
      bias_rows(y, b, rows, out);
    else
      beta = 0;
  } else if (b)
    for (size_t t = 0; t < rows; ++t)
      vDSP_vadd(y + t * out, 1, b, 1, y + t * out, 1, out);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rows, (int)out, (int)in, 1, x, (int)in, W,
              (int)in, beta, y, (int)out);
}

// p holds hist + T rows: the input sits in rows hist.. (written by the
// caller); the history goes in front, the convolution into y (adding to y
// when accumulate), and the last hist rows become the new history.
static void cconv_run(cconv *v, float *p, size_t T, float *y, int accumulate) {
  size_t hist = v->hist, in = v->in;
  memcpy(p, v->state, hist * in * sizeof *p);
  if (accumulate)
    for (size_t t = 0; t < T; ++t)
      vDSP_vadd(y + t * v->out, 1, v->b, 1, y + t * v->out, 1, v->out);
  else
    bias_rows(y, v->b, T, v->out);
  for (uint32_t k = 0; k < v->kernel; ++k) {
    const float *src = p + (size_t)k * v->dilation * in;
    if (v->out == 1)
      cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)T, (int)in, 1, src, (int)in, v->w + (size_t)k * in, 1,
                  1, y, 1);
    else
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)v->out, (int)in, 1, src, (int)in,
                  v->w + (size_t)k * v->out * in, (int)in, 1, y, (int)v->out);
  }
  memcpy(v->state, p + T * in, hist * in * sizeof *p);
}

// p holds 1 + T input rows when the kernel is twice the stride (row 0 is
// the history), else T rows; y gets T * stride rows of out.
static void tconv_run(tconv *v, float *p, size_t T, float *y) {
  int n = (int)(v->stride * v->out);
  bias_rows(y, v->b, T, (size_t)n);
  const float *cur = v->hi ? p + v->in : p;
  if (v->hi)
    memcpy(p, v->state, v->in * sizeof *p);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, n, (int)v->in, 1, cur, (int)v->in, v->lo,
              (int)v->in, 1, y, n);
  if (v->hi) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, n, (int)v->in, 1, p, (int)v->in, v->hi,
                (int)v->in, 1, y, n);
    memcpy(v->state, p + T * v->in, v->in * sizeof *p);
  }
}

// dst = x + sin^2(a x) / b per channel (dst must not overlap x).
static void snake_rows(const snake *s, const float *x, size_t T, float *dst) {
  size_t C = s->channels;
  for (size_t t = 0; t < T; ++t)
    vDSP_vmul(x + t * C, 1, s->a, 1, dst + t * C, 1, C);
  int n = (int)(T * C);
  vvsinf(dst, dst, &n);
  vDSP_vsq(dst, 1, dst, 1, (vDSP_Length)n);
  for (size_t t = 0; t < T; ++t)
    vDSP_vma(dst + t * C, 1, s->ib, 1, x + t * C, 1, dst + t * C, 1, C);
}

// The sine dominates; split long inputs across cores (vForce is serial).
static void snake_run(const snake *s, const float *x, size_t T, float *dst) {
  size_t C = s->channels, elems = T * C, parts = elems / 65536;
  if (parts > 8)
    parts = 8;
  if (parts < 2) {
    snake_rows(s, x, T, dst);
    return;
  }
  size_t step = (T + parts - 1) / parts;
  dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
    size_t a = i * step, n = a >= T ? 0 : (T - a < step ? T - a : step);
    if (n)
      snake_rows(s, x + a * C, n, dst + a * C);
  });
}

static void rms_rows(const float *x, size_t T, uint32_t C, const float *w, float eps, float *y) {
  for (size_t t = 0; t < T; ++t) {
    float ms;
    vDSP_measqv(x + t * C, 1, &ms, C);
    float r = 1.f / sqrtf(ms + eps);
    vDSP_vsmul(x + t * C, 1, &r, y + t * C, 1, C);
    vDSP_vmul(y + t * C, 1, w, 1, y + t * C, 1, C);
  }
}

static void rope_rows(float *x, size_t T, uint32_t heads, uint32_t d, uint32_t pos0,
                      const double *inv) {
  uint32_t h2 = d / 2;
  for (size_t t = 0; t < T; ++t)
    for (uint32_t i = 0; i < h2; ++i) {
      double ang = (double)(pos0 + t) * inv[i];
      float cs = (float)cos(ang), sn = (float)sin(ang);
      for (uint32_t h = 0; h < heads; ++h) {
        float *p = x + t * heads * d + (size_t)h * d;
        float a = p[i], b = p[i + h2];
        p[i] = a * cs - b * sn;
        p[i + h2] = b * cs + a * sn;
      }
    }
}

// The sliding-window transformer over T new frames in x [T x hidden].
static void transformer(qt_codec *c, float *x, size_t T) {
  const qt_stack *S = &c->c.codec;
  const uint32_t hid = S->hidden, H = S->heads, d = S->head_dim, A = c->attn, win = c->c.codec_window;
  const float scale = 1.f / sqrtf((float)d);
  float *h = c->t_h;
  for (uint32_t li = 0; li < S->layers; ++li) {
    layer *l = &c->layers[li];
    rms_rows(x, T, hid, l->attn_norm, S->eps, h);
    linear(h, T, hid, l->q, NULL, A, c->t_q, 0);
    linear(h, T, hid, l->k, NULL, A, c->t_k, 0);
    linear(h, T, hid, l->v, NULL, A, c->t_v, 0);
    rope_rows(c->t_q, T, H, d, c->pos, c->inv_freq);
    rope_rows(c->t_k, T, H, d, c->pos, c->inv_freq);
    // Cache rows 0..cached-1 hold positions pos - cached .. pos - 1.
    memcpy(l->kc + (size_t)c->cached * A, c->t_k, T * A * sizeof(float));
    memcpy(l->vc + (size_t)c->cached * A, c->t_v, T * A * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
      size_t self = c->cached + t, first = self + 1 > win ? self + 1 - win : 0, n = self + 1 - first;
      for (uint32_t hh = 0; hh < H; ++hh) {
        const float *q = c->t_q + t * A + (size_t)hh * d;
        float *s = c->t_scores, top = -INFINITY;
        for (size_t j = 0; j < n; ++j) {
          float dot;
          vDSP_dotpr(q, 1, l->kc + (first + j) * A + (size_t)hh * d, 1, &dot, d);
          s[j] = dot * scale;
          top = fmaxf(top, s[j]);
        }
        float z = 0;
        for (size_t j = 0; j < n; ++j)
          z += s[j] = expf(s[j] - top);
        float *o = c->t_a + t * A + (size_t)hh * d;
        memset(o, 0, d * sizeof *o);
        for (size_t j = 0; j < n; ++j) {
          float wgt = s[j] / z;
          vDSP_vsma(l->vc + (first + j) * A + (size_t)hh * d, 1, &wgt, o, 1, o, 1, d);
        }
      }
    }
    linear(c->t_a, T, A, l->o, NULL, hid, h, 0);
    for (size_t t = 0; t < T; ++t)
      vDSP_vma(h + t * hid, 1, l->attn_scale, 1, x + t * hid, 1, x + t * hid, 1, hid);
    rms_rows(x, T, hid, l->mlp_norm, S->eps, h);
    linear(h, T, hid, l->gate, NULL, S->intermediate, c->t_g, 0);
    linear(h, T, hid, l->up, NULL, S->intermediate, c->t_u, 0);
    for (size_t i = 0; i < T * S->intermediate; ++i)
      c->t_g[i] = c->t_g[i] / (1 + expf(-c->t_g[i])) * c->t_u[i];
    linear(c->t_g, T, S->intermediate, l->down, NULL, hid, h, 0);
    for (size_t t = 0; t < T; ++t)
      vDSP_vma(h + t * hid, 1, l->mlp_scale, 1, x + t * hid, 1, x + t * hid, 1, hid);
  }
  // Keep the last win - 1 positions.
  size_t total = c->cached + T, keep = total < win - 1 ? total : win - 1;
  if (keep < total)
    for (uint32_t li = 0; li < S->layers; ++li) {
      memmove(c->layers[li].kc, c->layers[li].kc + (total - keep) * A, keep * A * sizeof(float));
      memmove(c->layers[li].vc, c->layers[li].vc + (total - keep) * A, keep * A * sizeof(float));
    }
  c->cached = (uint32_t)keep;
  c->pos += (uint32_t)T;
}

// ConvNeXt upsampler: x [T x C] -> y [T * ratio x C]. p and hid are scratch.
static void upsample(convnext *u, uint32_t C, const float *x, size_t T, float *y, float *p,
                     float *hid) {
  size_t L = T * u->up.stride;
  memcpy(p, x, T * C * sizeof *p);
  tconv_run(&u->up, p, T, y);
  // Depthwise causal kernel 7 over [6 history + L] rows.
  memcpy(p, u->dw_state, 6ull * C * sizeof *p);
  memcpy(p + 6ull * C, y, L * C * sizeof *p);
  memcpy(u->dw_state, p + L * C, 6ull * C * sizeof *p);
  float *z = hid; // L x C
  bias_rows(z, u->dw_b, L, C);
  for (size_t t = 0; t < L; ++t)
    for (uint32_t k = 0; k < 7; ++k)
      vDSP_vma(p + (t + k) * C, 1, u->dw + (size_t)k * C, 1, z + t * C, 1, z + t * C, 1, C);
  // LayerNorm over channels (eps 1e-6).
  for (size_t t = 0; t < L; ++t) {
    float *r = z + t * C, mean, var;
    vDSP_meanv(r, 1, &mean, C);
    float neg = -mean;
    vDSP_vsadd(r, 1, &neg, r, 1, C);
    vDSP_measqv(r, 1, &var, C);
    float inv = 1.f / sqrtf(var + 1e-6f);
    vDSP_vsmul(r, 1, &inv, r, 1, C);
    vDSP_vma(r, 1, u->norm_w, 1, u->norm_b, 1, r, 1, C);
  }
  float *g = p; // L x 4C
  linear(z, L, C, u->pw1, u->pw1_b, 4 * C, g, 0);
  for (size_t i = 0; i < L * 4 * C; ++i)
    g[i] = .5f * g[i] * (1 + erff(g[i] * (float)M_SQRT1_2));
  linear(g, L, 4 * C, u->pw2, u->pw2_b, C, z, 0);
  for (size_t t = 0; t < L; ++t)
    vDSP_vma(z + t * C, 1, u->gamma, 1, y + t * C, 1, y + t * C, 1, C);
}

static int decode_block(qt_codec *c, const int32_t *codes, size_t T, float *pcm, float *latent) {
  const qt_config *cfg = &c->c;
  const uint32_t half = c->half, cb = cfg->codebook_size, G = c->groups, lat = cfg->latent;
  float *A = c->s[0], *B = c->s[1], *P = c->s[2], *Y = c->s[3];
  // Codebooks: first and the sum of the rest, each projected to codebook_dim.
  float *e0 = Y, *er = Y + T * half;
  for (size_t t = 0; t < T; ++t) {
    const int32_t *row = codes + t * G;
    memcpy(e0 + t * half, c->codebooks + (size_t)row[0] * half, half * sizeof *e0);
    memset(er + t * half, 0, half * sizeof *er);
    for (uint32_t g = 1; g < G; ++g)
      vDSP_vadd(er + t * half, 1, c->codebooks + ((size_t)g * cb + (size_t)row[g]) * half, 1,
                er + t * half, 1, half);
  }
  const uint32_t D = cfg->codebook_dim;
  float *q = P + (size_t)c->pre.hist * D;
  linear(e0, T, half, c->proj_first, NULL, D, q, 0);
  linear(er, T, half, c->proj_rest, NULL, D, q, 1);
  cconv_run(&c->pre, P, T, A, 0); // A: T x lat
  float *x = c->t_x;
  linear(A, T, lat, c->in_proj, c->in_b, cfg->codec.hidden, x, 0);
  transformer(c, x, T);
  rms_rows(x, T, cfg->codec.hidden, c->final_norm, cfg->codec.eps, c->t_h);
  linear(c->t_h, T, cfg->codec.hidden, c->out_proj, c->out_b, lat, A, 0);
  if (latent)
    memcpy(latent, A, T * lat * sizeof *latent);
  size_t rows = T;
  float *cur = A, *next = B;
  for (uint32_t u = 0; u < cfg->ratio_count; ++u) {
    upsample(&c->up[u], lat, cur, rows, next, P, Y);
    rows *= cfg->ratios[u];
    float *t = cur;
    cur = next, next = t;
  }
  memcpy(P + (size_t)c->first.hist * lat, cur, rows * lat * sizeof *P);
  cconv_run(&c->first, P, rows, next, 0);
  { float *t = cur; cur = next, next = t; }
  for (uint32_t b = 0; b < cfg->rate_count; ++b) {
    vblock *v = &c->blocks[b];
    snake_run(&v->act, cur, rows, P + v->up.in);
    tconv_run(&v->up, P, rows, next);
    rows *= cfg->rates[b];
    { float *t = cur; cur = next, next = t; }
    uint32_t C = v->up.out;
    for (int r = 0; r < UNITS; ++r) {
      unit *n = &v->units[r];
      snake_run(&n->act1, cur, rows, P + (size_t)n->conv1.hist * C);
      cconv_run(&n->conv1, P, rows, Y, 0);
      snake_run(&n->act2, Y, rows, P);
      cconv_run(&n->conv2, P, rows, cur, 1);
    }
  }
  snake_run(&c->tail_act, cur, rows, P + (size_t)c->tail.hist * c->tail.in);
  cconv_run(&c->tail, P, rows, pcm, 0);
  float lo = -1, hi = 1;
  vDSP_vclip(pcm, 1, &lo, &hi, pcm, 1, rows);
  return 0;
}

int qt_codec_decode(qt_codec *c, const int32_t *codes, uint32_t frames, float *pcm, float *latent) {
  if (!c || (!codes && frames) || (!pcm && frames))
    return -1;
  for (size_t i = 0; i < (size_t)frames * c->groups; ++i)
    if (codes[i] < 0 || (uint32_t)codes[i] >= c->c.codebook_size)
      return -1;
  for (uint32_t f = 0; f < frames; f += QT_CODEC_BLOCK) {
    uint32_t n = frames - f < QT_CODEC_BLOCK ? frames - f : QT_CODEC_BLOCK;
    if (decode_block(c, codes + (size_t)f * c->groups, n, pcm + (size_t)f * c->c.samples_per_frame,
                     latent ? latent + (size_t)f * c->c.latent : NULL))
      return -1;
  }
  return 0;
}
