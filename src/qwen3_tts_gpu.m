// Qwen3-TTS talker and code predictor on Metal (docs/qwen3-tts.md, stage b).
#include "qwen3_tts_gpu.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// Argument blocks; the layouts match src/qwen3_tts.metal.
enum { MV_NORM = 1, MV_ADD = 2, MV_BIAS = 4, MV_SWIGLU = 8 };
typedef struct {
  uint32_t K, n, flags, rows0, rows1;
  uint32_t w0, w1, w2, y0, y1, y2, ld0, ld1, ld2;
  uint32_t x, ldx, nw, bias, up;
  float eps;
} mv_args;
typedef struct {
  uint32_t x, w, y, width;
  float eps;
} norm_args;
typedef struct {
  uint32_t q, k, qs, ks, heads, kv_heads, wq, wk, cos, sin, start;
  float eps;
} rope_args;
typedef struct {
  uint32_t q, k, v, y, qs, ks, heads, kv_heads, start;
  float scale;
} attend_args;
typedef struct {
  uint32_t width, dst, add, count;
  uint32_t table[32], slot[32];
} embed_args;
enum { SEL_GREEDY = 1, SEL_PENALTY = 2, SEL_SUPPRESS = 4, SEL_BLOCK_EOS = 8, SEL_FORCE = 16 };
typedef struct {
  uint32_t logits, V, k, flags;
  float temperature, penalty;
  uint32_t suppress, eos, uniform, force, out, seen;
} select_args;

// Integer buffer layout.
enum { I_CODES = 0, I_FORCE = 32, I_UNIFORM = 64, I_SEEN = 96, I_WORDS = 96 + 128 };
enum { HEAD_DIM = 128, MAX_VOCAB = 4096, PREFILL_ROWS = 128 };
static const uint32_t NONE = 0xffffffffu;

typedef struct {
  uint32_t in_norm, q, k, v, o, qn, kn, post, gate, up, down;
} layer_w;

// One decoder stack: weights, caches and per-row scratch (element offsets).
typedef struct {
  const qt_stack *s;
  layer_w l[QT_MAX_LAYERS];
  uint32_t norm, kcache, vcache, positions, q, att, mid, cos, sin;
} qt_stack_gpu;

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
  }
  return -1;
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

@interface QTEngine : NSObject {
@public
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> mv1, mv8, rmsnorm, rope, attend, embed, select;
  id<MTLBuffer> weights, scratch, ints;
  float *S;
  uint32_t *I;
  const qt_config *c;
  qt_stack_gpu talker, predictor;
  uint32_t max_positions;
  // Talker scratch.
  uint32_t tx, hcat, ptmp, text, tlogits;
  // Predictor scratch.
  uint32_t px, plogits;
  // Embedding tables, heads and the predictor's input projection.
  uint32_t cemb, head, pemb[QT_MAX_GROUPS], phead[QT_MAX_GROUPS], proj, proj_bias;
  int has_proj;
  // Request state.
  uint32_t position, frames;
  int prefilled, finished;
  uint64_t rng[4];
  float uniforms[QT_MAX_GROUPS];
  // Last submission.
  double wall_ms, gpu_ms, encode_ms;
  uint32_t dispatches;
}
@end
@implementation QTEngine
@end

// ---- Sampling defaults -------------------------------------------------------

void qt_sampling_defaults(qt_sampling *s) {
  *s = (qt_sampling){.greedy = 0,
                     .temperature = 0.9f,
                     .sub_temperature = 0.9f,
                     .top_k = 50,
                     .sub_top_k = 50,
                     .repetition_penalty = 1.05f,
                     .seed = 0};
}

int qt_sampling_load(const char *dir, qt_sampling *s, char *error, size_t size) {
  qt_sampling_defaults(s);
  char path[4096];
  snprintf(path, sizeof path, "%s/generation_config.json", dir);
  json_error_t je;
  json_t *j = json_load_file(path, 0, &je);
  if (!j)
    return access(path, F_OK) ? 0 : fail(error, size, "%s: %s", path, je.text);
  json_t *v;
  if ((v = json_object_get(j, "do_sample")) && json_is_false(v))
    s->greedy = 1;
  if ((v = json_object_get(j, "temperature")) && json_is_number(v))
    s->temperature = (float)json_number_value(v);
  if ((v = json_object_get(j, "subtalker_temperature")) && json_is_number(v))
    s->sub_temperature = (float)json_number_value(v);
  if ((v = json_object_get(j, "top_k")) && json_is_integer(v))
    s->top_k = (uint32_t)json_integer_value(v);
  if ((v = json_object_get(j, "subtalker_top_k")) && json_is_integer(v))
    s->sub_top_k = (uint32_t)json_integer_value(v);
  if ((v = json_object_get(j, "repetition_penalty")) && json_is_number(v))
    s->repetition_penalty = (float)json_number_value(v);
  json_decref(j);
  return 0;
}

// ---- RNG (xoshiro256**, seeded with splitmix64) ------------------------------

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next_u64(uint64_t s[4]) {
  uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t, s[3] = rotl(s[3], 45);
  return r;
}
static void seed_rng(uint64_t s[4], uint64_t seed) {
  for (int i = 0; i < 4; ++i) {
    uint64_t z = (seed += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    s[i] = z ^ (z >> 31);
  }
}

// ---- Open --------------------------------------------------------------------

typedef struct {
  const qt_weights *w;
  const uint8_t *base;
  char *error;
  size_t size;
  int bad;
} binder;

static uint32_t woff(binder *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static uint32_t woff(binder *b, const char *fmt, ...) {
  char name[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  if (b->bad)
    return 0;
  const uint8_t *p = qt_tensor(b->w, name, NULL);
  if (!p) {
    b->bad = fail(b->error, b->size, "%s: tensor not loaded", name);
    return 0;
  }
  uint64_t off = (uint64_t)(p - b->base);
  if (off % 8 || off / 2 > UINT32_MAX) {
    b->bad = fail(b->error, b->size, "%s: offset %llu is not 8-byte aligned or too large", name,
                  (unsigned long long)off);
    return 0;
  }
  return (uint32_t)(off / 2);
}

static void bind_stack(binder *b, qt_stack_gpu *st, const qt_stack *s, const char *prefix) {
  st->s = s;
  for (uint32_t i = 0; i < s->layers; ++i) {
    layer_w *l = &st->l[i];
    l->in_norm = woff(b, "%s.layers.%u.input_layernorm.weight", prefix, i);
    l->q = woff(b, "%s.layers.%u.self_attn.q_proj.weight", prefix, i);
    l->k = woff(b, "%s.layers.%u.self_attn.k_proj.weight", prefix, i);
    l->v = woff(b, "%s.layers.%u.self_attn.v_proj.weight", prefix, i);
    l->o = woff(b, "%s.layers.%u.self_attn.o_proj.weight", prefix, i);
    l->qn = woff(b, "%s.layers.%u.self_attn.q_norm.weight", prefix, i);
    l->kn = woff(b, "%s.layers.%u.self_attn.k_norm.weight", prefix, i);
    l->post = woff(b, "%s.layers.%u.post_attention_layernorm.weight", prefix, i);
    l->gate = woff(b, "%s.layers.%u.mlp.gate_proj.weight", prefix, i);
    l->up = woff(b, "%s.layers.%u.mlp.up_proj.weight", prefix, i);
    l->down = woff(b, "%s.layers.%u.mlp.down_proj.weight", prefix, i);
  }
  st->norm = woff(b, "%s.norm.weight", prefix);
}

// Bump allocator over the float scratch buffer (64-float alignment).
static uint32_t take(uint64_t *top, uint64_t floats) {
  uint64_t at = *top;
  *top += (floats + 63) / 64 * 64;
  return (uint32_t)at;
}

static void stack_scratch(uint64_t *top, qt_stack_gpu *st, uint32_t rows, uint32_t positions) {
  const qt_stack *s = st->s;
  uint64_t kvs = (uint64_t)s->kv_heads * HEAD_DIM, qd = (uint64_t)s->heads * HEAD_DIM;
  st->positions = positions;
  st->q = take(top, rows * qd);
  st->att = take(top, rows * qd);
  st->mid = take(top, (uint64_t)rows * s->intermediate);
  st->kcache = take(top, (uint64_t)s->layers * positions * kvs);
  st->vcache = take(top, (uint64_t)s->layers * positions * kvs);
  st->cos = take(top, (uint64_t)positions * HEAD_DIM / 2);
  st->sin = take(top, (uint64_t)positions * HEAD_DIM / 2);
}

static void rope_table(float *S, const qt_stack_gpu *st) {
  const uint32_t half = HEAD_DIM / 2;
  for (uint32_t p = 0; p < st->positions; ++p)
    for (uint32_t i = 0; i < half; ++i) {
      double inv = pow((double)st->s->theta, -2.0 * i / HEAD_DIM), a = p * inv;
      S[st->cos + p * half + i] = (float)cos(a);
      S[st->sin + p * half + i] = (float)sin(a);
    }
}

static int check_stack(const qt_stack *s, const char *what, char *error, size_t size) {
  if (s->head_dim != HEAD_DIM || !s->kv_heads || s->heads % s->kv_heads || s->hidden % 4 ||
      s->intermediate % 4 || s->layers > QT_MAX_LAYERS || !s->layers)
    return fail(error, size,
                "%s: unsupported shape (head_dim %u, heads %u/%u, hidden %u, intermediate %u)",
                what, s->head_dim, s->heads, s->kv_heads, s->hidden, s->intermediate);
  return 0;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> d, id<MTLLibrary> lib, NSString *name,
                                            NSUInteger threads, char *error, size_t size) {
  NSError *err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  id<MTLComputePipelineState> ps = fn ? [d newComputePipelineStateWithFunction:fn error:&err] : nil;
  if (!ps || ps.threadExecutionWidth != 32 || ps.maxTotalThreadsPerThreadgroup < threads) {
    fail(error, size, "Qwen3-TTS pipeline %s unavailable%s%s", name.UTF8String, err ? ": " : "",
         err ? err.localizedDescription.UTF8String : "");
    return nil;
  }
  return ps;
}

qt_gpu *qt_gpu_open(const qt_weights *w, uint32_t max_positions, char *error, size_t size) {
  @autoreleasepool {
    const qt_config *c = qt_weights_config(w);
    if (check_stack(&c->talker, "talker", error, size) ||
        check_stack(&c->predictor, "code predictor", error, size))
      return NULL;
    if (c->groups < 2 || c->groups > 32 || c->talker.vocab > MAX_VOCAB ||
        c->predictor.vocab > MAX_VOCAB || c->talker.vocab <= 1024 || c->codec_eos >= c->talker.vocab) {
      fail(error, size, "unsupported codebooks (%u groups, vocab %u/%u)", c->groups, c->talker.vocab,
           c->predictor.vocab);
      return NULL;
    }
    if (max_positions < 2) {
      fail(error, size, "max_positions must be at least 2");
      return NULL;
    }
    QTEngine *g = [QTEngine new];
    g->c = c;
    g->max_positions = max_positions;
    g->device = MTLCreateSystemDefaultDevice();
    g->queue = [g->device newCommandQueue];
    if (!g->device || !g->queue) {
      fail(error, size, "no Metal device");
      return NULL;
    }
    NSString *path = NSProcessInfo.processInfo.environment[@"QUENCH_QWEN3_TTS_METALLIB"];
    NSURL *url = path ? [NSURL fileURLWithPath:path]
                      : [NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent
                            URLByAppendingPathComponent:@"qwen3_tts.metallib"];
    NSError *err = nil;
    id<MTLLibrary> lib = [g->device newLibraryWithURL:url error:&err];
    if (!lib) {
      fail(error, size, "%s: %s", url.path.UTF8String, err.localizedDescription.UTF8String);
      return NULL;
    }
    id<MTLDevice> d = g->device;
    if (!(g->mv1 = pipeline(d, lib, @"mv1", 128, error, size)) ||
        !(g->mv8 = pipeline(d, lib, @"mv8", 128, error, size)) ||
        !(g->rmsnorm = pipeline(d, lib, @"rmsnorm", 32, error, size)) ||
        !(g->rope = pipeline(d, lib, @"qk_rope", 32, error, size)) ||
        !(g->attend = pipeline(d, lib, @"attend", 256, error, size)) ||
        !(g->embed = pipeline(d, lib, @"embed", 256, error, size)) ||
        !(g->select = pipeline(d, lib, @"select_code", 1024, error, size)))
      return NULL;

    // Weights: the whole model file, bound without copying.
    size_t length = 0;
    const uint8_t *base = qt_file_base(w, QT_FILE_MODEL, &length);
    size_t page = (size_t)getpagesize(), bound = (length + page - 1) / page * page;
    if (!base || (uintptr_t)base % page || bound > d.maxBufferLength) {
      fail(error, size, "model file (%zu bytes) cannot be bound as one Metal buffer (limit %lu)",
           length, (unsigned long)d.maxBufferLength);
      return NULL;
    }
    g->weights = [d newBufferWithBytesNoCopy:(void *)base
                                      length:bound
                                     options:MTLResourceStorageModeShared |
                                             MTLResourceHazardTrackingModeUntracked
                                 deallocator:nil];
    if (!g->weights) {
      fail(error, size, "cannot bind the model file as a Metal buffer");
      return NULL;
    }
    binder b = {w, base, error, size, 0};
    bind_stack(&b, &g->talker, &c->talker, "talker.model");
    bind_stack(&b, &g->predictor, &c->predictor, "talker.code_predictor.model");
    g->cemb = woff(&b, "talker.model.codec_embedding.weight");
    g->head = woff(&b, "talker.codec_head.weight");
    for (uint32_t i = 0; i + 1 < c->groups; ++i) {
      g->pemb[i] = woff(&b, "talker.code_predictor.model.codec_embedding.%u.weight", i);
      g->phead[i] = woff(&b, "talker.code_predictor.lm_head.%u.weight", i);
    }
    g->has_proj = c->predictor.hidden != c->talker.hidden;
    if (g->has_proj) {
      g->proj = woff(&b, "talker.code_predictor.small_to_mtp_projection.weight");
      g->proj_bias = woff(&b, "talker.code_predictor.small_to_mtp_projection.bias");
    }
    if (b.bad)
      return NULL;

    // Scratch, caches and rotary tables.
    uint32_t H = c->talker.hidden, PH = c->predictor.hidden;
    uint32_t rows = max_positions < PREFILL_ROWS ? max_positions : PREFILL_ROWS;
    uint64_t top = 0;
    g->tx = take(&top, (uint64_t)rows * H);
    g->hcat = take(&top, 2ull * H);
    g->ptmp = take(&top, H);
    g->text = take(&top, H);
    g->tlogits = take(&top, c->talker.vocab);
    g->px = take(&top, 2ull * PH);
    g->plogits = take(&top, (uint64_t)(c->groups - 1) * c->predictor.vocab);
    stack_scratch(&top, &g->talker, rows, max_positions);
    stack_scratch(&top, &g->predictor, 2, c->groups + 1);
    if (top > UINT32_MAX || top * 4 > d.maxBufferLength) {
      fail(error, size, "%u positions need %llu MB of scratch; too many", max_positions,
           (unsigned long long)(top * 4 >> 20));
      return NULL;
    }
    g->scratch = [d newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    g->ints = [d newBufferWithLength:I_WORDS * 4 options:MTLResourceStorageModeShared];
    if (!g->scratch || !g->ints) {
      fail(error, size, "cannot allocate %llu MB of Metal scratch", (unsigned long long)(top * 4 >> 20));
      return NULL;
    }
    g->S = g->scratch.contents;
    g->I = g->ints.contents;
    rope_table(g->S, &g->talker);
    rope_table(g->S, &g->predictor);
    return (qt_gpu *)CFBridgingRetain(g);
  }
}

void qt_gpu_close(qt_gpu *h) {
  if (h)
    CFBridgingRelease(h);
}

// ---- Encoding ----------------------------------------------------------------

static void dispatch(QTEngine *g, id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> ps,
                     const void *args, size_t len, MTLSize threads, MTLSize group, int groups) {
  [e setComputePipelineState:ps];
  [e setBytes:args length:len atIndex:3];
  if (groups)
    [e dispatchThreadgroups:threads threadsPerThreadgroup:group];
  else
    [e dispatchThreads:threads threadsPerThreadgroup:group];
  ++g->dispatches;
}

static void mv(QTEngine *g, id<MTLComputeCommandEncoder> e, mv_args a, uint32_t rows) {
  if (a.rows0 == 0)
    a.rows0 = a.rows1 = rows;
  dispatch(g, e, a.n == 1 ? g->mv1 : g->mv8, &a, sizeof a, MTLSizeMake(rows * 32, (a.n + 7) / 8, 1),
           MTLSizeMake(128, 1, 1), 0);
}

static void stack_forward(QTEngine *g, id<MTLComputeCommandEncoder> e, const qt_stack_gpu *st,
                          uint32_t x, uint32_t n, uint32_t start) {
  const qt_stack *s = st->s;
  uint32_t kvs = s->kv_heads * HEAD_DIM, qd = s->heads * HEAD_DIM, H = s->hidden;
  for (uint32_t i = 0; i < s->layers; ++i) {
    const layer_w *l = &st->l[i];
    uint32_t kl = st->kcache + i * st->positions * kvs, vl = st->vcache + i * st->positions * kvs;
    mv(g, e,
       (mv_args){.K = H, .n = n, .flags = MV_NORM, .rows0 = qd, .rows1 = qd + kvs,
                 .w0 = l->q, .w1 = l->k, .w2 = l->v, .y0 = st->q, .y1 = kl + start * kvs,
                 .y2 = vl + start * kvs, .ld0 = qd, .ld1 = kvs, .ld2 = kvs, .x = x, .ldx = H,
                 .nw = l->in_norm, .eps = s->eps},
       qd + 2 * kvs);
    rope_args r = {st->q, kl + start * kvs, qd, kvs, s->heads, s->kv_heads, l->qn, l->kn,
                   st->cos, st->sin, start, s->eps};
    dispatch(g, e, g->rope, &r, sizeof r, MTLSizeMake((s->heads + s->kv_heads) * 32, n, 1),
             MTLSizeMake(32, 1, 1), 0);
    attend_args at = {st->q, kl, vl, st->att, qd, kvs, s->heads, s->kv_heads, start,
                      1.0f / sqrtf((float)HEAD_DIM)};
    dispatch(g, e, g->attend, &at, sizeof at, MTLSizeMake(s->heads, n, 1), MTLSizeMake(256, 1, 1), 1);
    mv(g, e,
       (mv_args){.K = qd, .n = n, .flags = MV_ADD, .w0 = l->o, .y0 = x, .ld0 = H, .x = st->att,
                 .ldx = qd},
       H);
    mv(g, e,
       (mv_args){.K = H, .n = n, .flags = MV_NORM | MV_SWIGLU, .w0 = l->gate, .up = l->up,
                 .y0 = st->mid, .ld0 = s->intermediate, .x = x, .ldx = H, .nw = l->post,
                 .eps = s->eps},
       s->intermediate);
    mv(g, e,
       (mv_args){.K = s->intermediate, .n = n, .flags = MV_ADD, .w0 = l->down, .y0 = x, .ld0 = H,
                 .x = st->mid, .ldx = s->intermediate},
       H);
  }
}

static void gather(QTEngine *g, id<MTLComputeCommandEncoder> e, uint32_t dst, uint32_t add,
                   uint32_t count, const uint32_t *tables, const uint32_t *slots) {
  embed_args a = {.width = g->c->talker.hidden, .dst = dst, .add = add, .count = count};
  for (uint32_t i = 0; i < count; ++i)
    a.table[i] = tables[i], a.slot[i] = slots[i];
  dispatch(g, e, g->embed, &a, sizeof a, MTLSizeMake(a.width, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

// Predictor input row from a talker-width row: the projection, or a copy.
static void to_predictor(QTEngine *g, id<MTLComputeCommandEncoder> e, uint32_t src, uint32_t n,
                         uint32_t dst) {
  uint32_t H = g->c->talker.hidden, PH = g->c->predictor.hidden;
  if (g->has_proj) {
    mv(g, e,
       (mv_args){.K = H, .n = n, .flags = MV_BIAS, .w0 = g->proj, .y0 = dst, .ld0 = PH, .x = src,
                 .ldx = H, .bias = g->proj_bias},
       PH);
  } else {
    for (uint32_t i = 0; i < n; ++i)
      gather(g, e, dst + i * PH, src + i * H, 0, NULL, NULL);
  }
}

static id<MTLCommandBuffer> begin(QTEngine *g, id<MTLComputeCommandEncoder> __strong *e) {
  id<MTLCommandBuffer> cmd = [g->queue commandBuffer];
  *e = [cmd computeCommandEncoder];
  [*e setBuffer:g->weights offset:0 atIndex:0];
  [*e setBuffer:g->scratch offset:0 atIndex:1];
  [*e setBuffer:g->ints offset:0 atIndex:2];
  g->dispatches = 0;
  return cmd;
}

static int finish(QTEngine *g, id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> e,
                  double t0) {
  [e endEncoding];
  double t1 = now_ms();
  [cmd commit];
  [cmd waitUntilCompleted];
  g->encode_ms = t1 - t0;
  g->wall_ms = now_ms() - t0;
  g->gpu_ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    fprintf(stderr, "Qwen3-TTS Metal submission failed: %s\n",
            cmd.error.localizedDescription.UTF8String);
    return -1;
  }
  return 0;
}

// ---- Requests ----------------------------------------------------------------

int qt_gpu_prefill(qt_gpu *h, const float *rows, uint32_t n) {
  @autoreleasepool {
    QTEngine *g = (__bridge QTEngine *)h;
    if (!g || !rows || !n || n + 1 > g->max_positions)
      return -1;
    const qt_config *c = g->c;
    uint32_t H = c->talker.hidden;
    g->position = g->frames = 0;
    g->prefilled = g->finished = 0;
    memset(g->I + I_SEEN, 0, 128 * 4);
    uint32_t chunk = g->max_positions < PREFILL_ROWS ? g->max_positions : PREFILL_ROWS;
    double total = 0, gpu = 0, encode = 0;
    for (uint32_t at = 0; at < n; at += chunk) {
      uint32_t m = n - at < chunk ? n - at : chunk;
      memcpy(g->S + g->tx, rows + (size_t)at * H, (size_t)m * H * 4);
      double t0 = now_ms();
      id<MTLComputeCommandEncoder> e;
      id<MTLCommandBuffer> cmd = begin(g, &e);
      stack_forward(g, e, &g->talker, g->tx, m, at);
      if (at + m == n) {
        norm_args a = {g->tx + (m - 1) * H, g->talker.norm, g->hcat, H, c->talker.eps};
        dispatch(g, e, g->rmsnorm, &a, sizeof a, MTLSizeMake(32, 1, 1), MTLSizeMake(32, 1, 1), 0);
      }
      if (finish(g, cmd, e, t0))
        return -1;
      total += g->wall_ms, gpu += g->gpu_ms, encode += g->encode_ms;
    }
    g->wall_ms = total, g->gpu_ms = gpu, g->encode_ms = encode;
    g->position = n;
    g->prefilled = 1;
    return 0;
  }
}

int qt_gpu_frame(qt_gpu *h, const qt_sampling *s, const float *next_text, const int32_t *force,
                 int32_t *codes, float *talker_logits, float *predictor_logits) {
  @autoreleasepool {
    QTEngine *g = (__bridge QTEngine *)h;
    if (!g || !s || !next_text || !g->prefilled || g->finished ||
        g->position + 1 > g->max_positions)
      return -1;
    const qt_config *c = g->c;
    const uint32_t G = c->groups, H = c->talker.hidden, V = c->talker.vocab,
                   PV = c->predictor.vocab, PH = c->predictor.hidden;
    if (!s->greedy && (!(s->temperature > 0) || !(s->sub_temperature > 0) || !s->top_k ||
                       !s->sub_top_k))
      return -1;
    if (g->frames == 0) // each request draws from its own seed
      seed_rng(g->rng, s->seed);
    if (force)
      for (uint32_t i = 0; i < G; ++i) {
        uint32_t limit = i ? PV : V;
        if (force[i] < 0 || (uint32_t)force[i] >= limit)
          return -1;
        g->I[I_FORCE + i] = (uint32_t)force[i];
      }
    for (uint32_t i = 0; i < G; ++i) {
      float u = (float)(next_u64(g->rng) >> 40) * 0x1p-24f;
      g->uniforms[i] = u;
      memcpy(&g->I[I_UNIFORM + i], &u, 4);
    }
    memcpy(g->S + g->text, next_text, (size_t)H * 4);

    double t0 = now_ms();
    id<MTLComputeCommandEncoder> e;
    id<MTLCommandBuffer> cmd = begin(g, &e);
    uint32_t common = (s->greedy ? SEL_GREEDY : 0) | (force ? SEL_FORCE : 0);
    // Codebook 0 from the talker state.
    mv(g, e, (mv_args){.K = H, .n = 1, .w0 = g->head, .y0 = g->tlogits, .ld0 = V, .x = g->hcat, .ldx = H},
       V);
    select_args sel = {.logits = g->tlogits, .V = V, .k = s->top_k,
                       .flags = common | SEL_SUPPRESS | (g->frames < 2 ? SEL_BLOCK_EOS : 0) |
                                (s->repetition_penalty != 1.0f ? SEL_PENALTY : 0),
                       .temperature = s->temperature, .penalty = s->repetition_penalty,
                       .suppress = V - 1024, .eos = c->codec_eos, .uniform = I_UNIFORM,
                       .force = I_FORCE, .out = I_CODES, .seen = I_SEEN};
    dispatch(g, e, g->select, &sel, sizeof sel, MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1), 1);
    // Code predictor: [talker state, embedding(code 0)], then one row per codebook.
    uint32_t slot0 = I_CODES;
    gather(g, e, g->hcat + H, NONE, 1, &g->cemb, &slot0);
    to_predictor(g, e, g->hcat, 2, g->px);
    for (uint32_t k = 1; k < G; ++k) {
      uint32_t n = k == 1 ? 2 : 1, start = k == 1 ? 0 : k;
      stack_forward(g, e, &g->predictor, g->px, n, start);
      mv(g, e,
         (mv_args){.K = PH, .n = 1, .flags = MV_NORM, .w0 = g->phead[k - 1],
                   .y0 = g->plogits + (k - 1) * PV, .ld0 = PV, .x = g->px + (n - 1) * PH, .ldx = PH,
                   .nw = g->predictor.norm, .eps = c->predictor.eps},
         PV);
      select_args ps = {.logits = g->plogits + (k - 1) * PV, .V = PV, .k = s->sub_top_k,
                        .flags = common, .temperature = s->sub_temperature, .penalty = 1,
                        .suppress = PV, .eos = NONE, .uniform = I_UNIFORM + k,
                        .force = I_FORCE + k, .out = I_CODES + k, .seen = I_SEEN};
      dispatch(g, e, g->select, &ps, sizeof ps, MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1), 1);
      if (k + 1 < G) {
        uint32_t slot = I_CODES + k;
        if (g->has_proj) {
          gather(g, e, g->ptmp, NONE, 1, &g->pemb[k - 1], &slot);
          to_predictor(g, e, g->ptmp, 1, g->px);
        } else {
          gather(g, e, g->px, NONE, 1, &g->pemb[k - 1], &slot);
        }
      }
    }
    // Next talker step: the frame's codebook embeddings plus the text row.
    uint32_t tables[QT_MAX_GROUPS], slots[QT_MAX_GROUPS];
    tables[0] = g->cemb, slots[0] = I_CODES;
    for (uint32_t k = 1; k < G; ++k)
      tables[k] = g->pemb[k - 1], slots[k] = I_CODES + k;
    gather(g, e, g->tx, g->text, G, tables, slots);
    stack_forward(g, e, &g->talker, g->tx, 1, g->position);
    norm_args a = {g->tx, g->talker.norm, g->hcat, H, c->talker.eps};
    dispatch(g, e, g->rmsnorm, &a, sizeof a, MTLSizeMake(32, 1, 1), MTLSizeMake(32, 1, 1), 0);
    if (finish(g, cmd, e, t0))
      return -1;

    for (uint32_t i = 0; i < G; ++i)
      if (codes)
        codes[i] = (int32_t)g->I[I_CODES + i];
    if (talker_logits)
      memcpy(talker_logits, g->S + g->tlogits, (size_t)V * 4);
    if (predictor_logits)
      memcpy(predictor_logits, g->S + g->plogits, (size_t)(G - 1) * PV * 4);
    uint32_t code0 = g->I[I_CODES];
    if (code0 == c->codec_eos) {
      g->finished = 1;
      return 1;
    }
    g->I[I_SEEN + code0 / 32] |= 1u << (code0 % 32);
    ++g->position;
    ++g->frames;
    return 0;
  }
}

void qt_gpu_hidden(const qt_gpu *h, float *out) {
  QTEngine *g = (__bridge QTEngine *)h;
  memcpy(out, g->S + g->hcat, (size_t)g->c->talker.hidden * 4);
}

const float *qt_gpu_uniforms(const qt_gpu *h) {
  QTEngine *g = (__bridge QTEngine *)h;
  return g->uniforms;
}

void qt_gpu_get_stats(const qt_gpu *h, qt_gpu_stats *out) {
  QTEngine *g = (__bridge QTEngine *)h;
  *out = (qt_gpu_stats){.wall_ms = g->wall_ms, .gpu_ms = g->gpu_ms, .encode_ms = g->encode_ms,
                        .dispatches = g->dispatches, .position = g->position, .frames = g->frames,
                        .allocated = g->device.currentAllocatedSize};
}

void qt_gpu_device_memory(uint64_t *allocated, uint64_t *working_set) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    *allocated = d ? d.currentAllocatedSize : 0;
    *working_set = d ? d.recommendedMaxWorkingSetSize : 0;
  }
}
