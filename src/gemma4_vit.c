// Modular Gemma 4 ViT image encoder + multimodal projector (26B-A4B / 31B).
// Implements the 27-layer Gemma4VisionModel (16x16 patches, 2D learned position
// embeddings, 2D RoPE theta=100, QKV RMSNorm, scale=1 bidirectional attention,
// GeGLU MLP, 3x3 average pooling * sqrt(H), std_bias/std_scale, and
// embed_vision RMSNormNoScale + affine Q4/BF16 linear projection).
// Shares MPS linear execution (vision_metal.h) and Accelerate vDSP/BLAS.
#define ACCELERATE_NEW_LAPACK
#include "vision_input.h"
#include "vision_metal.h"
#include "vision_tower.h"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
  G4V_PATCH_SIDE = 16,
  G4V_POOL = 3,
  G4V_PATCH_DIM = G4V_PATCH_SIDE * G4V_PATCH_SIDE * 3, // 768
  G4V_POS_TABLE = 10240,
  G4V_MAX_SOFT = 280,
};

static int load_embed_proj(qv_tower *ctx, uint32_t in, uint32_t out,
                           float *dst) {
  const char *wname = "embed_vision.embedding_projection.weight";
  const qd_tensor *wt = qv_tower_find(ctx->ck, wname);
  if (!wt) {
    snprintf(ctx->error, ctx->error_size, "missing %s", wname);
    return -1;
  }
  if (wt->dtype == QD_TYPE_BF16)
    return qv_tower_load(ctx, wname, 2, out, in, 0, dst);

  // MLX affine 4-bit, group 64
  const qd_tensor *st =
      qv_tower_find(ctx->ck, "embed_vision.embedding_projection.scales");
  const qd_tensor *bt =
      qv_tower_find(ctx->ck, "embed_vision.embedding_projection.biases");
  uint32_t packed = in / 8u, groups = in / 64u;
  if (wt->dtype != QD_TYPE_U32 || wt->rank != 2 || wt->rows != out ||
      wt->columns != packed || wt->bytes != (size_t)out * packed * 4u || !st ||
      st->dtype != QD_TYPE_BF16 || st->rank != 2 || st->rows != out ||
      st->columns != groups || st->bytes != (size_t)out * groups * 2u || !bt ||
      bt->dtype != QD_TYPE_BF16 || bt->rank != 2 || bt->rows != out ||
      bt->columns != groups || bt->bytes != (size_t)out * groups * 2u) {
    snprintf(ctx->error, ctx->error_size,
             "incompatible embed_vision.embedding_projection layout");
    return -1;
  }
  if (!dst)
    return 0;

  uint32_t *wraw = malloc(wt->bytes);
  uint16_t *sraw = malloc(st->bytes);
  uint16_t *braw = malloc(bt->bytes);
  int ok = wraw && sraw && braw;
  if (ok) {
    const qd_tensor *ts[3] = {wt, st, bt};
    void *ps[3] = {wraw, sraw, braw};
    for (int k = 0; ok && k < 3; ++k) {
      int fd = openat(qd_checkpoint_directory(ctx->ck),
                      qd_checkpoint_shard(ctx->ck, ts[k]->shard), O_RDONLY);
      if (fd < 0)
        ok = 0;
      else {
        ok = pread(fd, ps[k], ts[k]->bytes, (off_t)ts[k]->offset) ==
             (ssize_t)ts[k]->bytes;
        close(fd);
      }
    }
  }
  if (ok) {
    size_t total = (size_t)out * in;
    for (size_t i = 0; i < total; ++i) {
      uint32_t q = (wraw[i >> 3] >> (4u * (i & 7u))) & 15u;
      float sc = qv_bf16_to_f32(sraw[i >> 6]);
      float bi = qv_bf16_to_f32(braw[i >> 6]);
      dst[i] = qv_bf16_to_f32(qv_f32_to_bf16(fmaf((float)q, sc, bi)));
    }
  } else {
    snprintf(ctx->error, ctx->error_size,
             "cannot read embed_vision.embedding_projection");
  }
  free(wraw);
  free(sraw);
  free(braw);
  return ok ? 0 : -1;
}

int qv_gemma4_vit_weights(const qv_connector *c, const qd_checkpoint *ck) {
  char error[192] = {0};
  qv_tower ctx = {.ck = ck, .family = "Gemma 4", .error = error,
                  .error_size = sizeof error};
  int D = c->width, H = c->head, FF = c->ff;
  if (qv_tower_load(&ctx, "vision_tower.patch_embedder.input_proj.weight", 2,
                (uint64_t)D, G4V_PATCH_DIM, 0, NULL) ||
      qv_tower_load(&ctx, "vision_tower.patch_embedder.position_embedding_table", 3,
                2, G4V_POS_TABLE, (uint64_t)D, NULL) ||
      qv_tower_load(&ctx, "vision_tower.std_bias", 1, (uint64_t)D, 0, 0, NULL) ||
      qv_tower_load(&ctx, "vision_tower.std_scale", 1, (uint64_t)D, 0, 0, NULL) ||
      load_embed_proj(&ctx, (uint32_t)D, (uint32_t)c->out, NULL))
    return 0;
  for (int l = 0; l < c->depth; ++l) {
    char p[96], k[160];
    snprintf(p, sizeof p, "vision_tower.encoder.layers.%d.", l);
#define CHK2(suf, r, col)                                                      \
  (snprintf(k, sizeof k, "%s%s", p, suf),                                      \
   qv_tower_load(&ctx, k, 2, (uint64_t)(r), (uint64_t)(col), 0, NULL))
#define CHK1(suf, r)                                                           \
  (snprintf(k, sizeof k, "%s%s", p, suf),                                      \
   qv_tower_load(&ctx, k, 1, (uint64_t)(r), 0, 0, NULL))
    if (CHK1("input_layernorm.weight", D) ||
        CHK1("post_attention_layernorm.weight", D) ||
        CHK1("pre_feedforward_layernorm.weight", D) ||
        CHK1("post_feedforward_layernorm.weight", D) ||
        CHK1("self_attn.q_norm.weight", H) ||
        CHK1("self_attn.k_norm.weight", H) ||
        CHK2("self_attn.q_proj.linear.weight", D, D) ||
        CHK2("self_attn.k_proj.linear.weight", D, D) ||
        CHK2("self_attn.v_proj.linear.weight", D, D) ||
        CHK2("self_attn.o_proj.linear.weight", D, D) ||
        CHK2("mlp.gate_proj.linear.weight", FF, D) ||
        CHK2("mlp.up_proj.linear.weight", FF, D) ||
        CHK2("mlp.down_proj.linear.weight", D, FF))
      return 0;
#undef CHK1
#undef CHK2
  }
  return 1;
}

static int linear_layer(qv_tower *ctx, int layer, const char *suffix, int n,
                        int in, int out, const float *x, float *y) {
  char name[160];
  snprintf(name, sizeof name, "vision_tower.encoder.layers.%d.%s", layer,
           suffix);
  return qv_tower_linear(ctx, name, n, in, out, x, y);
}

static int norm_layer(qv_tower *ctx, int layer, const char *suffix, int n, int dim,
                      const float *x, float *y) {
  char name[160];
  snprintf(name, sizeof name, "vision_tower.encoder.layers.%d.%s", layer,
           suffix);
  if (qv_tower_load(ctx, name, 1, (uint64_t)dim, 0, 0, ctx->vec))
    return -1;
  qv_rms_norm(x, ctx->vec, y, n, dim, 1e-6f);
  return 0;
}

static void geglu_part(float *gate, const float *up, int n, float *tmp) {
  for (int i = 0; i < n; ++i) {
    float a = gate[i];
    float z = 0.7978845608f * a * (1.0f + 0.044715f * a * a);
    tmp[i] = z < -10.0f ? -10.0f : (z > 10.0f ? 10.0f : z);
  }
  vvtanhf(tmp, tmp, &n);
  for (int i = 0; i < n; ++i)
    gate[i] = 0.5f * gate[i] * (1.0f + tmp[i]) * up[i];
}

static void geglu(float *gate, const float *up, int n, float *tmp) {
  const int tile = 16384;
  dispatch_apply((size_t)((n + tile - 1) / tile), DISPATCH_APPLY_AUTO,
                 ^(size_t idx) {
                   int start = (int)idx * tile;
                   int count = n - start < tile ? n - start : tile;
                   geglu_part(gate + start, up + start, count, tmp + start);
                 });
}

// 2D multidimensional RoPE: head_dim=72 splits into two 36-channel halves
// (x-coordinate on 0..35, y-coordinate on 36..71), each rotated by half=18.
static void apply_rope_2d(float *x, int n, int n_heads, int head_dim,
                          const float *cos_tab, const float *sin_tab) {
  int cpd = head_dim / 2; // 36
  int hpd = cpd / 2;      // 18
  int D = n_heads * head_dim;
  for (int i = 0; i < n; ++i) {
    const float *cx = cos_tab + (size_t)i * cpd;
    const float *sx = sin_tab + (size_t)i * cpd;
    const float *cy = cx + hpd;
    const float *sy = sx + hpd;
    for (int h = 0; h < n_heads; ++h) {
      float *v = x + (size_t)i * D + h * head_dim;
      for (int j = 0; j < hpd; ++j) {
        float u0 = v[j], u1 = v[j + hpd];
        v[j] = u0 * cx[j] - u1 * sx[j];
        v[j + hpd] = u1 * cx[j] + u0 * sx[j];
        float w0 = v[cpd + j], w1 = v[cpd + j + hpd];
        v[cpd + j] = w0 * cy[j] - w1 * sy[j];
        v[cpd + j + hpd] = w1 * cy[j] + w0 * sy[j];
      }
    }
  }
}

// Load only rows 0..pW-1 (axis 0) and 0..pH-1 (axis 1) from [2, 10240, D].
static int add_pos_embed(qv_tower *ctx, float *x, int D, int pH, int pW) {
  const char *name = "vision_tower.patch_embedder.position_embedding_table";
  const qd_tensor *t = qv_tower_find(ctx->ck, name);
  if (!t || t->dtype != QD_TYPE_BF16 || t->rank != 3 || t->rows != 2 ||
      t->columns != G4V_POS_TABLE ||
      t->bytes != (size_t)2 * G4V_POS_TABLE * D * 2u || pW > G4V_POS_TABLE ||
      pH > G4V_POS_TABLE) {
    snprintf(ctx->error, ctx->error_size, "incompatible %s", name);
    return -1;
  }
  int fd = openat(qd_checkpoint_directory(ctx->ck),
                  qd_checkpoint_shard(ctx->ck, t->shard), O_RDONLY);
  if (fd < 0) {
    snprintf(ctx->error, ctx->error_size, "cannot open shard for %s", name);
    return -1;
  }
  size_t bx = (size_t)pW * D * 2u, by = (size_t)pH * D * 2u;
  uint16_t *rx = malloc(bx), *ry = malloc(by);
  int ok = rx && ry &&
           pread(fd, rx, bx, (off_t)t->offset) == (ssize_t)bx &&
           pread(fd, ry, by,
                 (off_t)(t->offset + (size_t)G4V_POS_TABLE * D * 2u)) ==
               (ssize_t)by;
  close(fd);
  if (!ok) {
    free(rx);
    free(ry);
    snprintf(ctx->error, ctx->error_size, "cannot read %s", name);
    return -1;
  }
  for (int py = 0; py < pH; ++py) {
    const uint16_t *row_y = ry + (size_t)py * D;
    for (int px = 0; px < pW; ++px) {
      const uint16_t *row_x = rx + (size_t)px * D;
      float *dst = x + (size_t)(py * pW + px) * D;
      for (int d = 0; d < D; ++d)
        dst[d] += qv_bf16_to_f32(row_x[d]) + qv_bf16_to_f32(row_y[d]);
    }
  }
  free(rx);
  free(ry);
  return 0;
}

int qv_gemma4_vit_encode(const qv_connector *cfg, const qd_checkpoint *ck,
                         qv_image *im, const uint8_t *rgba, int metal,
                         char *error, size_t size) {
  if (!im->height || !im->width || im->height > G4V_MAX_SOFT ||
      im->width > G4V_MAX_SOFT || im->height * im->width > G4V_MAX_SOFT) {
    snprintf(error, size, "invalid Gemma 4 image grid");
    return -1;
  }
  int sH = (int)im->height, sW = (int)im->width, M = sH * sW;
  int pH = sH * G4V_POOL, pW = sW * G4V_POOL, N = pH * pW;
  int D = cfg->width, H = cfg->head, FF = cfg->ff, OUT = cfg->out;
  int n_heads = D / H, cpd = H / 2, hpd = cpd / 2;
  int img_w = pW * G4V_PATCH_SIDE;

  int rc = -1;
  void *gpu = metal ? qv_gpu_open() : NULL;
  size_t max_w = (size_t)(FF > OUT ? FF : OUT) * D;
  qv_tower ctx = {
      .ck = ck,
      .family = "Gemma 4",
      .weight = qv_alloc(gpu, max_w * sizeof(float)),
      .vec = malloc((size_t)D * sizeof(float)),
      .gpu = gpu,
      .error = error,
      .error_size = size,
  };
  float *x = qv_alloc(gpu, (size_t)N * D * sizeof(float));
  float *y = qv_alloc(gpu, (size_t)N * D * sizeof(float));
  float *q = qv_alloc(gpu, (size_t)N * D * sizeof(float));
  float *k = qv_alloc(gpu, (size_t)N * D * sizeof(float));
  float *v = qv_alloc(gpu, (size_t)N * D * sizeof(float));
  float *gate = qv_alloc(gpu, (size_t)N * FF * sizeof(float));
  float *up = qv_alloc(gpu, (size_t)N * FF * sizeof(float));
  size_t attn_sc = (size_t)QV_ATTN_WORKERS * QV_ATTN_TILE * N;
  size_t gelu_sc = (size_t)N * FF;
  float *tmp = malloc((attn_sc > gelu_sc ? attn_sc : gelu_sc) * sizeof(float));
  float *cos_tab = malloc((size_t)N * cpd * sizeof(float));
  float *sin_tab = malloc((size_t)N * cpd * sizeof(float));
  float *std_b = malloc((size_t)D * sizeof(float));
  float *std_s = malloc((size_t)D * sizeof(float));
  float *pooled = qv_alloc(gpu, (size_t)M * D * sizeof(float));
  float *proj_out = qv_alloc(gpu, (size_t)M * OUT * sizeof(float));
  im->features = malloc((size_t)M * OUT * sizeof(uint16_t));

  if (!ctx.weight || !ctx.vec || !x || !y || !q || !k || !v || !gate || !up ||
      !tmp || !cos_tab || !sin_tab || !std_b || !std_s || !pooled ||
      !proj_out || !im->features) {
    snprintf(error, size, "cannot allocate Gemma 4 vision buffers");
    goto done;
  }

  // 1. Patchify RGBA -> [N, 768] in [-1, 1] (uses gate buffer as patch scratch)
  //    and precompute 2D RoPE cos/sin tables (theta = 100.0).
  float inv_freq[32];
  for (int j = 0; j < hpd; ++j)
    inv_freq[j] = powf(100.0f, -(2.0f / (float)cpd) * (float)j);
  for (int py = 0; py < pH; ++py) {
    for (int px = 0; px < pW; ++px) {
      int idx = py * pW + px;
      float *dst = gate + (size_t)idx * G4V_PATCH_DIM;
      for (int a = 0; a < G4V_PATCH_SIDE; ++a) {
        const uint8_t *src =
            rgba + ((size_t)(py * G4V_PATCH_SIDE + a) * img_w +
                    (size_t)px * G4V_PATCH_SIDE) *
                       4u;
        for (int b = 0; b < G4V_PATCH_SIDE; ++b) {
          dst[(a * G4V_PATCH_SIDE + b) * 3 + 0] = src[b * 4 + 0] / 127.5f - 1.0f;
          dst[(a * G4V_PATCH_SIDE + b) * 3 + 1] = src[b * 4 + 1] / 127.5f - 1.0f;
          dst[(a * G4V_PATCH_SIDE + b) * 3 + 2] = src[b * 4 + 2] / 127.5f - 1.0f;
        }
      }
      float *cx = cos_tab + (size_t)idx * cpd;
      float *sx = sin_tab + (size_t)idx * cpd;
      for (int j = 0; j < hpd; ++j) {
        float ax = (float)px * inv_freq[j], ay = (float)py * inv_freq[j];
        cx[j] = cosf(ax);
        sx[j] = sinf(ax);
        cx[hpd + j] = cosf(ay);
        sx[hpd + j] = sinf(ay);
      }
    }
  }

  if (qv_tower_load(&ctx, "vision_tower.patch_embedder.input_proj.weight", 2,
                (uint64_t)D, G4V_PATCH_DIM, 0, ctx.weight) ||
      qv_tower_matmul(&ctx, gate, ctx.weight, x, N, G4V_PATCH_DIM, D) ||
      add_pos_embed(&ctx, x, D, pH, pW))
    goto done;

  // 2. 27 Vision Transformer layers
  for (int l = 0; l < cfg->depth; ++l) {
    char qn_name[128], kn_name[128];
    snprintf(qn_name, sizeof qn_name,
             "vision_tower.encoder.layers.%d.self_attn.q_norm.weight", l);
    snprintf(kn_name, sizeof kn_name,
             "vision_tower.encoder.layers.%d.self_attn.k_norm.weight", l);

    if (norm_layer(&ctx, l, "input_layernorm.weight", N, D, x, y) ||
        linear_layer(&ctx, l, "self_attn.q_proj.linear.weight", N, D, D, y,
                     q) ||
        linear_layer(&ctx, l, "self_attn.k_proj.linear.weight", N, D, D, y,
                     k) ||
        linear_layer(&ctx, l, "self_attn.v_proj.linear.weight", N, D, D, y,
                     v) ||
        qv_tower_load(&ctx, qn_name, 1, (uint64_t)H, 0, 0, ctx.vec))
      goto done;
    qv_rms_norm(q, ctx.vec, q, N * n_heads, H, 1e-6f);
    if (qv_tower_load(&ctx, kn_name, 1, (uint64_t)H, 0, 0, ctx.vec))
      goto done;
    qv_rms_norm(k, ctx.vec, k, N * n_heads, H, 1e-6f);
    qv_rms_norm(v, NULL, v, N * n_heads, H, 1e-6f);

    apply_rope_2d(q, N, n_heads, H, cos_tab, sin_tab);
    apply_rope_2d(k, N, n_heads, H, cos_tab, sin_tab);
    // Scale 1: queries and keys are normalized above.
    qv_attention(q, k, v, N, H, n_heads, n_heads, 1.0f, tmp, y);

    if (linear_layer(&ctx, l, "self_attn.o_proj.linear.weight", N, D, D, y,
                     q) ||
        norm_layer(&ctx, l, "post_attention_layernorm.weight", N, D, q, y))
      goto done;
    vDSP_vadd(x, 1, y, 1, x, 1, (vDSP_Length)((size_t)N * D));

    if (norm_layer(&ctx, l, "pre_feedforward_layernorm.weight", N, D, x, y) ||
        linear_layer(&ctx, l, "mlp.gate_proj.linear.weight", N, D, FF, y,
                     gate) ||
        linear_layer(&ctx, l, "mlp.up_proj.linear.weight", N, D, FF, y, up))
      goto done;
    geglu(gate, up, N * FF, tmp);
    if (linear_layer(&ctx, l, "mlp.down_proj.linear.weight", N, FF, D, gate,
                     q) ||
        norm_layer(&ctx, l, "post_feedforward_layernorm.weight", N, D, q, y))
      goto done;
    vDSP_vadd(x, 1, y, 1, x, 1, (vDSP_Length)((size_t)N * D));
  }

  // 3. 3x3 average pool * sqrt(D), then standardize (x - std_bias) * std_scale
  if (qv_tower_load(&ctx, "vision_tower.std_bias", 1, (uint64_t)D, 0, 0, std_b) ||
      qv_tower_load(&ctx, "vision_tower.std_scale", 1, (uint64_t)D, 0, 0, std_s))
    goto done;
  float pool_scale = sqrtf((float)D) / (float)(G4V_POOL * G4V_POOL);
  for (int sy = 0; sy < sH; ++sy) {
    for (int sx = 0; sx < sW; ++sx) {
      float *dst = pooled + (size_t)(sy * sW + sx) * D;
      memset(dst, 0, (size_t)D * sizeof(float));
      for (int dy = 0; dy < G4V_POOL; ++dy) {
        for (int dx = 0; dx < G4V_POOL; ++dx) {
          const float *src =
              x + (size_t)((sy * G4V_POOL + dy) * pW + (sx * G4V_POOL + dx)) * D;
          vDSP_vadd(dst, 1, src, 1, dst, 1, (vDSP_Length)D);
        }
      }
      for (int d = 0; d < D; ++d)
        dst[d] = (dst[d] * pool_scale - std_b[d]) * std_s[d];
    }
  }

  // 4. Multimodal embedder: RMSNormNoScale -> embed_vision.embedding_projection
  qv_rms_norm(pooled, NULL, pooled, M, D, 1e-6f);
  if (load_embed_proj(&ctx, (uint32_t)D, (uint32_t)OUT, ctx.weight) ||
      qv_tower_matmul(&ctx, pooled, ctx.weight, proj_out, M, D, OUT))
    goto done;

  size_t total = (size_t)M * OUT;
  for (size_t j = 0; j < total; ++j) {
    if (!isfinite(proj_out[j])) {
      snprintf(error, size, "nonfinite Gemma 4 vision feature");
      goto done;
    }
    im->features[j] = qv_f32_to_bf16(proj_out[j]);
  }
  rc = 0;

done:
  if (gpu) {
    qv_gpu_close(gpu);
  } else {
    free(ctx.weight);
    free(x);
    free(y);
    free(q);
    free(k);
    free(v);
    free(gate);
    free(up);
    free(pooled);
    free(proj_out);
  }
  free(ctx.vec);
  free(tmp);
  free(cos_tab);
  free(sin_tab);
  free(std_b);
  free(std_s);
  if (rc) {
    free(im->features);
    im->features = NULL;
  }
  return rc;
}
