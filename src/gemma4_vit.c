// Modular Gemma 4 ViT image encoder + multimodal projector (E2B, E4B, 26B-A4B
// and 31B). Implements Gemma4VisionModel (16x16 patches, 2D learned position
// embeddings, 2D RoPE theta=100, QKV RMSNorm, scale=1 bidirectional attention,
// GeGLU MLP, 3x3 average pooling * sqrt(H), and embed_vision RMSNormNoScale +
// linear projection, affine or BF16). 26B-A4B and 31B have 27 layers and
// standardize the pooled rows (std_bias/std_scale). E2B and E4B have 16 smaller
// ones and clip the input and output of every projection in them. The weights
// come from the checkpoint or, for GGUF, from the projector beside the model.
// Shares MPS linear execution (vision_metal.h) and Accelerate vDSP/BLAS.
#define ACCELERATE_NEW_LAPACK
#include "affine_load.h"
#include "gemma_media_memory.h"
#include "gemma_mmproj.h"
#include "vision_input.h"
#include "vision_metal.h"
#include "vision_tower.h"
#include "weight_read.h"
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
  G4V_PATCH_DIM = G4V_PATCH_SIDE * G4V_PATCH_SIDE * 3, // 768
  G4V_POS_TABLE = 10240,
};

static const char *const k_bounds[] = {"input_min", "input_max", "output_min", "output_max"};

static int read_mmproj(const void *file, const char *name, uint64_t count, float *dst) {
  return gemma_mmproj_read(file, name, 0, count, dst);
}

static int load_embed_proj(qv_tower *ctx, uint32_t in, uint32_t out,
                           float *dst) {
  if (ctx->file)
    return qv_tower_load(ctx, "embed_vision.embedding_projection.weight", 2, out, in, 0, dst);
  return qd_affine_load(ctx->ck, "embed_vision.embedding_projection", out, in,
                        dst, ctx->error, ctx->error_size);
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
      (!c->clipped &&
       (qv_tower_load(&ctx, "vision_tower.std_bias", 1, (uint64_t)D, 0, 0, NULL) ||
        qv_tower_load(&ctx, "vision_tower.std_scale", 1, (uint64_t)D, 0, 0, NULL))) ||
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
    static const char *const clipped[] = {"self_attn.q_proj", "self_attn.k_proj",
                                          "self_attn.v_proj", "self_attn.o_proj",
                                          "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    for (int i = 0; c->clipped && i < 7 * 4; ++i) {
      snprintf(k, sizeof k, "%s%s.%s", p, clipped[i / 4], k_bounds[i % 4]);
      if (qv_tower_load(&ctx, k, 0, 1, 0, 0, NULL))
        return 0;
    }
  }
  return 1;
}

// Applies one projection of a layer. A clipped one puts its bounded input in
// room, which may be x.
static int linear_layer(qv_tower *ctx, const qv_connector *c, int layer, const char *module,
                        int n, int in, int out, float *x, float *room, float *y) {
  char name[160];
  float bounds[4];
  for (int i = 0; c->clipped && i < 4; ++i) {
    snprintf(name, sizeof name, "vision_tower.encoder.layers.%d.%s.%s", layer, module, k_bounds[i]);
    if (qv_tower_load(ctx, name, 0, 1, 0, 0, bounds + i))
      return -1;
  }
  if (c->clipped) {
    vDSP_vclip(x, 1, bounds, bounds + 1, room, 1, (vDSP_Length)n * (vDSP_Length)in);
    x = room;
  }
  snprintf(name, sizeof name, "vision_tower.encoder.layers.%d.%s.linear.weight", layer, module);
  if (qv_tower_linear(ctx, name, n, in, out, x, y))
    return -1;
  if (c->clipped)
    vDSP_vclip(y, 1, bounds + 2, bounds + 3, y, 1, (vDSP_Length)n * (vDSP_Length)out);
  return 0;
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

// 2D multidimensional RoPE: each head splits into two halves, for x and for y,
// and each half into the two parts that rotate: 36 and 18 channels of 72, 32 and
// 16 of 64.
static void apply_rope_2d(float *x, int n, int n_heads, int head_dim,
                          const float *cos_tab, const float *sin_tab) {
  int cpd = head_dim / 2;
  int hpd = cpd / 2;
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

// The first count rows of one axis of the [2, 10240, D] table.
static int position_rows(qv_tower *ctx, int axis, int count, int D, float *dst) {
  const char *name = "vision_tower.patch_embedder.position_embedding_table";
  const size_t first = (size_t)axis * G4V_POS_TABLE * D, values = (size_t)count * D;
  if (ctx->file) {
    if (!gemma_mmproj_read(ctx->file, name, first, values, dst))
      return 0;
    snprintf(ctx->error, ctx->error_size, "cannot read %s", name);
    return -1;
  }
  const qd_tensor *t = qv_tower_find(ctx->ck, name);
  if (!t || t->dtype != QD_TYPE_BF16 || t->rank != 3 || t->rows != 2 ||
      t->columns != G4V_POS_TABLE ||
      t->bytes != (size_t)2 * G4V_POS_TABLE * D * 2u || count > G4V_POS_TABLE) {
    snprintf(ctx->error, ctx->error_size, "incompatible %s", name);
    return -1;
  }
  int fd = openat(qd_checkpoint_directory(ctx->ck),
                  qd_checkpoint_shard(ctx->ck, t->shard), O_RDONLY);
  if (fd < 0) {
    snprintf(ctx->error, ctx->error_size, "cannot open shard for %s", name);
    return -1;
  }
  uint16_t *raw = malloc(values * 2u);
  int ok = raw && !qd_weight_read_one(fd, raw, t->offset + first * 2u, values * 2u);
  close(fd);
  for (size_t i = 0; ok && i < values; ++i)
    dst[i] = qv_bf16_to_f32(raw[i]);
  free(raw);
  if (!ok)
    snprintf(ctx->error, ctx->error_size, "cannot read %s", name);
  return ok ? 0 : -1;
}

// Columns take rows 0..pW-1 of axis 0, and rows 0..pH-1 of axis 1.
static int add_pos_embed(qv_tower *ctx, float *x, int D, int pH, int pW) {
  float *rx = malloc((size_t)pW * D * sizeof *rx), *ry = malloc((size_t)pH * D * sizeof *ry);
  int status = -1;
  if (!rx || !ry)
    snprintf(ctx->error, ctx->error_size, "cannot allocate Gemma 4 image positions");
  else
    status = position_rows(ctx, 0, pW, D, rx) || position_rows(ctx, 1, pH, D, ry) ? -1 : 0;
  for (int py = 0; !status && py < pH; ++py)
    for (int px = 0; px < pW; ++px) {
      const float *row_x = rx + (size_t)px * D, *row_y = ry + (size_t)py * D;
      float *dst = x + (size_t)(py * pW + px) * D;
      for (int d = 0; d < D; ++d)
        dst[d] += row_x[d] + row_y[d];
    }
  free(rx);
  free(ry);
  return status;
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
  gemma_mmproj file = {.fd = -1};
  if (cfg->mmproj && gemma_mmproj_open(&file, cfg->directory, (uint32_t)OUT, error, size))
    return -1;
  void *gpu = metal ? qv_gpu_open() : NULL;
  size_t bytes[G4V_BUFFERS];
  float *b[G4V_BUFFERS] = {0};
  gemma4_vit_sizes((size_t)D, (size_t)H, (size_t)FF, (size_t)OUT, (size_t)M, bytes);
  int complete = 1;
  for (int i = 0; i < G4V_BUFFERS; ++i)
    complete &= (b[i] = i < G4V_SHARED ? qv_alloc(gpu, bytes[i]) : malloc(bytes[i])) != NULL;
  qv_tower ctx = {
      .ck = ck,
      .family = "Gemma 4",
      .weight = b[G4V_WEIGHT],
      .vec = b[G4V_VEC],
      .gpu = gpu,
      .error = error,
      .error_size = size,
      .file = cfg->mmproj ? &file : NULL,
      .read = read_mmproj,
  };
  float *x = b[G4V_X], *y = b[G4V_Y], *q = b[G4V_Q], *k = b[G4V_K], *v = b[G4V_V];
  float *gate = b[G4V_GATE], *up = b[G4V_UP], *tmp = b[G4V_TMP];
  float *cos_tab = b[G4V_COS], *sin_tab = b[G4V_SIN];
  float *std_b = b[G4V_STD_BIAS], *std_s = b[G4V_STD_SCALE];
  float *pooled = b[G4V_POOLED], *proj_out = b[G4V_PROJECTED];
  im->features = malloc((size_t)M * OUT * sizeof(uint16_t));

  if (!complete || !im->features) {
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

  // 2. Vision Transformer layers. Clipped inputs go to buffers that are free then.
  for (int l = 0; l < cfg->depth; ++l) {
    char qn_name[128], kn_name[128];
    snprintf(qn_name, sizeof qn_name,
             "vision_tower.encoder.layers.%d.self_attn.q_norm.weight", l);
    snprintf(kn_name, sizeof kn_name,
             "vision_tower.encoder.layers.%d.self_attn.k_norm.weight", l);

    if (norm_layer(&ctx, l, "input_layernorm.weight", N, D, x, y) ||
        linear_layer(&ctx, cfg, l, "self_attn.q_proj", N, D, D, y, gate, q) ||
        linear_layer(&ctx, cfg, l, "self_attn.k_proj", N, D, D, y, gate, k) ||
        linear_layer(&ctx, cfg, l, "self_attn.v_proj", N, D, D, y, gate, v) ||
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

    if (linear_layer(&ctx, cfg, l, "self_attn.o_proj", N, D, D, y, y, q) ||
        norm_layer(&ctx, l, "post_attention_layernorm.weight", N, D, q, y))
      goto done;
    vDSP_vadd(x, 1, y, 1, x, 1, (vDSP_Length)((size_t)N * D));

    if (norm_layer(&ctx, l, "pre_feedforward_layernorm.weight", N, D, x, y) ||
        linear_layer(&ctx, cfg, l, "mlp.gate_proj", N, D, FF, y, q, gate) ||
        linear_layer(&ctx, cfg, l, "mlp.up_proj", N, D, FF, y, q, up))
      goto done;
    geglu(gate, up, N * FF, tmp);
    if (linear_layer(&ctx, cfg, l, "mlp.down_proj", N, FF, D, gate, gate, q) ||
        norm_layer(&ctx, l, "post_feedforward_layernorm.weight", N, D, q, y))
      goto done;
    vDSP_vadd(x, 1, y, 1, x, 1, (vDSP_Length)((size_t)N * D));
  }

  // 3. 3x3 average pool * sqrt(D), then standardize (x - std_bias) * std_scale
  if (!cfg->clipped &&
      (qv_tower_load(&ctx, "vision_tower.std_bias", 1, (uint64_t)D, 0, 0, std_b) ||
       qv_tower_load(&ctx, "vision_tower.std_scale", 1, (uint64_t)D, 0, 0, std_s)))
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
        dst[d] = cfg->clipped ? dst[d] * pool_scale : (dst[d] * pool_scale - std_b[d]) * std_s[d];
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
  for (int i = gpu ? G4V_SHARED : 0; i < G4V_BUFFERS; ++i)
    free(b[i]);
  qv_gpu_close(gpu);
  if (file.gguf)
    gemma_mmproj_close(&file);
  if (rc) {
    free(im->features);
    im->features = NULL;
  }
  return rc;
}
