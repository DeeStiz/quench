// Native MLX C LTX-2.5 2x Spatial Latent Upsampler (LatentUpsampler).
// Un-normalizes video latents with VAE per_channel_statistics, runs 3D ResBlocks
// + 2D Conv/PixelShuffle(2) + 3D post-ResBlocks, then re-normalizes for Stage 2.
#include "ltx.h"
#include "weight_read.h"
#include <mlx/c/mlx.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef mlx_array A;

typedef struct {
  mlx_stream stream;
  mlx_map_string_to_array up_w;
  mlx_map_string_to_array vae_w;
  A handles[2048];
  int used;
  bool ok;
} UpCtx;

static void up_err(const char *msg, void *arg) {
  (void)arg;
  fprintf(stderr, "LTX MLX upscale: %s\n", msg);
}

static A u_hold(UpCtx *c, A x) {
  if (!x.ctx || c->used >= (int)(sizeof c->handles / sizeof *c->handles)) {
    fprintf(stderr, "LTX MLX upscale: handle pool exhausted (%d)\n", c->used);
    c->ok = false;
    return (A){0};
  }
  c->handles[c->used++] = x;
  return x;
}

static void u_release(UpCtx *c, int mark) {
  while (c->used > mark)
    mlx_array_free(c->handles[--c->used]);
}

static A u_finish(UpCtx *c, int mark, A x) {
  if (!c->ok || !x.ctx)
    return (A){0};
  if (mlx_array_eval(x)) {
    c->ok = false;
    return (A){0};
  }
  A copy = mlx_array_new();
  if (mlx_array_set(&copy, x)) {
    c->ok = false;
    mlx_array_free(copy);
    return (A){0};
  }
  u_release(c, mark);
  return u_hold(c, copy);
}

#define UOP(c, fn, ...)                                                        \
  ({                                                                           \
    A r_ = mlx_array_new();                                                    \
    if (!(c)->ok || mlx_##fn(&r_, __VA_ARGS__, (c)->stream)) {                 \
      (c)->ok = false;                                                         \
      mlx_array_free(r_);                                                      \
      r_ = (A){0};                                                             \
    } else {                                                                   \
      r_ = u_hold((c), r_);                                                    \
    }                                                                          \
    r_;                                                                        \
  })

#define UDIMS(...)                                                             \
  (int[]){__VA_ARGS__}, sizeof((int[]){__VA_ARGS__}) / sizeof(int)

static A u_get(UpCtx *c, mlx_map_string_to_array map, const char *name,
               mlx_dtype dt) {
  A w = mlx_array_new();
  if (!c->ok || mlx_map_string_to_array_get(&w, map, name)) {
    fprintf(stderr, "LTX MLX upscale: missing tensor %s\n", name);
    c->ok = false;
    mlx_array_free(w);
    return (A){0};
  }
  w = u_hold(c, w);
  if (mlx_array_dtype(w) != dt)
    w = UOP(c, astype, w, dt);
  return w;
}

static A u_silu(UpCtx *c, A x) {
  return UOP(c, multiply, x, UOP(c, sigmoid, x));
}

// GroupNorm(32, C, eps=1e-5) on NDHWC [1, T, H, W, C] in F32.
static A group_norm_3d(UpCtx *c, A x, const char *prefix) {
  int t = mlx_array_dim(x, 1), h = mlx_array_dim(x, 2),
      w = mlx_array_dim(x, 3), ch = mlx_array_dim(x, 4);
  int g = 32, cpg = ch / g;
  int sp = t * h * w;
  A y = UOP(c, reshape, x, UDIMS(sp, g, cpg));
  y = UOP(c, transpose_axes, y, UDIMS(1, 0, 2));
  y = UOP(c, reshape, y, UDIMS(g, sp * cpg));
  const A no_p = {0};
  y = UOP(c, fast_layer_norm, y, no_p, no_p, 1e-5f);
  y = UOP(c, reshape, y, UDIMS(g, t, h, w, cpg));
  y = UOP(c, transpose_axes, y, UDIMS(1, 2, 3, 0, 4));
  y = UOP(c, reshape, y, UDIMS(1, t, h, w, ch));
  char wk[128], bk[128];
  snprintf(wk, sizeof wk, "%s.weight", prefix);
  snprintf(bk, sizeof bk, "%s.bias", prefix);
  y = UOP(c, multiply, y, u_get(c, c->up_w, wk, MLX_FLOAT32));
  return UOP(c, add, y, u_get(c, c->up_w, bk, MLX_FLOAT32));
}

// Conv3d 3x3x3 pad=1 in BF16 (NDHWC) with F32 return for GroupNorm/residuals.
static A conv3d_layer(UpCtx *c, A x, const char *prefix) {
  char wk[128], bk[128];
  snprintf(wk, sizeof wk, "%s.weight", prefix);
  snprintf(bk, sizeof bk, "%s.bias", prefix);
  A xb = UOP(c, astype, x, MLX_BFLOAT16);
  // PyTorch [Cout, Cin, kD, kH, kW] -> MLX [Cout, kD, kH, kW, Cin]
  A w = UOP(c, transpose_axes, u_get(c, c->up_w, wk, MLX_BFLOAT16),
            UDIMS(0, 2, 3, 4, 1));
  A y = UOP(c, conv3d, xb, w, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
  y = UOP(c, astype, y, MLX_FLOAT32);
  return UOP(c, add, y, u_get(c, c->up_w, bk, MLX_FLOAT32));
}

static A resblock_3d(UpCtx *c, A x, const char *prefix) {
  int mark = c->used;
  char k[128];
  snprintf(k, sizeof k, "%s.conv1", prefix);
  A h = conv3d_layer(c, x, k);
  snprintf(k, sizeof k, "%s.norm1", prefix);
  h = u_silu(c, group_norm_3d(c, h, k));
  snprintf(k, sizeof k, "%s.conv2", prefix);
  h = conv3d_layer(c, h, k);
  snprintf(k, sizeof k, "%s.norm2", prefix);
  h = group_norm_3d(c, h, k);
  return u_finish(c, mark, u_silu(c, UOP(c, add, h, x)));
}

static bool load_st(const char *path, mlx_map_string_to_array *out) {
  *out = mlx_map_string_to_array_new();
  mlx_map_string_to_string meta = mlx_map_string_to_string_new();
  mlx_stream cpu = mlx_default_cpu_stream_new();
  int rc = mlx_load_safetensors(out, &meta, path, cpu);
  mlx_stream_free(cpu);
  mlx_map_string_to_string_free(meta);
  return rc == 0;
}

sd_tensor_t *ltx_upscale_latent(const char *dir, const sd_tensor_t *latent) {
  if (!dir || !latent || sd_tensor_type(latent) != SD_TENSOR_F32 ||
      sd_tensor_rank(latent) < 4 || sd_tensor_dim(latent, 3) != 128)
    return NULL;
  int lw = (int)sd_tensor_dim(latent, 0);
  int lh = (int)sd_tensor_dim(latent, 1);
  int lt = (int)sd_tensor_dim(latent, 2);
  if (lw <= 0 || lh <= 0 || lt <= 0)
    return NULL;

  char up_path[4096], vae_path[4096];
  if (snprintf(up_path, sizeof up_path, "%s/%s", dir, LTX_UPSCALER) >=
          (int)sizeof up_path ||
      snprintf(vae_path, sizeof vae_path, "%s/%s", dir, LTX_VAE) >=
          (int)sizeof vae_path)
    return NULL;

  UpCtx ctx = {.ok = true};
  mlx_set_error_handler(up_err, NULL, NULL);
  ctx.stream = mlx_default_gpu_stream_new();
  size_t old_limit = 0;
  mlx_set_cache_limit(&old_limit, 1024u << 20);
  if (!load_st(up_path, &ctx.up_w) || !load_st(vae_path, &ctx.vae_w)) {
    fprintf(stderr, "LTX MLX upscale: failed to load %s or %s\n", up_path,
            vae_path);
    ctx.ok = false;
  }

  sd_tensor_t *out = NULL;
  if (ctx.ok) {
    // sd_tensor [lw, lh, lt, 128, 1] -> row-major [1, 128, lt, lh, lw]
    A z = u_hold(&ctx, mlx_array_new_data(sd_tensor_data(latent),
                                          UDIMS(1, 128, lt, lh, lw),
                                          MLX_FLOAT32));
    // Un-normalize with video VAE per_channel_statistics before upscaling.
    A mean = UOP(&ctx, reshape,
                 u_get(&ctx, ctx.vae_w, "per_channel_statistics.mean-of-means",
                       MLX_FLOAT32),
                 UDIMS(1, 128, 1, 1, 1));
    A stdv = UOP(&ctx, reshape,
                 u_get(&ctx, ctx.vae_w, "per_channel_statistics.std-of-means",
                       MLX_FLOAT32),
                 UDIMS(1, 128, 1, 1, 1));
    A x = UOP(&ctx, add, UOP(&ctx, multiply, z, stdv), mean);
    // [1, 128, lt, lh, lw] -> NDHWC [1, lt, lh, lw, 128]
    x = UOP(&ctx, transpose_axes, x, UDIMS(0, 2, 3, 4, 1));

    int mark = ctx.used;
    x = conv3d_layer(&ctx, x, "initial_conv");
    x = u_silu(&ctx, group_norm_3d(&ctx, x, "initial_norm"));
    x = u_finish(&ctx, mark, x);

    for (int i = 0; i < 4; i++) {
      char k[64];
      snprintf(k, sizeof k, "res_blocks.%d", i);
      x = resblock_3d(&ctx, x, k);
    }

    // Spatial 2x upsample: [1, lt, lh, lw, 1024] -> [lt, lh, lw, 1024] ->
    // Conv2d 3x3 (1024 -> 4096) -> PixelShuffle(2) -> [1, lt, lh*2, lw*2, 1024]
    mark = ctx.used;
    A x2 = UOP(&ctx, astype, UOP(&ctx, reshape, x, UDIMS(lt, lh, lw, 1024)),
               MLX_BFLOAT16);
    A uw = UOP(&ctx, transpose_axes,
               u_get(&ctx, ctx.up_w, "upsampler.0.weight", MLX_BFLOAT16),
               UDIMS(0, 2, 3, 1));
    x2 = UOP(&ctx, conv2d, x2, uw, 1, 1, 1, 1, 1, 1, 1);
    x2 = UOP(&ctx, add, UOP(&ctx, astype, x2, MLX_FLOAT32),
             u_get(&ctx, ctx.up_w, "upsampler.0.bias", MLX_FLOAT32));
    // PyTorch PixelShuffle(2): channel dim 4096 is [C=1024, pH=2, pW=2].
    x2 = UOP(&ctx, reshape, x2, UDIMS(lt, lh, lw, 1024, 2, 2));
    x2 = UOP(&ctx, transpose_axes, x2, UDIMS(0, 1, 4, 2, 5, 3));
    x = u_finish(&ctx, mark,
                 UOP(&ctx, reshape, x2, UDIMS(1, lt, lh * 2, lw * 2, 1024)));

    for (int i = 0; i < 4; i++) {
      char k[64];
      snprintf(k, sizeof k, "post_upsample_res_blocks.%d", i);
      x = resblock_3d(&ctx, x, k);
    }

    x = conv3d_layer(&ctx, x, "final_conv");
    // NDHWC [1, lt, lh*2, lw*2, 128] -> [1, 128, lt, lh*2, lw*2]
    x = UOP(&ctx, transpose_axes, x, UDIMS(0, 4, 1, 2, 3));
    // Re-normalize back into DiT latent space: (x - mean) / std
    x = UOP(&ctx, divide, UOP(&ctx, subtract, x, mean), stdv);
    x = UOP(&ctx, contiguous, x, false);

    if (ctx.ok && !mlx_array_eval(x)) {
      const float *data = mlx_array_data_float32(x);
      if (data) {
        size_t n = (size_t)128 * (size_t)lt * (size_t)(lh * 2) * (size_t)(lw * 2);
        out = sd_tensor_create(SD_TENSOR_F32, 5,
                               (int64_t[]){lw * 2, lh * 2, lt, 128, 1}, data,
                               n * sizeof(float));
      }
    }
  }

  u_release(&ctx, 0);
  if (ctx.up_w.ctx)
    mlx_map_string_to_array_free(ctx.up_w);
  qd_file_cache_drop(up_path); // MLX read it through the file cache
  if (ctx.vae_w.ctx)
    mlx_map_string_to_array_free(ctx.vae_w);
  mlx_stream_free(ctx.stream);
  mlx_clear_cache();
  size_t dummy = 0;
  mlx_set_cache_limit(&dummy, old_limit);
  return out;
}
