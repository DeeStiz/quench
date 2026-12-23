// Native MLX C LTX-2.5 Audio VAE Decoder + BigVGAN Vocoder + 48 kHz BWE.
// Self-contained (no shared mutable globals with ltx_decode/ltx_dit) so audio
// and video decoding can run sequentially or concurrently safely.
#include "ltx.h"
#include "weight_read.h"
#include <math.h>
#include <mlx/c/mlx.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef mlx_array A;

typedef struct {
  mlx_stream stream;
  mlx_map_string_to_array weights;
  A handles[4096];
  int used;
  bool ok;
} AudioCtx;

static void audio_mlx_err(const char *msg, void *arg) {
  (void)arg;
  fprintf(stderr, "LTX MLX audio: %s\n", msg);
}

static A a_hold(AudioCtx *c, A x) {
  if (!x.ctx || c->used >= (int)(sizeof c->handles / sizeof *c->handles)) {
    fprintf(stderr, "LTX MLX audio: handle pool exhausted (%d)\n", c->used);
    c->ok = false;
    return (A){0};
  }
  c->handles[c->used++] = x;
  return x;
}

static void a_release(AudioCtx *c, int mark) {
  while (c->used > mark)
    mlx_array_free(c->handles[--c->used]);
}

static A a_finish(AudioCtx *c, int mark, A x) {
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
  a_release(c, mark);
  return a_hold(c, copy);
}

#define AOP(c, fn, ...)                                                        \
  ({                                                                           \
    A r_ = mlx_array_new();                                                    \
    if (!(c)->ok || mlx_##fn(&r_, __VA_ARGS__, (c)->stream)) {                 \
      (c)->ok = false;                                                         \
      mlx_array_free(r_);                                                      \
      r_ = (A){0};                                                             \
    } else {                                                                   \
      r_ = a_hold((c), r_);                                                    \
    }                                                                          \
    r_;                                                                        \
  })

#define ADIMS(...)                                                             \
  (int[]){__VA_ARGS__}, sizeof((int[]){__VA_ARGS__}) / sizeof(int)

static A a_f32(AudioCtx *c, float v) {
  return a_hold(c, mlx_array_new_float32(v));
}

static A a_w(AudioCtx *c, const char *name) {
  A w = mlx_array_new();
  if (!c->ok || mlx_map_string_to_array_get(&w, c->weights, name)) {
    fprintf(stderr, "LTX MLX audio: missing tensor %s\n", name);
    c->ok = false;
    mlx_array_free(w);
    return (A){0};
  }
  w = a_hold(c, w);
  if (mlx_array_dtype(w) != MLX_FLOAT32)
    w = AOP(c, astype, w, MLX_FLOAT32);
  return w;
}

static A a_slice(AudioCtx *c, A x, int axis, int start, int count) {
  if (!c->ok || !x.ctx)
    return (A){0};
  int n = (int)mlx_array_ndim(x);
  int lo[6] = {0}, hi[6], st[6] = {1, 1, 1, 1, 1, 1};
  memcpy(hi, mlx_array_shape(x), (size_t)n * sizeof(int));
  lo[axis] = start;
  hi[axis] = start + count;
  return AOP(c, slice, x, lo, (size_t)n, hi, (size_t)n, st, (size_t)n);
}

static A a_pad1d(AudioCtx *c, A x, int axis, int lo, int hi, const char *mode) {
  if (!c->ok || (lo == 0 && hi == 0))
    return x;
  int ax[1] = {axis}, lp[1] = {lo}, hp[1] = {hi};
  return AOP(c, pad, x, ax, 1, lp, 1, hp, 1, a_f32(c, 0.0f), mode);
}

static A a_silu(AudioCtx *c, A x) {
  return AOP(c, multiply, x, AOP(c, sigmoid, x));
}

// --- Stage 1: 2D AudioDecoder (NHWC: [1, T, F, C]) ---

static A pixel_norm_2d(AudioCtx *c, A x) {
  const A no_w = {0};
  return AOP(c, fast_rms_norm, x, no_w, 1e-6f);
}

static A height_causal_conv2d(AudioCtx *c, A x, const char *prefix) {
  char wk[256], bk[256];
  snprintf(wk, sizeof wk, "%s.conv.weight", prefix);
  snprintf(bk, sizeof bk, "%s.conv.bias", prefix);
  A w = a_w(c, wk);
  A b = a_w(c, bk);
  if (!c->ok)
    return (A){0};
  int kh = mlx_array_dim(w, 2), kw = mlx_array_dim(w, 3);
  // PyTorch [Cout, Cin, kh, kw] -> MLX [Cout, kh, kw, Cin]
  w = AOP(c, transpose_axes, w, ADIMS(0, 2, 3, 1));
  int pad_h = kh - 1, pad_w = kw - 1;
  if (pad_h > 0 || pad_w > 0) {
    int axes[2] = {1, 2};
    int lo[2] = {pad_h, pad_w / 2};
    int hi[2] = {0, pad_w - pad_w / 2};
    x = AOP(c, pad, x, axes, 2, lo, 2, hi, 2, a_f32(c, 0.0f), "constant");
  }
  A y = AOP(c, conv2d, x, w, 1, 1, 0, 0, 1, 1, 1);
  return AOP(c, add, y, b);
}

static A audio_resblock_2d(AudioCtx *c, A x, const char *prefix,
                           bool has_shortcut) {
  int mark = c->used;
  char k[256];
  A h = a_silu(c, pixel_norm_2d(c, x));
  snprintf(k, sizeof k, "%s.conv1", prefix);
  h = height_causal_conv2d(c, h, k);
  h = a_silu(c, pixel_norm_2d(c, h));
  snprintf(k, sizeof k, "%s.conv2", prefix);
  h = height_causal_conv2d(c, h, k);
  if (has_shortcut) {
    snprintf(k, sizeof k, "%s.nin_shortcut", prefix);
    x = height_causal_conv2d(c, x, k);
  }
  return a_finish(c, mark, AOP(c, add, x, h));
}

static A audio_upsample_2d(AudioCtx *c, A x, const char *prefix) {
  int mark = c->used;
  int t = mlx_array_dim(x, 1), f = mlx_array_dim(x, 2), ch = mlx_array_dim(x, 3);
  x = AOP(c, reshape, x, ADIMS(1, t, 1, f, 1, ch));
  x = AOP(c, broadcast_to, x, ADIMS(1, t, 2, f, 2, ch));
  x = AOP(c, reshape, x, ADIMS(1, t * 2, f * 2, ch));
  char k[256];
  snprintf(k, sizeof k, "%s.conv", prefix);
  x = height_causal_conv2d(c, x, k);
  // Drop first causal time frame (axis 1).
  x = a_slice(c, x, 1, 1, t * 2 - 1);
  return a_finish(c, mark, x);
}

static A run_audio_decoder(AudioCtx *c, A latent, int target_time,
                           int target_freq) {
  // latent: [1, 8, na, 16] (NCHW)
  A mean = AOP(c, reshape,
               a_w(c, "audio_vae.per_channel_statistics.mean-of-means"),
               ADIMS(1, 8, 1, 16));
  A stdv = AOP(c, reshape,
               a_w(c, "audio_vae.per_channel_statistics.std-of-means"),
               ADIMS(1, 8, 1, 16));
  A x = AOP(c, add, AOP(c, multiply, latent, stdv), mean);
  // NCHW [1, 8, na, 16] -> NHWC [1, na, 16, 8]
  x = AOP(c, transpose_axes, x, ADIMS(0, 2, 3, 1));
  x = height_causal_conv2d(c, x, "audio_vae.decoder.conv_in");
  x = audio_resblock_2d(c, x, "audio_vae.decoder.mid.block_1", false);
  x = audio_resblock_2d(c, x, "audio_vae.decoder.mid.block_2", false);

  const int mults[3] = {1, 2, 4};
  int cur_ch = 128 * mults[2];
  for (int lvl = 2; lvl >= 0; lvl--) {
    int out_ch = 128 * mults[lvl];
    for (int bi = 0; bi < 3; bi++) {
      char k[256];
      snprintf(k, sizeof k, "audio_vae.decoder.up.%d.block.%d", lvl, bi);
      x = audio_resblock_2d(c, x, k, cur_ch != out_ch);
      cur_ch = out_ch;
    }
    if (lvl != 0) {
      char k[256];
      snprintf(k, sizeof k, "audio_vae.decoder.up.%d.upsample", lvl);
      x = audio_upsample_2d(c, x, k);
    }
  }
  x = a_silu(c, pixel_norm_2d(c, x));
  x = height_causal_conv2d(c, x, "audio_vae.decoder.conv_out");
  int t = mlx_array_dim(x, 1), f = mlx_array_dim(x, 2);
  if (t > target_time)
    x = a_slice(c, x, 1, 0, target_time);
  if (f > target_freq)
    x = a_slice(c, x, 2, 0, target_freq);
  return x; // [1, target_time, 64, 2]
}

// --- Stage 2 & 3: 1D Vocoder & BWE (NLC: [1, L, C]) ---

static A conv1d_layer(AudioCtx *c, A x, const char *prefix, int stride,
                      int padding, int dilation, bool has_bias) {
  char wk[256], bk[256];
  snprintf(wk, sizeof wk, "%s.weight", prefix);
  A w = a_w(c, wk);
  // PyTorch [Cout, Cin, K] -> MLX [Cout, K, Cin]
  w = AOP(c, transpose_axes, w, ADIMS(0, 2, 1));
  A y = AOP(c, conv1d, x, w, stride, padding, dilation, 1);
  if (has_bias) {
    snprintf(bk, sizeof bk, "%s.bias", prefix);
    y = AOP(c, add, y, a_w(c, bk));
  }
  return y;
}

static A conv_transpose1d_layer(AudioCtx *c, A x, const char *prefix,
                                int stride, int padding) {
  char wk[256], bk[256];
  snprintf(wk, sizeof wk, "%s.weight", prefix);
  snprintf(bk, sizeof bk, "%s.bias", prefix);
  A w = a_w(c, wk);
  // PyTorch ConvTranspose1d [Cin, Cout, K] -> MLX [Cout, K, Cin]
  w = AOP(c, transpose_axes, w, ADIMS(1, 2, 0));
  A y = AOP(c, conv_transpose1d, x, w, stride, padding, 1, 0, 1);
  return AOP(c, add, y, a_w(c, bk));
}

// Shared 1D filter applied depthwise across all C channels via batch=C, Cin=1.
static A depthwise_up1d(AudioCtx *c, A x, A filt_1_k_1, int stride) {
  int l = mlx_array_dim(x, 1), ch = mlx_array_dim(x, 2);
  A xb = AOP(c, reshape, AOP(c, transpose_axes, x, ADIMS(0, 2, 1)),
             ADIMS(ch, l, 1));
  A y = AOP(c, conv_transpose1d, xb, filt_1_k_1, stride, 0, 1, 0, 1);
  y = AOP(c, multiply, y, a_f32(c, (float)stride));
  int lout = mlx_array_dim(y, 1);
  y = AOP(c, transpose_axes, AOP(c, reshape, y, ADIMS(1, ch, lout)),
          ADIMS(0, 2, 1));
  return y;
}

static A depthwise_down1d(AudioCtx *c, A x, A filt_1_k_1, int stride) {
  int l = mlx_array_dim(x, 1), ch = mlx_array_dim(x, 2);
  A xb = AOP(c, reshape, AOP(c, transpose_axes, x, ADIMS(0, 2, 1)),
             ADIMS(ch, l, 1));
  A y = AOP(c, conv1d, xb, filt_1_k_1, stride, 0, 1, 1);
  int lout = mlx_array_dim(y, 1);
  y = AOP(c, transpose_axes, AOP(c, reshape, y, ADIMS(1, ch, lout)),
          ADIMS(0, 2, 1));
  return y;
}

static A activation1d(AudioCtx *c, A x, const char *prefix) {
  char kf[256];
  // 1. Upsample x2 with Kaiser filter (K=12, ratio=2)
  snprintf(kf, sizeof kf, "%s.upsample.filter", prefix);
  A upf = AOP(c, reshape, a_w(c, kf), ADIMS(1, 12, 1));
  x = a_pad1d(c, x, 1, 5, 5, "edge");
  x = depthwise_up1d(c, x, upf, 2);
  int lu = mlx_array_dim(x, 1);
  x = a_slice(c, x, 1, 15, lu - 30);

  // 2. SnakeBeta1D: x + sin(x * exp(alpha))^2 / (exp(beta) + 1e-9)
  snprintf(kf, sizeof kf, "%s.act.alpha", prefix);
  A alpha = AOP(c, exp, a_w(c, kf));
  snprintf(kf, sizeof kf, "%s.act.beta", prefix);
  A beta = AOP(c, exp, a_w(c, kf));
  A s = AOP(c, sin, AOP(c, multiply, x, alpha));
  A osc = AOP(c, divide, AOP(c, multiply, s, s),
              AOP(c, add, beta, a_f32(c, 1e-9f)));
  x = AOP(c, add, x, osc);

  // 3. Downsample x2 with lowpass filter (K=12, ratio=2)
  snprintf(kf, sizeof kf, "%s.downsample.lowpass.filter", prefix);
  A dnf = AOP(c, reshape, a_w(c, kf), ADIMS(1, 12, 1));
  x = a_pad1d(c, x, 1, 5, 6, "edge");
  return depthwise_down1d(c, x, dnf, 2);
}

static A amp_block1(AudioCtx *c, A x, const char *prefix, int kernel_size) {
  const int dil[3] = {1, 3, 5};
  for (int i = 0; i < 3; i++) {
    int mark = c->used;
    char k[256];
    snprintf(k, sizeof k, "%s.acts1.%d", prefix, i);
    A h = activation1d(c, x, k);
    snprintf(k, sizeof k, "%s.convs1.%d", prefix, i);
    h = conv1d_layer(c, h, k, 1, (kernel_size * dil[i] - dil[i]) / 2, dil[i],
                     true);
    snprintf(k, sizeof k, "%s.acts2.%d", prefix, i);
    h = activation1d(c, h, k);
    snprintf(k, sizeof k, "%s.convs2.%d", prefix, i);
    h = conv1d_layer(c, h, k, 1, kernel_size / 2, 1, true);
    x = a_finish(c, mark, AOP(c, add, x, h));
  }
  return x;
}

static A run_vocoder(AudioCtx *c, A x_1_T_128, const char *prefix,
                     const int *rates, const int *kernels, int n_ups,
                     bool clamp_out) {
  const int res_ks[3] = {3, 7, 11};
  char k[256];
  snprintf(k, sizeof k, "%s.conv_pre", prefix);
  A x = conv1d_layer(c, x_1_T_128, k, 1, 3, 1, true);
  int ridx = 0;
  for (int i = 0; i < n_ups; i++) {
    int mark = c->used;
    snprintf(k, sizeof k, "%s.ups.%d", prefix, i);
    x = conv_transpose1d_layer(c, x, k, rates[i], (kernels[i] - rates[i]) / 2);
    x = a_finish(c, mark, x);
    A sum = {0};
    for (int j = 0; j < 3; j++) {
      snprintf(k, sizeof k, "%s.resblocks.%d", prefix, ridx++);
      A bo = amp_block1(c, x, k, res_ks[j]);
      sum = j == 0 ? bo : AOP(c, add, sum, bo);
    }
    x = a_finish(c, mark, AOP(c, multiply, sum, a_f32(c, 1.0f / 3.0f)));
  }
  int mark = c->used;
  snprintf(k, sizeof k, "%s.act_post", prefix);
  x = activation1d(c, x, k);
  snprintf(k, sizeof k, "%s.conv_post", prefix);
  x = conv1d_layer(c, x, k, 1, 3, 1, false);
  if (clamp_out)
    x = AOP(c, clip, x, a_f32(c, -1.0f), a_f32(c, 1.0f));
  return a_finish(c, mark, x);
}

static A build_hann_filter(AudioCtx *c, int ratio) {
  const double pi = 3.14159265358979323846;
  const double rolloff = 0.99;
  const int lowpass_w = 6;
  const int width = (int)ceil((double)lowpass_w / rolloff); // 7
  const int ksize = 2 * width * ratio + 1;                  // 43
  const double half_lp_pi = pi / (double)lowpass_w / 2.0;
  float buf[64];
  for (int i = 0; i < ksize; i++) {
    double t = ((double)i / (double)ratio - (double)width) * rolloff;
    double tc = t < -lowpass_w ? -lowpass_w : (t > lowpass_w ? lowpass_w : t);
    double w = cos(tc * half_lp_pi);
    w *= w;
    double sinc = t == 0.0 ? 1.0 : sin(pi * t) / (pi * t);
    buf[i] = (float)(sinc * w * rolloff / (double)ratio);
  }
  return a_hold(c, mlx_array_new_data(buf, ADIMS(1, ksize, 1), MLX_FLOAT32));
}

static A compute_bwe_log_mel(AudioCtx *c, A wave_1_T_2) {
  // wave_1_T_2: [1, T, 2] -> [2, T, 1]
  int t = mlx_array_dim(wave_1_T_2, 1);
  A x = AOP(c, reshape, AOP(c, transpose_axes, wave_1_T_2, ADIMS(0, 2, 1)),
            ADIMS(2, t, 1));
  // forward_basis: [514, 1, 512], hop = 80, left_pad = 512 - 80 = 432
  x = a_pad1d(c, x, 1, 432, 0, "constant");
  A fb = AOP(c, transpose_axes,
             a_w(c, "vocoder.mel_stft.stft_fn.forward_basis"), ADIMS(0, 2, 1));
  A frames = AOP(c, conv1d, x, fb, 80, 0, 1, 1); // [2, F, 514]
  A re = a_slice(c, frames, 2, 0, 257);
  A im = a_slice(c, frames, 2, 257, 257);
  A mag = AOP(c, sqrt, AOP(c, add, AOP(c, multiply, re, re),
                           AOP(c, multiply, im, im)));
  // mel_basis: [64, 257] -> transpose [257, 64]
  A mb = AOP(c, transpose, a_w(c, "vocoder.mel_stft.mel_basis"));
  A mel = AOP(c, matmul, mag, mb); // [2, F, 64]
  mel = AOP(c, log, AOP(c, clip, mel, a_f32(c, 1e-5f), a_f32(c, 1e30f)));
  int nframes = mlx_array_dim(mel, 1);
  // [2, F, 64] -> [1, F, 2, 64] -> [1, F, 128]
  mel = AOP(c, transpose_axes, mel, ADIMS(1, 0, 2));
  return AOP(c, reshape, mel, ADIMS(1, nframes, 128));
}

sd_tensor_t *ltx_audio_decode(const char *dir, const sd_tensor_t *latent,
                              uint32_t *out_rate) {
  if (!dir || !latent || sd_tensor_type(latent) != SD_TENSOR_F32 ||
      sd_tensor_rank(latent) < 3 || sd_tensor_dim(latent, 0) != 16 ||
      sd_tensor_dim(latent, 2) != 8)
    return NULL;
  int na = (int)sd_tensor_dim(latent, 1);
  if (na <= 0)
    return NULL;

  char path[4096];
  if (snprintf(path, sizeof path, "%s/%s", dir, LTX_AUDIO_VAE) >=
      (int)sizeof path)
    return NULL;

  AudioCtx ctx = {.ok = true};
  mlx_set_error_handler(audio_mlx_err, NULL, NULL);
  ctx.stream = mlx_default_gpu_stream_new();
  ctx.weights = mlx_map_string_to_array_new();
  mlx_map_string_to_string meta = mlx_map_string_to_string_new();
  mlx_stream cpu = mlx_default_cpu_stream_new();
  if (mlx_load_safetensors(&ctx.weights, &meta, path, cpu)) {
    fprintf(stderr, "LTX MLX audio: failed to load %s\n", path);
    ctx.ok = false;
  }
  mlx_stream_free(cpu);
  mlx_map_string_to_string_free(meta);

  sd_tensor_t *out = NULL;
  if (ctx.ok) {
    // sd_tensor [16, na, 8, 1] -> row-major [1, 8, na, 16]
    A z = a_hold(&ctx, mlx_array_new_data(sd_tensor_data(latent),
                                          ADIMS(1, 8, na, 16), MLX_FLOAT32));
    int target_time = na * 4 - 3;
    A mel = run_audio_decoder(&ctx, z, target_time, 64); // [1, T_mel, 64, 2]
    // Prepare vocoder input [1, T_mel, 64, 2] -> [1, T_mel, 128]
    int tm = mlx_array_dim(mel, 1);
    A v_in = AOP(&ctx, reshape, AOP(&ctx, transpose_axes, mel, ADIMS(0, 1, 3, 2)),
                 ADIMS(1, tm, 128));
    const int base_rates[6] = {5, 2, 2, 2, 2, 2};
    const int base_ks[6] = {11, 4, 4, 4, 4, 4};
    A wave = run_vocoder(&ctx, v_in, "vocoder.vocoder", base_rates, base_ks, 6,
                         true); // [1, L_16k, 2]

    // BWE 16 kHz -> 48 kHz
    int low_time = mlx_array_dim(wave, 1);
    int out_time = low_time * 3;
    int rem = low_time % 80;
    A bwe_in = rem ? a_pad1d(&ctx, wave, 1, 0, 80 - rem, "constant") : wave;
    A bwe_mel = compute_bwe_log_mel(&ctx, bwe_in);
    const int bwe_rates[5] = {6, 5, 2, 2, 2};
    const int bwe_ks[5] = {12, 11, 4, 4, 4};
    A residual = run_vocoder(&ctx, bwe_mel, "vocoder.bwe_generator", bwe_rates,
                             bwe_ks, 5, false);

    // Hann skip upsampler (ratio=3, width=7, K=43, pad_left=42, pad_right=40)
    A hann = build_hann_filter(&ctx, 3);
    A skip = a_pad1d(&ctx, bwe_in, 1, 7, 7, "edge");
    skip = depthwise_up1d(&ctx, skip, hann, 3);
    int ls = mlx_array_dim(skip, 1);
    skip = a_slice(&ctx, skip, 1, 42, ls - 82);

    wave = AOP(&ctx, clip, AOP(&ctx, add, residual, skip), a_f32(&ctx, -1.0f),
               a_f32(&ctx, 1.0f));
    if (mlx_array_dim(wave, 1) > out_time)
      wave = a_slice(&ctx, wave, 1, 0, out_time);
    wave = AOP(&ctx, contiguous, wave, false);

    if (ctx.ok && !mlx_array_eval(wave)) {
      const float *pcm = mlx_array_data_float32(wave);
      if (pcm) {
        size_t nbytes = (size_t)out_time * 2u * sizeof(float);
        out = sd_tensor_create(SD_TENSOR_F32, 2, (int64_t[]){2, out_time}, pcm,
                               nbytes);
        if (out_rate)
          *out_rate = 48000;
      }
    }
  }

  a_release(&ctx, 0);
  mlx_map_string_to_array_free(ctx.weights);
  qd_file_cache_drop(path); // MLX read it through the file cache
  mlx_stream_free(ctx.stream);
  mlx_clear_cache();
  return out;
}
