// Native MLX C LTX-2.5 22B AVTransformer3DModel sampler.
// Runs BF16 activations with MLX affine Q4/Q6/mixed weights on M5 NAX.
#include "klein.h"
#include "ltx.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double mono_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void mlx_dit_msg(const char *message, void *arg) {
  (void)arg;
  fprintf(stderr, "MLX DiT: %s\n", message);
}

// Deterministic CPU Box-Muller PRNG for reproducible initial & ancestral noise.
static uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static A randn_f32(uint64_t *rng, const int *dims, size_t ndim) {
  size_t n = 1;
  for (size_t i = 0; i < ndim; i++)
    n *= (size_t)dims[i];
  float *buf = malloc(n * sizeof(float));
  if (!buf)
    fail("OOM in randn");
  for (size_t i = 0; i < n; i += 2) {
    double u1 = ((double)(splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1));
    double theta = 6.28318530717958647692 * u2;
    buf[i] = (float)(r * cos(theta));
    if (i + 1 < n)
      buf[i + 1] = (float)(r * sin(theta));
  }
  A arr = hold(mlx_array_new_data(buf, dims, ndim, MLX_FLOAT32));
  free(buf);
  return arr;
}

// Check if a weight tensor is quantized (U32) or dense (BF16/F32) and apply.
// Quantized GEMMs execute in FP16 on M5 NAX (10-bit mantissa vs BF16's 7-bit);
// dense small projections preserve x's dtype (F32).
static A proj(A x, const char *prefix, const char *name, bool has_bias) {
  A w = weight(prefix, name);
  A y;
  if (mlx_array_dtype(w) == MLX_UINT32) {
    A xh = (mlx_array_dtype(x) == MLX_FLOAT16) ? x : cast(x, MLX_FLOAT16);
    char sname[192], bname[192];
    snprintf(sname, sizeof sname, "%s.scales", name);
    snprintf(bname, sizeof bname, "%s.biases", name);
    A sc = weight(prefix, sname);
    A bi = weight(prefix, bname);
    if (mlx_array_dtype(sc) != MLX_FLOAT16)
      sc = cast(sc, MLX_FLOAT16);
    if (mlx_array_dtype(bi) != MLX_FLOAT16)
      bi = cast(bi, MLX_FLOAT16);
    int in_d = dim(xh, (int)mlx_array_ndim(xh) - 1);
    int qw = dim(w, 1);
    int bits = (qw * 32) / in_d;
    y = OP(quantized_matmul, xh, w, sc, bi, true, (mlx_optional_int){64, true},
           (mlx_optional_int){bits, true}, "affine");
  } else {
    y = OP(matmul, x, OP(transpose, cast(w, mlx_array_dtype(x))));
  }
  if (has_bias) {
    // Replace trailing ".weight" with ".bias"
    char bkey[192];
    size_t len = strlen(name);
    if (len < 7 || strcmp(name + len - 7, ".weight") != 0)
      fail("unexpected bias key");
    snprintf(bkey, sizeof bkey, "%.*s.bias", (int)(len - 7), name);
    y = add(y, cast(weight(prefix, bkey), mlx_array_dtype(y)));
  }
  return y;
}

// Sinusoidal timestep embedding (matches ggml_timestep_embedding: cos then sin).
static A timestep_emb_f32(const float *ts, int count) {
  float *raw = malloc((size_t)count * 256 * sizeof(float));
  if (!raw)
    fail("OOM in timestep_emb");
  const double log_max = log(10000.0);
  for (int r = 0; r < count; r++) {
    for (int i = 0; i < 128; i++) {
      double freq = exp(-log_max * (double)i / 128.0);
      double arg = (double)ts[r] * freq;
      raw[r * 256 + i] = (float)cos(arg);
      raw[r * 256 + 128 + i] = (float)sin(arg);
    }
  }
  A x = hold(mlx_array_new_data(raw, DIMS(count, 256), MLX_FLOAT32));
  free(raw);
  return x;
}

typedef struct {
  A mod; // [count, coeff, dim] F32
  A emb; // [count, dim] F32
} AdaPair;

static AdaPair adaln_single(const char *prefix, const float *ts, int count,
                            int coeff, int dim_d) {
  A x = timestep_emb_f32(ts, count);
  char p1[192], p2[192];
  snprintf(p1, sizeof p1, "%semb.timestep_embedder.", prefix);
  snprintf(p2, sizeof p2, "%s", prefix);
  A h = proj(x, p1, "linear_1.weight", true);
  h = silu(h);
  A emb = proj(h, p1, "linear_2.weight", true);
  A mod = proj(silu(emb), p2, "linear.weight", true);
  return (AdaPair){reshape(mod, count, coeff, dim_d), emb};
}

// Precomputed split-head RoPE tables: cos & sin in [1, heads, tokens, hd/2].
typedef struct {
  A cos_t, sin_t;
} RopeTable;

static void fill_freq_grid(double theta, int pos_dims, int dim_d, double *out,
                           int *out_n) {
  int n = dim_d / (2 * pos_dims);
  *out_n = n;
  if (n <= 0)
    return;
  const double half_pi = 1.57079632679489661923;
  if (n == 1) {
    out[0] = half_pi;
    return;
  }
  double log_theta = log(theta);
  for (int i = 0; i < n; i++) {
    double ratio = (double)i / (double)(n - 1);
    out[i] = exp(log_theta * ratio) * half_pi;
  }
}

static RopeTable build_rope_from_freqs(const double *freqs, int tokens,
                                       int dim_d, int heads) {
  int half = dim_d / 2;
  int per_head = half / heads;
  size_t total = (size_t)heads * (size_t)tokens * (size_t)per_head;
  float *cb = malloc(total * sizeof(float));
  float *sb = malloc(total * sizeof(float));
  if (!cb || !sb)
    fail("OOM in RoPE table");
  for (int t = 0; t < tokens; t++) {
    const double *row = freqs + (size_t)t * (size_t)half;
    for (int h = 0; h < heads; h++) {
      size_t dst = ((size_t)h * (size_t)tokens + (size_t)t) * (size_t)per_head;
      for (int i = 0; i < per_head; i++) {
        double a = row[h * per_head + i];
        cb[dst + i] = (float)cos(a);
        sb[dst + i] = (float)sin(a);
      }
    }
  }
  A c = hold(mlx_array_new_data(cb, DIMS(1, heads, tokens, per_head),
                                MLX_FLOAT32));
  A s = hold(mlx_array_new_data(sb, DIMS(1, heads, tokens, per_head),
                                MLX_FLOAT32));
  free(cb);
  free(sb);
  return (RopeTable){c, s};
}

static double video_corner_sec(int idx, int scale_t, double fps) {
  double p = (double)(idx * scale_t) + 1.0 - (double)scale_t;
  if (p < 0.0)
    p = 0.0;
  return p / fps;
}

static RopeTable build_video_rope(int lt, int lh, int lw) {
  const int dim_d = 4096, heads = 32, half = 2048;
  double grid[1024];
  int fn = 0;
  fill_freq_grid(10000.0, 3, dim_d, grid, &fn);
  int pad = half - fn * 3;
  int tokens = lt * lh * lw;
  double *freqs = calloc((size_t)tokens * (size_t)half, sizeof(double));
  if (!freqs)
    fail("OOM in video freqs");
  int tok = 0;
  for (int t = 0; t < lt; t++) {
    double ct = 0.5 * (video_corner_sec(t, 8, 24.0) +
                       video_corner_sec(t + 1, 8, 24.0)) /
                20.0;
    for (int h = 0; h < lh; h++) {
      double ch = ((double)h * 32.0 + 16.0) / 2048.0;
      for (int w = 0; w < lw; w++) {
        double cw = ((double)w * 32.0 + 16.0) / 2048.0;
        double coords[3] = {ct * 2.0 - 1.0, ch * 2.0 - 1.0, cw * 2.0 - 1.0};
        double *row = freqs + (size_t)tok * (size_t)half + pad;
        for (int i = 0; i < fn; i++) {
          row[3 * i + 0] = grid[i] * coords[0];
          row[3 * i + 1] = grid[i] * coords[1];
          row[3 * i + 2] = grid[i] * coords[2];
        }
        tok++;
      }
    }
  }
  RopeTable r = build_rope_from_freqs(freqs, tokens, dim_d, heads);
  free(freqs);
  return r;
}

static RopeTable build_1d_rope(const double *coords, int tokens, int dim_d,
                               int heads, double max_pos) {
  int half = dim_d / 2;
  double grid[1024];
  int fn = 0;
  fill_freq_grid(10000.0, 1, dim_d, grid, &fn);
  int pad = half - fn;
  double *freqs = calloc((size_t)tokens * (size_t)half, sizeof(double));
  if (!freqs)
    fail("OOM in 1d freqs");
  for (int t = 0; t < tokens; t++) {
    double c = (coords[t] / max_pos) * 2.0 - 1.0;
    double *row = freqs + (size_t)t * (size_t)half + pad;
    for (int i = 0; i < fn; i++)
      row[i] = grid[i] * c;
  }
  RopeTable r = build_rope_from_freqs(freqs, tokens, dim_d, heads);
  free(freqs);
  return r;
}

static RopeTable build_video_temporal_rope(int lt, int lh, int lw) {
  int tokens = lt * lh * lw;
  double *coords = malloc((size_t)tokens * sizeof(double));
  if (!coords)
    fail("OOM");
  int tok = 0;
  for (int t = 0; t < lt; t++) {
    double ct = 0.5 * (video_corner_sec(t, 8, 24.0) +
                       video_corner_sec(t + 1, 8, 24.0));
    for (int hw = 0; hw < lh * lw; hw++)
      coords[tok++] = ct;
  }
  RopeTable r = build_1d_rope(coords, tokens, 2048, 32, 20.0);
  free(coords);
  return r;
}

static double audio_start_sec(int idx) {
  double mel = (double)(idx * 4) + 1.0 - 4.0;
  if (mel < 0.0)
    mel = 0.0;
  return mel * 160.0 / 16000.0;
}

static RopeTable build_audio_rope(int na) {
  double *coords = malloc((size_t)na * sizeof(double));
  if (!coords)
    fail("OOM");
  for (int t = 0; t < na; t++)
    coords[t] = 0.5 * (audio_start_sec(t) + audio_start_sec(t + 1));
  RopeTable r = build_1d_rope(coords, na, 2048, 32, 20.0);
  free(coords);
  return r;
}

static A apply_split_rope(A x, RopeTable r) {
  int half = dim(x, 3) / 2;
  A x0 = slice(x, 3, 0, half);
  A x1 = slice(x, 3, half, half);
  A y0 = sub(mul(x0, r.cos_t), mul(x1, r.sin_t));
  A y1 = add(mul(x0, r.sin_t), mul(x1, r.cos_t));
  return cat(y0, y1, 3);
}

static A f16_const(float v) { return cast(scalar(v), MLX_FLOAT16); }

// Clamped FP16 GELU(approx): clamping x to [-10, 10] inside tanh avoids x^3
// overflow in FP16 while remaining exact (tanh(±40) == ±1 in FP16).
static A gelu_approx_f16(A x) {
  A xc = OP(clip, x, f16_const(-10.0f), f16_const(10.0f));
  A x2 = mul(xc, xc);
  A inner = mul(f16_const(0.7978845608f),
                mul(xc, add(f16_const(1.0f), mul(f16_const(0.044715f), x2))));
  return mul(mul(f16_const(0.5f), x), add(f16_const(1.0f), OP(tanh, inner)));
}

// Modulate [N, D] F32 by [count, D] F32 where count == 1 (uniform) or count == 2
// (frame 0 uses row 0, remaining frames use row 1). Zero 144 MiB repeats!
static A mod_apply(A x, A shift, A scale, int f0_tokens) {
  int n = dim(x, 0);
  if (dim(shift, 0) == 1 || f0_tokens <= 0 || f0_tokens >= n)
    return add(mul(x, add(scalar(1.0f), scale)), shift);
  A x0 = slice(x, 0, 0, f0_tokens);
  A x1 = slice(x, 0, f0_tokens, n - f0_tokens);
  A y0 = add(mul(x0, add(scalar(1.0f), slice(scale, 0, 0, 1))),
             slice(shift, 0, 0, 1));
  A y1 = add(mul(x1, add(scalar(1.0f), slice(scale, 0, 1, 1))),
             slice(shift, 0, 1, 1));
  return cat(y0, y1, 0);
}

static A gate_apply(A x, A gate, int f0_tokens) {
  int n = dim(x, 0);
  if (dim(gate, 0) == 1 || f0_tokens <= 0 || f0_tokens >= n)
    return mul(x, gate);
  A y0 = mul(slice(x, 0, 0, f0_tokens), slice(gate, 0, 0, 1));
  A y1 = mul(slice(x, 0, f0_tokens, n - f0_tokens), slice(gate, 0, 1, 1));
  return cat(y0, y1, 0);
}

// Extract [count, D] from [count, coeff, D] at index idx.
static A ada_pick(A ada, int idx) {
  int cnt = dim(ada, 0), d = dim(ada, 2);
  return reshape(slice(ada, 1, idx, 1), cnt, d);
}

static A run_cross_attn(const char *prefix, A x, A ctx, int nheads, int hd,
                        const RopeTable *q_rope, const RopeTable *k_rope) {
  int nq = dim(x, 0);
  A xh = cast(x, MLX_FLOAT16);
  A ch = ctx.ctx ? cast(ctx, MLX_FLOAT16) : xh;
  int nk = dim(ch, 0);
  int inner = nheads * hd;

  A q = cast(proj(xh, prefix, "to_q.weight", true), MLX_FLOAT32);
  A k = cast(proj(ch, prefix, "to_k.weight", true), MLX_FLOAT32);
  A v = proj(ch, prefix, "to_v.weight", true);

  q = OP(fast_rms_norm, q, cast(weight(prefix, "q_norm.weight"), MLX_FLOAT32),
         1e-5f);
  k = OP(fast_rms_norm, k, cast(weight(prefix, "k_norm.weight"), MLX_FLOAT32),
         1e-5f);

  q = permute(reshape(q, 1, nq, nheads, hd), 0, 2, 1, 3);
  k = permute(reshape(k, 1, nk, nheads, hd), 0, 2, 1, 3);
  v = permute(reshape(v, 1, nk, nheads, hd), 0, 2, 1, 3);

  if (q_rope) {
    q = apply_split_rope(q, *q_rope);
    k = apply_split_rope(k, k_rope ? *k_rope : *q_rope);
  }

  A out = OP(fast_scaled_dot_product_attention, cast(q, MLX_FLOAT16),
             cast(k, MLX_FLOAT16), v, 1.0f / sqrtf((float)hd), "", none, none,
             true);

  // Gated attention: 2 * sigmoid(to_gate_logits(x)) per head (computed in F32).
  A gl = proj(x, prefix, "to_gate_logits.weight", true);
  A g = cast(mul(OP(sigmoid, gl), scalar(2.0f)), MLX_FLOAT16);
  g = permute(reshape(g, 1, nq, nheads, 1), 0, 2, 1, 3);
  out = mul(out, g);
  out = reshape(permute(out, 0, 2, 1, 3), nq, inner);
  return cast(proj(out, prefix, "to_out.0.weight", true), MLX_FLOAT32);
}

static void run_block(int idx, A *vx_p, A *ax_p, A v_ctx, A a_ctx,
                      A v_tmod, A a_tmod, A vp_tmod, A ap_tmod, A ca_v_tmod,
                      A ca_a_tmod, A a2v_g_tmod, A v2a_g_tmod, RopeTable v_pe,
                      RopeTable a_pe, RopeTable vc_pe, RopeTable ac_pe,
                      int f0_tokens) {
  char p[96], sub[128];
  snprintf(p, sizeof p, "transformer_blocks.%d.", idx);
  A vx = *vx_p, ax = *ax_p;

  // Pre-add block tables to timestep modulations in F32: [count, coeff, D].
  A vt = add(reshape(cast(weight(p, "scale_shift_table"), MLX_FLOAT32), 1, 9,
                     4096),
             v_tmod);
  A at = add(reshape(cast(weight(p, "audio_scale_shift_table"), MLX_FLOAT32),
                     1, 9, 2048),
             a_tmod);
  A vpt = add(reshape(cast(weight(p, "prompt_scale_shift_table"), MLX_FLOAT32),
                      1, 2, 4096),
              vp_tmod);
  A apt = add(
      reshape(cast(weight(p, "audio_prompt_scale_shift_table"), MLX_FLOAT32),
              1, 2, 2048),
      ap_tmod);

  // 1. Video self-attention
  A vn = mod_apply(OP(fast_rms_norm, vx, none, 1e-6f), ada_pick(vt, 0),
                   ada_pick(vt, 1), f0_tokens);
  snprintf(sub, sizeof sub, "%sattn1.", p);
  A v_sa = run_cross_attn(sub, vn, none, 32, 128, &v_pe, NULL);
  vx = add(vx, gate_apply(v_sa, ada_pick(vt, 2), f0_tokens));

  // 2. Video text cross-attention (with cross_attention_adaln)
  A vq = mod_apply(OP(fast_rms_norm, vx, none, 1e-6f), ada_pick(vt, 6),
                   ada_pick(vt, 7), f0_tokens);
  A vcm = mod_apply(v_ctx, ada_pick(vpt, 0), ada_pick(vpt, 1), 0);
  snprintf(sub, sizeof sub, "%sattn2.", p);
  A v_txt = run_cross_attn(sub, vq, vcm, 32, 128, NULL, NULL);
  vx = add(vx, gate_apply(v_txt, ada_pick(vt, 8), f0_tokens));

  // 3. Audio self-attention
  A an = mod_apply(OP(fast_rms_norm, ax, none, 1e-6f), ada_pick(at, 0),
                   ada_pick(at, 1), 0);
  snprintf(sub, sizeof sub, "%saudio_attn1.", p);
  A a_sa = run_cross_attn(sub, an, none, 32, 64, &a_pe, NULL);
  ax = add(ax, gate_apply(a_sa, ada_pick(at, 2), 0));

  // 4. Audio text cross-attention
  A aq = mod_apply(OP(fast_rms_norm, ax, none, 1e-6f), ada_pick(at, 6),
                   ada_pick(at, 7), 0);
  A acm = mod_apply(a_ctx, ada_pick(apt, 0), ada_pick(apt, 1), 0);
  snprintf(sub, sizeof sub, "%saudio_attn2.", p);
  A a_txt = run_cross_attn(sub, aq, acm, 32, 64, NULL, NULL);
  ax = add(ax, gate_apply(a_txt, ada_pick(at, 8), 0));

  // 5. Bidirectional A<->V cross-attention (NOTE: table order is scale then shift!)
  A vx_n3 = OP(fast_rms_norm, vx, none, 1e-6f);
  A ax_n3 = OP(fast_rms_norm, ax, none, 1e-6f);
  A ca_v_tbl = cast(weight(p, "scale_shift_table_a2v_ca_video"), MLX_FLOAT32);
  A ca_a_tbl = cast(weight(p, "scale_shift_table_a2v_ca_audio"), MLX_FLOAT32);
  A ca_v = add(reshape(slice(ca_v_tbl, 0, 0, 4), 1, 4, 4096), ca_v_tmod);
  A ca_a = add(reshape(slice(ca_a_tbl, 0, 0, 4), 1, 4, 2048), ca_a_tmod);
  A a2v_gate = add(reshape(slice(ca_v_tbl, 0, 4, 1), 1, 1, 4096), a2v_g_tmod);
  A v2a_gate = add(reshape(slice(ca_a_tbl, 0, 4, 1), 1, 1, 2048), v2a_g_tmod);

  snprintf(sub, sizeof sub, "%saudio_to_video_attn.", p);
  A a2v_out = run_cross_attn(
      sub, mod_apply(vx_n3, ada_pick(ca_v, 1), ada_pick(ca_v, 0), f0_tokens),
      mod_apply(ax_n3, ada_pick(ca_a, 1), ada_pick(ca_a, 0), 0), 32, 64,
      &vc_pe, &ac_pe);
  vx = add(vx, gate_apply(a2v_out, ada_pick(a2v_gate, 0), 0));

  snprintf(sub, sizeof sub, "%svideo_to_audio_attn.", p);
  A v2a_out = run_cross_attn(
      sub, mod_apply(ax_n3, ada_pick(ca_a, 3), ada_pick(ca_a, 2), 0),
      mod_apply(vx_n3, ada_pick(ca_v, 3), ada_pick(ca_v, 2), f0_tokens), 32, 64,
      &ac_pe, &vc_pe);
  ax = add(ax, gate_apply(v2a_out, ada_pick(v2a_gate, 0), 0));

  // 6. Audio FFN (with bias)
  A af = mod_apply(OP(fast_rms_norm, ax, none, 1e-6f), ada_pick(at, 3),
                   ada_pick(at, 4), 0);
  snprintf(sub, sizeof sub, "%saudio_ff.net.", p);
  af = cast(proj(gelu_approx_f16(proj(af, sub, "0.proj.weight", true)), sub,
                 "2.weight", true),
            MLX_FLOAT32);
  ax = add(ax, gate_apply(af, ada_pick(at, 5), 0));

  // 7. Video FFN (no bias)
  A vf = mod_apply(OP(fast_rms_norm, vx, none, 1e-6f), ada_pick(vt, 3),
                   ada_pick(vt, 4), f0_tokens);
  snprintf(sub, sizeof sub, "%sff.net.", p);
  vf = cast(proj(gelu_approx_f16(proj(vf, sub, "0.proj.weight", false)), sub,
                 "2.weight", false),
            MLX_FLOAT32);
  vx = add(vx, gate_apply(vf, ada_pick(vt, 5), f0_tokens));

  *vx_p = vx;
  *ax_p = ax;
}

static void eval_velocity(A z_v, A z_a, A v_ctx, A a_ctx, float sigma,
                          bool has_key, int lt, int lh, int lw, int na,
                          RopeTable v_pe, RopeTable a_pe, RopeTable vc_pe,
                          RopeTable ac_pe, A *v_out, A *a_out) {
  int nv = lt * lh * lw;
  int f0_tokens = has_key ? (lh * lw) : 0;

  // Patchify video [128, lt, lh, lw] -> [nv, 128], audio [8, na, 16] -> [na, 128]
  A vx = reshape(permute(z_v, 1, 2, 3, 0), nv, 128);
  vx = proj(vx, "", "patchify_proj.weight", true);
  // Keyframe absolute position embedding added to frame 0 tokens.
  A kpe = cast(weight("", "keyframes_abs_pos_embedding"), MLX_FLOAT32);
  int f0_n = lh * lw;
  A vx0 = add(slice(vx, 0, 0, f0_n), kpe);
  vx = (f0_n < nv) ? cat(vx0, slice(vx, 0, f0_n, nv - f0_n), 0) : vx0;

  A ax = reshape(permute(z_a, 1, 0, 2), na, 128);
  ax = proj(ax, "", "audio_patchify_proj.weight", true);

  float v_ts[2] = {has_key ? 0.0f : sigma * 1000.0f, sigma * 1000.0f};
  int v_cnt = has_key ? 2 : 1;
  float s_ts[1] = {sigma * 1000.0f};

  AdaPair v_ada = adaln_single("adaln_single.", v_ts, v_cnt, 9, 4096);
  AdaPair a_ada = adaln_single("audio_adaln_single.", s_ts, 1, 9, 2048);
  AdaPair vp_ada = adaln_single("prompt_adaln_single.", s_ts, 1, 2, 4096);
  AdaPair ap_ada = adaln_single("audio_prompt_adaln_single.", s_ts, 1, 2, 2048);
  AdaPair ca_v_ada = adaln_single("av_ca_video_scale_shift_adaln_single.", v_ts,
                                  v_cnt, 4, 4096);
  AdaPair ca_a_ada = adaln_single("av_ca_audio_scale_shift_adaln_single.", s_ts,
                                  1, 4, 2048);
  AdaPair a2v_g_ada =
      adaln_single("av_ca_a2v_gate_adaln_single.", s_ts, 1, 1, 4096);
  AdaPair v2a_g_ada =
      adaln_single("av_ca_v2a_gate_adaln_single.", s_ts, 1, 1, 2048);

  // Materialize prelude before looping over 48 blocks.
  {
    A pre[] = {vx, ax, v_ada.mod, a_ada.mod, vp_ada.mod, ap_ada.mod,
               ca_v_ada.mod, ca_a_ada.mod, a2v_g_ada.mod, v2a_g_ada.mod,
               v_ada.emb, a_ada.emb};
    mlx_vector_array vec = mlx_vector_array_new_data(pre, 12);
    check(mlx_async_eval(vec));
    mlx_vector_array_free(vec);
  }
  int loop_mark = used;
  A prev_v = none, prev_a = none;
  for (int i = 0; i < 48; i++) {
    run_block(i, &vx, &ax, v_ctx, a_ctx, v_ada.mod, a_ada.mod, vp_ada.mod,
              ap_ada.mod, ca_v_ada.mod, ca_a_ada.mod, a2v_g_ada.mod,
              v2a_g_ada.mod, v_pe, a_pe, vc_pe, ac_pe, f0_tokens);
    // Double-buffered per-block pipelining: enqueue block i asynchronously and
    // wait on block i-1 so Metal stays fed while capping live intermediates to
    // <= 2 blocks even at 4 s, avoiding OS memory pressure and buffer churn.
    mlx_vector_array cur = mlx_vector_array_new_data((A[]){vx, ax}, 2);
    check(mlx_async_eval(cur));
    mlx_vector_array_free(cur);
    if (prev_v.ctx) {
      mlx_vector_array prev =
          mlx_vector_array_new_data((A[]){prev_v, prev_a}, 2);
      check(mlx_eval(prev));
      mlx_vector_array_free(prev);
      mlx_array_free(prev_v);
      mlx_array_free(prev_a);
    }
    prev_v = mlx_array_new();
    prev_a = mlx_array_new();
    check(mlx_array_set(&prev_v, vx));
    check(mlx_array_set(&prev_a, ax));
    A vx_keep = mlx_array_new(), ax_keep = mlx_array_new();
    check(mlx_array_set(&vx_keep, vx));
    check(mlx_array_set(&ax_keep, ax));
    release_to(loop_mark);
    vx = hold(vx_keep);
    ax = hold(ax_keep);
  }
  if (prev_v.ctx) {
    mlx_vector_array prev = mlx_vector_array_new_data((A[]){prev_v, prev_a}, 2);
    check(mlx_eval(prev));
    mlx_vector_array_free(prev);
    mlx_array_free(prev_v);
    mlx_array_free(prev_a);
  }

  // Output LayerNorm + scale/shift + proj_out (all F32)
  A v_tbl = reshape(cast(weight("", "scale_shift_table"), MLX_FLOAT32), 1, 2,
                    4096);
  A v_emb = reshape(v_ada.emb, v_cnt, 1, 4096);
  A v_ss = add(v_tbl, v_emb);
  vx = mod_apply(OP(fast_layer_norm, vx, none, none, 1e-6f), ada_pick(v_ss, 0),
                 ada_pick(v_ss, 1), f0_tokens);
  vx = proj(vx, "", "proj_out.weight", true);
  *v_out = permute(reshape(vx, lt, lh, lw, 128), 3, 0, 1, 2);

  A a_tbl = reshape(cast(weight("", "audio_scale_shift_table"), MLX_FLOAT32),
                    1, 2, 2048);
  A a_emb = reshape(a_ada.emb, 1, 1, 2048);
  A a_ss = add(a_tbl, a_emb);
  ax = mod_apply(OP(fast_layer_norm, ax, none, none, 1e-6f), ada_pick(a_ss, 0),
                 ada_pick(a_ss, 1), 0);
  ax = proj(ax, "", "audio_proj_out.weight", true);
  *a_out = permute(reshape(ax, na, 8, 16), 1, 0, 2);
}

static void ancestral_flow_step(float sigma, float sigma_to, float eta,
                                float *sigma_down, float *sigma_up,
                                float *alpha_scale) {
  *sigma_down = sigma_to;
  *sigma_up = 0.0f;
  *alpha_scale = 1.0f;
  if (eta <= 0.0f || sigma <= 0.0f || sigma_to <= 0.0f)
    return;
  if (eta > 1.0f)
    eta = 1.0f;
  float ratio = sigma_to / sigma;
  float sd = sigma_to * (1.0f + (ratio - 1.0f) * eta);
  if (sd < 0.0f) sd = 0.0f;
  if (sd > sigma_to) sd = sigma_to;
  float denom = 1.0f - sd;
  if (denom <= 0.0f)
    return;
  float as = (1.0f - sigma_to) / denom;
  float term = (sd / sigma_to) * as;
  if (term < -1.0f) term = -1.0f;
  if (term > 1.0f) term = 1.0f;
  *sigma_down = sd;
  *alpha_scale = as;
  *sigma_up = sigma_to * sqrtf(fmaxf(0.0f, 1.0f - term * term));
}

static int sample_pass_loaded(const sd_tensor_t *vision,
                              const sd_tensor_t *sound, const sd_tensor_t *key,
                              int width, int height, int frames, int64_t seed,
                              const float *sigmas, int n_steps,
                              const sd_tensor_t *init_video,
                              const sd_tensor_t *init_audio,
                              sd_tensor_t **out_video,
                              sd_tensor_t **out_audio) {
  int lw = width / 32, lh = height / 32, lt = (frames - 1) / 8 + 1;
  int na = (frames * 25 + 23) / 24;
  int ntxt = (int)sd_tensor_dim(vision, 1);

  // Prepare conditioning tensors [ntxt, 4096] and [ntxt, 2048] in F32.
  A v_ctx = hold(mlx_array_new_data(sd_tensor_data(vision), DIMS(ntxt, 4096),
                                    MLX_FLOAT32));
  A a_ctx = hold(mlx_array_new_data(sd_tensor_data(sound), DIMS(ntxt, 2048),
                                    MLX_FLOAT32));

  A key_lat = none;
  if (key) {
    key_lat = hold(mlx_array_new_data(sd_tensor_data(key), DIMS(128, 1, lh, lw),
                                      MLX_FLOAT32));
  }

  // Precompute RoPE tables once for all steps.
  RopeTable v_pe = build_video_rope(lt, lh, lw);
  RopeTable a_pe = build_audio_rope(na);
  RopeTable vc_pe = build_video_temporal_rope(lt, lh, lw);
  RopeTable ac_pe = a_pe;
  check(mlx_array_eval(v_ctx));
  check(mlx_array_eval(a_ctx));
  check(mlx_array_eval(v_pe.cos_t));
  check(mlx_array_eval(v_pe.sin_t));
  check(mlx_array_eval(a_pe.cos_t));
  check(mlx_array_eval(a_pe.sin_t));
  check(mlx_array_eval(vc_pe.cos_t));
  check(mlx_array_eval(vc_pe.sin_t));

  uint64_t rng = (uint64_t)seed + 0x123456789abcdef0ULL;
  A z_v = randn_f32(&rng, DIMS(128, lt, lh, lw));
  A z_a = randn_f32(&rng, DIMS(8, na, 16));
  if (init_video) {
    A base_v = hold(mlx_array_new_data(sd_tensor_data(init_video),
                                       DIMS(128, lt, lh, lw), MLX_FLOAT32));
    z_v = add(mul(base_v, scalar(1.0f - sigmas[0])), mul(z_v, scalar(sigmas[0])));
  }
  if (init_audio) {
    A base_a = hold(mlx_array_new_data(sd_tensor_data(init_audio),
                                       DIMS(8, na, 16), MLX_FLOAT32));
    z_a = add(mul(base_a, scalar(1.0f - sigmas[0])), mul(z_a, scalar(sigmas[0])));
  }
  if (key_lat.ctx) {
    z_v = (lt > 1) ? cat(key_lat, slice(z_v, 1, 1, lt - 1), 1) : key_lat;
  }
  check(mlx_array_eval(z_v));
  check(mlx_array_eval(z_a));

  int step_mark = used;
  for (int step = 0; step < n_steps; step++) {
    double t0 = mono_sec();
    float sigma = sigmas[step];
    float sigma_to = sigmas[step + 1];
    A v_pred, a_pred;
    eval_velocity(z_v, z_a, v_ctx, a_ctx, sigma, key_lat.ctx != NULL, lt, lh,
                  lw, na, v_pe, a_pe, vc_pe, ac_pe, &v_pred, &a_pred);

    // Flow denoised estimate: x_0 = x - sigma * v
    A den_v = sub(z_v, mul(v_pred, scalar(sigma)));
    A den_a = sub(z_a, mul(a_pred, scalar(sigma)));

    if (sigma_to == 0.0f) {
      z_v = den_v;
      z_a = den_a;
    } else {
      float sd, su, as;
      ancestral_flow_step(sigma, sigma_to, 1.0f, &sd, &su, &as);
      float sr = sd / sigma;
      z_v = add(mul(z_v, scalar(sr)), mul(den_v, scalar(1.0f - sr)));
      z_a = add(mul(z_a, scalar(sr)), mul(den_a, scalar(1.0f - sr)));
      if (su > 0.0f) {
        z_v = add(mul(z_v, scalar(as)),
                  mul(randn_f32(&rng, DIMS(128, lt, lh, lw)), scalar(su)));
        z_a = add(mul(z_a, scalar(as)),
                  mul(randn_f32(&rng, DIMS(8, na, 16)), scalar(su)));
      }
    }
    if (key_lat.ctx) {
      z_v = (lt > 1) ? cat(key_lat, slice(z_v, 1, 1, lt - 1), 1) : key_lat;
    }
    {
      mlx_vector_array out_pair = mlx_vector_array_new_data((A[]){z_v, z_a}, 2);
      check(mlx_eval(out_pair));
      mlx_vector_array_free(out_pair);
    }
    A zv_keep = mlx_array_new(), za_keep = mlx_array_new();
    check(mlx_array_set(&zv_keep, z_v));
    check(mlx_array_set(&za_keep, z_a));
    release_to(step_mark);
    z_v = hold(zv_keep);
    z_a = hold(za_keep);
    fprintf(stderr, "LTX step %d/%d %.4f s\n", step + 1, n_steps,
            mono_sec() - t0);
  }

  z_v = OP(contiguous, z_v, false);
  z_a = OP(contiguous, z_a, false);
  {
    mlx_vector_array final_pair = mlx_vector_array_new_data((A[]){z_v, z_a}, 2);
    check(mlx_eval(final_pair));
    mlx_vector_array_free(final_pair);
  }
  const float *vdata = mlx_array_data_float32(z_v);
  const float *adata = mlx_array_data_float32(z_a);
  if (!vdata || !adata)
    fail("cannot read sampled LTX latents");
  size_t vn = (size_t)128 * lt * lh * lw;
  size_t an = (size_t)8 * na * 16;
  *out_video = sd_tensor_create(SD_TENSOR_F32, 5,
                                (int64_t[]){lw, lh, lt, 128, 1}, vdata,
                                vn * sizeof(float));
  *out_audio = sd_tensor_create(SD_TENSOR_F32, 4, (int64_t[]){16, na, 8, 1},
                                adata, an * sizeof(float));
  release_to(0);
  return (*out_video && *out_audio) ? 0 : -1;
}

int ltx_sample_mlx(const char *dir, const char *weights_file,
                   const sd_tensor_t *vision, const sd_tensor_t *sound,
                   const sd_tensor_t *key, int width, int height, int frames,
                   int64_t seed, const float *sigmas, int n_steps,
                   const sd_tensor_t *init_video,
                   const sd_tensor_t *init_audio,
                   sd_tensor_t **out_video, sd_tensor_t **out_audio) {
  if (!dir || !weights_file || !vision || !sound || !out_video || !out_audio ||
      !sigmas || n_steps < 1)
    return -1;
  mlx_set_error_handler(mlx_dit_msg, NULL, NULL);
  stream = mlx_default_gpu_stream_new();
  // Allow 6 GiB Metal buffer cache so per-block intermediates recycle with
  // minimal kernel page-fault churn; close_stage() clears the cache on exit.
  size_t old_limit;
  check(mlx_set_cache_limit(&old_limit, (size_t)6u << 30));
  model_root = dir;
  open_stage(weights_file, NULL);
  int rc = sample_pass_loaded(vision, sound, key, width, height, frames, seed,
                              sigmas, n_steps, init_video, init_audio,
                              out_video, out_audio);
  close_stage();
  size_t dummy_limit;
  check(mlx_set_cache_limit(&dummy_limit, old_limit));
  mlx_stream_free(stream);
  return rc;
}

int ltx_sample_two_stage_mlx(const char *dir, const char *weights_file,
                             const sd_tensor_t *vision,
                             const sd_tensor_t *sound,
                             const sd_tensor_t *key_half,
                             const sd_tensor_t *key_full, int width, int height,
                             int frames, int64_t seed,
                             const float *sigmas_s1, int n_steps_s1,
                             const float *sigmas_s2, int n_steps_s2,
                             sd_tensor_t **out_video, sd_tensor_t **out_audio) {
  if (!dir || !weights_file || !vision || !sound || !out_video || !out_audio ||
      !sigmas_s1 || n_steps_s1 < 1 || !sigmas_s2 || n_steps_s2 < 1)
    return -1;
  mlx_set_error_handler(mlx_dit_msg, NULL, NULL);
  stream = mlx_default_gpu_stream_new();
  size_t old_limit;
  check(mlx_set_cache_limit(&old_limit, (size_t)6u << 30));
  model_root = dir;
  // Open the 22B transformer once and keep it mapped across Stage 1, latent
  // upscaling (self-contained UpCtx, 0.95 GB), and Stage 2 refinement.
  open_stage(weights_file, NULL);

  sd_tensor_t *v1 = NULL, *a1 = NULL, *v_up = NULL;
  double t0 = mono_sec();
  int rc = sample_pass_loaded(vision, sound, key_half, width / 2, height / 2,
                              frames, seed, sigmas_s1, n_steps_s1, NULL, NULL,
                              &v1, &a1);
  double t1 = mono_sec();
  if (!rc && v1 && a1) {
    mlx_clear_cache();
    v_up = ltx_upscale_latent(dir, v1);
    mlx_set_error_handler(mlx_dit_msg, NULL, NULL);
    size_t tmp_limit;
    check(mlx_set_cache_limit(&tmp_limit, (size_t)6u << 30));
  }
  if (v1)
    sd_tensor_free(v1);
  double t2 = mono_sec();
  if (!rc && v_up && a1)
    rc = sample_pass_loaded(vision, sound, key_full, width, height, frames,
                            seed + 1, sigmas_s2, n_steps_s2, v_up, a1,
                            out_video, out_audio);
  else
    rc = -1;
  double t3 = mono_sec();
  if (v_up)
    sd_tensor_free(v_up);
  if (a1)
    sd_tensor_free(a1);
  if (!rc)
    fprintf(stderr,
            "LTX two-stage: stage1 %.3f s, upscale %.3f s, stage2 %.3f s\n",
            t1 - t0, t2 - t1, t3 - t2);
  close_stage();
  size_t dummy_limit;
  check(mlx_set_cache_limit(&dummy_limit, old_limit));
  mlx_stream_free(stream);
  return rc;
}
