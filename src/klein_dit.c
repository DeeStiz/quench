// Distilled FLUX.2 Klein 4B. Five paired blocks, then twenty parallel
// attention/MLP blocks over [text, generated patches, reference patches].
#include "flow.h"
#include "klein.h"

typedef struct {
  A cosine, sine, swap;
} positions;
static positions coordinates(int h, int w, bool edit) {
  int n = h * w, rows = TEXT + n * (1 + edit);
  float *c = malloc(rows * HEAD * sizeof(float)),
        *s = malloc(rows * HEAD * sizeof(float));
  if (!c || !s)
    fail("position allocation");
  int swap[HEAD];
  for (int j = 0; j < HEAD; j++) {
    swap[j] = j ^ 1;
    double frequency = pow(2000., -((j % 32) / 2) / 16.);
    for (int i = 0; i < rows; i++) {
      int patch = (i - TEXT) % n;
      int coords[] = {i >= TEXT + n ? 10 : 0, i < TEXT ? 0 : patch / w,
                      i < TEXT ? 0 : patch % w, i < TEXT ? i : 0};
      double angle = frequency * coords[j / 32];
      c[i * HEAD + j] = (float)cos(angle);
      s[i * HEAD + j] = (j % 2 ? 1.f : -1.f) * (float)sin(angle);
    }
  }
  positions p = {hold(mlx_array_new_data(c, DIMS(rows, HEAD), MLX_FLOAT32)),
                 hold(mlx_array_new_data(s, DIMS(rows, HEAD), MLX_FLOAT32)),
                 hold(mlx_array_new_data(swap, DIMS(HEAD), MLX_INT32))};
  free(c);
  free(s);
  return p;
}
static A rotate(A x, positions p) {
  A pair = OP(take_axis, x, p.swap, 3);
  return cast(add(mul(x, p.cosine), mul(pair, p.sine)), MLX_BFLOAT16);
}
static A timestep(float t) {
  float raw[256];
  for (int i = 0; i < 128; i++) {
    float phase = 1000.f * t * powf(10000.f, -i / 128.f);
    raw[i] = cosf(phase);
    raw[i + 128] = sinf(phase);
  }
  A x = cast(hold(mlx_array_new_data(raw, DIMS(1, 256), MLX_FLOAT32)),
             MLX_BFLOAT16);
  const char *p = "time_guidance_embed.timestep_embedder.";
  return silu(
      linear(silu(linear(x, p, "linear_1.weight")), p, "linear_2.weight"));
}
static A chunk(A x, int i) { return slice(x, 1, i * WIDTH, WIDTH); }
static A modulate(A x, A mod, int offset) {
  A y = OP(fast_layer_norm, x, none, none, 1e-6f);
  return add(mul(y, add(chunk(mod, offset + 1), cast(scalar(1), MLX_BFLOAT16))),
             chunk(mod, offset));
}
static A swiglu(A x, int start) {
  return mul(silu(slice(x, 1, start, 3 * WIDTH)),
             slice(x, 1, start + 3 * WIDTH, 3 * WIDTH));
}

typedef struct {
  A q, k, v;
} projection;
static projection project(A x, A mod, const char *p, bool text) {
  A a = modulate(x, mod, 0);
  A q = linear(a, p, text ? "attn.add_q_proj.weight" : "attn.to_q.weight");
  A k = linear(a, p, text ? "attn.add_k_proj.weight" : "attn.to_k.weight");
  A v = linear(a, p, text ? "attn.add_v_proj.weight" : "attn.to_v.weight");
  return (projection){
      rms(heads(q, HEAD),
          weight(p, text ? "attn.norm_added_q.weight" : "attn.norm_q.weight")),
      rms(heads(k, HEAD),
          weight(p, text ? "attn.norm_added_k.weight" : "attn.norm_k.weight")),
      heads(v, HEAD)};
}
static A residual(A x, A attn, A mod, const char *p, bool text) {
  A delta =
      linear(attn, p, text ? "attn.to_add_out.weight" : "attn.to_out.0.weight");
  x = add(x, mul(chunk(mod, 2), delta));
  A ff = linear(modulate(x, mod, 3), p,
                text ? "ff_context.linear_in.weight" : "ff.linear_in.weight");
  ff = linear(swiglu(ff, 0), p,
              text ? "ff_context.linear_out.weight" : "ff.linear_out.weight");
  return add(x, mul(chunk(mod, 5), ff));
}

static A paired(A x, A txt_mod, A img_mod, positions pos, const char *p) {
  int n = dim(x, 0) - TEXT;
  A txt = slice(x, 0, 0, TEXT), img = slice(x, 0, TEXT, n);
  projection t = project(txt, txt_mod, p, true),
             i = project(img, img_mod, p, false);
  A q = rotate(cat(t.q, i.q, 2), pos);
  A k = rotate(cat(t.k, i.k, 2), pos);
  A a = attend(q, k, cat(t.v, i.v, 2), none);
  return cat(residual(txt, slice(a, 0, 0, TEXT), txt_mod, p, true),
             residual(img, slice(a, 0, TEXT, n), img_mod, p, false), 0);
}
static A single(A x, A mod, positions pos, const char *p) {
  A z = linear(modulate(x, mod, 0), p, "to_qkv_mlp_proj.weight");
  A q = rms(heads(chunk(z, 0), HEAD), weight(p, "norm_q.weight"));
  A k = rms(heads(chunk(z, 1), HEAD), weight(p, "norm_k.weight"));
  A a = attend(rotate(q, pos), rotate(k, pos), heads(chunk(z, 2), HEAD), none);
  A delta = linear(cat(a, swiglu(z, 3 * WIDTH), 1), p, "to_out.weight");
  return add(x, mul(chunk(mod, 2), delta));
}

static A velocity(A latent, A context, A ref, positions pos, float time) {
  A t = timestep(time);
  A txt_mod = linear(t, "double_stream_modulation_txt.", "linear.weight");
  A img_mod = linear(t, "double_stream_modulation_img.", "linear.weight");
  A mod = linear(t, "single_stream_modulation.", "linear.weight");
  int mark = used;
  A input = cast(latent, MLX_BFLOAT16);
  if (ref.ctx)
    input = cat(input, cast(ref, MLX_BFLOAT16), 0);
  A x = cat(context, linear(input, "", "x_embedder.weight"), 0);
  char p[80];
  for (int i = 0; i < 5; i++) {
    snprintf(p, sizeof p, "transformer_blocks.%d.", i);
    x = finish(mark, paired(x, txt_mod, img_mod, pos, p));
  }
  for (int i = 0; i < 20; i++) {
    snprintf(p, sizeof p, "single_transformer_blocks.%d.attn.", i);
    x = finish(mark, single(x, mod, pos, p));
  }
  // AdaLayerNormContinuous stores scale then shift (opposite the blocks).
  A m = linear(t, "norm_out.", "linear.weight");
  x = modulate(slice(x, 0, TEXT, dim(latent, 0)),
               cat(chunk(m, 1), chunk(m, 0), 1), 0);
  return linear(x, "", "proj_out.weight");
}

static void schedule(double *times, double n) {
  // Empirical FLUX.2 resolution shift, interpolated at four evaluations.
  double m200 = .00016927 * n + .45666666,
         m10 = .0000873809524 * n + 1.89833333;
  double mu = n > 4300 ? m200 : m200 + (m200 - m10) * (STEPS - 200) / 190.;
  if (qf_times(times, STEPS, (float)exp(mu)))
    fail("invalid flow schedule");
}

static klein_progress_fn g_klein_progress_cb = NULL;
static void *g_klein_progress_user = NULL;

void klein_set_progress_cb(klein_progress_fn cb, void *user) {
  g_klein_progress_cb = cb;
  g_klein_progress_user = user;
}

A denoise(A latent, A condition, A reference, int h, int w) {
  int stage = used;
  open_stage("transformer/diffusion_pytorch_model.safetensors", NULL);
  positions pos = coordinates(h, w, reference.ctx != NULL);
  A context = linear(condition, "", "context_embedder.weight");
  double times[STEPS + 1];
  schedule(times, h * w);
  int mark = used;
  for (int i = 0; i < STEPS; i++) {
    if (g_klein_progress_cb) {
      float frac = 0.20f + 0.65f * ((float)i / (float)STEPS);
      g_klein_progress_cb("Denoising", i + 1, STEPS, frac, g_klein_progress_user);
    }
    A v = velocity(latent, context, reference, pos, (float)times[i]);
    latent =
        finish(mark, sub(latent, mul(scalar((float)(times[i] - times[i + 1])),
                                     cast(v, MLX_FLOAT32))));
    fprintf(stderr, "Klein step %d/%d\n", i + 1, STEPS);
    if (g_klein_progress_cb) {
      float frac = 0.20f + 0.65f * ((float)(i + 1) / (float)STEPS);
      g_klein_progress_cb("Denoising", i + 1, STEPS, frac, g_klein_progress_user);
    }
  }
  latent = finish(stage, latent);
  close_stage();
  return latent;
}
