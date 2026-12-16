// FLUX.2 autoencoder. Activations are NHWC, convolutions use OHWI filters.
#include "klein.h"
static const char *file = "vae/diffusion_pytorch_model.safetensors";

static A conv(A x, const char *p, int stride) {
  A w = permute(weight(p, "weight"), 0, 2, 3, 1);
  int pad = stride == 1 ? dim(w, 1) / 2 : 0;
  if (stride == 2) {
    // The encoder pads only the trailing edges before striding.
    x = OP(pad, x, DIMS(1, 2), DIMS(0, 0), DIMS(1, 1),
           cast(scalar(0), MLX_BFLOAT16), "constant");
  }
  return add(OP(conv2d, x, w, stride, stride, pad, pad, 1, 1, 1),
             weight(p, "bias"));
}
static A group(A x, const char *p) {
  int h = dim(x, 1), w = dim(x, 2), c = dim(x, 3);
  A rows = reshape(cast(x, MLX_FLOAT32), h * w, 32, c / 32);
  A mean = OP(mean_axes, rows, DIMS(0, 2), true);
  A centered = sub(rows, mean);
  A variance = OP(mean_axes, mul(centered, centered), DIMS(0, 2), true);
  A norm = mul(centered, OP(rsqrt, add(variance, scalar(1e-6f))));
  A y = add(mul(reshape(norm, 1, h, w, c), weight(p, "weight")),
            weight(p, "bias"));
  return cast(y, MLX_BFLOAT16);
}
static A block(A x, const char *p) {
  char name[160];
  snprintf(name, sizeof name, "%snorm1.", p);
  A y = silu(group(x, name));
  snprintf(name, sizeof name, "%sconv1.", p);
  y = conv(y, name, 1);
  snprintf(name, sizeof name, "%snorm2.", p);
  y = silu(group(y, name));
  snprintf(name, sizeof name, "%sconv2.", p);
  y = conv(y, name, 1);
  if (dim(x, 3) != dim(y, 3)) {
    snprintf(name, sizeof name, "%sconv_shortcut.", p);
    x = conv(x, name, 1);
  }
  return add(x, y);
}
static A middle(A x, const char *side) {
  char p[96];
  snprintf(p, sizeof p, "%s.mid_block.resnets.0.", side);
  x = block(x, p);
  int h = dim(x, 1), w = dim(x, 2), c = dim(x, 3);
  snprintf(p, sizeof p, "%s.mid_block.attentions.0.group_norm.", side);
  A a = reshape(group(x, p), h * w, c);
  snprintf(p, sizeof p, "%s.mid_block.attentions.0.", side);
  A q = heads(add(linear(a, p, "to_q.weight"), weight(p, "to_q.bias")), c);
  A k = heads(add(linear(a, p, "to_k.weight"), weight(p, "to_k.bias")), c);
  A v = heads(add(linear(a, p, "to_v.weight"), weight(p, "to_v.bias")), c);
  a = add(linear(attend(q, k, v, none), p, "to_out.0.weight"),
          weight(p, "to_out.0.bias"));
  x = add(x, reshape(a, 1, h, w, c));
  snprintf(p, sizeof p, "%s.mid_block.resnets.1.", side);
  return block(x, p);
}
static A pyramid(A x, int mark, bool up) {
  char p[96];
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < (up ? 3 : 2); j++) {
      snprintf(p, sizeof p, "%s.%d.resnets.%d.",
               up ? "decoder.up_blocks" : "encoder.down_blocks", i, j);
      x = finish(mark, block(x, p));
    }
    if (i == 3)
      break;
    if (up) {
      snprintf(p, sizeof p, "decoder.up_blocks.%d.upsamplers.0.conv.", i);
      x = OP(repeat_axis, OP(repeat_axis, x, 2, 1), 2, 2);
    } else
      snprintf(p, sizeof p, "encoder.down_blocks.%d.downsamplers.0.conv.", i);
    x = finish(mark, conv(x, p, up ? 1 : 2));
  }
  return x;
}
static A variance(void) {
  return add(cast(weight("bn.", "running_var"), MLX_FLOAT32), scalar(.0001f));
}
A encode_rgb(A rgb) {
  int mark = used;
  open_stage(file, NULL);
  A x = conv(cast(rgb, MLX_BFLOAT16), "encoder.conv_in.", 1);
  x = pyramid(x, mark, false);
  x = middle(x, "encoder");
  x = conv(silu(group(x, "encoder.conv_norm_out.")), "encoder.conv_out.", 1);
  x = slice(conv(x, "quant_conv.", 1), 3, 0, 32);
  // Patch order is channel, vertical offset, horizontal offset.
  int h = dim(x, 1) / 2, w = dim(x, 2) / 2;
  x = reshape(permute(reshape(x, h, 2, w, 2, 32), 0, 2, 4, 1, 3), h * w, 128);
  x = mul(sub(cast(x, MLX_FLOAT32), weight("bn.", "running_mean")),
          OP(rsqrt, variance()));
  x = finish(mark, x);
  close_stage();
  return x;
}
static A decode_latent_patch(A z) {
  int mark = used;
  A x = conv(cast(z, MLX_BFLOAT16), "post_quant_conv.", 1);
  x = middle(conv(x, "decoder.conv_in.", 1), "decoder");
  x = pyramid(x, mark, true);
  x = conv(silu(group(x, "decoder.conv_norm_out.")), "decoder.conv_out.", 1);
  return finish(mark, OP(contiguous, cast(x, MLX_FLOAT32), false));
}

static void plan_tiles(int total, int max_tile, int overlap, int starts[8],
                       int ends[8], int *count) {
  int n = 0;
  if (total <= max_tile) {
    starts[0] = 0;
    ends[0] = total;
    *count = 1;
    return;
  }
  int stride = max_tile - overlap;
  int pos = 0;
  while (pos < total && n < 8) {
    int end = pos + max_tile;
    if (end >= total) {
      end = total;
      pos = total - max_tile;
      if (pos < 0)
        pos = 0;
      starts[n] = pos;
      ends[n] = end;
      n++;
      break;
    }
    starts[n] = pos;
    ends[n] = end;
    n++;
    pos += stride;
  }
  *count = n;
}

A decode_rgb(A latent, int h, int w) {
  int mark = used;
  open_stage(file, NULL);
  A z = add(mul(latent, OP(sqrt, variance())), weight("bn.", "running_mean"));
  z = reshape(permute(reshape(z, h, w, 32, 2, 2), 0, 3, 1, 4, 2), 1, 2 * h,
              2 * w, 32);
  // Up to 1024x1024 (h <= 64, w <= 64): single pass for bit-exact parity.
  if (h <= 64 && w <= 64) {
    A x = decode_latent_patch(z);
    x = finish(mark, x);
    close_stage();
    return x;
  }

  // Above 1024x1024 (e.g. 2048x2048): decode in overlapping latent tiles
  // (up to 144x144 latent = 1152x1152 px, 32-latent = 256 px feather overlap)
  // so 2K VAE stays well within unified memory without swapping.
  z = finish(mark, z);
  int zh = 2 * h, zw = 2 * w;
  int out_h = 16 * h, out_w = 16 * w;
  int ys[8], ye[8], xs[8], xe[8], ny = 0, nx = 0;
  plan_tiles(zh, 144, 32, ys, ye, &ny);
  plan_tiles(zw, 144, 32, xs, xe, &nx);

  size_t pixels = (size_t)out_h * (size_t)out_w;
  float *acc = calloc(pixels * 3, sizeof(float));
  float *wsum = calloc(pixels, sizeof(float));
  if (!acc || !wsum) {
    free(acc);
    free(wsum);
    fail("out of memory allocating tiled 2K VAE buffer");
  }

  int tile_mark = used;
  const int blend_px = 256;
  for (int ty = 0; ty < ny; ++ty) {
    for (int tx = 0; tx < nx; ++tx) {
      int y0 = ys[ty], y1 = ye[ty];
      int x0 = xs[tx], x1 = xe[tx];
      A sub_z = slice(slice(z, 1, y0, y1 - y0), 2, x0, x1 - x0);
      A tile = decode_latent_patch(sub_z);
      const float *td = mlx_array_data_float32(tile);
      int th = (y1 - y0) * 8;
      int tw = (x1 - x0) * 8;
      int py0 = y0 * 8;
      int px0 = x0 * 8;
      for (int r = 0; r < th; ++r) {
        float wy = 1.0f;
        if (y0 > 0 && r < blend_px)
          wy = (float)(r + 1) / (float)(blend_px + 1);
        if (y1 < zh && th - 1 - r < blend_px) {
          float wr = (float)(th - r) / (float)(blend_px + 1);
          if (wr < wy)
            wy = wr;
        }
        size_t dst_row = (size_t)(py0 + r) * (size_t)out_w + (size_t)px0;
        size_t src_row = (size_t)r * (size_t)tw;
        for (int c = 0; c < tw; ++c) {
          float wx = 1.0f;
          if (x0 > 0 && c < blend_px)
            wx = (float)(c + 1) / (float)(blend_px + 1);
          if (x1 < zw && tw - 1 - c < blend_px) {
            float wr = (float)(tw - c) / (float)(blend_px + 1);
            if (wr < wx)
              wx = wr;
          }
          float wt = wy * wx;
          size_t di = dst_row + (size_t)c;
          size_t si = (src_row + (size_t)c) * 3;
          acc[di * 3 + 0] += td[si + 0] * wt;
          acc[di * 3 + 1] += td[si + 1] * wt;
          acc[di * 3 + 2] += td[si + 2] * wt;
          wsum[di] += wt;
        }
      }
      release_to(tile_mark);
      mlx_clear_cache();
    }
  }
  for (size_t i = 0; i < pixels; ++i) {
    float inv = wsum[i] > 0.0f ? (1.0f / wsum[i]) : 1.0f;
    acc[i * 3 + 0] *= inv;
    acc[i * 3 + 1] *= inv;
    acc[i * 3 + 2] *= inv;
  }
  free(wsum);
  A out = mlx_array_new_data(acc, DIMS(1, out_h, out_w, 3), MLX_FLOAT32);
  free(acc);
  out = finish(mark, hold(out));
  close_stage();
  return out;
}
