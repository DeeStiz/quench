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
A decode_rgb(A latent, int h, int w) {
  int mark = used;
  open_stage(file, NULL);
  A x = add(mul(latent, OP(sqrt, variance())), weight("bn.", "running_mean"));
  x = reshape(permute(reshape(x, h, w, 32, 2, 2), 0, 3, 1, 4, 2), 1, 2 * h,
              2 * w, 32);
  x = conv(cast(x, MLX_BFLOAT16), "post_quant_conv.", 1);
  x = middle(conv(x, "decoder.conv_in.", 1), "decoder");
  x = pyramid(x, mark, true);
  x = conv(silu(group(x, "decoder.conv_norm_out.")), "decoder.conv_out.", 1);
  x = finish(mark, OP(contiguous, cast(x, MLX_FLOAT32), false));
  close_stage();
  return x;
}
