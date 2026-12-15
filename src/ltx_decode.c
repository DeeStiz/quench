// LTX-2.5 convolutional video VAE (encoder and decoder).
// All activations are [time,height,width,channels].
#include "klein.h"
#include "ltx.h"
#include <string.h>

static void mlx_message(const char *message, void *arg) {
  (void)arg;
  fprintf(stderr, "MLX: %s\n", message);
}

// Pack the three temporal taps into the channel axis. The 2D convolution
// consumes [out,3,3,3*in] filters without a full video im2col buffer.
// Replicate the first/last frame only at real boundaries, never at batch edges.
static A conv(A x, const char *prefix, int out) {
  int t = dim(x, 0), h = dim(x, 1), w = dim(x, 2), c = dim(x, 3);
  A kernel = weight(prefix, ".conv.weight");
  A bias = weight(prefix, ".conv.bias");
  if (mlx_array_ndim(kernel) != 5 || dim(kernel, 0) != out ||
      dim(kernel, 1) != c || dim(kernel, 2) != 3 || dim(kernel, 3) != 3 ||
      dim(kernel, 4) != 3 || mlx_array_ndim(bias) != 1 || dim(bias, 0) != out)
    fail("invalid LTX convolution");
  A filter = reshape(permute(cast(kernel, MLX_FLOAT16), 0, 3, 4, 2, 1), out, 3,
                     3, 3 * c);
  filter = OP(contiguous, filter, false);
  x = cast(x, MLX_FLOAT16);
  A parts[97]; // At most four seconds plus the endpoint.
  size_t count = 0;
  int batch = (32 << 20) / (h * w * c);
  if (batch < 1)
    batch = 1;
  for (int i = 0; i < t; i += batch) {
    int iter = used;
    int n = t - i < batch ? t - i : batch;
    A mid = slice(x, 0, i, n);
    A prev = i ? slice(x, 0, i - 1, n)
               : slice(cat(slice(x, 0, 0, 1), mid, 0), 0, 0, n);
    A next = i + n < t ? slice(x, 0, i + 1, n)
                       : slice(cat(mid, slice(x, 0, t - 1, 1), 0), 0, 1, n);
    A taps = cat(cat(prev, mid, 3), next, 3);
    A y = OP(conv2d, taps, filter, 1, 1, 1, 1, 1, 1, 1);
    y = add(cast(y, MLX_FLOAT32), cast(bias, MLX_FLOAT32));
    parts[count++] = (t > 2 * batch) ? finish(iter, y) : y;
  }
  if (count == 1)
    return parts[0];
  mlx_vector_array list = mlx_vector_array_new_data(parts, count);
  A result = OP(concatenate_axis, list, 0);
  mlx_vector_array_free(list);
  return result;
}

static A activation_eps(A x, float eps) {
  return silu(OP(fast_rms_norm, x, none, eps));
}

static A activation(A x) { return activation_eps(x, 1e-8f); }

static A residual(A x, int block, int layer) {
  char key[120];
  snprintf(key, sizeof key, "decoder.up_blocks.%d.res_blocks.%d.conv1", block,
           layer);
  A y = conv(activation(x), key, dim(x, 3));
  snprintf(key, sizeof key, "decoder.up_blocks.%d.res_blocks.%d.conv2", block,
           layer);
  return add(x, conv(activation(y), key, dim(x, 3)));
}

static A expand(A x, int block, int time, int space, int channels) {
  int t = dim(x, 0), h = dim(x, 1), w = dim(x, 2);
  char key[80];
  snprintf(key, sizeof key, "decoder.up_blocks.%d.conv", block);
  A y = conv(x, key, channels * time * space * space);
  // Packed channels are [channel,dt,dy,dx]. The first frame has no predecessor.
  y = reshape(y, t, h, w, channels, time, space, space);
  y = reshape(permute(y, 0, 4, 1, 5, 2, 6, 3), t * time, h * space, w * space,
              channels);
  return time == 1 ? y : slice(y, 0, 1, 2 * t - 1);
}

// Single-frame causal 3D convolution: causal temporal padding repeats frame 0
// twice, so all three taps see the same frame. Summing the three temporal taps
// in FP32 gives an exact 2D convolution.
static A enc_conv(A x, const char *prefix, int out, bool force_f32) {
  (void)force_f32;
  int c = dim(x, 3);
  A kernel = weight(prefix, ".conv.weight");
  A bias = weight(prefix, ".conv.bias");
  if (mlx_array_ndim(kernel) != 5 || dim(kernel, 0) != out ||
      dim(kernel, 1) != c || dim(kernel, 2) != 3 || dim(kernel, 3) != 3 ||
      dim(kernel, 4) != 3 || mlx_array_ndim(bias) != 1 || dim(bias, 0) != out)
    fail("invalid LTX encoder convolution");
  A k2d = OP(sum_axis, cast(kernel, MLX_FLOAT32), 2, false);
  A filter = OP(contiguous, permute(k2d, 0, 2, 3, 1), false);
  A y = OP(conv2d, cast(x, MLX_FLOAT32), filter, 1, 1, 1, 1, 1, 1, 1);
  return add(y, cast(bias, MLX_FLOAT32));
}

static A enc_residual(A x, int block, int layer) {
  char key[120];
  snprintf(key, sizeof key, "encoder.down_blocks.%d.res_blocks.%d.conv1", block,
           layer);
  A y = enc_conv(activation_eps(x, 1e-6f), key, dim(x, 3), false);
  snprintf(key, sizeof key, "encoder.down_blocks.%d.res_blocks.%d.conv2", block,
           layer);
  return add(x, enc_conv(activation_eps(y, 1e-6f), key, dim(x, 3), false));
}

// 3D space-to-depth downsample with parameter-free group-averaged residual.
// For a single frame (t = 1), prepending (ft - 1) copies of frame 0 makes all
// ft temporal slices identical, matching CausalVideoAutoencoder exactly.
static A avg_down(A x, int out_c, int ft, int fs) {
  int h = dim(x, 1), w = dim(x, 2), c = dim(x, 3);
  if (ft > 1)
    x = cat(x, x, 0);
  int t = dim(x, 0);
  int group = (c * ft * fs * fs) / out_c;
  x = reshape(x, t / ft, ft, h / fs, fs, w / fs, fs, c);
  x = permute(x, 0, 2, 4, 6, 1, 3, 5);
  x = reshape(x, t / ft, h / fs, w / fs, out_c, group);
  return group == 1 ? reshape(x, t / ft, h / fs, w / fs, out_c)
                    : OP(mean_axis, x, 4, false);
}

static A enc_downsample(A x, int block, int ft, int fs, int out_c,
                        bool force_f32) {
  char key[80];
  snprintf(key, sizeof key, "encoder.down_blocks.%d.conv", block);
  int conv_out = out_c / (ft * fs * fs);
  A skip = avg_down(x, out_c, ft, fs);
  A h = enc_conv(x, key, conv_out, force_f32);
  h = avg_down(h, out_c, ft, fs);
  return add(h, skip);
}

sd_tensor_t *ltx_encode(const char *dir, const sd_tensor_t *first, int width,
                        int height) {
  if (width < 32 || height < 32 || width > 768 || height > 768 || width % 32 ||
      height % 32 || !first || sd_tensor_type(first) != SD_TENSOR_U8 ||
      sd_tensor_rank(first) != 3 || sd_tensor_dim(first, 0) != 3 ||
      sd_tensor_dim(first, 1) != width || sd_tensor_dim(first, 2) != height ||
      !sd_tensor_data(first))
    return NULL;
  mlx_set_error_handler(mlx_message, NULL, NULL);
  stream = mlx_default_gpu_stream_new();
  size_t old;
  check(mlx_set_cache_limit(&old, 256u << 20));
  model_root = dir;
  open_stage(LTX_VAE, NULL);
  A u8 = hold(mlx_array_new_data(sd_tensor_data(first),
                                 DIMS(1, height, width, 3), MLX_UINT8));
  A x = sub(mul(cast(u8, MLX_FLOAT32), scalar(1.f / 127.5f)), scalar(1.f));
  // Patchify 4x4 with [channel, dx, dy] packing (inverse of ltx_decode).
  x = reshape(x, 1, height / 4, 4, width / 4, 4, 3);
  x = reshape(permute(x, 0, 1, 3, 5, 4, 2), 1, height / 4, width / 4, 48);
  x = finish(0, enc_conv(x, "encoder.conv_in", 128, false));

  const int layers[] = {4, 6, 4, 2, 2};
  const int ft[] = {1, 2, 2, 2};
  const int fs[] = {2, 1, 2, 2};
  const int out_c[] = {256, 512, 1024, 1024};
  for (int stage = 0; stage < 5; stage++) {
    for (int j = 0; j < layers[stage]; j++)
      x = finish(0, enc_residual(x, 2 * stage, j));
    if (stage < 4)
      x = finish(0, enc_downsample(x, 2 * stage + 1, ft[stage], fs[stage],
                                   out_c[stage], stage == 3));
  }
  x = enc_conv(activation(x), "encoder.conv_out", 129, false);
  x = slice(x, 3, 0, 128);
  x = OP(divide,
         sub(cast(x, MLX_FLOAT32),
             cast(weight("per_channel_statistics.", "mean-of-means"),
                  MLX_FLOAT32)),
         cast(weight("per_channel_statistics.", "std-of-means"), MLX_FLOAT32));
  // Output ggml layout [w/32, h/32, 1, 128, 1] -> row-major [128, 1, h/32, w/32].
  x = finish(0, OP(contiguous, permute(x, 3, 0, 1, 2), false));
  const float *data = mlx_array_data_float32(x);
  size_t n = (size_t)128 * (height / 32) * (width / 32);
  if (!data)
    fail("cannot read encoded LTX latent");
  for (size_t i = 0; i < n; i++)
    if (!isfinite(data[i]))
      fail("nonfinite LTX latent");
  sd_tensor_t *output = sd_tensor_create(
      SD_TENSOR_F32, 5, (int64_t[]){width / 32, height / 32, 1, 128, 1}, data,
      n * sizeof(float));
  release_to(0);
  close_stage();
  size_t dummy;
  check(mlx_set_cache_limit(&dummy, old));
  mlx_stream_free(stream);
  return output;
}

sd_tensor_t *ltx_decode(const char *dir, const sd_tensor_t *z, int width,
                        int height, int frames) {
  if (frames < 9 || frames > 97 || (frames - 1) % 8 || width < 32 ||
      height < 32 || width > 768 || height > 768 || width % 32 || height % 32)
    return NULL;
  int t = (frames - 1) / 8 + 1, h = height / 32, w = width / 32;
  if (!z || sd_tensor_type(z) != SD_TENSOR_F32 || sd_tensor_rank(z) != 5 ||
      sd_tensor_dim(z, 0) != w || sd_tensor_dim(z, 1) != h ||
      sd_tensor_dim(z, 2) != t || sd_tensor_dim(z, 3) != 128 ||
      sd_tensor_dim(z, 4) != 1 || !sd_tensor_data(z))
    return NULL;
  mlx_set_error_handler(mlx_message, NULL, NULL);
  stream = mlx_default_gpu_stream_new();
  size_t old;
  check(mlx_set_cache_limit(&old, 1024u << 20));
  model_root = dir;
  open_stage(LTX_VAE, NULL);
  A x = hold(
      mlx_array_new_data(sd_tensor_data(z), DIMS(128, t, h, w), MLX_FLOAT32));
  x = permute(x, 1, 2, 3, 0);
  x = add(
      mul(x,
          cast(weight("per_channel_statistics.", "std-of-means"), MLX_FLOAT32)),
      cast(weight("per_channel_statistics.", "mean-of-means"), MLX_FLOAT32));
  x = finish(0, conv(x, "decoder.conv_in", 1024));
  const int layers[] = {2, 2, 4, 6, 4};
  const int channels[] = {512, 512, 256, 128};
  for (int stage = 0; stage < 5; stage++) {
    for (int j = 0; j < layers[stage]; j++)
      x = finish(0, residual(x, 2 * stage, j));
    if (stage < 4)
      x = finish(0, expand(x, 2 * stage + 1, stage == 3 ? 1 : 2,
                           stage == 2 ? 1 : 2, channels[stage]));
  }
  x = conv(activation(x), "decoder.conv_out", 48);
  // The final patch projection orders each channel's pixels by dx then dy.
  x = reshape(x, frames, height / 4, width / 4, 3, 4, 4);
  x = permute(x, 0, 1, 5, 2, 4, 3);
  A ok = OP(all, OP(isfinite, x), false);
  A scaled = mul(add(cast(x, MLX_FLOAT32), scalar(1.f)), scalar(127.5f));
  A u8 = OP(contiguous,
            cast(OP(round, OP(clip, scaled, scalar(0.f), scalar(255.f)), 0),
                 MLX_UINT8),
            false);
  check(mlx_array_eval(ok));
  check(mlx_array_eval(u8));
  const bool *finite = mlx_array_data_bool(ok);
  const uint8_t *rgb = mlx_array_data_uint8(u8);
  if (!finite || !*finite)
    fail("nonfinite LTX pixel");
  if (!rgb)
    fail("cannot read decoded LTX frames");
  size_t n = (size_t)frames * width * height * 3;
  sd_tensor_t *output = sd_tensor_create(
      SD_TENSOR_U8, 4, (int64_t[]){3, width, height, frames}, rgb, n);
  release_to(0);
  close_stage();
  size_t dummy;
  check(mlx_set_cache_limit(&dummy, old));
  mlx_stream_free(stream);
  return output;
}
