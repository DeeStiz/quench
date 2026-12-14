// LTX-2.5 convolutional video VAE. All activations are
// [time,height,width,channels].
#include "klein.h"
#include "ltx.h"

static void mlx_message(const char *message, void *arg) {
  (void)arg;
  fprintf(stderr, "MLX: %s\n", message);
}

// Pack the three temporal taps into the channel axis. The 2D convolution
// consumes [out,3,3,3*in] filters without a full video im2col buffer.
// Replicate the first/last frame only at real boundaries, never at batch edges.
static A conv(A x, const char *prefix, int out) {
  int mark = used;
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
  int batch = (8 << 20) / (h * w * c);
  if (batch < 1)
    batch = 1;
  for (int i = 0; i < t; i += batch) {
    int chunk = used;
    int n = t - i < batch ? t - i : batch;
    A mid = slice(x, 0, i, n);
    A prev = i ? slice(x, 0, i - 1, n)
               : slice(cat(slice(x, 0, 0, 1), mid, 0), 0, 0, n);
    A next = i + n < t ? slice(x, 0, i + 1, n)
                       : slice(cat(mid, slice(x, 0, t - 1, 1), 0), 0, 1, n);
    A taps = cat(cat(prev, mid, 3), next, 3);
    A y = OP(conv2d, taps, filter, 1, 1, 1, 1, 1, 1, 1);
    y = add(cast(y, MLX_FLOAT32), cast(bias, MLX_FLOAT32));
    parts[count++] = finish(chunk, y);
  }
  if (count == 1)
    return finish(mark, parts[0]);
  mlx_vector_array list = mlx_vector_array_new_data(parts, count);
  A result = OP(concatenate_axis, list, 0);
  mlx_vector_array_free(list);
  return finish(mark, result);
}

static A activation(A x) { return silu(OP(fast_rms_norm, x, none, 1e-8f)); }

static A residual(A x, int block, int layer) {
  char key[120];
  int mark = used;
  snprintf(key, sizeof key, "decoder.up_blocks.%d.res_blocks.%d.conv1", block,
           layer);
  A y = finish(mark, conv(activation(x), key, dim(x, 3)));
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
  check(mlx_set_cache_limit(&old, 256u << 20));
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
  x = finish(0, OP(contiguous, permute(x, 0, 1, 5, 2, 4, 3), false));
  const float *data = mlx_array_data_float32(x);
  size_t n = (size_t)frames * width * height * 3;
  uint8_t *rgb = malloc(n);
  if (!data || !rgb)
    fail("cannot read decoded LTX frames");
  for (size_t i = 0; i < n; i++) {
    if (!isfinite(data[i]))
      fail("nonfinite LTX pixel");
    rgb[i] = (uint8_t)lrintf(fminf(255, fmaxf(0, (data[i] + 1) * 127.5f)));
  }
  sd_tensor_t *output = sd_tensor_create(
      SD_TENSOR_U8, 4, (int64_t[]){3, width, height, frames}, rgb, n);
  free(rgb);
  release_to(0);
  close_stage();
  mlx_stream_free(stream);
  return output;
}
