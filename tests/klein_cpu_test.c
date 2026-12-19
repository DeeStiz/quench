// Exercise patch coordinates and padded attention on the CPU without weights.
#include "../src/klein_dit.c"
#include <assert.h>

int main(void) {
  // Diffusers empirical exponential shift for a 512 x 512 output.
  const double expected[] = {1., .9580853716, .8839818317, .7174965587, 0.};
  double times[STEPS + 1];
  schedule(times, 1024);
  for (int i = 0; i <= STEPS; i++)
    assert(fabs(times[i] - expected[i]) < 1.e-6);

  stream = mlx_default_cpu_stream_new();
  positions p = coordinates(2, 3, true);
  const float *cosine = mlx_array_data_float32(p.cosine);
  const float *sine = mlx_array_data_float32(p.sine);
  assert(dim(p.cosine, 0) == TEXT + 12);
  assert(fabsf(cosine[7 * 128 + 96] - cosf(7)) < 1e-6f);
  assert(fabsf(sine[(TEXT + 5) * 128 + 33] - sinf(1)) < 1e-6f);
  assert(fabsf(sine[(TEXT + 5) * 128 + 64] + sinf(2)) < 1e-6f);
  assert(fabsf(cosine[(TEXT + 6) * 128] - cosf(10)) < 1e-6f);
  assert(cosine[TEXT * 128] == 1);
  release_to(0);

  float data[] = {1, 2, 3, 4, 5, 6},
        mask[] = {0, -INFINITY, -INFINITY, 0, 0, -INFINITY, 0, 0, -INFINITY};
  A x = hold(mlx_array_new_data(data, DIMS(3, 2), MLX_FLOAT32));
  A v = heads(x, 2), q = mul(v, scalar(0));
  A bias = hold(mlx_array_new_data(mask, DIMS(3, 3), MLX_FLOAT32));
  A a = finish(0, attend(q, q, v, bias));
  assert(used == 1 && dim(a, 0) == 3 && dim(a, 1) == 2);
  const float *out = mlx_array_data_float32(a);
  assert(out[0] == 1 && out[1] == 2 && out[2] == 2 && out[3] == 3 &&
         out[4] == 2 && out[5] == 3);
  release_to(0);
  // Equal logits must average all three values, including the distant row.
  x = hold(mlx_array_new_data(data, DIMS(3, 2), MLX_FLOAT32));
  v = heads(x, 2);
  q = mul(v, scalar(0));
  a = finish(0, attend(q, q, v, none));
  out = mlx_array_data_float32(a);
  for (int i = 0; i < 6; ++i)
    assert(fabsf(out[i] - (3 + i % 2)) < 1e-5f);
  release_to(0);
  mlx_stream_free(stream);
  return 0;
}
