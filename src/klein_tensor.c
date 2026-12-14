#include "klein.h"
#include <string.h>
mlx_stream stream;
const A none = {0};
const char *model_root;
static mlx_map_string_to_array weights[2];
static A handles[4096];
int used;

_Noreturn void fail(const char *message) {
  fprintf(stderr, "quench-image: %s\n", message);
  exit(1);
}
void check(int code) {
  if (code)
    fail("MLX operation failed");
}

A hold(A x) {
  if (!x.ctx || used >= (int)(sizeof handles / sizeof *handles))
    fail("array allocation failed");
  handles[used++] = x;
  return x;
}
void release_to(int mark) {
  while (used > mark)
    mlx_array_free(handles[--used]);
}
A finish(int mark, A x) {
  check(mlx_array_eval(x));
  A copy = mlx_array_new();
  check(mlx_array_set(&copy, x));
  release_to(mark);
  return hold(copy);
}

static mlx_map_string_to_array load(const char *file) {
  char path[4096];
  if (snprintf(path, sizeof path, "%s/%s", model_root, file) >=
      (int)sizeof path)
    fail("model path too long");
  mlx_map_string_to_array arrays = mlx_map_string_to_array_new();
  mlx_map_string_to_string metadata = mlx_map_string_to_string_new();
  mlx_stream cpu = mlx_default_cpu_stream_new();
  check(mlx_load_safetensors(&arrays, &metadata, path, cpu));
  mlx_stream_free(cpu);
  mlx_map_string_to_string_free(metadata);
  return arrays;
}
void open_stage(const char *file, const char *other) {
  weights[0] = load(file);
  if (other)
    weights[1] = load(other);
}
void close_stage(void) {
  for (int i = 0; i < 2; i++) {
    if (weights[i].ctx)
      mlx_map_string_to_array_free(weights[i]);
    weights[i].ctx = NULL;
  }
  check(mlx_clear_cache());
}
A weight(const char *prefix, const char *suffix) {
  char name[256];
  if (snprintf(name, sizeof name, "%s%s", prefix, suffix) >= (int)sizeof name)
    fail("tensor key too long");
  A w = mlx_array_new();
  for (int i = 0; i < 2; i++)
    if (weights[i].ctx && !mlx_map_string_to_array_get(&w, weights[i], name))
      return hold(w);
  fail(name);
}

A slice(A x, int axis, int start, int count) {
  int n = (int)mlx_array_ndim(x);
  int lo[6] = {0}, hi[6], strides[6] = {1, 1, 1, 1, 1, 1};
  if (n > 6 || axis < 0 || axis >= n || start < 0 || count <= 0 ||
      start > dim(x, axis) - count)
    fail("unexpected tensor dimensions");
  memcpy(hi, mlx_array_shape(x), n * sizeof *hi);
  lo[axis] = start;
  hi[axis] = start + count;
  return OP(slice, x, lo, n, hi, n, strides, n);
}
A cat(A x, A y, int axis) {
  mlx_vector_array pair = mlx_vector_array_new_data((A[]){x, y}, 2);
  A result = OP(concatenate_axis, pair, axis);
  mlx_vector_array_free(pair);
  return result;
}
A linear(A x, const char *prefix, const char *name) {
  A w = weight(prefix, name);
  return OP(matmul, x, OP(transpose, w));
}
A heads(A x, int d) {
  return permute(reshape(x, 1, dim(x, 0), -1, d), 0, 2, 1, 3);
}
A attend(A q, A k, A v, A mask) {
  A a = OP(fast_scaled_dot_product_attention, q, k, v, 1.f / sqrtf(dim(q, 3)),
           mask.ctx ? "array" : "", mask, none, false);
  return reshape(permute(a, 0, 2, 1, 3), dim(a, 2), -1);
}
