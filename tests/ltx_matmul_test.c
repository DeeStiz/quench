// Emit raw matrix results for exact comparison between two pinned Metal builds.
// Run via tests/ltx_matmul_test.sh in an exclusive window. See docs/media.md.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-metal.h>
#include <ggml.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static void check(int ok) {
  if (!ok) {
    fprintf(stderr, "LTX matrix check failed\n");
    exit(1);
  }
}

static void matrix(ggml_backend_t gpu, enum ggml_type type, enum ggml_type rhs,
                   int m, int n, int k) {
  struct ggml_context *ctx = ggml_init((struct ggml_init_params){
      .mem_size = ggml_graph_overhead() + 8 * ggml_tensor_overhead(),
      .no_alloc = true});
  check(ctx != NULL);
  struct ggml_tensor *a = ggml_new_tensor_2d(ctx, type, k, m);
  struct ggml_tensor *b = ggml_new_tensor_2d(ctx, rhs, k, n);
  struct ggml_tensor *c = ggml_mul_mat(ctx, a, b);
  struct ggml_cgraph *g = ggml_new_graph(ctx);
  ggml_build_forward_expand(g, c);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
  check(buffer && ggml_backend_supports_op(gpu, c));

  uint32_t seed = 42;
  struct ggml_tensor *inputs[] = {a, b};
  for (int i = 0; i < 2; ++i) {
    struct ggml_tensor *t = inputs[i];
    size_t bytes = ggml_nbytes(t);
    void *packed = malloc(bytes);
    float *values = malloc((size_t)ggml_nelements(t) * sizeof(float));
    check(packed && values);
    for (int64_t j = 0; j < ggml_nelements(t); ++j) {
      seed = 1664525u * seed + 1013904223u;
      values[j] = (float)(seed >> 8) / 8388608.f - 1.f;
    }
    check(ggml_quantize_chunk(t->type, values, packed, 0, t->ne[1], k, NULL) == bytes);
    ggml_backend_tensor_set(t, packed, 0, bytes);
    free(packed);
    free(values);
  }
  check(ggml_backend_graph_compute(gpu, g) == GGML_STATUS_SUCCESS);
  float *out = malloc(ggml_nbytes(c));
  check(out != NULL);
  ggml_backend_tensor_get(c, out, 0, ggml_nbytes(c));
  double total = 0;
  for (int i = 0; i < m * n; ++i)
    total += fabs(out[i]);
  check(isfinite(total) && total > 0);
  check(fwrite(out, 1, ggml_nbytes(c), stdout) == ggml_nbytes(c));
  free(out);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
}

int main(void) {
  if (isatty(STDOUT_FILENO)) {
    fprintf(stderr, "Redirect the binary output or run tests/ltx_matmul_test.sh\n");
    return 2;
  }
  ggml_backend_t gpu = ggml_backend_metal_init();
  check(gpu != NULL);
  const enum ggml_type weights[] = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 2; ++j) {
      enum ggml_type rhs = j ? GGML_TYPE_F16 : GGML_TYPE_F32;
      matrix(gpu, weights[i], rhs, 63, 27, 256);
      matrix(gpu, weights[i], rhs, 16, 32, 512);
      matrix(gpu, weights[i], rhs, 17, 33, 768);
      matrix(gpu, weights[i], rhs, 31, 52, 2048);
      matrix(gpu, weights[i], rhs, 32, 64, 256);
      matrix(gpu, weights[i], rhs, 33, 65, 512);
      matrix(gpu, weights[i], rhs, 48, 96, 256);
      matrix(gpu, weights[i], rhs, 49, 97, 512);
      matrix(gpu, weights[i], rhs, 64, 128, 512);
      matrix(gpu, weights[i], rhs, 65, 129, 768);
      matrix(gpu, weights[i], rhs, 128, 384, 4096);
    }
  }
  ggml_backend_free(gpu);
  return fflush(stdout) != 0;
}
