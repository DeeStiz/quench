// Host-only checks for image kernels. No checkpoint or Metal device needed.
#include "../src/vision.c"
#include <assert.h>

static float *values(size_t count) {
  static uint32_t seed = 19;
  float *x = malloc(count * sizeof *x);
  assert(x);
  for (size_t i = 0; i < count; ++i) {
    seed = seed * 1664525u + 1013904223u;
    x[i] = (float)(seed >> 8) / 8388608 - 1;
  }
  return x;
}

static void check_widen(void) {
  float data[66];
  for (int n = 1; n <= 65; ++n) {
    uint16_t raw[65];
    for (int i = 0; i < n; ++i)
      raw[i] = (uint16_t)(i * 2729 + n);
    data[n] = 1;
    memcpy((unsigned char *)data + 2 * n, raw, 2 * n);
    widen(data, n);
    for (int i = 0; i < n; ++i) {
      uint32_t word;
      memcpy(&word, data + i, 4);
      assert(word == (uint32_t)raw[i] << 16);
    }
    assert(data[n] == 1);
  }
}

static void check_gelu(int n) {
  float *x = values(n), *tmp = values(n), *whole = values(n);
  for (int exact = 0; exact <= 1; ++exact) {
    memcpy(whole, x, n * sizeof *x);
    gelu_part(whole, n, tmp, exact);
    gelu(x, n, tmp, exact);
    assert(!memcmp(x, whole, n * sizeof *x));
  }
  free(whole);
  free(tmp);
  free(x);
}

static void check_attention(int width, int head, int n) {
  qv_connector cfg = {.width = width, .head = head};
  float *qkv = values(3 * n * width), *angles = values(n * head);
  float *tiled = values(n * width), *whole = values(n * width);
  size_t count = (size_t)n * ATTN_TILE * ATTN_WORKERS;
  float *tmp = malloc((count + 1) * sizeof *tmp);
  assert(tmp && n <= ATTN_TILE * ATTN_WORKERS);
  tmp[count] = 123;
  attention(&cfg, qkv, n, angles, tmp, tiled);
  assert(tmp[count] == 123);
  // attention has applied rotary positions in place. Compare with a
  // full score matrix per head using the same rotated queries and keys.
  for (int h = 0; h < width; h += head)
    attention_rows(&cfg, qkv, n, h, 0, n, tmp, whole);
  assert(!memcmp(tiled, whole, n * width * sizeof *tiled));
  free(tmp);
  free(whole);
  free(tiled);
  free(angles);
  free(qkv);
}

int main(void) {
  uint8_t rgba[16 * 19 * 4];
  for (size_t i = 0; i < sizeof rgba; ++i)
    rgba[i] = (uint8_t)(i * 13 + i / 11);
  float hf[PATCH], mlx[PATCH];
  qv_patch_row(hf, rgba, 19, 1);
  qv_patch_row(mlx, rgba, 19, 0);
  for (int i = 0; i < 256; ++i)
    for (int c = 0; c < 3; ++c)
      for (int t = 0; t < 2; ++t) {
        float v = rgba[(i / 16 * 19 + i % 16) * 4 + c] / 127.5f - 1;
        assert(hf[(c * 2 + t) * 256 + i] == v);
        assert(mlx[(t * 256 + i) * 3 + c] == v);
      }
  check_widen();
  check_gelu(12);
  check_gelu(32768);
  check_gelu(65536 + 12);
  const int rows[] = {4, 124, 128, 132, 256, 516};
  for (size_t i = 0; i < sizeof rows / sizeof *rows; ++i) {
    check_attention(768, 64, rows[i]);
    check_attention(1024, 64, rows[i]);
    check_attention(1152, 72, rows[i]);
  }
  puts("vision weight expansion, GELU and attention matched");
  return 0;
}
