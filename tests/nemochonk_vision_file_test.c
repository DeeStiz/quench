// Check the published projector layout on CPU. With a real model directory
// and no --fixture, this binary only validates the GGUF header and descriptors.
#include "../src/nemochonk_vision_math.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void weights(const nkv_file *f) {
  const qg_tensor *q = f->layers[29].q;
  float *data = malloc((q->elements + 1) * sizeof(float));
  assert(data);
  data[q->elements] = 123.0f;
  assert(!nkv_read(f, f->pre, data));
  assert(data[0] == -1.25f && data[2047] == 3.25f);
  assert(!nkv_read(f, q, data));
  if (q->type == QG_TYPE_Q8_0) {
    assert(data[0] == -127.0f * (1.0f + 1.0f / 1024));
    assert(data[q->elements - 1] == 9.0f / 8);
  } else {
    assert(q->type == QG_TYPE_BF16);
    assert(data[0] == -1.5f && data[q->elements - 1] == 2.125f);
  }
  for (size_t i = 1; i + 1 < q->elements; ++i)
    assert(data[i] == 0.0f);
  assert(data[q->elements] == 123.0f);
  free(data);
}

static void geometry(const nkv_file *f) {
  enum { ROWS = 4, COLS = 6, N = ROWS * COLS, D = NKV_WIDTH, H = NKV_HEAD };
  uint8_t rgba[N * 14 * 14 * 4];
  for (size_t i = 0; i < sizeof rgba; ++i)
    rgba[i] = (uint8_t)(i * 7 + i / 13);
  float *x = malloc(N * D * sizeof(float)), *y = malloc(N * D * sizeof(float));
  assert(x && y);
  nkv_patches(f, rgba, ROWS, COLS, x);
  for (int r = 0; r < ROWS * 14; ++r)
    for (int c = 0; c < COLS * 14; ++c)
      for (int k = 0; k < 3; ++k) {
        int patch = (r / 14) * COLS + c / 14;
        int index = ((patch * 3 + k) * 14 + r % 14) * 14 + c % 14;
        float v = rgba[4 * (r * COLS * 14 + c) + k] / 255.0f;
        assert(x[index] == (v - f->mean[k]) / f->std[k]);
      }

  float table[COLS * H];
  nkv_angles(table, COLS, f->theta);
  for (int i = 0; i < N * D; ++i)
    x[i] = i % 2 ? 0.5f : 1.0f;
  nkv_rotate(x, ROWS, COLS, table);
  for (int p = 0; p < N; ++p)
    for (int h = 0; h < 16; ++h)
      for (int pair = 0; pair < 64; ++pair) {
        int pos = pair < 32 ? p / COLS : p % COLS;
        int index = 2 * (pair % 32) + (pair >= 32);
        double angle = pos / pow(10000.0, index / 64.0);
        int i = p * D + h * H + 2 * pair;
        assert(fabs(x[i] - (cos(angle) - 0.5 * sin(angle))) < 1e-6);
        assert(fabs(x[i + 1] - (sin(angle) + 0.5 * cos(angle))) < 1e-6);
      }

  for (int i = 0; i < N * D; ++i)
    x[i] = (float)i;
  nkv_unfold(x, ROWS, COLS, y);
  for (int r = 0; r < ROWS; ++r)
    for (int c = 0; c < COLS; ++c)
      for (int d = 0; d < D; ++d) {
        int token = (r / 2) * (COLS / 2) + c / 2;
        int i = (token * D + d) * 4 + r % 2 * 2 + c % 2;
        assert(y[i] == x[(r * COLS + c) * D + d]);
      }
  free(y);
  free(x);
}

int main(int argc, char **argv) {
  if (argc != 2 && (argc != 3 || strcmp(argv[2], "--fixture")))
    return 2;
  nkv_file f;
  char error[256] = "";
  int available = nk_vision_available(argv[1]);
  if (nkv_open(&f, argv[1], error, sizeof error)) {
    assert(!available);
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  assert(available);
  if (argc == 3) {
    weights(&f);
    geometry(&f);
  }
  puts(f.first->type == QG_TYPE_Q8_0 ? "q8_0" : "bf16");
  nkv_close(&f);
  return 0;
}
