// Layouts shared by the Pixtral tower and its host-only checks.
#ifndef QUENCH_NEMOCHONK_VISION_MATH_H
#define QUENCH_NEMOCHONK_VISION_MATH_H
#include "nemochonk_vision_file.h"
#include <math.h>

enum {
  NKV_KERNEL = NKV_PATCH * NKV_PATCH * 3,
  NKV_HEAD = NKV_WIDTH / NKV_HEADS
};

// The input convolution reads channels, then rows, then columns within a patch.
static inline void nkv_patches(const nkv_file *f, const uint8_t *rgba,
                               int rows, int cols, float *out) {
  int stride = cols * NKV_PATCH;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) {
      const uint8_t *patch = rgba + 4 * NKV_PATCH * (r * stride + c);
      for (int k = 0; k < 3; ++k)
        for (int y = 0; y < NKV_PATCH; ++y)
          for (int x = 0; x < NKV_PATCH; ++x) {
            float p = patch[4 * (y * stride + x) + k] / 255.0f;
            *out++ = (p - f->mean[k]) / f->std[k];
          }
    }
}

// The first half of a head encodes height at even frequencies, the second
// width at odd frequencies. Store cos/sin pairs once per axis coordinate.
static inline void nkv_angles(float *table, int length, float theta) {
  for (int d = 0; d < NKV_HEAD; d += 2) {
    int frequency = d % (NKV_HEAD / 2) + d / (NKV_HEAD / 2);
    float step = powf(theta, -2.0f * (float)frequency / NKV_HEAD);
    for (int i = 0; i < length; ++i) {
      table[i * NKV_HEAD + d] = cosf((float)i * step);
      table[i * NKV_HEAD + d + 1] = sinf((float)i * step);
    }
  }
}

static inline void nkv_rotate(float *x, int rows, int cols, const float *table) {
  for (int i = 0; i < rows * cols; ++i)
    for (int axis = 0; axis < 2; ++axis) {
      int pos = axis ? i % cols : i / cols;
      int start = axis * (NKV_HEAD / 2);
      const float *angle = table + pos * NKV_HEAD + start;
      for (int h = 0; h < NKV_HEADS; ++h) {
        float *p = x + i * NKV_WIDTH + h * NKV_HEAD + start;
        for (int d = 0; d < NKV_HEAD / 2; d += 2) {
          float a = p[d], b = p[d + 1], c = angle[d], s = angle[d + 1];
          p[d] = a * c - b * s;
          p[d + 1] = a * s + b * c;
        }
      }
    }
}

// A merged row holds all four neighbours of channel 0, then channel 1, etc.
static inline void nkv_unfold(const float *x, int rows, int cols, float *out) {
  int stride = cols * NKV_WIDTH;
  for (int r = 0; r < rows; r += 2)
    for (int c = 0; c < cols; c += 2) {
      const float *p = x + r * stride + c * NKV_WIDTH;
      for (int d = 0; d < NKV_WIDTH; ++d) {
        *out++ = p[d];
        *out++ = p[d + NKV_WIDTH];
        *out++ = p[d + stride];
        *out++ = p[d + stride + NKV_WIDTH];
      }
    }
}

#endif
