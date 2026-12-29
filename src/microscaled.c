// See microscaled.h.
#include "microscaled.h"

#include <math.h>
#include <string.h>

enum { TYPE_Q8_0 = 8, TYPE_NVFP4_WIDE = 100 };

static const float k_e2m1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

// The seven low bits are a float's exponent and mantissa, off by 2^120. That
// holds for subnormals too.
static inline float e4m3(uint8_t code) {
  uint32_t bits = (uint32_t)(code & 127) << 20 | (uint32_t)(code >> 7) << 31;
  float v;
  memcpy(&v, &bits, sizeof v);
  return v * 0x1p120f;
}

void qd_microscaled_floats(const qd_microscaled *w, size_t count, float *out) {
  if (w->global != 0) {
    for (size_t i = 0; i < count; ++i) {
      uint8_t pair = w->codes[i / 2];
      out[i] = k_e2m1[i % 2 ? pair >> 4 : pair & 15] * (e4m3(w->scales[i / 16]) * w->global);
    }
    return;
  }
  for (size_t at = 0; at < count; at += 32) {
    const float scale = ldexpf(1, w->scales[at / 32] - 127);
    for (size_t i = at; i < at + 32; ++i)
      out[i] = e4m3(w->codes[i]) * scale;
  }
}

uint32_t qd_microscaled_type(int nvfp4) { return nvfp4 ? TYPE_NVFP4_WIDE : TYPE_Q8_0; }

uint64_t qd_microscaled_bytes(int nvfp4, uint64_t count) {
  return nvfp4 ? count / 64 * 40 : count / 32 * 34;
}

static int put_half(uint8_t *out, float v) {
  const _Float16 half = (_Float16)v;
  memcpy(out, &half, sizeof half);
  return isfinite((float)half) ? 0 : -1;
}

int qd_microscaled_pack(const qd_microscaled *w, size_t count, uint8_t *out) {
  int status = 0;
  if (w->global != 0) {
    // 2^10 moves small scales out of F16's subnormals. ggml_slices.h takes it off.
    for (size_t at = 0; at < count; at += 64, out += 40) {
      for (size_t i = 0; i < 4; ++i)
        status |= put_half(out + 2 * i, e4m3(w->scales[at / 16 + i]) * w->global * 0x1p10f);
      memcpy(out + 8, w->codes + at / 2, 32);
    }
    return status;
  }
  for (size_t at = 0; at < count; at += 32, out += 34) {
    float v[32], most = 0;
    qd_microscaled_floats(&(qd_microscaled){w->codes + at, w->scales + at / 32, 0}, 32, v);
    for (size_t i = 0; i < 32; ++i)
      most = fmaxf(most, fabsf(v[i]));
    status |= put_half(out, most / 127);
    _Float16 half;
    memcpy(&half, out, sizeof half);
    const float inverse = half > 0 ? 1 / (float)half : 0;
    for (size_t i = 0; i < 32; ++i) {
      const float code = rintf(v[i] * inverse);
      out[2 + i] = (uint8_t)(int8_t)(code > 127 ? 127 : code < -127 ? -127 : code);
    }
  }
  return status;
}
