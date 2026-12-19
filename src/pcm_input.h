// Shared local speech input. Return the unpadded frame count at 16 kHz.
// Keep the allocation zero-padded to 40 ms for Gemma's projection.
#ifndef QUENCH_PCM_INPUT_H
#define QUENCH_PCM_INPUT_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint32_t qa_pcm_le16(const uint8_t *b) { return b[0] | (b[1] << 8); }
static uint32_t qa_pcm_le32(const uint8_t *b) {
  return qa_pcm_le16(b) | (qa_pcm_le16(b + 2) << 16);
}
static float qa_pcm_sample(const uint8_t *p, unsigned channels) {
  float y = (int16_t)qa_pcm_le16(p) / 32768.f;
  return channels == 1 ? y : (y + (int16_t)qa_pcm_le16(p + 2) / 32768.f) * .5f;
}
static int qa_pcm16_input(const uint8_t *p, size_t len, float **out) {
  if (len < 44 || memcmp(p, "RIFF", 4) || memcmp(p + 8, "WAVE", 4) ||
      qa_pcm_le32(p + 4) != len - 8)
    return -1;
  unsigned channels = 0, rate = 0;
  for (size_t i = 12; i + 8 <= len;) {
    size_t n = qa_pcm_le32(p + i + 4);
    if (n > len - i - 8)
      return -1;
    const uint8_t *q = p + i + 8;
    if (!memcmp(p + i, "fmt ", 4)) {
      if (n < 16 || qa_pcm_le16(q) != 1 || qa_pcm_le16(q + 14) != 16)
        return -1;
      channels = qa_pcm_le16(q + 2);
      rate = qa_pcm_le32(q + 4);
      if (!channels || channels > 2 || rate < 8000 || rate > 96000 ||
          qa_pcm_le16(q + 12) != 2 * channels)
        return -1;
    } else if (!memcmp(p + i, "data", 4)) {
      if (!channels || !n || n % (2 * channels))
        return -1;
      size_t frames = n / (2 * channels);
      if (frames > 30 * rate)
        return -1;
      size_t samples = (frames * 16000 + rate - 1) / rate;
      float *x = calloc((samples + 639) / 640 * 640, sizeof *x);
      if (!x)
        return -1;
      for (size_t j = 0; j < samples; j++) {
        size_t a = j * rate / 16000;
        float t = (j * rate % 16000) / 16000.f;
        size_t b = a + 1 < frames ? a + 1 : a;
        x[j] = (1 - t) * qa_pcm_sample(q + 2 * channels * a, channels) +
               t * qa_pcm_sample(q + 2 * channels * b, channels);
      }
      *out = x;
      return (int)samples;
    }
    i += 8 + n + (n & 1);
  }
  return -1;
}

#endif
