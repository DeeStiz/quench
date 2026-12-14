// Tiny transient tensors exercise the same C ABI and muxer as model outputs.
#include "../src/media_output.h"
#include <assert.h>
#include <math.h>
#include <string.h>
int main(int argc, char **argv) {
  assert(argc == 3);
  uint8_t rgb[25 * 16 * 16 * 3] = {0};
  for (int i = 0; i < 25; i++)
    memset(rgb + i * 768, i * 10, 768);
  float samples[24000];
  for (int i = 0; i < 24000; i++)
    samples[i] = 0.001f * sinf(i * 0.2f);
  sd_tensor_t *v = sd_tensor_create(SD_TENSOR_U8, 4, (int64_t[]){3, 16, 16, 25},
                                    rgb, sizeof rgb);
  sd_tensor_t *a = sd_tensor_create(SD_TENSOR_F32, 2, (int64_t[]){1, 24000},
                                    samples, sizeof samples);
  static uint8_t still[256 * 256 * 3];
  sd_tensor_t *im = sd_tensor_create(SD_TENSOR_U8, 3, (int64_t[]){3, 256, 256},
                                     still, sizeof still);
  assert(v && a && im);
  sd_video_t clip = {v, 24, {24000, NULL}};
  assert(media_mp4(argv[1], 16, 16, 25, &clip));
  clip.audio.data = a;
  assert(media_mp4(argv[1], 16, 16, 24, &clip));
  clip.audio.sample_rate = 48000;
  assert(media_mp4(argv[1], 16, 16, 25, &clip));
  clip.audio.sample_rate = 24000;
  samples[10] = NAN;
  sd_tensor_t *bad = sd_tensor_create(SD_TENSOR_F32, 2, (int64_t[]){1, 24000},
                                      samples, sizeof samples);
  assert(bad);
  clip.audio.data = bad;
  assert(media_mp4(argv[1], 16, 16, 25, &clip));
  clip.audio.data = a;
  assert(!media_mp4(argv[1], 16, 16, 25, &clip));
  assert(media_mp4(argv[1], 16, 16, 25, &clip));
  assert(media_png(argv[2], 16, 16, v));
  assert(!media_png(argv[2], 256, 256, im));
  assert(media_png(argv[2], 256, 256, im));
  sd_tensor_free(bad);
  sd_tensor_free(v);
  sd_tensor_free(im);
  sd_tensor_free(a);
}
