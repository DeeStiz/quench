// Test the CPU reference operations directly, without a model or GPU.
#include "../src/fish_audio.c"
#include "../src/fish_sampling.h"
#include "../src/fish_text.c"
#include <assert.h>

static void check_s2_mask(void) {
  int ids[S2_TOP_K];
  // Fish masks cumulative mass above 0.7, even if the first rank
  // has only 0.6 of the probability. Rank zero always survives.
  float example[] = {logf(.6f), logf(.3f), logf(.1f)};
  assert(s2_candidates(example, 3, 0, ids) == 1 && ids[0] == 0);
  float peaked[] = {0, 10, -1};
  assert(s2_candidates(peaked, 3, 1, ids) == 1 && ids[0] == 1);
  float repeat[] = {logf(.3f), logf(.15f), logf(.55f)};
  assert(s2_candidates(repeat, 3, 0, ids) == 1 && ids[0] == 2);
  assert(s2_candidates(repeat, 3, 1, ids) == 2 && ids[0] == 2 && ids[1] == 0);
  float ties[100] = {0};
  assert(s2_candidates(ties, 100, 0, ids) == S2_TOP_K);
  for (int i = 0; i < S2_TOP_K; i++)
    assert(ids[i] == i);
  ties[99] = NAN;
  assert(s2_candidates(ties, 100, 0, ids) == -1);
}

int main(int argc, char **argv) {
  check_s2_mask();
  // One affine Q4 group, low nibble first. The two groups have different
  // scales and offsets so a mistaken stride cannot accidentally pass.
  uint32_t data[18] = {0};
  __fp16 p[4] = {.5f, -1.f, 2.f, .25f};
  memcpy(data, p, 4);
  memcpy(data + 9, p + 2, 4);
  for (int i = 1; i < 9; i++) {
    data[i] = 0x82418241;
    data[i + 9] = 0x10321032;
  }
  float x[128] = {0}, y[1];
  x[0] = 1;
  x[1] = 2;
  x[2] = 3;
  x[3] = 4;
  x[64] = 5;
  x[65] = 6;
  expert_mv(y, data, x, 1, 128);
  assert(y[0] == -.5f + 2 + 0 + 12 + 5 * 4.25f + 6 * 6.25f);

  uint16_t w[65 * 128] = {0};
  w[0] = 0x3f80;
  w[64 * 128 + 65] = 0xbf00;
  float result[65] = {0};
  mv(result, w, x, 65, 128);
  assert(result[0] == 1 && result[64] == -3);
  for (int i = 1; i < 64; i++)
    assert(!result[i]);

  // Split-half partial RoPE must preserve the other 192 channels.
  float head[HEAD] = {0};
  head[0] = 1;
  head[64] = 2;
  rotate(head, 1);
  assert(fabsf(head[0] - cosf(1)) < 1e-6f && fabsf(head[32] - sinf(1)) < 1e-6f);
  assert(head[64] == 2);

  // With equal scores the last token averages precisely the last 256 values.
  int n = 257;
  float *buffer = calloc(4 * n * D, sizeof(float));
  assert(buffer);
  float *v = buffer + 2 * n * D, *out = v + n * D;
  v[0] = 1024;
  v[D] = 256;
  v[256 * D] = 512;
  attention(buffer, buffer + n * D, v, out, n);
  assert(out[0] == 1024 && out[D] == 640 && out[256 * D] == 3);
  free(buffer);

  float pcm[16000] = {0}, mel[100 * 128];
  assert(fish_features(pcm, 0, mel, 100) < 0);
  assert(!fish_features(pcm, 16000, mel, 100));
  for (int i = 0; i < 100 * 128; i++)
    assert(fabsf(mel[i] + .63960062f) < 1.e-6f);
  for (int i = 0; i < 16000; i++)
    pcm[i] = sinf(2 * M_PI * 440 * i / 16000) * .25f;
  assert(!fish_features(pcm, 16000, mel, 100));
  // Binary float output consumed by the independent NumPy FFT comparison.
  if (argc == 2 && !strcmp(argv[1], "--asr")) {
    assert(qwen_asr_features(pcm, 200, mel) < 0);
    assert(qwen_asr_features(pcm, 480001, mel) < 0);
    assert(qwen_asr_features(pcm, 16000, mel) == 100);
  }
  return fwrite(mel, sizeof mel, 1, stdout) != 1;
}
