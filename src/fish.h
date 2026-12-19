// Realtime1-Mini-Thinker. The audio encoder is shared by both text backends.
#ifndef QUENCH_FISH_H
#define QUENCH_FISH_H
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

enum {
  FISH_D = 2048,
  FISH_AUDIO = 1280,
  FISH_MAX_SECONDS = 30,
  FISH_MAX_REPLY = 256,
  FISH_CONTEXT = 1024,
  FISH_VOCAB = 252288
};

typedef const uint16_t *fish_bf;
typedef struct {
  fish_bf w, b;
} fish_affine;
typedef struct {
  fish_affine pre, q, k, v, out, post, up, down;
} fish_audio_layer;
typedef struct {
  fish_bf pre, post, q, k, v, qnorm, knorm, out;
  fish_bf qkv, a, b, z, conv, rate, dt, norm;
  fish_bf router, shared_gate, gate, up, down;
  const uint32_t *gate_up_experts, *down_experts;
} fish_layer;

typedef struct {
  struct qd_checkpoint *checkpoint;
  void *maps[15];
  size_t lengths[15];
  struct qt_tokenizer *tokenizer;
  fish_affine conv[3], final, proj1, proj2;
  fish_bf conv_out;
  fish_audio_layer audio[32];
  fish_bf embedding, norm, head;
  fish_layer layers[40];
} fish_model;

int fish_open(fish_model *m, const char *dir, int audio_only, char *err,
              size_t size);
void fish_close(fish_model *m);
float fish_float(uint16_t b);
int fish_features(const float *pcm, int count, float *mel, int frames);
// Output capacity must be ceil(count / 16000) * 13 * FISH_D floats.
int fish_encode(const fish_model *m, const float *pcm, int count,
                float *output);
void *fish_gpu_open(const fish_model *m);
void fish_gpu_close(void *handle);
int fish_gpu_forward(void *handle, const fish_model *m, int start,
                     const float *input, int n, float *logits);

typedef struct {
  void *gpu;
  _Atomic bool *cancel;
  const float *previous;
  int rows;
  const char *answer, *prompt;
} fish_options;
int fish_reply(const fish_options *opt, const fish_model *m, const float *audio,
               int rows, const char *prompt, char *reply, size_t size,
               char *error, size_t error_size);

#endif
