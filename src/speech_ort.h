#ifndef QUENCH_SPEECH_ORT_H
#define QUENCH_SPEECH_ORT_H
#include "fish_voice.h"
#include "tokenizer.h"
#include "speech_graph.h"
enum { EMBED, DECODER, HEAD, FAST, CODEC, GRAPHS };
enum {
  KV = 72,
  D = 2560,
  SEM = 151678,
  END = 4096,
  MAX_TEXT = 512,
  MAX_FRAMES = 512
};
struct fish_voice {
  struct fast_style *style;
  qt_tokenizer *tok;
  const OrtApi *api;
  OrtEnv *env;
  OrtMemoryInfo *mem;
  OrtSession *graph[GRAPHS];
  char cache_names[2][KV][48];
};
struct fast_style *read_style(const char *dir);
float *supertonic(fish_voice *v, const char *text, size_t *length,
                  fish_cancel cancel, void *user);

#endif
