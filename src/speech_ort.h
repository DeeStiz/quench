#pragma once
#include "fish_voice.h"
#include "tokenizer.h"
#include <onnxruntime_c_api.h>
#include <stdio.h>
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
static int failed(const OrtApi *a, OrtStatus *s) {
  if (!s)
    return 0;
  fprintf(stderr, "Voice graph: %s\n", a->GetErrorMessage(s));
  a->ReleaseStatus(s);
  return 1;
}
#define TRY(call)                                                              \
  do {                                                                         \
    if (failed(a, a->call))                                                    \
      goto done;                                                               \
  } while (0)

// Check lengths and types before reading any graph result.
static void *data(const OrtApi *a, OrtValue *t, int type, size_t *count) {
  OrtTensorTypeAndShapeInfo *info = NULL;
  ONNXTensorElementDataType dt;
  size_t n;
  void *p = NULL;
  TRY(GetTensorTypeAndShape(t, &info));
  TRY(GetTensorElementType(info, &dt));
  TRY(GetTensorShapeElementCount(info, &n));
  if ((int)dt != type || (*count && n != *count))
    goto done;
  *count = n;
  TRY(GetTensorMutableData(t, &p));
done:
  a->ReleaseTensorTypeAndShapeInfo(info);
  return p;
}

struct fast_style *read_style(const char *dir);
float *supertonic(fish_voice *v, const char *text, size_t *length,
                  fish_cancel cancel, void *user);
