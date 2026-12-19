#ifndef QUENCH_SPEECH_GRAPH_H
#define QUENCH_SPEECH_GRAPH_H
#include <onnxruntime_c_api.h>
#include <stdio.h>
static int failed(const OrtApi *a, OrtStatus *s) {
  if (!s)
    return 0;
  fprintf(stderr, "Speech graph: %s\n", a->GetErrorMessage(s));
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

#endif
