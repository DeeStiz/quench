#ifndef QUENCH_QWEN_ASR_H
#define QUENCH_QWEN_ASR_H
#include <stdatomic.h>
#include <stddef.h>

typedef struct qwen_asr qwen_asr;
qwen_asr *qwen_asr_open(const char *dir);
void qwen_asr_close(qwen_asr *asr);
// Input is mono 16 kHz. A cancelled or incomplete decode returns -1.
int qwen_asr_transcribe(qwen_asr *asr, const float *pcm, int count, char *text,
                        size_t size, _Atomic bool *cancel);
// Caller provides 128 * (count / 160) floats.
int qwen_asr_features(const float *pcm, int count, float *out);

#endif
