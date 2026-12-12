#ifndef QUENCH_VISION_METAL_H
#define QUENCH_VISION_METAL_H
#include <stddef.h>
void *qv_gpu_open(void);
void qv_gpu_close(void *handle);
float *qv_alloc(void *handle, size_t bytes);
int qv_gpu_linear(void *, const float *, const float *, float *, int, int, int,
                  int);
#endif
