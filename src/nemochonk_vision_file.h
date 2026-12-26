// The two published Pixtral GGUF projectors have the same graph and shapes.
// Keep probing and tensor reads independent of Metal and Accelerate.
#ifndef QUENCH_NEMOCHONK_VISION_FILE_H
#define QUENCH_NEMOCHONK_VISION_FILE_H
#include "gguf.h"

enum {
  NKV_PATCH = 14, NKV_MERGE = 2, NKV_PIXELS = NKV_PATCH * NKV_MERGE,
  NKV_MAX_SIDE = 1540, NKV_WIDTH = 2048, NKV_HEADS = 16,
  NKV_FF = 6144, NKV_OUT = 3072, NKV_BLOCKS = 30
};

typedef struct {
  const qg_tensor *ln1, *q, *k, *v, *o, *ln2, *gate, *up, *down;
} nkv_layer;

typedef struct {
  qg_file *gguf;
  int fd;
  float mean[3], std[3], epsilon, theta;
  const qg_tensor *patch, *pre, *norm, *merge, *first, *second;
  nkv_layer layers[NKV_BLOCKS];
} nkv_file;

// Probe the header and full tensor directory, without touching the weights.
int nk_vision_available(const char *directory);
int nkv_open(nkv_file *file, const char *directory, char *error, size_t size);
void nkv_close(nkv_file *file);
// dst holds t->elements floats. The packed tensor fits inside that same space.
int nkv_read(const nkv_file *file, const qg_tensor *t, float *dst);

#endif
