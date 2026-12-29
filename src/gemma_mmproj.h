// The image projector published beside Gemma 4's GGUF files (mmproj-*.gguf):
// the image encoder of E2B, E4B, 26B-A4B and 31B, or the 12B's image and audio
// projections. It goes into companions/ in the model's folder. This finds and
// checks it and reads its weights under the names of the original checkpoint.
// Portable, for quench check too.
#ifndef QUENCH_GEMMA_MMPROJ_H
#define QUENCH_GEMMA_MMPROJ_H

#include "gguf.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
  qg_file *gguf;
  int fd;
  int unified;                       // the 12B's projections, without an encoder
  int width, head, ff, depth, out;   // of the encoder; out is the text width
} gemma_mmproj;

// hidden is the text model's width, which no two sizes share. 0 when the folder
// has a projector for it with every tensor in place. 1 without any projector, and
// -1 for one that can't be used, both with the reason in error.
int gemma_mmproj_open(gemma_mmproj *p, const char *directory, uint32_t hidden, char *error,
                      size_t size);
void gemma_mmproj_close(gemma_mmproj *p);

// The count values of a tensor from first on, as FP32. name is the one in the
// original checkpoint. -1 when that isn't in the file or can't be read.
int gemma_mmproj_read(const gemma_mmproj *p, const char *name, uint64_t first, uint64_t count,
                      float *out);

#endif
