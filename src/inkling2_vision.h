#ifndef QUENCH_INKLING2_VISION_H
#define QUENCH_INKLING2_VISION_H
#include "inkling2_vision_file.h"
#include "vision.h"

// Encodes RGBA pixels of im->height x im->width tokens, 40 pixels on each side, into
// im->features [tokens, out] as BF16. Alpha 0 marks padding. Without a checkpoint the
// weights come from the companion of the GGUF model in directory.
int i2v_encode(const char *directory, const qd_checkpoint *ck, uint32_t out, qv_image *im,
               const uint8_t *rgba, int metal, char *error, size_t size);
#endif
