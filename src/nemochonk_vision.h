// NemoChonk's 30-layer Pixtral encoder and 2x2 spatial merger.
#ifndef QUENCH_NEMOCHONK_VISION_H
#define QUENCH_NEMOCHONK_VISION_H
#include "nemochonk_vision_file.h"
#include "vision.h"

// rgba is NKV_PIXELS pixels per merged patch on each axis. On success the
// caller owns im->features, with one BF16 row per patch in raster order.
// [IMG_BREAK] between rows and [IMG_END] use the language model's embeddings.
int nk_vision_encode(const char *directory, qv_image *im, const uint8_t *rgba,
                     int metal, char *error, size_t size);

#endif
