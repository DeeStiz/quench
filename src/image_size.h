// The largest picture that anything here decodes. ImageIO makes room for the
// size that a file declares, whatever the file holds, so ask before decoding.
#ifndef QUENCH_IMAGE_SIZE_H
#define QUENCH_IMAGE_SIZE_H

#include <stddef.h>

enum { IMAGE_MAX_SIDE = 16384, IMAGE_MAX_PIXELS = 50000000 }; // a 48-megapixel photo fits

static inline int image_size_ok(size_t width, size_t height) {
  return width && height && width <= IMAGE_MAX_SIDE && height <= IMAGE_MAX_SIDE &&
         width * height <= IMAGE_MAX_PIXELS;
}

#endif
