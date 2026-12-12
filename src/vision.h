// One still image occupies height * width merged patches in prompt order.
#ifndef QUENCH_VISION_H
#define QUENCH_VISION_H
#include <stdint.h>

enum { QV_IMAGES = 4, QV_GROUPS = 512, QV_DIM = 2048, QV_PAD = 248056 };
typedef struct {
  uint32_t start, height, width;
  uint16_t *features; // BF16 rows, valid until stream completion
} qv_image;

typedef struct qv_prompt {
  uint32_t count;
  qv_image images[QV_IMAGES];
} qv_prompt;

// In the trunk, text after an image advances by the longer side of
// the merged grid. Pack t,h-t,w-t into the existing 32-bit position
// cache, including the sparse indexer's pooled positions.
static inline uint32_t qv_position(const qv_prompt *v, uint32_t pos) {
  if (!v)
    return pos;
  uint32_t shift = 0;
  for (uint32_t i = 0; i < v->count; ++i) {
    const qv_image *im = v->images + i;
    if (pos < im->start)
      break;
    uint32_t j = pos - im->start, area = im->height * im->width;
    if (j < area)
      return (im->start - shift) | ((j / im->width) << 18) |
             ((j % im->width) << 25);
    shift += area - (im->width > im->height ? im->width : im->height);
  }
  return pos - shift;
}
#endif
