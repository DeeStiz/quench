// One still image occupies height * width merged patches in prompt order.
#ifndef QUENCH_VISION_H
#define QUENCH_VISION_H
#include "engine.h"
#include "image_positions.h"
#include <stdint.h>
#include <string.h>

enum { QV_IMAGES = 4, QV_GROUPS = 512, QV_DIM = 2048, QV_PAD = 248056 };
_Static_assert(QD_ENGINE_MAX_CAPACITY <= QV_POSITIONS && QV_GROUPS <= 32 * 32,
               "image positions do not fit their word");
typedef struct {
  uint32_t start, height, width;
  uint16_t *features; // BF16 rows, valid until stream completion
} qv_image;

enum { QV_MEDIA=32, GEM_IMAGE=258880, GEM_AUDIO=258881, GEM_VIDEO=258884 };
typedef struct qv_prompt {
  uint32_t count, dim, cache_hits;
  uint32_t pad; // the image token, or 0 for QV_PAD
  qv_image images[QV_MEDIA];
} qv_prompt;

// In the trunk, text after an image advances by the longer side of
// the merged grid. Pack t,h-t,w-t (image_positions.h) into the existing
// 32-bit position cache, including the sparse indexer's pooled positions.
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
      return qv_pack(im->start - shift, j / im->width, j % im->width);
    shift += area - (im->width > im->height ? im->width : im->height);
  }
  return pos - shift;
}

// Only decoder-local lookup IDs are marked. Position tracking, PLE and
// speculative verification always see the original pad tokens.
static inline int qv_valid(const qv_prompt *v, const uint32_t *ids,
                           uint32_t count, uint32_t dim) {
  if (!v || !v->count || v->count > QV_IMAGES || v->dim != dim)
    return 0;
  uint32_t end = 0, pad = v->pad ? v->pad : QV_PAD;
  for (uint32_t i = 0; i < v->count; ++i) {
    const qv_image *im = v->images + i;
    if (!im->features || !im->height || !im->width || im->height > 128 ||
        im->width > 128 || im->start < end || im->start >= count ||
        im->height * im->width > QV_GROUPS ||
        im->height * im->width > count - im->start)
      return 0;
    end = im->start + im->height * im->width;
    for (uint32_t j = im->start; j < end; ++j)
      if (ids[j] != pad)
        return 0;
  }
  return 1;
}

static inline void qv_overlay(const qv_prompt *v, uint32_t pos, uint32_t rows,
                              uint32_t *ids, uint16_t *out, uint32_t streams) {
  for (uint32_t i = 0; i < v->count; ++i) {
    const qv_image *im = v->images + i;
    uint32_t end = im->start + im->height * im->width;
    for (uint32_t p = im->start > pos ? im->start : pos;
         p < end && p < pos + rows; ++p) {
      uint32_t r = p - pos;
      ids[r] = UINT32_MAX;
      for (uint32_t s = 0; s < streams; ++s)
        memcpy(out + (streams * r + s) * v->dim,
               im->features + (p - im->start) * v->dim, 2 * v->dim);
    }
  }
}
#endif
