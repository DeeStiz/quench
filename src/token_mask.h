// Visit token IDs in increasing order for stable ties and seeded draws.
#ifndef QUENCH_TOKEN_MASK_H
#define QUENCH_TOKEN_MASK_H

#include <stdint.h>

typedef struct {
  const uint32_t *mask;
  uint32_t vocab, index, bits;
} qs_ids;

// Extract the least significant set bit. The caller checks for an empty word.
static inline uint32_t qs_take(uint32_t *bits) {
  uint32_t index = (uint32_t)__builtin_ctz(*bits);
  *bits &= *bits - 1;
  return index;
}

// Stop at the first result >= vocab, including padding in the last word.
// A NULL mask denotes the whole vocabulary.
static inline uint32_t qs_next(qs_ids *it) {
  if (!it->mask)
    return it->index++;
  while (!it->bits) {
    if (!it->vocab || it->index > (it->vocab - 1) / 32)
      return it->vocab;
    it->bits = it->mask[it->index++];
  }
  return (it->index - 1) * 32 + qs_take(&it->bits);
}

#endif
