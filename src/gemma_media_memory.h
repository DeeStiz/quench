// The memory that reading a picture or sound for Gemma 4 takes, freed before the
// reply. The encoder allocates from this list (src/gemma4_vit.c) and quench check
// adds it up (src/plan_gemma4.c).
#ifndef QUENCH_GEMMA_MEDIA_MEMORY_H
#define QUENCH_GEMMA_MEDIA_MEMORY_H

#include "vision_tower.h"

#include <stddef.h>
#include <stdint.h>

enum {
  G4V_POOL = 3,       // patches along each side of a token
  G4V_MAX_SOFT = 280, // tokens of an image
};

// The buffers of an encoder, those that Metal reads first.
enum {
  G4V_WEIGHT, G4V_X, G4V_Y, G4V_Q, G4V_K, G4V_V, G4V_GATE, G4V_UP, G4V_POOLED, G4V_PROJECTED,
  G4V_SHARED, // how many of them those are
  G4V_TMP = G4V_SHARED, G4V_COS, G4V_SIN, G4V_VEC, G4V_STD_BIAS, G4V_STD_SCALE,
  G4V_BUFFERS
};

// For an image of `soft` tokens, in bytes.
static inline void gemma4_vit_sizes(size_t width, size_t head, size_t ff, size_t out, size_t soft,
                                    size_t bytes[G4V_BUFFERS]) {
  const size_t n = soft * G4V_POOL * G4V_POOL;
  const size_t scores = (size_t)QV_ATTN_WORKERS * QV_ATTN_TILE * n;
  const size_t values[G4V_BUFFERS] = {
      [G4V_WEIGHT] = (ff > out ? ff : out) * width,
      [G4V_X] = n * width, [G4V_Y] = n * width,
      [G4V_Q] = n * width, [G4V_K] = n * width, [G4V_V] = n * width,
      [G4V_GATE] = n * ff, [G4V_UP] = n * ff,
      [G4V_POOLED] = soft * width, [G4V_PROJECTED] = soft * out,
      [G4V_TMP] = scores > n * ff ? scores : n * ff,
      [G4V_COS] = n * (head / 2), [G4V_SIN] = n * (head / 2),
      [G4V_VEC] = width, [G4V_STD_BIAS] = width, [G4V_STD_SCALE] = width,
  };
  for (int i = 0; i < G4V_BUFFERS; ++i)
    bytes[i] = values[i] * sizeof(float);
}

// The 12B's projections (src/gemma_project.c): three matrices, the position table
// and the rows of the longest input, in FP32.
enum { GEM_WIDTH = 3840, GEM_PIXELS = 48 * 48 * 3, GEM_SAMPLES = 640, GEM_ROWS = 750,
       GEM_POSITIONS = 1120 };
static inline uint64_t gemma_project_bytes(void) {
  return 4ull * ((uint64_t)GEM_WIDTH * (GEM_PIXELS + GEM_WIDTH + GEM_SAMPLES + 2 * GEM_POSITIONS) +
                 (uint64_t)GEM_ROWS * (GEM_PIXELS + GEM_WIDTH));
}

#endif
