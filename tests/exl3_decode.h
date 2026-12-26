// CPU reference for checking packed EXL3 projections. No Metal dependencies.
#ifndef QUENCH_EXL3_DECODE_H
#define QUENCH_EXL3_DECODE_H

#include <stddef.h>
#include <stdint.h>

// A single packed tile to [16 inputs][16 outputs], before the transforms.
// The codebook is 0 (3inst), 1 (mcg) or 2 (mul1). Both calls return -1 on error.
int qd_exl3_decode_tile(const void *packed, size_t bytes, unsigned codebook, float out[256]);

// One row. The packed matrix has k/16 by n/16 tiles. Both dimensions
// are multiples of 128. suh[k] and svh[n] hold FP16 bit patterns.
int qd_exl3_linear(const void *packed, size_t bytes, unsigned codebook,
                   const uint16_t *suh, const uint16_t *svh, uint32_t k, uint32_t n,
                   const float *x, float *y);

#endif
