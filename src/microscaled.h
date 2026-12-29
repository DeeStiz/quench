// NVIDIA's microscaled weights, as its safetensors files store them, and the
// packed blocks that Quench's kernels read instead (pure C).
//
// NVFP4: E2M1 codes, two in a byte with the first in the low half, an E4M3 scale
// for 16 weights and one float for the matrix.
// MXFP8: E4M3 codes and a power of two, 2^(byte - 127), for 32 weights.
#ifndef QUENCH_MICROSCALED_H
#define QUENCH_MICROSCALED_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
  const uint8_t *codes, *scales;
  float global; // NVFP4's matrix scale; 0 for MXFP8
} qd_microscaled;

// count weights, a multiple of 32.
void qd_microscaled_floats(const qd_microscaled *w, size_t count, float *out);

// The packed type (src/ggml_types.h) that qd_microscaled_pack writes, and the
// bytes that count weights, a multiple of 64, take in it. NVFP4 keeps its codes,
// in blocks of 64: four F16 scales with the matrix scale multiplied in, then the
// 32 bytes of codes. MXFP8 becomes Q8_0.
uint32_t qd_microscaled_type(int nvfp4);
uint64_t qd_microscaled_bytes(int nvfp4, uint64_t count);
// -1 when a scale is out of F16's range.
int qd_microscaled_pack(const qd_microscaled *w, size_t count, uint8_t *out);

#endif
