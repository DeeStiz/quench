// Affine weight quantization on the CPU, in the layout MLX checkpoints use:
// each group of `group` weights along a row has a BF16 scale and bias,
// w = scale * code + bias, and codes are packed from the low bits up.
#ifndef QUENCH_AFFINE_QUANTIZE_H
#define QUENCH_AFFINE_QUANTIZE_H

#include <stdint.h>

// bits is 4, 6 or 8; group divides columns. codes takes rows * columns * bits / 8
// bytes, scales and biases rows * columns / group values. Rows run in parallel.
void qd_affine_quantize(const uint16_t *weights, uint32_t rows, uint32_t columns, uint32_t group,
                        uint32_t bits, uint8_t *codes, uint16_t *scales, uint16_t *biases);

#endif
