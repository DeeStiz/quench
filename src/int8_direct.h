// Signatures of the prompt kernels that multiply 8-bit inputs by weight codes
// as they lie in an MLX affine checkpoint (src/int8_direct.metal), of Qwen4's
// 8-bit hyper-connections (src/hyper_int8.metal) and of its DeltaNet scan in
// blocks (src/delta_blocks.metal). They need the integer matrix units.
#ifndef QUENCH_INT8_DIRECT_H
#define QUENCH_INT8_DIRECT_H

#include <stdint.h>

int qd_direct_register(void);
// Name i, or NULL past the last.
const char *qd_direct_kernel(uint32_t i);

#endif
