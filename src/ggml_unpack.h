// Values out of ggml's packed blocks, on the CPU.
#ifndef QUENCH_GGML_UNPACK_H
#define QUENCH_GGML_UNPACK_H

#include <stdint.h>

// Whether qd_ggml_unpack reads a GGML type (src/gguf.h).
int qd_ggml_unpacks(uint32_t type);
// Writes values, rounded to the nearest BF16. values is a multiple of the type's
// block. blocks may start on any byte. -1 for a type it doesn't read.
int qd_ggml_unpack(uint32_t type, const void *blocks, uint64_t values, uint16_t *out);

#endif
