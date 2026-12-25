// Reads a tensor whose bytes in a GGUF file aren't the tensor (qd_tensor.stored).
#ifndef QUENCH_GGUF_READ_H
#define QUENCH_GGUF_READ_H

#include "checkpoint.h"

// Writes the t->bytes of the tensor to out. fd is its file. -1 with errno;
// ENOTSUP when heads don't fall on whole blocks of a packed type.
int qd_gguf_read(int fd, const qd_stored *s, uint64_t rows, uint64_t bytes, void *out);

// The same for a matrix with s->group: codes gets s->bits for each of rows * columns
// values, scales and biases one BF16 for each group.
int qd_gguf_read_affine(int fd, const qd_stored *s, uint64_t rows, uint64_t columns,
                        uint8_t *codes, uint16_t *scales, uint16_t *biases);

#endif
