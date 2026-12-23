// One matrix of an MLX checkpoint on the CPU, in whatever format the file
// gives it. The projections of Gemma's image and audio input are read this way.
#ifndef QUENCH_AFFINE_LOAD_H
#define QUENCH_AFFINE_LOAD_H

#include "checkpoint.h"

#include <stddef.h>
#include <stdint.h>

// The weights of module, FP32 [n, k], in out. A module without .scales is
// BF16. For any other, config.json gives the format, and each weight is rounded
// once to BF16. With out NULL only the stored layout is checked.
int qd_affine_load(const qd_checkpoint *ck, const char *module, uint32_t n,
                   uint32_t k, float *out, char *error, size_t size);

#endif
