// Native EXL3 checkpoint validation, binding and projection ops.
#ifndef QUENCH_EXL3_H
#define QUENCH_EXL3_H

#include "checkpoint.h"
#include "layer_ops.h"
#include "weights_bind.h"
#include <jansson.h>
#include <stdbool.h>
#include <string.h>

static inline bool qd_exl3_config(const json_t *root) {
  const json_t *q = json_object_get(root, "quantization_config");
  const char *method = json_string_value(json_object_get(q, "quant_method"));
  return method && !strcmp(method, "exl3");
}

// qd_matrix.bits: 0 = BF16, 31 = FP16, 32 + twice the bit rate = trellis.
// For trellises scales/biases hold input/output factors and group names the book.
enum { QD_EXL3_F16 = 31, QD_EXL3_PACKED = 32 };

int qd_exl3_check_matrix(const qd_checkpoint *ck, const char *base, uint32_t K, uint32_t N,
                         bool embed, uint32_t *consumed, char *error, size_t size);
uint64_t qd_exl3_sign_bytes(const qd_tensor *t);
int qd_exl3_bind_matrix(const qd_weights *weights, const char *base, qd_matrix *out,
                        char *error, size_t size);
int qd_exl3_check_bank(const qd_checkpoint *ck, const char *base, uint32_t experts,
                       uint32_t K, uint32_t N, uint32_t *consumed, char *error, size_t size);
int qd_exl3_bf16(const qd_bound_tensor *t, uint32_t *out, char *error, size_t size);
// Scratch in floats: rows * K and rows * round_up(N, 128).
void qd_exl3_project(qd_graph *g, qd_matrix w, uint32_t x, uint32_t y, uint32_t K,
                     uint32_t N, uint32_t rows, uint32_t input_scratch, uint32_t product_scratch);
void qd_exl3_embed(qd_graph *g, qd_matrix w, uint32_t ids, uint32_t y, uint32_t H, uint32_t rows);

#endif
