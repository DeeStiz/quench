// Shared by the dense decoder, Qwen3.5 and DFlash2.
#include "exl3.h"

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  qd_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
          sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

static const char *const k_exl3_rows[9] = {
    [1] = "exl3_product",    [2] = "exl3_product_r2", [3] = "exl3_product_r3",
    [4] = "exl3_product_r4", [5] = "exl3_product_r5", [6] = "exl3_product_r6",
    [7] = "exl3_product_r7", [8] = "exl3_product_r8",
};

void qd_exl3_project(qd_graph *g, qd_matrix w, uint32_t x, uint32_t y, uint32_t K,
                     uint32_t N, uint32_t rows, uint32_t rot, uint32_t dots) {
  if (w.bits >= QD_EXL3_PACKED) {
    uint32_t padded = (N + 127u) & ~127u;
    EMIT(g, "exl3_input", B(x, w.scales, rot), B(K), K / 128, rows, 1, 128);
    if (rows <= 8u) {
      EMIT(g, k_exl3_rows[rows], B(rot, w.weight, dots),
           B(K, padded, w.bits - QD_EXL3_PACKED, w.group), padded / 16, 1, 1, 128);
    } else {
      EMIT(g, "exl3_product_nax", B(rot, w.weight, dots),
           B(K, padded, w.bits - QD_EXL3_PACKED, w.group, rows),
           padded / 64, (rows + 63u) / 64u, 1, 128);
    }
    EMIT(g, "exl3_output", B(dots, w.biases, y), B(N), padded / 128, rows, 1, 128);
  } else if (w.bits == QD_EXL3_F16) {
    if (rows >= 9u && K % 16u == 0u)
      EMIT(g, "decoder_f16_linear_nax", B(x, w.weight, y), B(K, N, rows),
           (N + 63u) / 64u, (rows + 63u) / 64u, 1, 128);
    else
      EMIT(g, "decoder_f16_linear", B(x, w.weight, y), B(K, N), (N + 3) / 4, rows, 1, 128);
  } else {
    qd_op_linear(g, x, w.weight, y, K, N, rows);
  }
}

void qd_exl3_embed(qd_graph *g, qd_matrix w, uint32_t ids, uint32_t y, uint32_t H, uint32_t rows) {
  if (w.bits == QD_EXL3_F16)
    EMIT(g, "decoder_f16_embed", B(ids, w.weight, y), B(H), (H + 127) / 128, rows, 1, 128);
  else
    qd_op_embed(g, ids, w.weight, y, H, rows);
}
