// Layout changes for a Qwen4 mlx-lm text export. The binder and the
// memory planner must agree on every independent converted buffer.
#ifndef QUENCH_QWEN4_MLX_H
#define QUENCH_QWEN4_MLX_H

#include "checkpoint.h"
#include "qwen4_config.h"
#include <string.h>

typedef struct {
  uint64_t rows, inject, row_bytes; // output geometry, inject is a second buffer
  uint32_t k, bits;                 // zero bits copies BF16 scales and biases
  int unfold;
} qd_mlx_copy;

static inline int qd_mlx_name(const char *name) {
  return !strncmp(name, "model.", 6) || !strncmp(name, "lm_head.", 8);
}

static inline int qd_mlx_suffix(const char *s, size_t n, const char *suffix) {
  size_t len = strlen(suffix);
  return n >= len && !memcmp(s + n - len, suffix, len);
}

// Input names are the ones in the checkpoint. A zero return keeps the
// source binding, a positive return describes the copies and -1 rejects a
// matrix that cannot be converted as a 4-bit, group-64 export.
static inline int qd_mlx_layout(const char *name, uint8_t dtype, uint32_t rank,
                                uint64_t rows, uint64_t bytes, qd_mlx_copy *out) {
  static const char *const norms[] = {
      ".q_norm.weight", ".k_norm.weight", ".hc_norm.weight", ".norm_key.weight",
      ".norm_query.weight", ".norm_conv.weight", ".q_layernorm.weight", ".k_layernorm.weight",
  };
  for (size_t i = 0; i < sizeof norms / sizeof *norms; ++i)
    if (qd_mlx_suffix(name, strlen(name), norms[i])) {
      if (dtype != QD_TYPE_BF16)
        return -1;
      *out = (qd_mlx_copy){.rows = 1, .row_bytes = bytes, .unfold = 1};
      return 1;
    }
  static const struct {
    const char *suffix;
    uint32_t k, bits;
    int split;
  } fixed[] = {
      {"_hyper_connection.input_mix_weight_down", Q4_STREAMS, 8, 1},
      {"hyper_connection_mixer.input_mix_weight_down", Q4_STREAMS, 8, 0},
      {".input_mix_weight_up", Q4_HC_LOWRANK, 8, 0},
      {".ple.key_proj", Q4_HIDDEN, 8, 0},
      {".ple.value_proj", Q4_HIDDEN, 8, 0},
      {"model.embed_tokens", Q4_HIDDEN, 8, 0},
      {"lm_head", Q4_HIDDEN, 6, 0},
  };
  const char *dot = strrchr(name, '.');
  if (!dot)
    return 0;
  int weight = !strcmp(dot, ".weight");
  if (!weight && strcmp(dot, ".scales") && strcmp(dot, ".biases"))
    return 0;
  for (size_t i = 0; i < sizeof fixed / sizeof *fixed; ++i) {
    if (!qd_mlx_suffix(name, (size_t)(dot - name), fixed[i].suffix))
      continue;
    uint32_t k = fixed[i].k;
    uint64_t stride = weight ? k / 2 : k / 64 * 2;
    if (!rows || rank != 2 || dtype != (weight ? QD_TYPE_U32 : QD_TYPE_BF16) ||
        bytes / rows != stride || bytes % rows)
      return -1;
    uint64_t inject = fixed[i].split && rows == Q4_HC_LOWRANK + Q4_HC_COUNT ? Q4_HC_COUNT : 0;
    if (!weight && !inject)
      return 0;
    uint32_t bits = weight ? fixed[i].bits : 0;
    *out = (qd_mlx_copy){.rows = rows - inject, .inject = inject,
                         .row_bytes = weight ? k * bits / 8 : stride, .k = k, .bits = bits};
    return 1;
  }
  return 0;
}

#endif
