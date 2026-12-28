#ifndef QUENCH_KV_CACHE_H
#define QUENCH_KV_CACHE_H

// KV cache precision modes shared by engine options, memory planners, CLI and
// server flags (--kv-cache bf16|nvfp4|q8|k8v4).
//
// Row byte layouts (head_dim D, multiple of 32):
//   bf16 : 2*D bytes per K and V row.
//   nvfp4: 5*D/8 bytes per K and V row (E2M1 group-16 + FP16 scales).
//   q8   : D + D/16 bytes per K and V row (symmetric int8 group-32 + FP16 scales).
//   k8v4 : K in q8 (D + D/16 B/row), V in nvfp4 (5*D/8 B/row).
#include <stdint.h>
#include <string.h>

typedef enum {
  QD_KV_BF16 = 0,
  QD_KV_NVFP4 = 1,
  QD_KV_Q8 = 2,
  QD_KV_K8V4 = 3,
} qd_kv_mode;

static inline int qd_kv_parse(const char *s, int *out) {
  if (!s || !out)
    return -1;
  if (!strcmp(s, "bf16"))
    *out = QD_KV_BF16;
  else if (!strcmp(s, "nvfp4"))
    *out = QD_KV_NVFP4;
  else if (!strcmp(s, "q8"))
    *out = QD_KV_Q8;
  else if (!strcmp(s, "k8v4"))
    *out = QD_KV_K8V4;
  else
    return -1;
  return 0;
}

static inline const char *qd_kv_name(int mode) {
  switch (mode) {
  case QD_KV_NVFP4:
    return "nvfp4";
  case QD_KV_Q8:
    return "q8";
  case QD_KV_K8V4:
    return "k8v4";
  default:
    return "bf16";
  }
}

static inline const char *qd_kv_display(int mode) {
  switch (mode) {
  case QD_KV_NVFP4:
    return "NVFP4";
  case QD_KV_Q8:
    return "Q8";
  case QD_KV_K8V4:
    return "K8V4";
  default:
    return "BF16";
  }
}

static inline uint32_t qd_kv_k_row_bytes(int mode, uint32_t head_dim) {
  switch (mode) {
  case QD_KV_NVFP4:
    return (head_dim >> 1) + (head_dim >> 3);
  case QD_KV_Q8:
  case QD_KV_K8V4:
    return head_dim + (head_dim >> 4);
  default:
    return head_dim * 2u;
  }
}

static inline uint32_t qd_kv_v_row_bytes(int mode, uint32_t head_dim) {
  switch (mode) {
  case QD_KV_NVFP4:
  case QD_KV_K8V4:
    return (head_dim >> 1) + (head_dim >> 3);
  case QD_KV_Q8:
    return head_dim + (head_dim >> 4);
  default:
    return head_dim * 2u;
  }
}

#endif
