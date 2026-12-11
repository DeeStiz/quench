// Architecture adapter boundary (Phase 2): auto-detects model architecture
// from config.json and dispatches engine lifecycle/generation calls to the
// matching adapter (Qwen4 or Inkling-2-Loop) on top of the shared Metal 4
// runtime, hazard barrier planner, and safetensors loader.
#ifndef QUENCH_ADAPTER_H
#define QUENCH_ADAPTER_H

#include "engine.h"

#include <stddef.h>
#include <stdint.h>

typedef enum {
  QD_ARCH_UNKNOWN = 0,
  QD_ARCH_QWEN4 = 1,
  QD_ARCH_INKLING2 = 2,
  QD_ARCH_NEMOTRON_H = 3,
} qd_arch;

// Inspect <directory>/config.json and return the detected architecture, or
// QD_ARCH_UNKNOWN with a diagnostic in error.
qd_arch qd_detect_arch(const char *directory, char *error, size_t error_size);
const char *qd_arch_name(qd_arch arch);

typedef struct qd_adapter qd_adapter;

typedef struct {
  qd_arch arch;
  const char *name;
  qd_adapter *(*open)(const char *directory, const char *metallib,
                      const qd_engine_options *options, char *error,
                      size_t error_size);
  void (*close)(qd_adapter *a);
  int (*generate)(qd_adapter *a, const uint32_t *ids, uint32_t count,
                  uint32_t tokens, uint32_t *out, qd_engine_result *r);
  int (*stream)(qd_adapter *a, const qd_engine_request *q,
                qd_engine_result *r);
  uint32_t (*capacity)(const qd_adapter *a);
  double (*warm)(qd_adapter *a);
  const char *(*error)(const qd_adapter *a);
  const char *(*draft_mode)(const qd_adapter *a);
} qd_adapter_ops;

extern const qd_adapter_ops qd_qwen4_adapter_ops;
extern const qd_adapter_ops qd_inkling2_adapter_ops;
extern const qd_adapter_ops qd_nemotron_h_adapter_ops;

#endif
