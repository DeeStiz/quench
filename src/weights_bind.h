// Architecture-neutral safetensors checkpoint binding to Metal buffers and
// zero-copy mapped file slices (src/checkpoint_bind.c).
#ifndef QUENCH_WEIGHTS_BIND_H
#define QUENCH_WEIGHTS_BIND_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
  const char *name, *shard;
  uint64_t offset, bytes; // file offset and size
  uint64_t rows;          // leading dimension
  uint32_t handle;
  uint32_t remainder; // address modulo 16 of a file-backed view, else 0
  uint32_t source;    // 1 + index of the tensor a derived binding views
  uint8_t mapped, quantized, dtype; // QD_TYPE_* in checkpoint.h
  uint32_t rank;
  uint64_t columns; // second dimension, or 0 for scalars and vectors
  const struct qd_stored *stored; // as in qd_tensor (checkpoint.h)
} qd_bound_tensor;

typedef struct {
  uint32_t handle;
  const char *shard;
  uint64_t offset, bytes;
} qd_bound_span;

typedef struct qd_weights qd_weights;
struct qd_checkpoint;

// component is QD_BACKBONE (0) or QD_MTP (1) from src/checkpoint.h.
qd_weights *qd_weights_bind(const char *directory, uint32_t component,
                            char *error, size_t error_size);
// For kernels requiring aligned typed loads, copy even misaligned packed
// families directly from the shard instead of keeping a second mapped view.
qd_weights *qd_weights_bind_typed(const char *directory, uint32_t component,
                                  char *error, size_t error_size);
// As qd_weights_bind with packed-weight alignment rules on an open checkpoint.
qd_weights *qd_weights_bind_packed(const struct qd_checkpoint *checkpoint,
                                   uint32_t component, char *error,
                                   size_t error_size);
// Bind only the selected typed tensors of an already validated checkpoint.
qd_weights *qd_weights_bind_selected(const struct qd_checkpoint *checkpoint,
                                     uint32_t component,
                                     int (*keep)(const char *), char *error,
                                     size_t error_size);
// Aligned copies of the byte-aligned tensors whose names contain pattern.
int qd_weights_align(qd_weights *w, const char *pattern, char *error,
                     size_t error_size);
// Frees the description; the buffers stay with the device.
void qd_weights_free(qd_weights *w);
uint32_t qd_weights_count(const qd_weights *w);
const qd_bound_tensor *qd_weights_tensor(const qd_weights *w, uint32_t i);
uint32_t qd_weights_spans(const qd_weights *w);
const qd_bound_span *qd_weights_span(const qd_weights *w, uint32_t i);

#endif
