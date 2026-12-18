// Read sparse input rows from the three packed token tables. Only the
// current chunk needs to occupy Metal buffers. The F32 embedding kernel
// still decodes the original codes and BF16 scales and biases.
#ifndef QUENCH_NEMOCHONK_EMBEDDING_H
#define QUENCH_NEMOCHONK_EMBEDDING_H

#include "checkpoint.h"
#include <stddef.h>
#include <string.h>

enum { NK_CODES, NK_SCALES, NK_BIASES, NK_TABLES };

static inline int nk_input_table(const char *name) {
  if (!strcmp(name, "tok_embeddings.weight"))
    return NK_CODES;
  if (!strcmp(name, "tok_embeddings.scales"))
    return NK_SCALES;
  if (!strcmp(name, "tok_embeddings.biases"))
    return NK_BIASES;
  return -1;
}

static inline int nk_resident(const char *name) { return nk_input_table(name) < 0; }

// Both the planner and the engine use the validated tensor's row stride.
// Quantization bits and group size can differ between conversions.
static inline size_t nk_row_bytes(const qd_tensor *t, uint32_t vocab) {
  return vocab && t->rows == vocab && !(t->bytes % vocab) ? t->bytes / vocab : 0;
}

typedef struct {
  void *mapping;
  size_t length, stride;
  const unsigned char *rows;
  unsigned char *chunk;
} nk_input_view;

typedef struct {
  nk_input_view view[NK_TABLES];
  uint32_t vocab, capacity;
} nk_input;

int nk_input_map(nk_input_view *v, int fd, const qd_tensor *t, uint32_t vocab);
void nk_input_close(nk_input *input);
int nk_input_stage(const nk_input *input, const uint32_t *ids, uint32_t count);

#endif
