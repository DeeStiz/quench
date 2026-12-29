// Read sparse input rows from the three packed token tables. Only the
// current chunk needs to occupy Metal buffers. The F32 embedding kernel
// still decodes the original codes and BF16 scales and biases.
#ifndef QUENCH_NEMOCHONK_EMBEDDING_H
#define QUENCH_NEMOCHONK_EMBEDDING_H

#include "checkpoint.h"
#include "vision.h"
#include <stddef.h>
#include <string.h>

enum { NK_CODES, NK_SCALES, NK_BIASES, NK_TABLES };

static inline int nk_input_table(const char *name) {
  // Converted checkpoints, then oQ exports.
  static const char *const modules[] = {"tok_embeddings.", "language_model.model.embed_tokens."};
  static const char *const tables[NK_TABLES] = {"weight", "scales", "biases"};
  for (int m = 0; m < 2; ++m) {
    size_t n = strlen(modules[m]);
    if (strncmp(name, modules[m], n))
      continue;
    for (int i = 0; i < NK_TABLES; ++i)
      if (!strcmp(name + n, tables[i]))
        return i;
  }
  return -1;
}

// Backbone tensors the engine binds. An export's MTP head is under the text
// model's prefix and is bound only to draft (nk_own_head).
static inline int nk_resident(const char *name) {
  return nk_input_table(name) < 0 && strncmp(name, "language_model.mtp.", 19);
}

// The MTP head of a converted checkpoint or an export.
static inline int nk_own_head(const char *name) {
  return !strncmp(name, "mtp_", 4) || !strncmp(name, "language_model.mtp.", 19);
}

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

enum { NK_IMG = 10, NK_BREAK = 12, NK_END = 13 };
int nk_images_valid(const qv_prompt *v, const uint32_t *ids, uint32_t count, uint32_t dim);
void nk_images_stage(const nk_input *input, const qv_prompt *v, uint32_t pos, uint32_t rows);

int nk_input_map(nk_input_view *v, int fd, const qd_tensor *t, uint32_t vocab);
void nk_input_close(nk_input *input);
int nk_input_stage(const nk_input *input, const uint32_t *ids, uint32_t count);

#endif
