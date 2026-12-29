// DSpark drafts from llama.cpp's GGUF files (dspark-*.gguf, architecture dflash).
// A GGUF model has its draft in companions/ beside the model file. Reading and
// checking the header needs no GPU, so quench check and the server's catalog use
// the same code as the loader (src/dspark.c).
#ifndef QUENCH_DSPARK_GGUF_H
#define QUENCH_DSPARK_GGUF_H

#include "dspark.h"
#include "gguf.h"

enum { QD_DSPARK_FOLD_BYTES = 272 }; // 256 int8 and 8 half scales, one for each 32

// How the loader takes a tensor.
typedef enum {
  QD_DSPARK_COPY,       // rounded to BF16
  QD_DSPARK_MASK,       // the same, one row for all slots
  QD_DSPARK_IN_PLACE,   // BF16, read where it is in the file
  QD_DSPARK_PROJECTION, // Q8_0 or BF16, read where it is in the file
  QD_DSPARK_HEAD,       // markov_w2, which becomes the folded head
  QD_DSPARK_HEAD_BIAS,
  QD_DSPARK_CHECKED,    // read here only
} qd_dspark_use;

typedef struct {
  qg_file *gguf;
  qd_dspark_config config;
  float alpha[QD_DSPARK_MAX_LAYERS + 1][QD_DSPARK_MAX_TAPS]; // weights of the taps
  uint32_t type; // of the projections: QG_TYPE_Q8_0 or QG_TYPE_BF16
} qd_dspark_gguf;

// Whether the folder's model is a GGUF file, which has its draft in companions/.
int qd_dspark_wants_gguf(const char *directory);
// 1 when there is no draft file, 0 when it fits the model, -1 with error otherwise.
int qd_dspark_gguf_open(qd_dspark_gguf *f, const char *directory, const qd_dspark_lm *lm,
                        char *error, size_t size);
void qd_dspark_gguf_close(qd_dspark_gguf *f);

// The name a tensor has in mtp.safetensors, and how it is loaded. "" for markov_w2
// and the tensors that are only checked. -1 for a tensor of another layout.
int qd_dspark_gguf_name(const char *name, char out[64], qd_dspark_use *use);
// Memory the loader takes for the weights, without the folded head.
uint64_t qd_dspark_gguf_bytes(const qd_dspark_gguf *f, uint64_t *largest);

// count values of an F32 or BF16 tensor from first on, rounded to BF16.
int qd_dspark_gguf_read(int fd, const qg_file *g, const qg_tensor *t, uint64_t first,
                        uint64_t count, uint16_t *out);
// One row of markov_w2 as the kernels read the folded head: 8 groups of 32 int8
// codes, then their scales (dspark_fold_q4_lm_head_q8 in dspark.metal).
void qd_dspark_fold_row(const uint16_t row[256], uint8_t out[QD_DSPARK_FOLD_BYTES]);

#endif
