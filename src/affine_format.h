// Formats of MLX affine matrices, one record per matrix (pure C23 + jansson).
//
// MLX stores a quantized matrix as three tensors. .weight holds the codes as
// a little-endian bit stream in U32 words, .scales and .biases one value per
// group of inputs, and a weight is code * scale + bias. config.json gives the
// default bits and group size under "quantization". An entry named after a
// module overrides them for that module, which is how oQ files mix widths.
//
// A GGUF file has other formats, which keep the scales between the codes. Such a
// matrix has its stored type (QD_TYPE_GGML and up) for bits, and the kernels take
// .weight in place of .scales and .biases, which they don't read.
//
// Nothing here knows a model family. An adapter parses each module's format,
// compares the stored shapes with qd_affine_words and qd_affine_groups, takes
// table from the stored .scales, and asks for the dispatch of a projection.
#ifndef QUENCH_AFFINE_FORMAT_H
#define QUENCH_AFFINE_FORMAT_H

#include "graph_ir.h"

#include <stddef.h>
#include <stdint.h>

struct json_t;

typedef struct {
  uint8_t bits;   // 0: neither MLX affine nor packed; QD_TYPE_GGML + type: packed
  uint8_t table;  // type of .scales and .biases: QD_TYPE_BF16 or QD_TYPE_F16
  uint16_t group; // inputs that share a scale and a bias (32, 64 or 128)
  uint8_t lut;    // 0: linear scale * q + bias; 1: 4-bit LUT4 scale * lut[q] + bias
} qd_affine;

// What the kernels read, for messages.
#define QD_AFFINE_SUPPORTED "MLX affine 3, 4, 5, 6 or 8-bit codes in groups of 32, 64 or 128"

// Columns of .weight, and of .scales and .biases, for a matrix of k inputs.
static inline uint64_t qd_affine_words(qd_affine f, uint32_t k) {
  return (uint64_t)k * f.bits / 32u;
}
static inline uint64_t qd_affine_groups(qd_affine f, uint32_t k) {
  return k / f.group;
}
static inline int qd_affine_equal(qd_affine a, qd_affine b) {
  return a.bits == b.bits && a.table == b.table && a.group == b.group && a.lut == b.lut;
}

// The format of a matrix with a stored type of GGUF, all 0 for one without kernels.
qd_affine qd_affine_packed(uint32_t dtype);

// Read module's format from a "quantization" object: its own entry, else the
// defaults. module names it in messages, key is its entry (NULL: module).
// Fails for formats without kernels and for a module the file leaves
// unquantized. table stays 0 until the caller has seen the tensors.
int qd_affine_parse(const struct json_t *quantization, const char *module,
                    const char *key, qd_affine *out, char *error, size_t size);

// Kernels of one format, for compiling pipelines ahead of a request.
enum {
  QD_AFFINE_ROWS = 5,              // [m - 1] for 1 to 5 rows
  QD_AFFINE_TILE = QD_AFFINE_ROWS, // up to 16 rows (packed: the next one)
  QD_AFFINE_STAGED,                // any number of rows
  QD_AFFINE_SWIGLU,                // the same for silu(x G^T) * (x U^T)
  QD_AFFINE_KERNELS
};
// QD_AFFINE_KERNELS names, or NULL when the format has none.
const char *const *qd_affine_kernels(qd_affine f);

// Register the kernels' signatures (idempotent).
int qd_affine_register(void);

// Graph builders and replay use the same eligibility and dispatch geometry.
// EXACT preserves one-row arithmetic. Tiles may round differently. SWIGLU
// takes two weight matrices. A refused request leaves op unchanged.
typedef enum {
  QD_PROJECT_DEFAULT, QD_PROJECT_EXACT, QD_PROJECT_TILE16, QD_PROJECT_TILE64, QD_PROJECT_SWIGLU
} qd_affine_request;
int qd_affine_select(qd_affine f, uint32_t k, uint32_t n, uint32_t m,
                     qd_affine_request request, qd_op *op);

// y[m, n] = x[m, k] W^T for BF16 x and y. Sets op's kernel, params, grid,
// width and count. The buffers are x, .weight, .scales, .biases, y.
//
// 1 to 5 rows run kernels that give a row the same bits whatever the count,
// so batched verification reproduces single-row decode. More rows run on the
// matrix units and round differently.
// Returns -1 when no kernel takes the format or shape: k and n must be
// multiples of 64.
int qd_affine_project(qd_affine f, uint32_t k, uint32_t n, uint32_t m, qd_op *op);

// y[m, n] = silu(x G^T) * (x U^T) for two matrices of format f. The buffers
// are x, G's three, y, U's three. Both projections and the SiLU round to BF16
// before they are used, and the sigmoid is FP32.
int qd_affine_swiglu(qd_affine f, uint32_t k, uint32_t n, uint32_t m, qd_op *op);

// qd_affine_project for up to 8 rows, on the row kernels alone: a row has the
// same bits as when it is computed alone.
int qd_affine_rows(qd_affine f, uint32_t k, uint32_t n, uint32_t m, qd_op *op);

// y[m, k] = the rows ids[m] of a matrix of k inputs, as BF16. With eps, each
// row is divided by sqrt(mean(row^2) + eps) first. The buffers are ids,
// .weight, .scales, .biases, y. Packed types take no eps.
int qd_affine_embed(qd_affine f, uint32_t k, uint32_t m, float eps, qd_op *op);

// The first count weights of a matrix on the CPU, each rounded once to BF16.
// The tables are BF16, and count is a multiple of the group.
void qd_affine_weights(qd_affine f, const uint32_t *codes, const uint16_t *scales,
                       const uint16_t *biases, size_t count, float *out);

#endif
