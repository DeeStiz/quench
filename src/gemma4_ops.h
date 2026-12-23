// The weight-matrix ops of a Gemma 4 graph, for every format
// gemma4_config.h accepts (pure C, so tests can build them without Metal).
//
// 4-bit matrices and 8-bit routers keep the kernels Gemma has always run,
// because its saved outputs depend on their rounding. Every other format takes
// the shared affine kernels (affine_format.h). Up to 8 rows, which covers
// copied drafts, a row has the same bits as when it is computed alone.
#ifndef QUENCH_GEMMA4_OPS_H
#define QUENCH_GEMMA4_OPS_H

#include "gemma4_config.h"
#include "qwen35_ops.h"

#include <stdint.h>

// Register the signatures of every kernel below (idempotent).
int gemma4_ops_register(void);

// y[m, H] = the rows ids[m] of the embedding table.
void gemma4_embed(q35_graph *g, uint32_t ids, q35_matrix table, uint32_t y,
                  uint32_t H, uint32_t m);

// y[m, n] = x[m, k] W^T. From 16 rows on, x and y hold whole blocks of 16.
void gemma4_project(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                    uint32_t k, uint32_t n, uint32_t m);
// The same for a router's scores, which may also be BF16.
void gemma4_route(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                  uint32_t k, uint32_t n, uint32_t m);

// Gate, up and GeGLU in one pass from 16 rows on. rows[r] is the row of x that
// output row r takes, for all 16-row blocks of m.
void gemma4_geglu(q35_graph *g, uint32_t x, q35_matrix gate, q35_matrix up,
                  uint32_t y, uint32_t rows, uint32_t k, uint32_t n, uint32_t m);

// The experts of a sparse MoE block. Up to 8 rows of K slots each: gate, up
// and GeGLU per slot, then down and the weighted sum per row.
void gemma4_expert_rows(q35_graph *g, const gemma4_moe_layer *l, uint32_t x,
                        uint32_t ids, uint32_t weights, uint32_t mid, uint32_t y,
                        uint32_t H, uint32_t MF, uint32_t K, uint32_t m);
// More rows: the slots are grouped by expert (gemma4_moe_plan), cap of them in
// at most bound runs.
void gemma4_expert_groups(q35_graph *g, const gemma4_moe_layer *l, uint32_t x,
                          uint32_t owner, uint32_t runs, uint32_t source,
                          uint32_t mid, uint32_t y, uint32_t H, uint32_t MF,
                          uint32_t cap, uint32_t bound);

#endif
