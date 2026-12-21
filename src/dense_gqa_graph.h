// Metal-free forward graph builder for dense GQA models (Qwen3 and Llama).
// Records ops and takes scratch from qd_scratch_pool so a future Metal adapter
// and memory planner share the exact same graph and scratch schedule.
#ifndef QUENCH_DENSE_GQA_GRAPH_H
#define QUENCH_DENSE_GQA_GRAPH_H

#include "dense_gqa.h"
#include "graph_ir.h"
#include "scratch_pool.h"

#include <stdint.h>

enum {
  DG_OP_EMBED = 1,
  DG_OP_RMSNORM = 2,
  DG_OP_LINEAR = 3,
  DG_OP_ROPE = 4,
  DG_OP_KV_WRITE = 5,
  DG_OP_ATTN = 6,
  DG_OP_RESIDUAL_ADD = 7,
  DG_OP_SWIGLU = 8,
  DG_OP_ARGMAX = 9,
  DG_OP_SLICE_LAST = 10,
};

enum {
  DG_MAX_OPS = 2048,
};

typedef struct {
  uint32_t kind;
  uint32_t layer;
  uint32_t flags; // DG_FLAG_QK_NORM, DG_FLAG_ROPE_LLAMA3
  uint32_t start, rows;
  uint32_t k, n;
  uint32_t a, b, c, out; // abstract buffer handles
} dg_op;

enum {
  DG_FLAG_QK_NORM = 1u,
  DG_FLAG_ROPE_LLAMA3 = 2u,
};

typedef struct {
  uint32_t in_norm, post_norm;
  uint32_t q, k, v, o;
  uint32_t q_norm, k_norm;
  uint32_t gate, up, down;
  uint32_t k_cache, v_cache;
} dg_layer_handles;

typedef struct {
  dg_config c;
  uint32_t capacity;
  int kv_q4; // 0: BF16, 1: NVFP4 planned row size
  uint32_t embed, norm_f, lm_head;
  uint32_t io_ids, logits, token;
  dg_layer_handles layer[DG_MAX_LAYERS];
  qd_scratch_pool scratch;
  char error[512];
} dg_graph;

// Bytes for one KV head row (BF16 or NVFP4).
uint64_t dg_kv_row_bytes(const dg_config *c, int kv_q4);

// Build one forward step (start, rows) into ops, taking scratch from g->scratch.
int dg_graph_build(dg_graph *g, uint32_t start, uint32_t rows, int logits,
                   dg_op *ops, uint32_t max_ops, uint32_t *out_count);

// Prime scratch pool with the largest chunk graph so subsequent shorter steps
// reuse buffers without growing the pool.
int dg_graph_prime(dg_graph *g, uint32_t chunk, dg_op *ops, uint32_t max_ops);

#endif
