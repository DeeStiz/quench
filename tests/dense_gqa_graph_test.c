// Counting-pool unit tests for src/dense_gqa_graph.c (no GPU, no model).
#include "../src/dense_gqa_graph.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  int next_handle;
  uint64_t created_bytes;
} fake_ctx;

static int fake_create(void *ctx, uint64_t bytes) {
  fake_ctx *f = ctx;
  f->created_bytes += bytes;
  return f->next_handle++;
}

static dg_config make_cfg(dg_variant v, uint32_t layers, int qk_norm,
                          dg_rope_type rt) {
  return (dg_config){
      .variant = v,
      .hidden = 256,
      .layers = layers,
      .vocab = 512,
      .inter = 512,
      .n_heads = 8,
      .n_kv = 2,
      .head_dim = 32,
      .eps = 1e-6f,
      .rope_theta = 1000000.0f,
      .rope_type = rt,
      .qk_norm = qk_norm,
  };
}

static void init_handles(dg_graph *g) {
  uint32_t h = 1;
  g->embed = h++;
  g->norm_f = h++;
  g->lm_head = h++;
  g->io_ids = h++;
  g->logits = h++;
  g->token = h++;
  for (uint32_t l = 0; l < g->c.layers; ++l) {
    dg_layer_handles *lh = &g->layer[l];
    lh->in_norm = h++;
    lh->post_norm = h++;
    lh->q = h++;
    lh->k = h++;
    lh->v = h++;
    lh->o = h++;
    if (g->c.qk_norm) {
      lh->q_norm = h++;
      lh->k_norm = h++;
    }
    lh->gate = h++;
    lh->up = h++;
    lh->down = h++;
    lh->k_cache = h++;
    lh->v_cache = h++;
  }
}

int main(void) {
  dg_op ops[DG_MAX_OPS];

  // 1. Qwen3 with Q/K norms: priming with 128 rows keeps pool constant across
  // shorter prefills and decode steps.
  fake_ctx fq = {.next_handle = 1};
  dg_graph gq = {
      .c = make_cfg(DG_VARIANT_QWEN3, 4, 1, DG_ROPE_DEFAULT),
      .capacity = 256,
      .scratch = {.create = fake_create, .context = &fq, .lowest_handle = 1},
  };
  init_handles(&gq);
  assert(dg_graph_prime(&gq, 128, ops, DG_MAX_OPS) == 0);
  uint64_t primed_bytes = gq.scratch.bytes;
  assert(primed_bytes > 0 && primed_bytes == fq.created_bytes);

  uint32_t n_full = 0, n_mid = 0, n_dec = 0;
  assert(dg_graph_build(&gq, 0, 128, 1, ops, DG_MAX_OPS, &n_full) == 0);
  assert(n_full > 4);
  // Multi-row prefill with logits must slice row (rows - 1) before final norm.
  assert(ops[n_full - 4].kind == DG_OP_SLICE_LAST &&
         ops[n_full - 4].start == 127 && ops[n_full - 4].rows == 128 &&
         ops[n_full - 3].kind == DG_OP_RMSNORM &&
         ops[n_full - 3].a == ops[n_full - 4].out &&
         ops[n_full - 3].start == 127);
  uint32_t qk_norms = 0;
  for (uint32_t i = 0; i < n_full; ++i)
    if (ops[i].kind == DG_OP_RMSNORM && (ops[i].flags & DG_FLAG_QK_NORM))
      ++qk_norms;
  assert(qk_norms == 8); // 2 per layer * 4 layers

  assert(dg_graph_build(&gq, 128, 37, 1, ops, DG_MAX_OPS, &n_mid) == 0);
  assert(ops[n_mid - 4].kind == DG_OP_SLICE_LAST &&
         ops[n_mid - 4].start == 36 && ops[n_mid - 4].rows == 37);
  assert(dg_graph_build(&gq, 165, 1, 1, ops, DG_MAX_OPS, &n_dec) == 0);
  assert(ops[n_dec - 4].kind != DG_OP_SLICE_LAST &&
         ops[n_dec - 3].kind == DG_OP_RMSNORM && ops[n_dec - 3].start == 165);
  assert(gq.scratch.bytes == primed_bytes);
  qd_scratch_free(&gq.scratch);

  // 2. Llama with llama3 RoPE and no Q/K norms.
  fake_ctx fl = {.next_handle = 1};
  dg_graph gl = {
      .c = make_cfg(DG_VARIANT_LLAMA, 4, 0, DG_ROPE_LLAMA3),
      .capacity = 256,
      .scratch = {.create = fake_create, .context = &fl, .lowest_handle = 1},
  };
  init_handles(&gl);
  uint32_t n_l = 0;
  assert(dg_graph_build(&gl, 0, 16, 1, ops, DG_MAX_OPS, &n_l) == 0);
  uint32_t rope_llama3 = 0, qk_l = 0;
  for (uint32_t i = 0; i < n_l; ++i) {
    if (ops[i].kind == DG_OP_RMSNORM && (ops[i].flags & DG_FLAG_QK_NORM))
      ++qk_l;
    if (ops[i].kind == DG_OP_ROPE && (ops[i].flags & DG_FLAG_ROPE_LLAMA3))
      ++rope_llama3;
  }
  assert(qk_l == 0 && rope_llama3 == 4);
  assert(dg_kv_row_bytes(&gl.c, 0) == 64 && dg_kv_row_bytes(&gl.c, 1) == 20);
  assert(dg_graph_build(&gl, 250, 10, 1, ops, DG_MAX_OPS, &n_l) != 0);
  qd_scratch_free(&gl.scratch);

  puts("dense_gqa_graph_test: all checks passed");
  return 0;
}
