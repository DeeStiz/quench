// Nemotron-H forward graph: the ops and the scratch requests of one step,
// recorded without Metal. The adapter (src/nemotron_h.c) binds the handles
// and runs what is recorded; the memory planner (src/plan_nemotron_h.c) runs
// the same function on a scratch pool that only counts, so a plan's scratch
// is what the engine would request.
#ifndef QUENCH_NEMOTRON_H_GRAPH_H
#define QUENCH_NEMOTRON_H_GRAPH_H

#include "decode_graph.h"
#include "nemotron_h.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum { NH_MAX_OPS = 1024 }; // the ops one graph may hold

// An MLX affine 4-bit group-64 linear: weight, scales, biases; k inputs, n
// outputs.
typedef struct {
  uint32_t w, s, b, k, n;
} nh_q4;

typedef struct {
  uint32_t norm;
  // Mamba2
  nh_q4 in_proj, out_proj;
  uint32_t conv_w, conv_b, a_log, d, dt_bias, gnorm;
  uint32_t conv_state, ssm_state; // BF16 [3, conv_dim], FP32 [heads, 64, 128]
  // Attention
  nh_q4 q, k, v, o;
  uint32_t k_cache, v_cache;
  // MoE
  uint32_t gate_w, gate_bias;
  nh_q4 fc1, fc2, sh_up, sh_down;
} nh_layer;

// What a forward graph is built from. The handles only name buffers in the
// recorded ops, except logits: a zero destination makes the head take scratch.
typedef struct {
  nh_config c;
  uint32_t capacity; // positions the attention caches hold
  int kv_cache_q4;   // NVFP4 KV rows
  nh_q4 embed, head;
  uint32_t norm_f;
  nh_layer layer[NH_MAX_LAYERS];
  uint32_t io_ids, dummy, logits, winners, token;
  qd_scratch_pool scratch;
  char error[512];
} nh_graph;

// Set k and n of every projection from g->c.
void nh_graph_shape(nh_graph *g);

// The parts a step's attention splits its keys in, or 0 when the step takes
// the prefill kernel. A step's scratch sizes depend on start only through
// this.
uint32_t nh_graph_parts(const nh_graph *g, uint32_t start, uint32_t rows);

// Record rows starting at start into ops, with the head and argmax when
// logits is set, taking scratch from g->scratch. Returns 0 with the op count,
// or -1 with g->error set.
int nh_graph_forward(nh_graph *g, uint32_t start, uint32_t rows, int logits,
                     qd_op *ops, uint32_t max_ops, uint32_t *out_count);

// Build, without running it, the largest graph the engine takes: a whole
// chunk (or the capacity when smaller) at position 0 with the head. The
// engine does this once when it opens, before any other graph, and the
// planner does the same, so every later graph takes its scratch from these
// buffers (src/scratch_pool.h) and the pool stays at one chunk's working set.
int nh_graph_prime(nh_graph *g, uint32_t chunk, qd_op *ops, uint32_t max_ops);

#endif
