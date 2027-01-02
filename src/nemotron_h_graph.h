// Nemotron-H forward graph: the ops and the scratch requests of one step,
// recorded without Metal. The adapter (src/nemotron_h.c) binds the handles
// and runs what is recorded; the memory planner (src/plan_nemotron_h.c) runs
// the same function on a scratch pool that only counts, so a plan's scratch
// is what the engine would request.
#ifndef QUENCH_NEMOTRON_H_GRAPH_H
#define QUENCH_NEMOTRON_H_GRAPH_H

#include "decode_graph.h"
#include "layer_ops.h"
#include "moe_experts.h"
#include "nemotron_h.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum { NH_MAX_OPS = 2048 }; // the ops one graph may hold

// A quantized or BF16 linear: weight, scales, biases; k inputs, n outputs.
// bits == 0: BF16; 4/5/6/8: MLX affine with `group` inputs per scale;
// >= QD_TYPE_GGML: packed GGML tensor (scales and biases alias weight).
typedef struct {
  uint32_t w, s, b, k, n, bits, group;
} nh_q4;

typedef struct {
  uint32_t norm;
  // Mamba2
  nh_q4 in_proj, out_proj;
  uint32_t conv_w, conv_b, a_log, d, dt_bias, gnorm;
  uint32_t conv_state, ssm_state; // BF16 [3, conv_dim], FP32 [heads, 64, 128]
  // Copy-draft verification (0 without copies): the state before a verify
  // block and the block's in_proj and conv rows, which a rollback reruns.
  uint32_t conv_save, ssm_save, proj_save, conv_out_save;
  // Attention
  nh_q4 q, k, v, o;
  uint32_t k_cache, v_cache;
  // MoE (optional LatentMoE down/up projections when c->moe_latent != 0)
  uint32_t gate_w, gate_bias;
  nh_q4 latent_down, latent_up;
  nh_q4 fc1, fc2, sh_up, sh_down;
} nh_layer;

// What a forward graph is built from. The handles only name buffers in the
// recorded ops, except logits: a zero destination makes the head take scratch.
typedef struct {
  nh_config c;
  uint32_t capacity; // positions the attention caches hold
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  int kv_cache_q4;   // NVFP4 KV rows
  int split;         // SSD-paged experts: split ops after routing/planning
  nh_q4 embed, head;
  uint32_t norm_f;
  nh_layer layer[NH_MAX_LAYERS];
  uint32_t io_ids, dummy, logits, winners, token;
  // Verify blocks (NH_VERIFY): per-row argmax partials and IDs; logits then
  // holds one row per verified ID.
  uint32_t row_vals, row_ids, row_tokens;
  // SSD expert cuts recorded by nh_graph_forward when split is set.
  uint32_t cut_count, cuts[NH_MAX_LAYERS], cut_layer[NH_MAX_LAYERS];
  uint32_t cut_slots[NH_MAX_LAYERS], cut_experts[NH_MAX_LAYERS];
  uint8_t cut_is_step[NH_MAX_LAYERS];
  uint32_t expert_ids, expert_owner, expert_runs;
  qd_scratch_pool scratch;
  char error[512];
} nh_graph;

struct qd_checkpoint;
// Map every MoE layer's routed expert tensors for SSD paging (src/moe_experts.h).
int nh_moe_map(const nh_config *c, const struct qd_checkpoint *ck, const char *prefix,
               qd_moe_map *m, char *error, size_t size);

// Set k and n of every projection from g->c.
void nh_graph_shape(nh_graph *g);

// The parts a step's attention splits its keys in, or 0 when the step takes
// the prefill kernel. A step's scratch sizes depend on start only through
// this.
uint32_t nh_graph_parts(const nh_graph *g, uint32_t start, uint32_t rows);

// Record rows starting at start into ops, with the head and argmax when
// logits is set, taking scratch from g->scratch. Returns 0 with the op count,
// or -1 with g->error set.
// logits 1: the last row's logits and greedy ID. NH_VERIFY (at most
// NH_VERIFY_ROWS rows, BF16 KV): every row's logits and ID (row_tokens), with
// each Mamba2 layer's state and inputs kept in its save buffers.
enum { NH_VERIFY = 2, NH_VERIFY_ROWS = 8 };
int nh_graph_forward(nh_graph *g, uint32_t start, uint32_t rows, int logits,
                     qd_op *ops, uint32_t max_ops, uint32_t *out_count);

// After an NH_VERIFY block, return every Mamba2 layer to its state after the
// block's first keep rows: restore the saved state, then rerun the conv and
// selective update over those rows' saved inputs. The attention caches need
// nothing: the next block overwrites the rejected positions.
int nh_graph_rollback(nh_graph *g, uint32_t keep, qd_op *ops, uint32_t max_ops,
                      uint32_t *out_count);

// Build, without running it, the largest graph the engine takes: a whole
// chunk (or the capacity when smaller) at position 0 with the head, and with
// copies a verification block at the end of the context. The engine does this
// once when it opens, before any other graph, and the planner does the same,
// so every later graph takes its scratch from these buffers
// (src/scratch_pool.h) and the pool stays at one chunk's working set.
int nh_graph_prime(nh_graph *g, uint32_t chunk, int copies, qd_op *ops, uint32_t max_ops);

#endif
