// Inkling-2 forward graph: the ops and the scratch requests of one step,
// recorded without Metal. The adapter (src/inkling2.c) binds the handles and
// runs what is recorded; the memory planner (src/plan_inkling2.c) runs the
// same function on a scratch pool that only counts, so a plan's scratch is
// what the engine would request.
#ifndef QUENCH_INKLING2_GRAPH_H
#define QUENCH_INKLING2_GRAPH_H

#include "checkpoint.h"
#include "decode_graph.h"
#include "engine.h"
#include "inkling2_config.h"
#include "inkling2_park.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum {
  INK_MAX_OPS = 4096, // the ops one graph may hold
  // Copied drafts a verify step may carry. With the pending row that is
  // eight rows, the most a verify step has.
  INK_COPY_LIMIT = 7,
  INK_MAX_IMAGES = 4,
};

typedef struct {
  uint32_t w, s, b;
  uint32_t k, n;
  uint32_t type; // 0: MLX's 4-bit codes; else QD_TYPE_BF16 or a packed type, in w alone
} ink_q4;

typedef struct {
  uint32_t down, forget, gain; // BF16 [64, 2*H], [H, 64], [H, 64]
} ink_msg_ctrl;

typedef struct {
  int is_sliding, is_loop, is_boundary, is_mxfp8;
  uint32_t attn_query;  // F32 [H] or [3, H] (0 for layer 0)
  uint32_t mlp_query;   // F32 [H]
  uint32_t input_norm;  // BF16 [H] (sliding)
  uint32_t q_norm, k_norm, v_norm; // BF16 [H] (full)
  uint32_t post_norm;   // BF16 [H]
  ink_q4 q_proj, k_proj, v_proj, r_proj, gate_proj, o_proj, sink_proj;
  uint32_t q_scale, rel_scale, rel_proj; // BF16
  // Convolutions:
  uint32_t k_sconv_w, v_sconv_w; // static: [1024,4,1] BF16; dynamic: static_weight [4,1024] BF16
  ink_q4 k_sconv_proj, v_sconv_proj; // dynamic weight_proj [32, H]
  uint32_t attn_sconv_w, mlp_sconv_w; // [H, 4, 1] BF16
  // Loop controllers (when is_loop):
  ink_msg_ctrl ctrl[4]; // 0=attn(q), 1=k, 2=v, 3=mlp
  // MoE:
  uint32_t router_w;    // BF16 [E, H]
  uint32_t router_bias; // F32 [E]
  uint32_t gw, gs, gs2; // gate_proj (NVFP4: gs2!=0; MXFP8: gs2==0)
  uint32_t uw, us, us2; // up_proj
  uint32_t dw, ds, ds2; // down_proj
  // GGUF: the packed types of gate and up, and of down. gs2 and ds2 hold a factor
  // for each expert, in the layers that have them.
  uint32_t glu_type, down_type;
  int scaled;
  uint32_t message_queries; // GGUF: this layer's part of ink_graph.message_queries
} ink_layer;

// The drafter's part of a forward graph (src/dspark.c through the adapter).
// capture and commit append their ops and return nonzero when those do not
// fit in max.
typedef struct {
  void *context;
  uint32_t taps;              // hidden taps
  const uint32_t *tap_visits; // tap t reads the block entering this visit
  int (*capture)(void *context, uint32_t x, uint32_t rows, uint32_t tap,
                 qd_op *ops, uint32_t *count, uint32_t max);
  int (*commit)(void *context, uint32_t start, uint32_t rows, int skip_local,
                qd_op *ops, uint32_t *count, uint32_t max);
} ink_drafter;

// What a forward graph is built from. The handles only name buffers in the
// recorded ops.
typedef struct {
  // Widths and the visit schedule (ink_graph_configure):
  uint32_t hidden, layers, vocab_size, unpadded_vocab;
  uint32_t n_heads, n_kv, head_dim, d_rel, rel_extent, window, ring_cap;
  uint32_t n_experts, top_k, inter_size, attn_res_block;
  uint32_t core_start, core_end, num_passes, gate_rank;
  uint32_t log_floor;
  float eps, qk_clip, rel_clip, route_scale, logit_cap;
  uint32_t num_visits;
  uint32_t visit_phys[INK_MAX_VISITS];
  uint32_t visit_pass[INK_MAX_VISITS]; // 0 for pre/pass0/post, 1..num_passes-1 for looped passes

  uint32_t capacity; // positions the global attention caches hold
  int kv_cache_q4;   // NVFP4 KV rows

  // Model weights:
  ink_q4 embed, lm_head;
  uint32_t embed_norm, final_query, final_norm, message_queries;
  int layer_queries; // message_queries are in the layers
  ink_layer layer[INK_MAX_LAYERS];

  // Runtime state & I/O buffers:
  ink_visit_state state[INK_MAX_VISITS];
  uint32_t io_ids, dummy, logits_buf, vocab_token, vocab_winners;
  uint32_t vocab_seen, topk_p1_vals, topk_p1_ids, topk_p1_bad;
  uint32_t topk_vals, topk_ids, topk_meta;

  const ink_drafter *drafter; // NULL without a drafter

  // Rows of this step that images fill: the same rows of image_rows [chunk, hidden],
  // BF16, take the place of the normed embeddings.
  uint32_t image_rows, image_runs;
  struct {
    uint32_t first, rows;
  } image_run[INK_MAX_IMAGES];

  // Optional debug tap buffer (0 = off): [visits, hidden] BF16, the last
  // row's block after each visit.
  uint32_t tap;

  // The request's sampling (the verify head's shortlist pass):
  int sampling;
  qd_engine_sampling sample;

  qd_scratch_pool scratch;
  char error[512];
} ink_graph;

// Copies the widths, the visit schedule and each layer's kind from c, and
// sets every projection's shape.
void ink_graph_configure(ink_graph *g, const ink_config *c);

// Takes the types of the matrices from a GGUF file's tensors, and checks that Quench
// has kernels for them. MLX files keep type 0. Returns 0, or -1 with g->error set.
int ink_graph_formats(ink_graph *g, const qd_checkpoint *ck);

// Parts a global layer's split-K attention reduces over in a step of at most
// eight rows; 0 where the step takes no part buffer (the fused kernel up to
// position 256, and prefill steps). A step's scratch requests follow from its
// rows, its head and this.
uint32_t ink_graph_parts(uint32_t start, uint32_t rows);

// Record rows starting at start_pos into ops, taking scratch from g->scratch.
// logits_mode: 0 none, 1 the last row's argmax, 2 every row (verify).
// dspark_flags: bit0=capture taps, bit1=commit immediately (prefill),
// bit2=skip local layers. Returns 0 with the op count, or -1 with g->error
// set.
int ink_graph_forward(ink_graph *g, uint32_t start_pos, uint32_t rows,
                      int logits_mode, int capture_snap, int dspark_flags,
                      qd_op *ops, uint32_t max_ops, uint32_t *out_count);

// Build, without running it, the largest graph the engine takes: a whole
// chunk (or the capacity when smaller) at position 0 with the head and, with
// a drafter, the prefill's tap capture and commit. The engine does this once
// when it opens, before the verify graphs it prewarms and any other graph,
// and the planner does the same, so every later graph takes its scratch from
// these buffers (src/scratch_pool.h) and the pool stays at one chunk's
// working set.
int ink_graph_prime(ink_graph *g, uint32_t chunk, qd_op *ops, uint32_t max_ops);

// Op recording, for the adapter's other graphs (rollback, draft blocks).
typedef struct {
  ink_graph *g;
  qd_op *ops;
  uint32_t count, max;
  int failed;
} ink_builder;

void ink_emit(ink_builder *b, const char *kernel, const uint32_t *bufs,
              uint8_t nbuf, const uint32_t *params, uint32_t nparam,
              uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width);
// y[rows, H] = the normed embeddings of ids. raw[rows, H] is only for GGUF files.
int ink_emit_embed(ink_builder *b, uint32_t ids, uint32_t rows, uint32_t raw, uint32_t y);
// y[rows, unpadded_vocab] = x W^T for a GGUF file's head, up to eight rows and
// without the softcap (qd_dspark_lm.logits; context is the ink_graph).
int ink_graph_logits(void *context, uint32_t x, uint32_t rows, uint32_t y, qd_op *ops,
                     uint32_t *count, uint32_t max);

#endif
