// DFlash2 draft models of five attention and SwiGLU layers whose rows all see
// each other: Liquid's for LFM3 and the Qwen3-shaped one for Qwen3.8 27B. The
// layers read taps of the target's residual stream. One pass proposes the
// tokens after an anchor; the shared candidate selector (qd_dflash_walk) picks
// them. The draft uses the target's embedding and output head. Config and
// tensor checks and the graph are Metal-free; block_draft_run.c loads and runs.
#ifndef QUENCH_BLOCK_DRAFT_H
#define QUENCH_BLOCK_DRAFT_H

#include "checkpoint.h"
#include "layer_ops.h"
#include "scratch_pool.h"

#include <stddef.h>
#include <stdint.h>

enum {
  BLOCK_DRAFT_LAYERS = 5,
  BLOCK_DRAFT_TAPS = 5,
  BLOCK_DRAFT_ROWS = 16, // most rows of a block: the anchor and its masks
  BLOCK_DRAFT_TOPK = 16,
  BLOCK_DRAFT_RANK = 256,
  BLOCK_DRAFT_HEAD_DIM = 128,
  // The layers' projections are packed to 4 bits while loading.
  BLOCK_DRAFT_BITS = 4,
  BLOCK_DRAFT_GROUP = 64,
};

typedef enum {
  BLOCK_DRAFT_LFM3,  // model_type lfm3_dflash2_draft
  BLOCK_DRAFT_QWEN3, // DFlash2DraftModel with model_type qwen3, not causal
} block_draft_format;

// What the draft must fit.
typedef struct {
  block_draft_format format;
  uint32_t hidden, vocab, layers;
} block_draft_target;

typedef struct {
  uint32_t base, projection;
} block_draft_conv;

typedef struct {
  uint32_t in_norm, mid_norm, q_norm, k_norm;
  qd_matrix q, k, v, o, gate, up, down;
  block_draft_conv attn, mlp;
  uint32_t kc, vc; // rings [slots, kv_heads, 128]: the context's K and V, then the block's
} block_draft_layer;

typedef struct {
  block_draft_format format;
  uint32_t hidden, inter, vocab, heads, kv_heads, mask;
  uint32_t block;  // rows of one pass
  uint32_t window; // positions a row sees up to its own (0: all)
  uint32_t capacity, slots; // block_draft_size
  float eps, theta;
  uint32_t tap[BLOCK_DRAFT_TAPS]; // the target layers whose output is read
  uint32_t fc, hidden_norm, norm, hidden_projection, predecessor, successor;
  block_draft_layer layer[BLOCK_DRAFT_LAYERS];
  uint32_t ids, proj, top_ids, top_logits;
  // The target's.
  qd_matrix embed, head;
  int exl3; // shared token table and output head of a Qwen3.5 EXL3 target
  uint32_t dummy;
} block_draft;

// Check config.json against the target and every tensor. The caller closes
// the checkpoint; NULL with a message otherwise.
qd_checkpoint *block_draft_open(const char *directory, const block_draft_target *target,
                                block_draft *d, char *error, size_t size);
// Every projection stored as BF16 and packed while loading. A nonzero return
// stops the walk.
typedef int (*block_draft_visitor)(void *context, qd_matrix *w, const char *name, uint32_t rows,
                                   uint32_t columns);
int block_draft_packed(block_draft *d, block_draft_visitor f, void *context);
// Is this tensor bound as stored, rather than packed?
int block_draft_stored(const char *name);
// Fill the other weight handles from a name lookup (0 for a missing tensor).
int block_draft_bind(block_draft *d, uint32_t (*handle)(void *, const char *), void *context,
                     char *error, size_t size);

// Size the rings for a target of this capacity that appends at most chunk rows
// at once.
void block_draft_size(block_draft *d, uint32_t capacity, uint32_t chunk);
// K or V bytes of one layer.
uint64_t block_draft_kv_bytes(const block_draft *d);
// Bytes of ids, proj, top_ids and top_logits.
void block_draft_io_bytes(const block_draft *d, uint32_t bytes[4]);

// In the target's own graph: room for the taps of rows, a tap of x after a
// target layer that is read (nothing after the others), then the K and V the
// draft reads for target rows [start, start + rows).
uint32_t block_draft_taps(const block_draft *d, qd_graph *g, qd_scratch_pool *s, uint32_t rows);
void block_draft_tap(const block_draft *d, qd_graph *g, uint32_t layer, uint32_t x, uint32_t taps,
                     uint32_t rows);
void block_draft_append(const block_draft *d, qd_graph *g, qd_scratch_pool *s, uint32_t taps,
                        uint32_t start, uint32_t rows);

// Propose the block's tokens after the anchor at position start: top-16 IDs
// and logits, and the selector's projection of each slot.
int block_draft_graph(const block_draft *d, qd_scratch_pool *s, uint32_t start, qd_op *ops,
                      uint32_t max_ops, uint32_t *count, char *error, size_t size);
const char *const *block_draft_kernels(uint32_t *count);

#endif
