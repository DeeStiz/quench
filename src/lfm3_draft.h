// Liquid's DFlash2 draft for LFM3 (model_type lfm3_dflash2_draft): five
// attention and SwiGLU layers over taps of the target's residual stream. One
// pass proposes 15 tokens after an anchor; the shared candidate selector
// (qd_dflash_walk) picks them. The draft shares the target's embedding and
// output head. Config and tensor checks and the graph are Metal-free.
#ifndef QUENCH_LFM3_DRAFT_H
#define QUENCH_LFM3_DRAFT_H

#include "lfm3_graph.h"

enum {
  LFM3_DRAFT_LAYERS = 5,
  LFM3_DRAFT_TAPS = 5,
  LFM3_DRAFT_BLOCK = 16, // the anchor and 15 mask rows
  LFM3_DRAFT_SLOTS = 15,
  LFM3_DRAFT_TOPK = 16,
  LFM3_DRAFT_RANK = 256,
  // The layers' projections are packed to 4 bits while loading.
  LFM3_DRAFT_BITS = 4,
  LFM3_DRAFT_GROUP = 64,
};

typedef struct {
  uint32_t base, projection;
} lfm3_draft_conv;

typedef struct {
  uint32_t in_norm, mid_norm, q_norm, k_norm;
  q35_matrix q, k, v, o, gate, up, down;
  lfm3_draft_conv attn, mlp;
  uint32_t kc, vc; // K and V of every context position, then of the block
} lfm3_draft_layer;

struct lfm3_draft {
  uint32_t hidden, inter, vocab, heads, kv_heads, mask;
  float eps, theta;
  uint32_t tap[LFM3_DRAFT_TAPS]; // the target layers whose output is read
  uint32_t fc, hidden_norm, norm, hidden_projection, predecessor, successor;
  lfm3_draft_layer layer[LFM3_DRAFT_LAYERS];
  uint32_t ids, proj, top_ids, top_logits;
};

// Is this folder's config.json such a draft?
int lfm3_draft_detect(const char *directory);

// Check config.json against the target and every tensor. The caller closes
// the checkpoint; NULL with a message otherwise.
qd_checkpoint *lfm3_draft_open(const char *directory, const lfm3_config *target, lfm3_draft *d,
                               char *error, size_t size);
// Every projection stored as BF16 and packed while loading. A nonzero return
// stops the walk.
typedef int (*lfm3_draft_visitor)(void *context, q35_matrix *w, const char *name, uint32_t rows,
                                  uint32_t columns);
int lfm3_draft_packed(lfm3_draft *d, lfm3_draft_visitor f, void *context);
// Is this tensor bound as stored, rather than packed?
int lfm3_draft_stored(const char *name);
// Fill the other weight handles from a name lookup (0 for a missing tensor).
int lfm3_draft_bind(lfm3_draft *d, uint32_t (*handle)(void *, const char *), void *context,
                    char *error, size_t size);

// K or V bytes of one layer: the block needs its rows past the context.
uint64_t lfm3_draft_kv_bytes(const lfm3_draft *d, uint32_t capacity);

// Target rows [start, start + rows): project their taps and store the K and V
// the draft reads. Recorded into the target's own graph.
void lfm3_draft_append(lfm3_graph *f, q35_graph *g, uint32_t taps, uint32_t start, uint32_t rows);

// Propose `slots` tokens after the anchor at position start: top-16 IDs and
// logits, and the selector's projection of each slot.
int lfm3_draft_graph(lfm3_graph *f, uint32_t start, uint32_t slots, qd_op *ops, uint32_t max_ops,
                     uint32_t *count);
const char *const *lfm3_draft_kernels(uint32_t *count);

#endif
