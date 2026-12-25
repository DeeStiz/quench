// Optional Meta Muse Glimmer 1.5 INT4 DFlash-2 assistant.
// The predictor has a 16-row noncausal block (one anchor and 15 mask rows).
#ifndef QUENCH_MUSE_GLIMMER_DRAFT_H
#define QUENCH_MUSE_GLIMMER_DRAFT_H

#include "muse_glimmer_graph.h"

#include <jansson.h>

enum {
  MGDF_LAYERS = 5, MGDF_TAPS = 5, MGDF_H = 6656, MGDF_FF = 19968,
  MGDF_KV = 1024, MGDF_Q = 4096, MGDF_BLOCK = 16, MGDF_WINDOW = 2048,
  MGDF_RANK = 256, MGDF_TOP = 16, MGDF_VOCAB = 202048, MGDF_MASK = 201818,
  MGDF_CONV = 4 * (MGDF_H / 16), MGDF_MAX_VERIFY = 16,
  MGDF_TILE = 6, // Rows from which verification uses the matrix units.
  MGDF_MAP_BYTES = (MGDF_VOCAB / 4u) * sizeof(uint32_t)
};

typedef struct {
  uint32_t projection, base;
} mgdf_conv;

typedef struct {
  mg15_matrix q, k, v, o, gate, up, down;
  uint32_t in_norm, mid_norm, q_norm, k_norm;
  mgdf_conv attn_conv, mlp_conv;
  uint32_t kc, vc;
} mgdf_layer;

typedef struct mg15_draft {
  // Weight handles.
  mg15_matrix fc;
  uint32_t hidden_norm, norm, hidden_projection, predecessor, successor;
  mgdf_layer layer[MGDF_LAYERS];
  // Workspace shared across calls. The tap matrix is row-major [M, 5 * H].
  uint32_t taps, ids, proj, top_ids, top_logits, slots, verify_rows;
  uint32_t channels;  // Buffer of assistant head row groups.
  // Vocabulary rows to score, or zero for the full head. Packed INT4 heads
  // only: no affine kernel scores a subset of the rows.
  uint32_t shortlist;
} mg15_draft;

// Fill out[MGDF_VOCAB / 4] with sorted base IDs for groups of four
// assistant head rows. Return the number of vocabulary rows to score.
uint32_t mgdf_channels(const uint32_t *token, uint32_t count, uint32_t *out);

// Keep the shortlist only while it covers the emitted target IDs.
int mgdf_covered(const uint32_t *groups, uint32_t count, uint32_t token,
                 uint64_t *misses);

// Milliseconds to propose and verify a block of each width in a short
// conversation, and what 1,024 more positions add per row from MGDF_TILE rows.
typedef struct {
  double ms[MGDF_MAX_VERIFY + 1u], context;
} mgdf_costs;
extern const mgdf_costs mgdf_m5_max;

// Costs measured on this Mac. Reading fails, and leaves costs alone, unless the
// file holds one plausible set. Both return 0 on success.
int mgdf_read_costs(const char *path, mgdf_costs *costs);
int mgdf_save_costs(const char *path, const mgdf_costs *costs);

// Decide how much of a deterministic proposal to verify. The target has
// not drawn any tokens for these slots. Index zero is the first proposal.
uint32_t mgdf_verify_rows(const mgdf_costs *costs, const float *confidence, uint32_t limit,
                          uint32_t position);

typedef uint32_t (*mgdf_resolver)(void *context, const char *key);
int mgdf_config(const json_t *root, char *error, size_t size);
int mgdf_tensors(const qd_checkpoint *ck, mg15_draft *d, mgdf_resolver resolve,
                 void *context, char *error, size_t size);
qd_checkpoint *mgdf_checkpoint(const char *directory, const mg15_config *target,
                               char *error, size_t size);
int mgdf_graph(mg15_graph *g, uint32_t prefix, uint32_t rows, qd_op *ops,
               uint32_t max_ops, uint32_t *count);
#endif
