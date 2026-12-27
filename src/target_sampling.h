// The target distribution for Qwen4 and Inkling speculative decoding.
// The caller owns the RNG and the draft distribution.
#ifndef QUENCH_TARGET_SAMPLING_H
#define QUENCH_TARGET_SAMPLING_H
#include "engine.h"

typedef struct {
  float logit;
  uint32_t id;
} qd_candidate;

// Also controls whether the verification graph needs a GPU top-k pass.
// Top-p or min-p may prove that a wider request fits the shortlist.
static inline int qd_use_shortlist(const qd_engine_sampling *sample) {
  return (sample->top_k && sample->top_k <= 64) ||
         (sample->top_p > 0 && sample->top_p < 1) || sample->min_p > 0;
}

// One target row. The optional shortlist accounts for the seen bitset,
// but not IDs accepted since the block's GPU submission.
typedef struct {
  const qd_engine_sampling *sample;
  uint32_t vocab;
  const uint16_t *logits;
  const uint8_t *seen;
  const uint32_t *intra;
  uint32_t intra_n;
  const float *values;
  const uint32_t *ids;
  qd_candidate *c;
  double *probs;
  const uint32_t *allowed; // one bit per ID that may be drawn, for a direct
                           // draw from the full row; NULL for every ID
} qd_target_row;

// Scratch is 2 * vocab candidates and vocab doubles. Return the number
// of normalized probabilities in score order, or zero on error.
uint32_t qd_target_dist(qd_target_row row);

// The actual distribution used to propose one token. A NULL proposal
// requests a direct target draw (a copied row, first token or bonus).
typedef struct {
  uint32_t id, n;
  const uint32_t *ids;
  const float *probs;
} qd_proposal;

// u and accept are independent uniforms in [0, 1). Returns vocab on error.
uint32_t qd_target_pick(qd_target_row row, const qd_proposal *proposal,
                        double u, double accept);

#endif
