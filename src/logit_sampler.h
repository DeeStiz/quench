// CPU sampling over one row of BF16 logits, for pipelines that sample on the
// host from an engine's last-row logits (qd_engine_logits): a windowed
// repetition penalty, temperature, top-k, top-p and a seeded draw.
//
// The rule is upstream ACE-Music's (acemusic/backend/mlx/sampled_round.py,
// penalize_rows and truncate, the vLLM top-k/top-p rule): every distinct ID
// among the last `window` IDs of the history has its logit multiplied
// (negative) or divided (otherwise) by penalty^count; probabilities are the
// softmax of logit / temperature over the allowed IDs; top-k keeps exactly k
// IDs (ties: lowest IDs first), renormalizes, then top-p keeps the most
// likely IDs while the mass before them is below top_p (ties: lowest IDs
// first). The draw uses SplitMix64, not MLX's or PyTorch's generator, so
// sampled IDs are reproducible for a seed but never equal upstream's.
#ifndef QUENCH_LOGIT_SAMPLER_H
#define QUENCH_LOGIT_SAMPLER_H

#include "engine.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
  float temperature; // > 0
  uint32_t top_k;    // 0: no top-k
  float top_p;       // (0, 1]; 1: no top-p
  float penalty;     // >= 1; 1: none
  uint32_t window;   // history IDs the penalty sees; 0: none
} qs_params;

typedef struct qs_sampler qs_sampler;

qs_sampler *qs_open(uint32_t vocab);
void qs_close(qs_sampler *s);

// allowed: a bitmap of vocab bits (NULL: every ID). Returns the drawn ID, or
// -1 when no allowed ID has a finite logit or the parameters are invalid.
int64_t qs_sample(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed,
                  const qs_params *p, const uint32_t *history, size_t history_count,
                  uint64_t *rng);

// Stream draws use an additive presence penalty on previously emitted IDs and a
// repetition penalty on IDs in the prompt or the reply: a seen ID's logit is
// divided by it once, or multiplied when negative, before the presence penalty.
// A request resets the RNG and seen set. Record the ID after the emit callback.
int qs_begin(qs_sampler **slot, uint32_t vocab, const qd_engine_sampling *options,
             const uint32_t *prompt, uint32_t prompt_count);
int64_t qs_draw(qs_sampler *s, const uint16_t *logits, const uint32_t *allowed);
void qs_record(qs_sampler *s, uint32_t id);
// The largest of the allowed logits (ties: lowest ID), or vocab for none.
uint32_t qs_best(const uint16_t *logits, uint32_t vocab, const uint32_t *allowed);
// Holds a pick to a request's constraint (NULL for none): id, as picked from
// this row, where it may come next, else another pick among the IDs that may.
// The largest logit also is the largest of fewer IDs, and a drawn ID keeps its
// probability among them, so the check changes no pick that needs no change.
// s is the sampler that drew id, or NULL for a greedy pick. Returns vocab or
// more when there is no pick.
uint32_t qs_hold(const qd_constraint *c, uint32_t id, const uint16_t *logits,
                 uint32_t vocab, qs_sampler *s);
uint64_t qs_rng(const qs_sampler *s);
int qs_restore(qs_sampler **slot, uint32_t vocab, const qd_engine_sampling *options,
               uint64_t rng, const uint32_t *ids, uint32_t prompt_count,
               uint32_t generated); // ids: the prompt, then the reply so far

// SplitMix64 uniform in [0, 1) (53 bits).
double qs_uniform(uint64_t *rng);

#endif
