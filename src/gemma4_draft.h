// Google's draft model for Gemma 4 (Gemma4AssistantForCausalLM): a checked
// configuration, its tensors and the graph of a run of draft steps. Pure C, so
// the planner and tests use it without Metal; src/gemma4_draft_run.h loads it.
//
// It is four small Gemma blocks without keys and values of their own. Each
// block queries the cache of the target's last layer of its kind (sliding or
// full) that has one, so the draft keeps no state. A step takes the target's
// embedding of the last token beside a target-wide hidden row, and leaves the
// next token and the next hidden row. The first hidden row is the target's
// normalized output for the position before that token. Every step of a run asks
// from the position of the first token, since the cache ends there.
#ifndef QUENCH_GEMMA4_DRAFT_H
#define QUENCH_GEMMA4_DRAFT_H

#include "checkpoint.h"
#include "gemma4_config.h"

#include <stddef.h>
#include <stdint.h>

enum {
  GEMMA4_DRAFT_LAYERS = 4,
  // Matrices run as MLX affine in this format, whatever the file has.
  GEMMA4_DRAFT_BITS = 8,
  GEMMA4_DRAFT_GROUP = 64,
  GEMMA4_DRAFT_SPAN = 4096, // logits that one threadgroup reduces
  GEMMA4_DRAFT_OPS = 64,    // at most, per step
};

// The buffers of a run, in the order of gemma4_draft_sizes.
enum {
  G4D_TOKEN,   // the last token, which each step replaces
  G4D_PICKS,   // per step: the token and the F32 probability the draft gives it
  G4D_TAP,     // the target's residual row
  G4D_WIDE,    // a target-wide row: normalized, or the next hidden row
  G4D_PAIR,    // the input of a step: embedding, then hidden row
  G4D_X,       // the residual row, and what the next norm needs of it
  G4D_SCALED,
  G4D_SQUARES,
  G4D_UPDATE,
  G4D_UPDATE_SQUARES,
  G4D_Q,
  G4D_QUERY,
  G4D_CONTEXT,
  G4D_ACT,
  G4D_LOGITS,
  G4D_SPANS,
  G4D_BUFFERS
};

typedef struct {
  qd_matrix q, o, gate, up, down;
  uint32_t input, q_norm, post, pre_ff, post_ff, scalar;
  uint8_t full;
} gemma4_draft_layer;

typedef struct {
  uint32_t hidden, ff, heads, target, vocab; // target: the width of the model it drafts for
  int packed; // the checkpoint index already has the matrices as MLX affine (GGUF)
  float eps;
  uint32_t gpu_cores; // 0: reference 40-core M5 Max split-K budget
  qd_matrix table, pre, post;
  uint32_t norm;
  gemma4_draft_layer layer[GEMMA4_DRAFT_LAYERS];
  uint32_t buffer[G4D_BUFFERS];
} gemma4_draft;

// Whether a config.json is of such a draft, and the width of its target.
struct json_t;
int gemma4_is_draft(const struct json_t *config, uint32_t *target);

// The draft model in a folder: Google's model.safetensors in BF16, or a GGUF
// file, also beside an image projector as in a companions folder. Checks it and
// that it belongs to the target. NULL with the reason.
qd_checkpoint *gemma4_draft_open(const char *directory, const gemma4_config *target,
                                 gemma4_draft *d, char *error, size_t size);

// The tensors to bind from the file. The matrices of a safetensors file aren't
// among them: gemma4_draft_matrices visits all, to be packed.
int (*gemma4_draft_keep(const gemma4_draft *d))(const char *name);
int gemma4_draft_matrices(gemma4_draft *d,
                          int (*f)(void *, qd_matrix *, const char *name, uint32_t rows,
                                   uint32_t columns),
                          void *context);
// Fill the handles of what was bound.
int gemma4_draft_bind(gemma4_draft *d, uint32_t (*handle)(void *, const char *), void *context,
                      char *error, size_t size);
void gemma4_draft_sizes(const gemma4_draft *d, uint32_t steps, size_t bytes[G4D_BUFFERS]);

int gemma4_draft_register(void);
const qd_signature *gemma4_draft_signatures(uint32_t *count);

// steps draft steps for the token at pos, which is in G4D_TOKEN. The target's
// cache holds the positions before it, and row `row` of tap its residual at the
// last of them. parts: records for one row of the target (gemma4_step_part_bytes).
void gemma4_draft_build(qd_graph *g, const gemma4_draft *d, const gemma4_config *c,
                        const gemma4_roles *r, uint32_t tap, uint32_t row, uint32_t parts,
                        uint32_t pos, uint32_t steps);

// ---- How many tokens to draft ----

// In plain decode steps: one draft step, each token that a verify step checks,
// and what drafting adds to a step besides.
typedef struct {
  float draft, row, fixed;
} gemma4_draft_costs;
// For a target of this width; step_kernels: its decode steps run on src/gemma4_step.c.
gemma4_draft_costs gemma4_draft_cost(uint32_t target, int step_kernels);
// Whether `quench serve` drafts with it unasked: only where it was clearly faster
// and slowed no prompt we timed.
int gemma4_draft_by_default(uint32_t target, int gguf);

// Of one request. It only counts tokens, so a request repeats exactly.
typedef struct {
  float hits, tries; // recent draft tokens that were accepted, and that were decided
  uint32_t rest;     // plain steps to go before the next try
} gemma4_draft_pace;
void gemma4_draft_begin(gemma4_draft_pace *p);
// Tokens to draft now, up to max; 0 to take a plain step.
uint32_t gemma4_draft_count(gemma4_draft_pace *p, gemma4_draft_costs c, uint32_t max);
// How many of the drafted ones to check, from the draft's confidence in each.
uint32_t gemma4_draft_check(gemma4_draft_costs c, const float *confidence, uint32_t drafted);
// What became of them. A run of which none was worth checking counts as one miss.
void gemma4_draft_observe(gemma4_draft_pace *p, uint32_t checked, uint32_t accepted);

#endif
