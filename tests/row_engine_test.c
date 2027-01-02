// Run actual row requests with a deterministic CPU graph: each row predicts
// its input plus one. Only stage buffers and command submission are mocked.
#include "../src/row_engine.h"
#include "../src/stage_device.h"
#include "../src/vision.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { VOCAB = 16, CAP = 64, INPUT = 1, LOGITS, TOKEN, PICKS };
static uint32_t input[CAP], token, picks[QD_ROWS_MAX_VERIFY], committed, width;
static uint16_t logits[QD_ROWS_MAX_VERIFY][VOCAB];
static int encoded;

void *stage_data(unsigned handle) {
  switch (handle) {
  case INPUT: return input;
  case LOGITS: return logits;
  case TOKEN: return &token;
  case PICKS: return picks;
  default: assert(0); return NULL;
  }
}
int stage_profiling(void) { return 0; }
uint32_t qd_graph_cache_count(const qd_graph_cache *c) { (void)c; return 0; }
int qd_graph_cache_run(qd_graph_cache *c, const qd_op *ops, uint32_t count,
                       double *gpu, char *error, size_t size) {
  (void)c, (void)ops, (void)count, (void)gpu, (void)error, (void)size;
  return 0;
}
void qd_step_discard(qd_step_pipeline *p) { p->ready = 0; }
int qd_step_run(qd_graph_cache *c, qd_step_pipeline *p, uint32_t pos, int more,
                qd_step_build build, void *engine, qd_op *ops, double *gpu,
                char *error, size_t size) {
  (void)c, (void)p, (void)gpu, (void)error, (void)size;
  uint32_t count;
  encoded += more;
  return build(engine, pos, ops, &count);
}

static int forward(void *ctx, uint32_t start, uint32_t rows, int output,
                   qd_op *ops, uint32_t *count) {
  (void)ctx, (void)start, (void)ops;
  *count = 0;
  if (output == QD_ROWS_STATE)
    return 0;
  if (output == QD_ROWS_VERIFY)
    width = rows;
  else
    token = (input[rows - 1] + 1) % VOCAB;
  for (uint32_t i = 0; i < (output == QD_ROWS_VERIFY ? rows : 1u); ++i) {
    picks[i] = output == QD_ROWS_VERIFY ? (input[i] + 1) % VOCAB : token;
    memset(logits[i], 0, sizeof logits[i]);
    logits[i][picks[i]] = 0x3f80; // BF16 1.0
  }
  return 0;
}

static int commit(void *ctx, uint32_t rows) {
  (void)ctx;
  committed = rows;
  return 0;
}

static int replace(void *ctx, uint32_t *ids, uint32_t count) {
  (void)ctx;
  assert(count == 1);
  if (*ids == 2)
    *ids = 6;
  return 0;
}

static int pause_after_two(void *ctx, uint32_t n) {
  (void)ctx;
  return n >= 2;
}

static int propose(void *ctx, uint32_t id, uint32_t most, uint32_t *out, int sample) {
  (void)ctx;
  assert(!sample && most <= 3);
  for (uint32_t i = 0; i < most; ++i)
    out[i] = id + i + 1;
  return (int)most;
}

static uint32_t shorten(void *ctx, uint32_t start, uint32_t drafts) {
  (void)ctx;
  assert(start == 6 && drafts == 3);
  return 1;
}

static int accept(void *ctx, uint32_t id) {
  (void)ctx;
  return id == 5;
}

static const uint32_t *mask(void *ctx, uint32_t vocab) {
  (void)ctx;
  assert(vocab == VOCAB);
  static const uint32_t bits = 1u << 5;
  return &bits;
}

static int cancel(void *ctx, uint32_t done, uint32_t total) {
  const qv_prompt **vision = ctx;
  assert(*vision && done == 2 && total == 6);
  return 1;
}

int main(void) {
  uint32_t history[CAP], out[CAP], prompt[] = {1, 2, 3, 4, 5, 0}, stop = 3;
  double chunks[CAP];
  char error[128];
  uint64_t scratch = 42;
  qd_rows e = {.options = {.capacity = CAP, .chunk = CAP}, .vocab = VOCAB,
               .io_ids = INPUT, .logits = LOGITS, .token = TOKEN, .row_tokens = PICKS,
               .history = history, .chunk_s = chunks, .build = forward,
               .error = error, .error_size = sizeof error, .copier = {.gram = 1, .limit = 7}};
  qd_park_layout layout = {.vocab = VOCAB, .capacity = CAP, .logits = LOGITS, .token = TOKEN};
  qd_park_init(&e.park, &layout, 0, 0);
  qd_rows_policy policy = {.verify_rows = 4, .commit = commit, .scratch_bytes = &scratch};
  qd_engine_request q = {.ids = prompt, .count = 6, .max_tokens = 9,
                         .stops = &stop, .stop_count = 1};
  qd_engine_result r;
  // The copy limit exceeds this graph's width. A stop on an accepted
  // draft must commit only the consumed prefix and retain that row's scores.
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(width == 4 && committed == 2 && e.pos == 8 && token == 3);
  assert(logits[0][3] == 0x3f80 && logits[0][2] == 0);
  assert(r.generated == 3 && out[0] == 1 && out[1] == 2 && out[2] == 3);
  assert(r.copy[0] == 1 && r.copy[1] == 3 && r.copy[2] == 2 && r.scratch_bytes == 42);

  policy.limit_copies = shorten;
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(width == 2 && r.copy[1] == 1 && r.copy[2] == 1);
  policy.limit_copies = NULL;

  // Replacement rejects a matching copy. Resume must feed the replacement
  // once, with the original stop IDs and no stale speculative rows.
  qd_turn_state *ts = NULL;
  q.emit = replace;
  q.preempt_check = pause_after_two;
  q.turn_out = &ts;
  stop = 7;
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(ts && ts->pending_id == 6 && ts->pos == 7 && ts->generated == 2);
  assert(committed == 1 && out[1] == 2 && history[7] == 6 && r.copy[2] == 0);
  qd_engine_request resume = {.resume_turn = ts};
  assert(!qd_rows_request(&e, &policy, &resume, NULL, &r));
  assert(r.generated == 3 && token == 7 && e.pos == 8 && r.copy[1] == 3);
  qd_turn_state_free(ts);

  // Draft model fallback counts as verification but never as copied IDs.
  e.copier.gram = 0;
  policy.propose = propose;
  q = (qd_engine_request){.ids = prompt, .count = 6, .max_tokens = 6};
  encoded = 0;
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(r.mtp[0] == 3 && r.mtp[1] == 3 && !r.copy[0] && !r.copy[2]);
  assert(out[5] == 6 && !encoded && e.pos == 11);
  policy = (qd_rows_policy){.scratch_bytes = &scratch};
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(!r.mtp[2] && !encoded && r.generated == 6 && out[5] == 6);

  // Constrained picks use the same path even without a verifier.
  qd_constraint constraint = {.accept = accept, .mask = mask};
  q.constraint = &constraint;
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(out[0] == 5 && out[5] == 5 && history[6] == 5);

  // A cancelled image prefill releases the borrowed input. A text request
  // can start immediately, without resetting the engine.
  uint16_t feature = 0;
  qv_prompt image = {.count = 1, .dim = 1, .pad = 1,
                     .images = {{.height = 1, .width = 1, .features = &feature}}};
  const qv_prompt *bound = NULL;
  policy.vision = &bound;
  policy.hidden = policy.image_token = 1;
  e.options.chunk = 2;
  q = (qd_engine_request){.ids = prompt, .count = 6, .max_tokens = 2, .vision = &image,
                          .prefill_progress = cancel, .context = &bound};
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(!bound && !e.failed && r.chunks == 1 && !r.generated);
  q.vision = NULL;
  q.prefill_progress = NULL;
  assert(!qd_rows_request(&e, &policy, &q, out, &r));
  assert(!bound && r.chunks == 3 && r.generated == 2 && out[1] == 2);
  qd_copy_free(&e.copier);
  qd_park_free(&e.park);
  puts("row engine: ok");
}
