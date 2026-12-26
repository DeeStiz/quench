// What the engines that run whole rows share (src/decoder.c, src/lfm3.c): forward
// passes with the next row encoded early, prefill, and pausing and resuming a
// reply. A rejected draft row needs no undo: the next block starts at an earlier
// position. Conversations are kept by the shared store (conversation_park.h).
//
// An engine embeds a qd_rows, fills it in when it opens, and keeps its own graph,
// weights and decode loop.
#ifndef QUENCH_ROW_ENGINE_H
#define QUENCH_ROW_ENGINE_H

#include "copy_draft.h"
#include "engine.h"
#include "graph_cache.h"
#include "logit_sampler.h"
#include "conversation_park.h"
#include "turn_state.h"

#include <stddef.h>
#include <stdint.h>

// What a forward pass leaves behind. The values are the graph builders' own.
typedef enum {
  QD_ROWS_STATE,  // only the caches
  QD_ROWS_LAST,   // also the last row's logits and greedy ID
  QD_ROWS_VERIFY, // every row's
} qd_rows_output;

// Record the ops of rows starting at start.
typedef int (*qd_rows_build)(void *graph, uint32_t start, uint32_t rows, int output,
                             qd_op *ops, uint32_t *count);

typedef struct {
  qd_engine_options options;
  void *graph;
  qd_rows_build build;
  char *error; // the graph's
  size_t error_size;
  uint32_t arch, vocab;
  uint32_t io_ids, logits, token, row_tokens; // stage buffers
  qs_sampler *sampler;
  int failed;
  int reusing; // the current request tracks the live conversation
  double bind_s, prewarm_s, gpu_seconds;
  uint32_t pos;
  qd_park_store park;
  qd_copier copier;
  uint32_t *history; // prompt and output IDs of the current request
  qd_op *ops;
  qd_graph_cache cache;
  double *chunk_s;
} qd_rows;

// The next single-row step, encoded while the current one runs.
typedef struct {
  int ready;
  uint32_t slot, pos, next_slot;
  qd_graph_variant *variant;
} qd_rows_pipeline;

typedef struct {
  const qd_engine_request *q;
  qd_engine_result *r;
  uint32_t *out; // receives the emitted IDs when set
  uint32_t prompt, max_tokens;
  const uint32_t *stops;
  uint32_t stop_count;
  const qd_engine_sampling *sampling; // NULL: greedy
  int copies;
  double start, gpu_base;
} qd_rows_job;

double qd_rows_now(void);
// Write the message and return -1.
int qd_rows_fail(char *error, size_t size, const char *format, ...);

int qd_rows_run(qd_rows *e, const uint32_t *ids, uint32_t rows, qd_rows_output output);
// Run one row. With more, the row after it is encoded meanwhile.
int qd_rows_step(qd_rows *e, uint32_t id, int more, qd_rows_pipeline *p);
void qd_rows_discard(qd_rows_pipeline *p);

void qd_rows_begin(qd_rows *e, qd_engine_result *r);
int qd_rows_check(qd_rows *e, const qd_engine_request *q);
// Set up the job, sampler and history of a checked request. The engine counts
// as failed until the caller clears e->failed.
int qd_rows_start(qd_rows *e, const qd_engine_request *q, uint32_t *out, qd_engine_result *r,
                  qd_rows_job *j);
// Prefill what the reused state does not cover. 1 when the request's progress
// callback cancels at a chunk boundary.
int qd_rows_prefill(qd_rows *e, const qd_engine_request *q, qd_engine_result *r);
// The ID after the logits in `row`: a seeded draw, or the greedy ID, held to
// the request's constraint. -1 when there is none.
int64_t qd_rows_pick(qd_rows *e, const qd_rows_job *j, int verified, uint32_t row);
// Suspend the turn after n emitted IDs, the last of them not yet consumed.
// 1 when suspended, 0 to go on, -1 on error.
int qd_rows_pause(qd_rows *e, const qd_rows_job *j, uint32_t n, double gpu_s);
// Check q->resume_turn, restore it and set up its job, as qd_rows_start does.
int qd_rows_resume(qd_rows *e, const qd_engine_request *q, qd_engine_result *r, qd_rows_job *j);

#endif
