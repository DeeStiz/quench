// Shared request, prefill, verification and pause/resume loop for adapters
// that run whole rows. Adapters own the graph and supply only the operations
// that differ between models. See qd_rows_policy below.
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
// Optional custom submission hook (for split SSD-expert graphs).
typedef int (*qd_rows_submit)(void *context, const qd_op *ops, uint32_t count, uint32_t rows);

typedef struct {
  qd_engine_options options;
  void *graph;
  qd_rows_build build;
  qd_rows_submit run_ops;
  void *run_context;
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

// A verify block contains one pending ID followed by drafts. A plain
// adapter leaves verify_rows zero and runs synchronous, single-row steps.
enum { QD_ROWS_MAX_VERIFY = 16 };
typedef struct {
  const char *name;
  const uint64_t *scratch_bytes;
  uint32_t verify_rows;
  void *context;
  // Optional. Reduce the number of copies for the current position.
  uint32_t (*limit_copies)(void *context, uint32_t start, uint32_t drafts);
  // When copies miss, write at most 'most' proposals, returning their count
  // or -1. Such a draft uses the graph buffers, so don't encode a step early.
  int (*propose)(void *context, uint32_t anchor, uint32_t most, uint32_t *out, int sample);
  // Commit the consumed prefix of a verified block to recurrent state.
  // Position-indexed graphs need only the shared cursor update.
  int (*commit)(void *context, uint32_t rows);
  void (*observe)(uint32_t drafts, uint32_t accepted); // optional calibration
  // Optional graph input, installed only during prefill.
  const struct qv_prompt **vision;
  uint32_t image_token, hidden;
  const char *pick_error;
} qd_rows_policy;

double qd_rows_now(void);
// Write the message and return -1.
int qd_rows_fail(char *error, size_t size, const char *format, ...);

int qd_rows_run(qd_rows *e, const uint32_t *ids, uint32_t rows, qd_rows_output output);
// Run one row. With more, the row after it is encoded meanwhile.
int qd_rows_step(qd_rows *e, uint32_t id, int more, qd_step_pipeline *p);

// A fresh request or a resumed stream. out, when set, receives picked IDs
// before the client's emit callback can replace them.
int qd_rows_request(qd_rows *e, const qd_rows_policy *policy, const qd_engine_request *q,
                    uint32_t *out, qd_engine_result *r);

#endif
