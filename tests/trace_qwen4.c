// Test-only access to the same prepared Qwen4 engine as quench-generate.
#include "../src/engine.c"

void trace_reset(void);
int trace_views(qd_model *m, int decode, const uint16_t **views);
typedef int (*record_step)(uint32_t index, uint32_t greedy, const uint16_t *const *views);

int trace_qwen4(const char *model, const char *library, uint32_t chunk, int nvfp4,
                const uint32_t *ids, uint32_t count, const uint32_t *feed,
                uint32_t tokens, record_step record) {
  if (!ids || !feed || !record || !qd_request_fits(LIMIT, count, tokens))
    return -1;
  for (uint32_t i = 0; i < tokens; ++i)
    if (feed[i] >= VOCAB_IDS)
      return -1;
  qd_engine_options options = {.chunk = chunk, .capacity = count + tokens - 1,
                              .prewarm = 1, .overlap = 1, .kv_cache_q4 = nvfp4};
  trace_reset();
  char error[512];
  qd_adapter *a = qwen4_open(model, library, &options, error, sizeof error);
  if (!a) {
    fprintf(stderr, "%s\n", error);
    return -1;
  }

  qwen4_engine *e = (qwen4_engine *)a;
  uint32_t pick;
  qd_engine_result result;
  int status = qwen4_generate(a, ids, count, 1, &pick, &result);
  if (status)
    fprintf(stderr, "trace prefill: %s\n", e->error);
  for (uint32_t i = 0; !status && i < tokens; ++i) {
    // Wait for each submission before handing out views into reusable buffers.
    double seconds;
    const uint16_t *views[42] = {0};
    if ((i && qd_decoder_run(e->decoder, feed[i - 1], 1, &pick, &seconds)) ||
        trace_views(e->model, i != 0, views) || record(i, pick, views)) {
      fprintf(stderr, "trace failed at output %u\n", i);
      status = -1;
    }
  }
  qwen4_close(a);
  return status;
}

int qd_dl_trunk_rows(qd_decoder *d, const uint32_t *tokens, uint32_t rows, int verify, uint32_t *next);
typedef int (*record_rows)(uint32_t index, const uint16_t *logits);

// Verify blocks of rows recorded tokens after the prompt, all kept, and hand
// out each block's logits. feed[0] is the first reply token. plain verifies
// with the older single-row kernels, which sum in another order. seconds
// receives the GPU time of every block but the first.
int trace_qwen4_wide(const char *model, const char *library, uint32_t rows, int plain,
                     const uint32_t *ids, uint32_t count, const uint32_t *feed,
                     uint32_t blocks, record_rows record, double *seconds) {
  if (!ids || !feed || !seconds || rows < 3 || rows > QD_VERIFY_ROWS ||
      !qd_request_fits(LIMIT, count, blocks * rows))
    return -1;
  qd_engine_options options = {.chunk = 2048, .capacity = count + blocks * rows + rows,
                              .overlap = 1, .depth = 2, .batch_verify = 1};
  char error[512], name[32];
  qd_adapter *a = qwen4_open(model, library, &options, error, sizeof error);
  if (!a) {
    fprintf(stderr, "%s\n", error);
    return -1;
  }
  qwen4_engine *e = (qwen4_engine *)a;
  uint32_t pick, next[QD_VERIFY_ROWS], scores;
  qd_engine_result result;
  snprintf(name, sizeof name, "vocab.batch_scores.%u", rows);
  int status = qwen4_generate(a, ids, count, 1, &pick, &result) ||
               qd_binding(e->model, name, &scores);
  if (status)
    fprintf(stderr, "wide trace prefill: %s\n", e->error);
  if (plain)
    qd_model_fast_decode(e->model, 0);
  *seconds = 0;
  for (uint32_t i = 0; !status && i < blocks; ++i) {
    status = qd_dl_trunk_rows(e->decoder, feed + i * rows, rows, 1, next);
    if (i)
      *seconds += stage_gpu_seconds();
    if (status || (record && record(i, stage_data(scores)))) {
      fprintf(stderr, "wide trace failed at block %u: %s\n", i, qd_decoder_error(e->decoder));
      status = -1;
    }
  }
  qwen4_close(a);
  return status ? -1 : 0;
}
