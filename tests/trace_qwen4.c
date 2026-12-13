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
