// Optional, separately linked LiteRT-LM C API backend for Apple Core AI.
#include "embed.h"
#include "lane_abi.h"

QUENCH_EXPORT_LANE_ABI(QD_LANE_PLUGIN_EMBED, "embed", int)

#include <CLiteRTLM/embedding_engine.h>
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct qe_engine {
  LiteRtLmEmbeddingEngine *model;
  LiteRtLmEmbeddingOptions *options;
};

// The error belongs to this thread and is only defined for a failed call.
// Preserve it before cleanup can make another call into LiteRT.
#define CHECK(expr)                                                          \
  do {                                                                       \
    status = (expr);                                                         \
    if (status != kLiteRtLmStatusOk) {                                         \
      const char *message = litert_lm_get_last_error_message();                \
      snprintf(error, capacity, "LiteRT-LM (%d): %s", (int)status,             \
               message ? message : "unknown error");                         \
      goto fail;                                                             \
    }                                                                        \
  } while (0)

void qe_close(qe_engine *e) {
  if (!e)
    return;
  litert_lm_embedding_options_delete(e->options);
  litert_lm_embedding_engine_delete(e->model);
  free(e);
}

qe_engine *qe_open(const char *model, const char *dispatch_dir, const char *cache,
                   const char *unit, char *error, size_t capacity) {
  LiteRtLmEmbeddingEngineSettings *s = NULL;
  LiteRtLmStatusCode status;
  qe_engine *e = calloc(1, sizeof *e);
  if (!e) {
    snprintf(error, capacity, "embedding engine allocation failed");
    return NULL;
  }
  int major, minor, patch;
  CHECK(litert_lm_get_api_version(&major, &minor, &patch));
  if (major != LITERT_LM_C_API_VERSION_MAJOR || minor < LITERT_LM_C_API_VERSION_MINOR) {
    snprintf(error, capacity, "incompatible LiteRT-LM C API %d.%d.%d", major, minor, patch);
    goto fail;
  }
  char dir[PATH_MAX];
  if (!dispatch_dir) {
    // The pinned dispatch library lives next to this lane, under litert/.
    Dl_info info;
    char *slash;
    if (!dladdr((const void *)&qe_open, &info) || !info.dli_fname ||
        !realpath(info.dli_fname, dir) || !(slash = strrchr(dir, '/')) ||
        (size_t)(slash - dir) + sizeof("/litert") > sizeof dir) {
      snprintf(error, capacity, "cannot locate Core AI dispatch directory");
      goto fail;
    }
    memcpy(slash, "/litert", sizeof("/litert"));
    dispatch_dir = dir;
  }
  CHECK(litert_lm_embedding_engine_settings_create(model, "npu", NULL, NULL, &s));
  CHECK(litert_lm_embedding_engine_settings_set_litert_dispatch_lib_dir(s, dispatch_dir));
  CHECK(litert_lm_embedding_engine_settings_set_apple_coreai_compute_unit(s, unit));
  if (cache && *cache)
    CHECK(litert_lm_embedding_engine_settings_set_cache_dir(s, cache));
  CHECK(litert_lm_embedding_engine_create(s, &e->model));
  CHECK(litert_lm_embedding_options_create(&e->options));
  CHECK(litert_lm_embedding_options_set_normalize(e->options, true));
  CHECK(litert_lm_embedding_options_set_input_overflow_strategy(
      e->options, kLiteRtLmInputOverflowStrategyError));
  litert_lm_embedding_engine_settings_delete(s);
  return e;
fail:
  litert_lm_embedding_engine_settings_delete(s);
  qe_close(e);
  return NULL;
}

int qe_embed(qe_engine *e, const char *text, int dimensions,
             float *embedding, char *error, size_t capacity) {
  if (!text || !*text || (dimensions != 128 && dimensions != 256 &&
                           dimensions != 512 && dimensions != QE_DIMENSIONS)) {
    snprintf(error, capacity, "expected nonempty text and 128, 256, 512 or 768 dimensions");
    return 1;
  }
  LiteRtLmInputData *input = NULL;
  LiteRtLmEmbeddingResponse *response = NULL;
  LiteRtLmStatusCode status;
  int rc = -1;
  CHECK(litert_lm_embedding_options_set_output_size(e->options, dimensions));
  CHECK(litert_lm_input_data_create(kLiteRtLmInputDataTypeText, text, strlen(text), &input));
  const LiteRtLmInputData *inputs[] = {input};
  CHECK(litert_lm_embedding_engine_compute_embedding(e->model, inputs, 1, e->options, &response));
  size_t size;
  const float *values;
  CHECK(litert_lm_embedding_response_get_size(response, &size));
  CHECK(litert_lm_embedding_response_get_values(response, &values));
  if (size != (size_t)dimensions || !values) {
    snprintf(error, capacity, "unexpected embedding length %zu", size);
    goto fail;
  }
  double norm = 0;
  for (size_t i = 0; i < size; ++i)
    norm += (double)values[i] * values[i];
  if (!isfinite(norm) || fabs(norm - 1) > 0.001) {
    snprintf(error, capacity, "invalid normalized embedding");
    goto fail;
  }
  memcpy(embedding, values, size * sizeof(*values));
  rc = 0;
fail:
  litert_lm_embedding_response_delete(response);
  litert_lm_input_data_delete(input);
  return status == kLiteRtLmStatusInvalidArgument ? 1 : rc;
}
