// Text-only /v1/embeddings. Each input is one vector, including in a batch.
// Never submit a chat turn, evict a KV cache or load a path from a request.
#include "lane_abi.h"
#include "server_embed.h"
#include "server_media.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_BATCH = 32, MAX_INPUT_BYTES = 32768, MAX_BODY_BYTES = 262144 };

int qe_lane_open(qe_lane *lane, const char *library, const char *program,
                 const char *model, char *error, size_t capacity) {
  void *h = qm_dlopen_sibling(library, program, "quench_embed_lane.dylib",
                              "build/quench_embed_lane.dylib", error, capacity);
  if (!h)
    return -1;
  qd_lane_abi_fn abi_fn = (qd_lane_abi_fn)dlsym(h, "quench_lane_abi");
  const qd_lane_abi_info *abi = abi_fn ? abi_fn() : NULL;
  // The embedding lane exports plain functions, so its ABI struct is `int`.
  if (!abi || abi->abi_version != QUENCH_LANE_ABI_VERSION ||
      abi->kind != QD_LANE_PLUGIN_EMBED || abi->struct_bytes != sizeof(int)) {
    snprintf(error, capacity,
             "embedding lane ABI mismatch (got v%u kind %u size %u, expected v%u "
             "kind %u size %zu); rebuild quench_embed_lane.dylib",
             abi ? abi->abi_version : 0u, abi ? abi->kind : 0u,
             abi ? abi->struct_bytes : 0u, QUENCH_LANE_ABI_VERSION,
             (uint32_t)QD_LANE_PLUGIN_EMBED, sizeof(int));
    dlclose(h);
    return QD_LANE_ABI_MISMATCH;
  }
  typeof(qe_open) *open_model = dlsym(h, "qe_open");
  lane->close = dlsym(h, "qe_close");
  lane->embed = dlsym(h, "qe_embed");
  if (!open_model || !lane->close || !lane->embed) {
    snprintf(error, capacity, "missing embedding lane symbols");
    dlclose(h);
    return -1;
  }
  if (pthread_mutex_init(&lane->lock, NULL)) {
    snprintf(error, capacity, "cannot initialize embedding lane");
    dlclose(h);
    return -1;
  }
  lane->engine = open_model(model, NULL, getenv("QUENCH_COREAI_CACHE"),
                            "neural_engine", error, capacity);
  if (!lane->engine) {
    pthread_mutex_destroy(&lane->lock);
    dlclose(h);
    return -1;
  }
  lane->handle = h;
  return 0;
}

void qe_lane_close(qe_lane *lane) {
  if (!lane->engine)
    return;
  lane->close(lane->engine);
  pthread_mutex_destroy(&lane->lock);
  dlclose(lane->handle);
  lane->engine = NULL;
}

json_t *qe_model_info(const char *name) {
  json_t *meta = json_pack("{s:s,s:s,s:s,s:s,s:[s],s:b,s:i}",
                           "architecture", "EmbeddingGemma2", "lane", "embedding",
                           "backend", "litert-lm-coreai", "preferred_device", "neural_engine",
                           "capabilities", "embeddings", "active", 1,
                           "dimensions", QE_DIMENSIONS);
  return json_pack("{s:s,s:s,s:i,s:s,s:o}", "id", name, "object", "model",
                   "created", 0, "owned_by", "quench", "quench", meta);
}

static json_t *encode_vector(const float *values, int n, int base64) {
  if (base64) {
    // The Apple Silicon lane returns little-endian IEEE-754 float32.
    char *encoded = qm_base64_encode((const uint8_t *)values, (size_t)n * sizeof *values);
    if (!encoded)
      return NULL;
    json_t *value = json_string_nocheck(encoded);
    free(encoded);
    return value;
  }
  json_t *array = json_array();
  for (int j = 0; j < n; ++j)
    if (json_array_append_new(array, json_real(values[j]))) {
      json_decref(array);
      return NULL;
    }
  return array;
}

static json_t *run(qe_lane *lane, const char *name, json_t *body,
                   int *status, const char **message) {
  const char *model = json_string_value(json_object_get(body, "model"));
  if (!model || !*model) {
    *message = "expected an embedding model ID";
    return NULL;
  }
  if (strcmp(model, name)) {
    *status = 404;
    *message = "embedding model not found";
    return NULL;
  }
  json_t *dim = json_object_get(body, "dimensions");
  json_int_t n = dim ? json_integer_value(dim) : QE_DIMENSIONS;
  if (n != 128 && n != 256 && n != 512 && n != QE_DIMENSIONS) {
    *message = "dimensions must be 128, 256, 512 or 768";
    return NULL;
  }
  json_t *encoding = json_object_get(body, "encoding_format");
  const char *format = encoding ? json_string_value(encoding) : "float";
  if (!format || (strcmp(format, "float") && strcmp(format, "base64"))) {
    *message = "encoding_format must be float or base64";
    return NULL;
  }
  json_t *input = json_object_get(body, "input");
  size_t count = json_is_string(input) ? 1 : json_array_size(input);
  if (!count || count > MAX_BATCH) {
    *message = "input must be text or an array of 1 to 32 strings";
    return NULL;
  }
  const char *texts[MAX_BATCH];
  for (size_t i = 0; i < count; ++i) {
    json_t *item = json_is_string(input) ? input : json_array_get(input, i);
    size_t size = json_string_length(item);
    if (!size || size > MAX_INPUT_BYTES) {
      *message = "each input must be 1 to 32768 UTF-8 bytes";
      return NULL;
    }
    texts[i] = json_string_value(item);
  }
  // Bound work on the separate, non-thread-safe embedding handle. Waiting
  // callers must not consume the connection threads needed by chat.
  if (pthread_mutex_trylock(&lane->lock)) {
    *status = 429;
    *message = "embedding lane busy";
    return NULL;
  }
  *status = 500;
  *message = "embedding failed";
  json_t *data = json_array();
  for (size_t i = 0; i < count; ++i) {
    float output[QE_DIMENSIONS];
    char error[512];
    int rc = lane->embed(lane->engine, texts[i], (int)n, output, error, sizeof error);
    if (rc) {
      if (rc > 0) {
        *status = 400;
        *message = "input exceeds the encoder limit or is invalid";
      }
      goto fail;
    }
    json_t *vector = encode_vector(output, (int)n, !strcmp(format, "base64"));
    if (!vector || json_array_append_new(data, json_pack("{s:s,s:i,s:o}", "object", "embedding",
                                                         "index", (int)i, "embedding", vector)))
      goto fail;
  }
  pthread_mutex_unlock(&lane->lock);
  // The LiteRT embedding API supplies no token counts.
  json_t *result = json_pack("{s:s,s:s,s:o}", "object", "list", "model", name, "data", data);
  if (result)
    *status = 200;
  return result;
fail:
  pthread_mutex_unlock(&lane->lock);
  json_decref(data);
  return NULL;
}

json_t *qe_request(qe_lane *lane, const char *name, const char *body,
                   size_t length, int *status, const char **message) {
  if (!lane->engine) {
    *status = 404;
    *message = "no embedding model configured";
    return NULL;
  }
  *status = 400;
  if (length > MAX_BODY_BYTES) {
    *message = "embedding request exceeds 256 KiB";
    return NULL;
  }
  json_t *obj = json_loadb(body ? body : "", length, JSON_REJECT_DUPLICATES, NULL);
  json_t *result = run(lane, name, obj, status, message);
  json_decref(obj);
  return result;
}
