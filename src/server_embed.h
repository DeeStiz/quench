// Embeddings are an opt-in server lane. LiteRT-LM stays in the dylib.
#ifndef QUENCH_SERVER_EMBED_H
#define QUENCH_SERVER_EMBED_H

#include "embed.h"

#include <jansson.h>
#include <pthread.h>

typedef struct {
  void *handle;
  qe_engine *engine;
  typeof(qe_close) *close;
  typeof(qe_embed) *embed;
  pthread_mutex_t lock;
} qe_lane;

int qe_lane_open(qe_lane *lane, const char *library, const char *program,
                 const char *model, char *error, size_t capacity);
void qe_lane_close(qe_lane *lane);
json_t *qe_model_info(const char *name);
json_t *qe_request(qe_lane *lane, const char *name, const char *body,
                   size_t length, int *status, const char **message);

#endif
