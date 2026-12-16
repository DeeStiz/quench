// NVIDIA Nemotron Decision is a bidirectional classifier, separate from chat.
#ifndef QUENCH_DECISION_H
#define QUENCH_DECISION_H
#include <jansson.h>

enum { DECISION_CONTEXT = 4096 };
typedef struct decision decision;
int decision_is_checkpoint(const char *dir);
decision *decision_open(const char *dir, char *error, size_t size);
void decision_close(decision *d);
// A NULL library selects Accelerate. The optional server hooks reserve the
// process-wide stage device after request validation and until the last read.
typedef struct {
  const char *metallib;
  void *ctx;
  void (*acquire)(void *ctx, size_t bytes);
  void (*release)(void *ctx, size_t bytes);
} decision_backend;
void decision_metal_unload(decision *d);

// Caller serializes reads. Returns an owned System One response or NULL.
json_t *decision_read(decision *d, json_t *request, const decision_backend *backend,
                      int *status, char *error, size_t size);
#endif
