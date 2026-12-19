// Optional Core AI implementation of EmbeddingGemma 2. All inputs are UTF-8.
// A caller serializes requests on one handle. No LiteRT headers in the server.
#ifndef QUENCH_EMBED_H
#define QUENCH_EMBED_H

#include <stddef.h>

enum { QE_DIMENSIONS = 768 };
typedef struct qe_engine qe_engine;

qe_engine *qe_open(const char *model, const char *dispatch_dir, const char *cache,
                   const char *unit, char *error, size_t capacity);
void qe_close(qe_engine *engine);

// Writes exactly dimensions floats. Returns 0 on success, 1 for invalid
// input and -1 for a runtime failure.
int qe_embed(qe_engine *engine, const char *text, int dimensions,
             float *embedding, char *error, size_t capacity);

#endif
