// NVIDIA Nemotron Decision is a bidirectional classifier, separate from chat.
#ifndef QUENCH_DECISION_H
#define QUENCH_DECISION_H
#include <jansson.h>

enum { DECISION_CONTEXT = 4096 };
typedef struct decision decision;
int decision_is_checkpoint(const char *dir);
decision *decision_open(const char *dir, char *error, size_t size);
void decision_close(decision *d);
// Caller serializes reads. Returns an owned System One response or NULL.
json_t *decision_read(decision *d, json_t *request, int *status, char *error, size_t size);
#endif
