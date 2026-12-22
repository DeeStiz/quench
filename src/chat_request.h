// Model-independent validation and content stop matching for chat completions.
#ifndef QUENCH_CHAT_REQUEST_H
#define QUENCH_CHAT_REQUEST_H
#include <jansson.h>
#include <stdint.h>

enum { QC_MAX_STOPS = 4 };

typedef struct {
  const char *text;
  uint32_t len, matched;
  uint32_t *prefix;
} qc_pattern;

typedef struct {
  qc_pattern patterns[QC_MAX_STOPS];
  uint32_t count;
  const char *held;
  size_t held_len;
  const char *sequence; // matched stop string borrowed from the request, else NULL
} qc_stops;

typedef void (*qc_output)(void *context, const char *text, size_t len);

// Returns a request error before switching models or rendering the prompt.
const char *qc_request_error(const json_t *body);

// Returns an error for a form of reply that nothing here enforces, and the
// field that asks for it.
const char *qc_form_error(const json_t *body, const char **param);

// Recognize OpenCode v2 title and checkpoint envelopes. A match only
// affects the order of requests when the server opts in.
int qc_opencode_background(const json_t *body);

// After qc_request_error succeeds, clamp the requested completion budget
// to the advertised context length. Zero means the prompt fills the context.
uint32_t qc_completion_limit(const json_t *body, uint32_t capacity,
                             uint32_t prompt);

// stop must have passed qc_request_error. Strings belong to the request.
// Only content goes through the matcher. Flush before a change of channel.
int qc_stops_init(qc_stops *s, const json_t *stop);
void qc_stops_free(qc_stops *s);
void qc_stops_push(qc_stops *s, const char *text, size_t len,
                   qc_output emit, void *context);
void qc_stops_flush(qc_stops *s, qc_output emit, void *context);

#endif
