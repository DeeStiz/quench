// Renders the chat template that comes with a checkpoint: the part of Jinja2
// that chat templates use, with the settings and sandbox rules of transformers'
// apply_chat_template. qj_parse() refuses anything else by name and line, so a
// template that opens either renders as it does there or fails with a reason.
#ifndef QUENCH_JINJA_H
#define QUENCH_JINJA_H

#include <jansson.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

typedef struct qj_template qj_template;

// Reads len bytes of UTF-8. Returns NULL with "line N: reason" in error for a
// template that is malformed or uses something unsupported. The result never
// changes, so several threads can render it at once.
qj_template *qj_parse(const char *source, size_t len, char *error, size_t error_size);
void qj_free(qj_template *t);
// 1 when the template mentions this variable.
int qj_mentions(const qj_template *t, const char *variable);

typedef struct {
  const json_t *data;     // variables that hold other people's text: messages, tools
  const json_t *settings; // the engine's own, such as bos_token, which win; may be NULL
  time_t now;             // the time that strftime_now() shows
} qj_input;

typedef struct {
  char *text; // NUL-terminated
  // For each byte, 1 when it came from data. Such bytes are never part of a
  // control token, whatever they spell. The roles of messages don't count:
  // they are structure, and some templates build their tokens from them.
  uint8_t *from_data;
  size_t len;
} qj_output;

// Returns 0, or -1 with the reason in error. Release the output with
// qj_output_free().
int qj_render(const qj_template *t, const qj_input *in, qj_output *out, char *error,
              size_t error_size);
void qj_output_free(qj_output *out);

#endif
