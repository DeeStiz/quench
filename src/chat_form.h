// What a request asks of the form of its reply: response_format, tool_choice,
// parallel_tool_calls and strict functions (docs/server-api.md).
#ifndef QUENCH_CHAT_FORM_H
#define QUENCH_CHAT_FORM_H

#include "chat.h"
#include "chat_guard.h"

// Checks the fields and compiles the schemas, before the request queues. 0, or
// -1 with a message for a 400 and the field it is about.
int qc_form_error(const json_t *body, const char **param, char *error, size_t size);

// With out == NULL only check the opt-in. Otherwise return an owned copy
// for rendering or set *out to NULL to keep the original messages. Returns
// -1 for a request error or -2 for an allocation failure.
int qc_schema_prompt(const json_t *body, json_t **out, char *error, size_t size);

// What holds the reply to a request that passed qc_form_error, or NULL if it
// leaves the form open. tools are those the model is shown. *vocab keeps the
// tokenizer's vocabulary for the next request: start with NULL, and free it
// with the tokenizer. Returns -1 with a message for a 400 when this model
// cannot be held to it.
int qc_form_guard(const json_t *body, const json_t *tools, const qt_tokenizer *t,
                  int in_reasoning, qg_vocab **vocab, qc_guard **guard, char *error,
                  size_t size);

#endif
