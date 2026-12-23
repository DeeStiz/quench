// The OpenAI Responses API (/v1/responses), as the Codex CLI uses it, on top
// of the chat request and reply path. Pure C23 without sockets or the engine.
//
// The server keeps no responses, so a client sends the whole conversation each
// time. The model's reasoning travels in the reasoning items: as text, and in
// encrypted_content for clients that send only that field back.
#ifndef QUENCH_API_RESPONSES_H
#define QUENCH_API_RESPONSES_H

#include <jansson.h>
#include <stddef.h>

#include "chat.h"

// What a reply needs to know about its request.
typedef struct qr_request {
  json_t *echo;  // the response object, with the request's fields filled in
  json_t *names; // tool name the model sees -> {"namespace", "name"}
  int encrypted; // include has "reasoning.encrypted_content"
} qr_request;

// Writes the /v1/chat/completions request that asks for the same reply. The
// caller owns *chat and frees request. Returns 0, or -1 with the reason, which
// names the field that is wrong or not supported.
int qr_to_chat_request(const json_t *in, json_t **chat, qr_request *request, char *error,
                       size_t error_size);
void qr_request_free(qr_request *request);

typedef int (*qr_emit)(void *context, const char *data, size_t len);

// One reply. With emit it writes the event stream as the reply arrives, and
// without it only collects the output for qr_finish.
typedef struct {
  const qr_request *request;
  qr_emit emit;
  void *context;
  json_t *output;    // the finished items
  json_t *item;      // the open one, or NULL
  int reasoning;     // the open item is reasoning, not a message
  qc_buf text;       // its text so far
  json_int_t events; // written so far
  int failed;
} qr_reply;

int qr_start(qr_reply *r, const qr_request *request, const char *id, const char *model,
             long created, qr_emit emit, void *context);
int qr_push(qr_reply *r, int reasoning, const char *text, size_t len);
int qr_push_call(qr_reply *r, const char *call_id, const char *name, const char *arguments);
// Closes the reply: finish is the chat finish_reason, and usage (borrowed) the
// chat usage object. Returns the response object, which the caller owns, or
// NULL when out of memory.
json_t *qr_finish(qr_reply *r, const char *finish, const json_t *usage);
void qr_reply_free(qr_reply *r);

// Ends the stream with the event of a reply that failed.
int qr_fail(qr_reply *r, const char *code, const char *message);

#endif
