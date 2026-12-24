// Thin pure-C23 translator between Anthropic Messages API (/v1/messages) and
// Quench's internal OpenAI-compatible chat request/response stream pipeline.
// Zero engine, Metal, or socket dependencies.
#ifndef QUENCH_API_ANTHROPIC_H
#define QUENCH_API_ANTHROPIC_H

#include <jansson.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*qa_emit_fn)(void *ctx, const char *data, size_t len);

enum {
  QA_BLOCK_NONE = 0,
  QA_BLOCK_THINKING = 1,
  QA_BLOCK_TEXT = 2,
};

typedef struct {
  qa_emit_fn emit;
  void *ctx;
  int started;
  int finished;
  int failed;
  int block_kind;
  int next_index;
  int saw_tool_use;
} qa_stream;

// Translate an Anthropic /v1/messages JSON request body into an OpenAI
// /v1/chat/completions JSON object suitable for qc_request_error() and
// qc_render(). Caller owns *openai_out (json_decref). Returns 0 on success,
// -1 with a human-readable error message on invalid input.
int qa_to_openai_request(const json_t *in, json_t **openai_out, char *err,
                         size_t err_size);

// Lists the top-level fields of a request that the translator does not read, as
// "a, b" in out. Returns how many there are.
size_t qa_ignored_fields(const json_t *in, char *out, size_t size);

// Map Quench finish_reason ("tool_calls", "stop", "length", "stop_sequence")
// to Anthropic stop_reason ("tool_use", "end_turn", "max_tokens",
// "stop_sequence").
const char *qa_map_stop_reason(const char *finish_reason, int saw_tool_use,
                               int stopped_by_sequence);

// Build a non-streaming Anthropic Messages API response object. prompt_tokens
// is the whole prompt; the reply counts its cached part apart, as the API does.
json_t *qa_build_response(const char *msg_id, const char *model,
                          const char *reasoning, size_t reasoning_len,
                          const char *content, size_t content_len,
                          const json_t *tool_calls, const char *stop_reason,
                          const char *stop_sequence, uint32_t prompt_tokens,
                          uint32_t output_tokens, uint32_t cached_tokens);

// Build an Anthropic-formatted error body: {"type":"error","error":{...}}.
json_t *qa_error_json(int http_status, const char *type, const char *message);

// Streaming SSE state machine for /v1/messages. How much of the prompt was
// cached is only known later, so message_start reports none and the final
// message_delta the split.
void qa_stream_init(qa_stream *st, qa_emit_fn emit, void *ctx);
int qa_stream_start(qa_stream *st, const char *msg_id, const char *model,
                    uint32_t prompt_tokens);
int qa_stream_push_thinking(qa_stream *st, const char *text, size_t len);
int qa_stream_push_text(qa_stream *st, const char *text, size_t len);
int qa_stream_push_tool_use(qa_stream *st, const char *id, const char *name,
                            const char *arguments_json);
int qa_stream_finish(qa_stream *st, const char *stop_reason,
                     const char *stop_sequence, uint32_t prompt_tokens,
                     uint32_t output_tokens, uint32_t cached_tokens);
int qa_stream_error(qa_stream *st, const char *type, const char *message);

#ifdef __cplusplus
}
#endif

#endif
