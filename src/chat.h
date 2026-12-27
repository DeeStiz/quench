// Chat protocols in C (src/chat.c): Qwen4 (encoding_qwen4.py +
// qwen4_detector.py), Inkling2 (chat_template.jinja + response_template),
// Nemotron-H, Qwen3.5 and Gemma 4 Unified, dispatched by qt_format(t).
#ifndef QUENCH_CHAT_H
#define QUENCH_CHAT_H

#include "tokenizer.h"

#include <jansson.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
  char *data;
  size_t len, capacity;
} qc_buf;
int qc_buf_put(qc_buf *b, const void *data, size_t len);
int qc_buf_puts(qc_buf *b, const char *s);
void qc_buf_free(qc_buf *b);

// Python's json.dumps(value, ensure_ascii=False): ", " and ": " separators,
// keys in object order, floats as repr() writes them.
int qc_dumps(const json_t *value, qc_buf *out);

enum {
  QC_EFFORT_OFF,
  QC_EFFORT_MINIMAL,
  QC_EFFORT_LOW,
  QC_EFFORT_MEDIUM,
  QC_EFFORT_HIGH,
  QC_EFFORT_XHIGH
};
// Opt-in shortening of known OpenCode descriptions for this chat format.
int qc_compact_tools(json_t *tools, int format);
// Qwen4 only. Zero preserves the existing reasoning policy.
uint32_t qc_step_budget(const json_t *messages, const json_t *tools,
                        const char **step);
uint32_t qc_auto_budget(const json_t *messages, const json_t *tools);
// A request's thinking settings as the QC_EFFORT_* its prompt is rendered with.
// enable_thinking is -1 (unset), 0 or 1. effort is NULL or none (or off),
// minimal, low, medium, high, xhigh or max; a level the model doesn't have
// becomes the next one up, or its highest. src/chat_thinking.h says which it has.
int qc_effort_for(const qt_tokenizer *t, int enable_thinking,
                  const char *effort, int *out, char *error, size_t error_size);

// End-of-generation token IDs for t (writes up to 3 IDs, returns count).
uint32_t qc_stop_ids(const qt_tokenizer *t, uint32_t stops[3]);
// Where the reply that a prompt asks for starts: the index of its last token that
// opens a turn, for qd_engine_request.turn_mark. 0 if there is none.
uint32_t qc_reply_start(const qt_tokenizer *t, const uint32_t *ids, uint32_t count);
// Token ID that closes an active reasoning block (</think>, <|end_message|> or <channel|>).
uint32_t qc_reasoning_close_id(const qt_tokenizer *t);

// One previous segmented prompt, owned by a single request lane. Zero-init
// and clear before freeing or changing its tokenizer. Never shared by threads.
typedef struct {
  const qt_tokenizer *tokenizer;
  struct qc_cached_segment **items;
  size_t count, reused;
} qc_segment_cache;

void qc_segment_cache_clear(qc_segment_cache *cache);

typedef struct {
  int effort;            // QC_EFFORT_*
  int preserve_thinking; // keep reasoning of turns before the last user turn
  int generation_prompt; // end with the assistant header and <think>
  qc_segment_cache *cache; // optional, only for independently encoded segments
} qc_options;

// Qwen4ChatEncoder.encode + to_tokens for OpenAI-style messages and tools
// (NULL for none). Appends the IDs to ids and, if text is not NULL, the
// rendered string to text. Returns 0, or -1 with the reason in error.
int qc_render(const qt_tokenizer *t, const json_t *messages,
              const json_t *tools, const qc_options *o, qt_ids *ids,
              qc_buf *text, char *error, size_t error_size);

// Gives every system message after the first message a place this model's
// format has. One the format can render where it stands stays as it is. Any
// other joins the user turn before it, as a <system-reminder> block, which is
// what the Messages API documentation advises for a model that can't take the
// role there. -1 when out of memory.
int qc_place_system(const qt_tokenizer *t, json_t *messages);

// Reads generated IDs as they arrive. Reasoning (until </think>) and content
// are passed on as UTF-8 text, holding back incomplete characters; each
// complete <tool_call> becomes one call with its arguments as a JSON object,
// typed by the tool's parameter schema as Qwen4Detector does. Content after
// the first tool call is dropped, as the detector drops it.
typedef struct {
  void (*reasoning)(void *context, const char *text, size_t len);
  void (*content)(void *context, const char *text, size_t len);
  void (*tool_call)(void *context, const char *name, const char *arguments);
  void *context;
} qc_sink;
typedef struct qc_parser qc_parser;
// in_reasoning: the prompt ended inside <think> (thinking not off).
// NULL when out of memory or when the tokenizer has no chat format.
qc_parser *qc_parser_new(const qt_tokenizer *t, const json_t *tools,
                         int in_reasoning, qc_sink sink);
// 1 when the tokenizer's format has a chat protocol (qc_render, parsers).
int qc_has_chat(const qt_tokenizer *t);
// Reads what chats with this checkpoint need, such as its own template, before
// the first one. -1 with the reason in error when they can't work.
int qc_prepare(const qt_tokenizer *t, char *error, size_t error_size);
void qc_parser_free(qc_parser *p);
// Returns 1 for an end ID (<|im_end|> or <|endoftext|>), else 0; -1 on error.
int qc_parser_push(qc_parser *p, uint32_t id);
// Flushes held text. Returns the number of tool calls emitted.
uint32_t qc_parser_finish(qc_parser *p);
// 1 while the parser is inside an unfinished tool call.
int qc_parser_in_call(const qc_parser *p);
// 1 while the parser reads reasoning (before </think>).
int qc_parser_in_reasoning(const qc_parser *p);
// Payload IDs only, excluding channel markers and stop tokens.
uint32_t qc_parser_reasoning_tokens(const qc_parser *p);

// A reasoning loop: of the last QC_LOOP_WINDOW sentences of two or more
// words (letters and digits only, lowercased), at least QC_LOOP_REPEATS repeat a
// sentence seen earlier in the same reasoning. Ordinary reasoning, including
// reasoning over code and tool output, stays well below; a model stuck
// restating the same few lines does not.
enum { QC_LOOP_WINDOW = 40, QC_LOOP_REPEATS = 36, QC_LOOP_SET = 8192 };
typedef struct {
  char sentence[512];
  size_t len;
  char last;
  uint64_t set[QC_LOOP_SET];
  uint32_t set_count;
  uint8_t ring[QC_LOOP_WINDOW];
  uint32_t sentences, repeats;
  int looping;
  // Opt-in detection of short, verbatim cycles of prose.
  int detect_cycles, cycle, nonprose;
  uint64_t recent[24];
  unsigned recent_count;
  // Exact periodic token-ID repetition guard (catches runaway code/JSON/prose loops).
  uint32_t tok_ring[512];
  uint32_t tok_count;
  int tok_loop;
} qc_loop;
// Feed reasoning text; returns 1 once a loop is found.
int qc_loop_feed(qc_loop *l, const char *text, size_t len);
// Feed a generated token ID; returns 1 when a verbatim periodic token loop is
// detected (>= 128 tokens / 6 cycles in reasoning; >= 384 tokens / 8 cycles outside).
int qc_loop_feed_id(qc_loop *l, uint32_t id, int in_reasoning);

#endif
