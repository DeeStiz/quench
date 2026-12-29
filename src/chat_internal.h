// Internal shared helpers and per-provider chat protocol vtable.
#ifndef QUENCH_CHAT_INTERNAL_H
#define QUENCH_CHAT_INTERNAL_H

#include "chat.h"

#include <stddef.h>
#include <stdint.h>

// Diagnostics & JSON serialization
int qc_fail(char *error, size_t size, const char *format, ...);
int qc_dump_string(const char *s, size_t n, qc_buf *out);
int qc_dump_real(double v, qc_buf *out); // as Python's repr(float), or NaN and Infinity
typedef struct {
  const char *key;
  size_t len;
  const json_t *val;
} qc_json_kv;
int qc_cmp_json_kv(const void *a, const void *b);
int qc_dump_json(const json_t *v, qc_buf *out, int compact, int sort_keys);

// Segmented prompt buffer helpers
typedef struct {
  char *text;
  size_t len;
  int special;
} qc_segment;

typedef struct {
  qc_segment *items;
  size_t count, capacity;
  char *error;
  size_t error_size;
  int failed;
  qc_segment_cache *cache;
} qc_segments;

void qc_seg_add(qc_segments *s, const char *text, size_t len, int special);
void qc_seg_sp(qc_segments *s, const char *text);
void qc_seg_dt(qc_segments *s, const char *text, size_t len);
int qc_seg_bad(qc_segments *s, const char *format, ...);
void qc_seg_as_text(qc_segments *s, const json_t *v, qc_buf *out);
void qc_seg_dt_value(qc_segments *s, const json_t *v);
const char *qc_role_of(const json_t *m);

// Unicode whitespace & content helpers
size_t qc_space_width(const unsigned char *p, size_t len);
void qc_lstrip(qc_segment *g);
size_t qc_rstripped(const char *text, size_t len);
void qc_rstrip(qc_segment *g);
void qc_strip_copy(const char *text, size_t len, qc_buf *out, qc_segments *s);
void qc_reasoning_text(qc_segments *s, const json_t *r, qc_buf *out);
int qc_content_parts(qc_segments *s, const json_t *value, qc_buf *b, int images);

// Shared rendering finalizers
int qc_render_segments(const qt_tokenizer *t, qc_segments *s, qt_ids *ids,
                       qc_buf *text);
int qc_render_prompt_buf(const qt_tokenizer *t, qc_segments *s, qc_buf *prompt,
                         qt_ids *ids, qc_buf *text);

// Streaming output parser state and shared helpers
enum {
  QC_REASONING,
  QC_CONTENT,
  QC_CALL,
  QC_AFTER_CALL,
  QC_INK_IDLE,
  QC_INK_HEADER,
  QC_HARMONY_FIRST,
  QC_HARMONY_START,
  QC_HARMONY_ROLE,
  QC_HARMONY_CHANNEL,
  QC_HARMONY_SKIP
};

typedef struct qc_chat_ops qc_chat_ops;

struct qc_parser {
  const qt_tokenizer *t;
  const qc_chat_ops *ops;
  json_t *tools;
  qc_sink sink;
  int state, gemma_header;
  int content_started; // Llama: the reply has more than spaces
  uint32_t think_open, think_close, call_open, call_close, im_end, eos;
  uint32_t msg_model, text_open, tool_err_open, tool_text_open, end_msg;
  uint32_t channel, constrain; // Harmony
  qc_buf held; // undelivered bytes of the current channel or its header
  qc_buf call; // the current tool call's text
  uint32_t calls, reasoning_tokens;
  size_t call_split; // Mistral 5: offset of [ARGS] in call, or SIZE_MAX
};

uint32_t qc_special_id(const qt_tokenizer *t, const char *name);
void qc_parser_flush(qc_parser *p, int all);
// Makes the buffered tool call valid UTF-8 and hands it to the family's
// read_call. Returns 0, or -1 for a malformed call. Always call this one.
int qc_read_call(qc_parser *p);
int qc_parser_push_default(qc_parser *p, uint32_t id);
void qc_parser_init_xml(qc_parser *p, const qt_tokenizer *t, int in_reasoning,
                        const char *eos_token);
json_t *qc_decode_value_json(const char *raw, size_t n, const json_t *schema);
json_t *qc_nemotron_decode(const char *raw, size_t n, const json_t *schema);
// Shared decoder families: 1 when prompts that ask for thinking end inside
// <think>. The model opens it itself otherwise.
int qc_decoder_opens_thinking(const qt_tokenizer *t);
// What the checkpoint's own template says: whether the model thinks, and
// whether enable_thinking turns that off. -1 with the reason in error.
int qc_decoder_thinking(const qt_tokenizer *t, bool *thinks, bool *can_stop, char *error,
                        size_t error_size);
int qc_xml_read_call(qc_parser *p,
                     json_t *(*decode_fn)(const char *, size_t, const json_t *),
                     int map_crlf);
const json_t *qc_tool_properties(const json_t *tools, const char *name);
int qc_str_prefix(const char *s, size_t n, const char *word);
const char *qc_str_find(const char *s, size_t n, const char *word);

// Per-provider chat protocol vtable
struct qc_chat_ops {
  int format;
  // Reads what the family needs from the checkpoint, or says why it can't.
  // NULL when it needs nothing.
  int (*prepare)(const qt_tokenizer *t, char *error, size_t error_size);
  uint32_t (*stop_ids)(const qt_tokenizer *t, uint32_t stops[3]);
  uint32_t (*reasoning_close_id)(const qt_tokenizer *t);
  int (*render)(const qt_tokenizer *t, qc_segments *s, const json_t *messages,
                const json_t *tools, const qc_options *o, qt_ids *ids,
                qc_buf *text);
  void (*parser_init)(qc_parser *p, const qt_tokenizer *t, int in_reasoning);
  int (*parser_push)(qc_parser *p, uint32_t id);
  int (*read_call)(qc_parser *p);
  // Runs before qc_parser_finish delivers what is held. NULL: nothing to do.
  void (*parser_finish)(qc_parser *p);
};

extern const qc_chat_ops qc_qwen4_chat_ops;
extern const qc_chat_ops qc_qwen4_exp_chat_ops;
extern const qc_chat_ops qc_inkling2_chat_ops;
extern const qc_chat_ops qc_nemotron_h_chat_ops;
extern const qc_chat_ops qc_dory2_chat_ops;
extern const qc_chat_ops qc_qwen35_chat_ops;
extern const qc_chat_ops qc_gemma4_chat_ops;
extern const qc_chat_ops qc_mistral5_chat_ops;
extern const qc_chat_ops qc_mistral4_chat_ops;
extern const qc_chat_ops qc_muse_glimmer_chat_ops;
extern const qc_chat_ops qc_lfm3_chat_ops;
extern const qc_chat_ops qc_qwen3_chat_ops;
extern const qc_chat_ops qc_llama_chat_ops;
extern const qc_chat_ops qc_glm_chat_ops;
extern const qc_chat_ops qc_gpt_oss_chat_ops;
// The protocol registered for a tokenizer format (qd_arch), or NULL.
const qc_chat_ops *qc_chat_ops_for_format(int format);

#endif
