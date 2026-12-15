// Qwen3.5 text chat template and parser wiring.
#include "chat_internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Qwen3.5 drops reasoning through the last user query and preserves
// assistant thoughts on subsequent turns when requested.
static int encode_qwen35(qc_segments *s, const json_t *messages,
                         const json_t *tools, const qc_options *o, qc_buf *b) {
  if (tools && !json_is_null(tools) && (!json_is_array(tools) || json_array_size(tools)))
    return qc_seg_bad(s, "Qwen3.5 chat does not support tools");
  size_t last = SIZE_MAX, i;
  json_t *m;
  json_array_foreach((json_t *)messages, i, m) {
    const char *role = qc_role_of(m);
    if (!role || (strcmp(role, "user") && strcmp(role, "assistant") &&
                  (i || strcmp(role, "system"))))
      return qc_seg_bad(s, "expected an optional leading system message and user or assistant text");
    if (!strcmp(role, "user"))
      last = i;
    json_t *calls = json_object_get(m, "tool_calls");
    if (calls && !json_is_null(calls) && (!json_is_array(calls) || json_array_size(calls)))
      return qc_seg_bad(s, "Qwen3.5 chat does not support tool calls");
  }
  if (last == SIZE_MAX)
    return qc_seg_bad(s, "Qwen3.5 requires a user query");
  json_array_foreach((json_t *)messages, i, m) {
    const char *role = qc_role_of(m);
    qc_buf raw = {0}, text = {0}, thought = {0};
    int st = qc_content_parts(s, json_object_get(m, "content"), &raw, !strcmp(role, "user"));
    if (!st && raw.len && memchr(raw.data, 0, raw.len))
      st = qc_seg_bad(s, "embedded NUL in Qwen3.5 message");
    if (!st)
      qc_strip_copy(raw.data ? raw.data : "", raw.len, &text, s);
    const char *content = text.data ? text.data : "";
    if (!strcmp(role, "assistant")) {
      const char *r = json_string_value(json_object_get(m, "reasoning_content"));
      const char *end = strstr(content, "</think>");
      if (r) {
        if (strlen(r) != json_string_length(json_object_get(m, "reasoning_content")))
          st = qc_seg_bad(s, "embedded NUL in Qwen3.5 reasoning");
        qc_strip_copy(r, strlen(r), &thought, s);
      } else if (end) {
        const char *start = strstr(content, "<think>");
        start = start && start < end ? start + 7 : content;
        qc_strip_copy(start, (size_t)(end - start), &thought, s);
        content = end + 8;
        while (*content == '\n')
          ++content;
      }
    }
    st = st || s->failed || qc_buf_puts(b, "<|im_start|>") ||
         qc_buf_puts(b, role) || qc_buf_puts(b, "\n") ||
         (i > last && (qc_buf_puts(b, "<think>\n") ||
                       qc_buf_puts(b, thought.data ? thought.data : "") ||
                       qc_buf_puts(b, "\n</think>\n\n"))) ||
         qc_buf_puts(b, content) || qc_buf_puts(b, "<|im_end|>\n");
    qc_buf_free(&raw);
    qc_buf_free(&text);
    qc_buf_free(&thought);
    if (st)
      return -1;
  }
  if (!o->generation_prompt)
    return 0;
  return qc_buf_puts(b, "<|im_start|>assistant\n<think>\n") ||
         (o->effort == QC_EFFORT_OFF && qc_buf_puts(b, "\n</think>\n\n"));
}

static int qwen35_effort(int enable_thinking, const char *effort, int *out,
                         char *error, size_t size) {
  if (enable_thinking < 0 && !effort)
    enable_thinking = 0;
  return qc_effort(enable_thinking, effort, out, error, size);
}

static uint32_t qwen35_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  uint32_t n = 0;
  int32_t a = qt_special(t, "<|im_end|>");
  int32_t b = qt_special(t, "<|endoftext|>");
  if (a >= 0)
    stops[n++] = (uint32_t)a;
  if (b >= 0 && (!n || (uint32_t)b != stops[0]))
    stops[n++] = (uint32_t)b;
  return n;
}

static uint32_t qwen35_reasoning_close_id(const qt_tokenizer *t) {
  return qc_special_id(t, "</think>");
}

static int qwen35_render(const qt_tokenizer *t, qc_segments *s,
                         const json_t *messages, const json_t *tools,
                         const qc_options *o, qt_ids *ids, qc_buf *text) {
  qc_buf prompt = {0};
  int st = encode_qwen35(s, messages, tools, o, &prompt) ||
           qc_render_prompt_buf(t, s, &prompt, ids, text);
  qc_buf_free(&prompt);
  return st ? -1 : 0;
}

static void qwen35_parser_init(qc_parser *p, const qt_tokenizer *t,
                               int in_reasoning) {
  qc_parser_init_xml(p, t, in_reasoning, "<|endoftext|>");
}

static int qwen35_read_call(qc_parser *p) {
  return qc_xml_read_call(p, qc_decode_value_json, 0);
}

const qc_chat_ops qc_qwen35_chat_ops = {
    .format = QT_FORMAT_QWEN35,
    .effort = qwen35_effort,
    .stop_ids = qwen35_stop_ids,
    .reasoning_close_id = qwen35_reasoning_close_id,
    .render = qwen35_render,
    .parser_init = qwen35_parser_init,
    .parser_push = qc_parser_push_default,
    .read_call = qwen35_read_call,
};
