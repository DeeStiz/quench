// Qwen3.5 text chat template and parser wiring.
#include "chat_internal.h"
#include "vision.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Sandflow accepts one description or a sequence of views. Keep a supplied
// model-card header (e.g. flat CAD or explicit dimensions) intact.
static int dust_user(qc_segments *s, const json_t *value, qc_buf *b) {
  static const char header[] =
      "{\"task\":\"generate\",\"lang\":\"sand3d\",\"version\":\"1.x.x\","
      "\"form\":\"parts\",\"joints\":false}";
  qc_buf raw = {0}, text = {0};
  int st = 0;
  unsigned images = 0;
  if (json_is_string(value)) {
    st = qc_content_parts(s, value, &raw, 0);
  } else {
    size_t i;
    json_t *part;
    json_array_foreach((json_t *)value, i, part) {
      const char *type = json_string_value(json_object_get(part, "type"));
      json_t *v = json_object_get(part, "text");
      if (type && (!strcmp(type, "image_url") || !strcmp(type, "image")) &&
          json_object_get(part, type) && images < QV_IMAGES)
        ++images;
      else if (type && !strcmp(type, "text") && json_is_string(v)) {
        if (qc_buf_put(&raw, json_string_value(v), json_string_length(v))) {
          st = -1;
          break;
        }
      } else {
        st = qc_seg_bad(s, "Dust expects text or up to four images");
        break;
      }
    }
  }
  if (!st && raw.len && memchr(raw.data, 0, raw.len))
    st = qc_seg_bad(s, "embedded NUL in Dust message");
  if (!st)
    qc_strip_copy(raw.data ? raw.data : "", raw.len, &text, s);
  qc_buf_free(&raw);
  const char *input = text.data ? text.data : "";
  const char *prefix = "{\"task\":\"generate\",\"lang\":\"sand3d\",";
  int custom = !strncmp(input, prefix, strlen(prefix));
  if (!st && !s->failed) {
    if (strstr(input, "<|") || strstr(input, "<think>") ||
        strstr(input, "</think>") || (!images && !text.len) ||
        (images && text.len && (!custom || strchr(input, '\n'))) ||
        (!images && custom && !strstr(input, "\n\n")))
      st = qc_seg_bad(s, "Dust requires a description or images after the optional Sand3D header");
    else if (custom)
      st = qc_buf_puts(b, input);
    else
      st = qc_buf_puts(b, header) || qc_buf_puts(b, "\n\n") || qc_buf_puts(b, input);
    if (!st && images && custom)
      st = qc_buf_puts(b, "\n\n");
    for (unsigned i = 0; i < images && !st; ++i)
      st = (i && qc_buf_puts(b, "\n")) ||
           qc_buf_puts(b, "<|vision_start|><|image_pad|><|vision_end|>");
  }
  qc_buf_free(&text);
  return st || s->failed;
}

// Qwen3.5 drops reasoning through the last user query and preserves
// assistant thoughts on subsequent turns when requested.
static int encode_qwen35(qc_segments *s, const json_t *messages,
                         const json_t *tools, const qc_options *o, qc_buf *b,
                         int dust) {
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
  if (dust) {
    static const char system[] = "You are a Sandflow 3D model.";
    if (o->effort != QC_EFFORT_OFF)
      return qc_seg_bad(s, "Dust does not support thinking");
    if (last > 1 || json_array_size(messages) != last + 1)
      return qc_seg_bad(s, "Dust expects a single user message");
    if (last) {
      json_t *first = json_array_get(messages, 0);
      json_t *content = json_object_get(first, "content");
      if (strcmp(qc_role_of(first), "system") ||
          json_string_length(content) != sizeof system - 1 ||
          strcmp(json_string_value(content), system))
        return qc_seg_bad(s, "Dust uses a fixed Sandflow system message");
    }
    return qc_buf_puts(b, "<|im_start|>system\n") || qc_buf_puts(b, system) ||
           qc_buf_puts(b, "<|im_end|>\n<|im_start|>user\n") ||
           dust_user(s, json_object_get(json_array_get(messages, last), "content"), b) ||
           qc_buf_puts(b, "<|im_end|>\n") ||
           (o->generation_prompt && qc_buf_puts(b, "<|im_start|>assistant\n"));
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
  int st = encode_qwen35(s, messages, tools, o, &prompt,
                         (qt_quirks(t) & QD_TOK_DUST) != 0) ||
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
