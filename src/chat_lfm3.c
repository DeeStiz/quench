// Liquid LFM3-VL chat template and XML tool calls. Follows the checkpoint's
// chat_template.jinja; MLX exports ship an older revision that trims system
// and user text (QD_TOK_LFM3_TRIM_TEMPLATE).
#include "chat_internal.h"

#include <string.h>

// One item of a content list, as the template's parse_content writes it.
static int put_part(qc_segments *s, const json_t *part, qc_buf *b) {
  if (json_is_string(part))
    return qc_buf_put(b, json_string_value(part), json_string_length(part));
  const char *type = json_string_value(json_object_get(part, "type"));
  if (type && (!strcmp(type, "image") || !strcmp(type, "image_url")))
    return qc_buf_puts(b, "<|vision_start|><|image|><|vision_end|>");
  const json_t *text = json_object_get(part, "text");
  if (!type || strcmp(type, "text") || !json_is_string(text))
    return qc_seg_bad(s, "only text and image content parts are supported");
  return qc_buf_put(b, json_string_value(text), json_string_length(text));
}

// Message content with separator between list items.
static int put_content(qc_segments *s, const json_t *value, const char *separator, qc_buf *b) {
  if (!value || json_is_null(value))
    return 0;
  if (!json_is_array(value)) {
    if (!json_is_string(value))
      return qc_seg_bad(s, "message content must be text or a list of parts");
    return put_part(s, value, b);
  }
  size_t i;
  json_t *part;
  json_array_foreach((json_t *)value, i, part)
    if ((i && qc_buf_puts(b, separator)) || put_part(s, part, b))
      return -1;
  return 0;
}

static int has_nul(const qc_buf *b) { return b->len && memchr(b->data, 0, b->len) != NULL; }

// b = message content, trimmed on request.
static int text_of(qc_segments *s, const json_t *value, int trim, qc_buf *b) {
  qc_buf raw = {0};
  int st = put_content(s, value, "", trim ? &raw : b);
  if (!st && trim)
    qc_strip_copy(raw.data ? raw.data : "", raw.len, b, s);
  qc_buf_free(&raw);
  if (!st && has_nul(b))
    st = qc_seg_bad(s, "embedded NUL in LFM3 message");
  return st || s->failed ? -1 : 0;
}

static const json_t *function_of(const json_t *tool) {
  const json_t *fn = json_object_get(tool, "function");
  return fn ? fn : tool;
}

// The system turn's tool list: one JSON object per line. Tools marked
// defer_loading stay out.
static int put_tools(qc_segments *s, const json_t *tools, qc_buf *b) {
  if (!tools || json_is_null(tools))
    return 0;
  if (!json_is_array(tools))
    return qc_seg_bad(s, "tools must be a list");
  size_t i;
  json_t *tool;
  int first = 1;
  json_array_foreach((json_t *)tools, i, tool) {
    const json_t *fn = function_of(tool);
    if (!json_string_length(json_object_get(fn, "name")))
      return qc_seg_bad(s, "tool specification requires a function name");
    if (json_is_true(json_object_get(fn, "defer_loading")) ||
        json_is_true(json_object_get(tool, "defer_loading")))
      continue;
    if (qc_buf_puts(b, first ? b->len ? "\n\n<tools>\n" : "<tools>\n" : "\n"))
      return -1;
    first = 0;
    json_t *shown = json_copy((json_t *)fn);
    json_object_del(shown, "defer_loading");
    int st = !shown || qc_dumps(shown, b);
    json_decref(shown);
    if (st)
      return -1;
  }
  return first ? 0 : qc_buf_puts(b, "\n</tools>");
}

static int put_calls(qc_segments *s, const json_t *calls, qc_buf *b) {
  if (!calls || json_is_null(calls))
    return 0;
  if (!json_is_array(calls))
    return qc_seg_bad(s, "tool_calls must be a list");
  size_t i;
  json_t *call;
  json_array_foreach((json_t *)calls, i, call) {
    const json_t *fn = function_of(call), *name = json_object_get(fn, "name");
    if (!json_string_length(name))
      return qc_seg_bad(s, "a tool call requires a function name");
    // The template takes a mapping; the OpenAI API sends it as JSON text.
    const json_t *args = json_object_get(fn, "arguments");
    json_t *parsed = NULL;
    if (json_is_string(args) && json_string_length(args)) {
      parsed = json_loadb(json_string_value(args), json_string_length(args), JSON_DECODE_ANY, NULL);
      args = parsed;
      if (!parsed || (!json_is_object(parsed) && !json_is_null(parsed))) {
        json_decref(parsed);
        return qc_seg_bad(s, "tool arguments must be a JSON object");
      }
    } else if (args && !json_is_object(args) && !json_is_null(args) && !json_is_string(args)) {
      return qc_seg_bad(s, "tool arguments must be an object");
    }
    int st = (i && qc_buf_puts(b, "\n\n")) || qc_buf_puts(b, "<tool_call>\n<function=") ||
             qc_buf_put(b, json_string_value(name), json_string_length(name)) ||
             qc_buf_puts(b, ">\n");
    const char *key;
    json_t *v;
    if (json_is_object(args))
      json_object_foreach((json_t *)args, key, v) {
        st = st || qc_buf_puts(b, "<parameter=") || qc_buf_puts(b, key) || qc_buf_puts(b, ">\n") ||
             (json_is_string(v) ? qc_buf_put(b, json_string_value(v), json_string_length(v))
                                : qc_dumps(v, b)) ||
             qc_buf_puts(b, "\n</parameter>\n");
      }
    json_decref(parsed);
    if (st || qc_buf_puts(b, "</function>\n</tool_call>"))
      return -1;
  }
  return 0;
}

static const char *find_last(const char *text, const char *word) {
  const char *at = NULL;
  for (const char *p = text; (p = strstr(p, word)); ++p)
    at = p;
  return at;
}

static int put_assistant(qc_segments *s, const json_t *m, int keep, qc_buf *b) {
  static const char close[] = "</think>";
  qc_buf text = {0}, thought = {0};
  int st = text_of(s, json_object_get(m, "content"), 0, &text);
  const char *content = text.data ? text.data : "", *end = find_last(content, close);
  if (!st && !keep) {
    // Turns before the last user turn lose their reasoning.
    st = qc_buf_puts(b, "<think></think>");
    if (!st && end)
      qc_strip_copy(end + sizeof close - 1, strlen(end) - (sizeof close - 1), b, s);
    else
      st = st || qc_buf_puts(b, content);
  } else if (!st) {
    static const char *const keys[] = {"thinking", "reasoning", "reasoning_content"};
    const json_t *r = NULL;
    for (size_t i = 0; !r && i < sizeof keys / sizeof *keys; ++i)
      r = json_object_get(m, keys[i]);
    qc_reasoning_text(s, r, &thought);
    if (has_nul(&thought))
      st = qc_seg_bad(s, "embedded NUL in LFM3 reasoning");
    // Reasoning already inside the content stays there.
    if (!st && (r || !end || !json_is_string(json_object_get(m, "content"))))
      st = qc_buf_puts(b, "<think>") || qc_buf_put(b, thought.data ? thought.data : "", thought.len) ||
           qc_buf_puts(b, close);
    st = st || qc_buf_puts(b, content);
  }
  qc_buf_free(&text);
  qc_buf_free(&thought);
  return st || s->failed || put_calls(s, json_object_get(m, "tool_calls"), b);
}

// Tool results in a row that answer one call share a turn, one per line.
static int put_result(qc_segments *s, const json_t *m, const json_t *next, qc_buf *pending,
                      uint32_t *held, qc_buf *b) {
  const json_t *id = json_object_get(m, "tool_call_id"), *content = json_object_get(m, "content");
  int merge = next && !strcmp(qc_role_of(next), "tool") && json_string_length(id) &&
              json_equal((json_t *)id, json_object_get(next, "tool_call_id"));
  int empty = !content || json_is_null(content) ||
              (json_is_string(content) && !json_string_length(content)) ||
              (json_is_array(content) && !json_array_size(content));
  if (!merge && !*held && json_is_string(content) &&
      strstr(json_string_value(content), "<tool_response>"))
    return qc_buf_puts(b, "<|im_start|>tool\n") || put_content(s, content, "\n", b) ||
           qc_buf_puts(b, "<|im_end|>\n");
  if (!empty && ((*held && qc_buf_puts(pending, "\n")) || put_content(s, content, "\n", pending)))
    return -1;
  *held += !empty;
  if (merge)
    return 0;
  int st = has_nul(pending) ? qc_seg_bad(s, "embedded NUL in LFM3 tool result")
                            : qc_buf_puts(b, "<|im_start|>tool\n<tool_response>\n") ||
                                  qc_buf_put(b, pending->data ? pending->data : "", pending->len) ||
                                  qc_buf_puts(b, "\n</tool_response><|im_end|>\n");
  pending->len = 0;
  *held = 0;
  return st;
}

static int encode(qc_segments *s, const json_t *messages, const json_t *tools,
                  const qc_options *o, int trim, qc_buf *b, qc_buf *pending) {
  size_t n = json_array_size(messages), last_user = 0;
  if (!n)
    return qc_seg_bad(s, "expected at least one message");
  int have_user = 0;
  for (size_t i = 0; i < n; ++i) {
    const char *role = qc_role_of(json_array_get(messages, i));
    if (!role || (strcmp(role, "system") && strcmp(role, "user") && strcmp(role, "assistant") &&
                  strcmp(role, "tool")))
      return qc_seg_bad(s, "expected system, user, assistant or tool messages");
    if (!strcmp(role, "user"))
      last_user = i, have_user = 1;
  }
  const json_t *first = json_array_get(messages, 0);
  size_t at = !strcmp(qc_role_of(first), "system");
  qc_buf system = {0};
  int st = (at && text_of(s, json_object_get(first, "content"), trim, &system)) ||
           put_tools(s, tools, &system) || qc_buf_puts(b, "<|startoftext|>") ||
           (system.len && (qc_buf_puts(b, "<|im_start|>system\n") ||
                           qc_buf_put(b, system.data, system.len) ||
                           qc_buf_puts(b, "<|im_end|>\n")));
  qc_buf_free(&system);
  uint32_t held = 0;
  for (size_t i = at; i < n && !st; ++i) {
    const json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    if (!strcmp(role, "tool")) {
      st = put_result(s, m, i + 1 < n ? json_array_get(messages, i + 1) : NULL, pending, &held, b);
      continue;
    }
    st = qc_buf_puts(b, "<|im_start|>") || qc_buf_puts(b, role) || qc_buf_puts(b, "\n");
    if (!strcmp(role, "assistant")) {
      st = st || put_assistant(s, m, o->preserve_thinking || !have_user || i > last_user, b);
    } else {
      qc_buf text = {0};
      st = st || text_of(s, json_object_get(m, "content"), trim, &text) ||
           (text.len && qc_buf_put(b, text.data, text.len));
      qc_buf_free(&text);
    }
    st = st || qc_buf_puts(b, "<|im_end|>\n");
  }
  if (!st && o->generation_prompt)
    st = qc_buf_puts(b, "<|im_start|>assistant\n<think>") ||
         (o->effort == QC_EFFORT_OFF && qc_buf_puts(b, "</think>"));
  return st;
}

static int lfm3_render(const qt_tokenizer *t, qc_segments *s, const json_t *messages,
                       const json_t *tools, const qc_options *o, qt_ids *ids, qc_buf *text) {
  qc_buf prompt = {0}, pending = {0};
  int st = encode(s, messages, tools, o, (qt_quirks(t) & QD_TOK_LFM3_TRIM_TEMPLATE) != 0, &prompt,
                  &pending) ||
           s->failed || qc_render_prompt_buf(t, s, &prompt, ids, text);
  qc_buf_free(&prompt);
  qc_buf_free(&pending);
  return st ? -1 : 0;
}

// The model thinks or it does not; every level above off means thinking.
static int lfm3_effort(int enable_thinking, const char *effort, int *out, char *error,
                       size_t size) {
  static const struct {
    const char *name;
    int value;
  } levels[] = {{"off", QC_EFFORT_OFF},     {"none", QC_EFFORT_OFF},
                {"low", QC_EFFORT_LOW},     {"medium", QC_EFFORT_MEDIUM},
                {"high", QC_EFFORT_HIGH},   {"xhigh", QC_EFFORT_XHIGH}};
  int level = -1;
  for (size_t i = 0; effort && i < sizeof levels / sizeof *levels; ++i)
    if (!strcmp(effort, levels[i].name))
      level = levels[i].value;
  if (effort && level < 0)
    return qc_fail(error, size,
                   "unsupported reasoning_effort value: '%s', expected one of xhigh, high, "
                   "medium, low, off",
                   effort);
  if (effort && enable_thinking >= 0 && (enable_thinking != 0) != (level != QC_EFFORT_OFF))
    return qc_fail(error, size,
                   "conflicting thinking settings: enable_thinking=%s reasoning_effort=%s",
                   enable_thinking ? "True" : "False", effort);
  *out = level >= 0 ? level : enable_thinking ? QC_EFFORT_HIGH : QC_EFFORT_OFF;
  return 0;
}

static uint32_t lfm3_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  static const char *const names[] = {"<|im_end|>", "<|endoftext|>"};
  uint32_t n = 0;
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i) {
    int32_t id = qt_special(t, names[i]);
    if (id >= 0)
      stops[n++] = (uint32_t)id;
  }
  return n;
}

static uint32_t lfm3_reasoning_close_id(const qt_tokenizer *t) {
  return qc_special_id(t, "</think>");
}

static void lfm3_parser_init(qc_parser *p, const qt_tokenizer *t, int in_reasoning) {
  qc_parser_init_xml(p, t, in_reasoning, "<|endoftext|>");
}

static int lfm3_read_call(qc_parser *p) { return qc_xml_read_call(p, qc_decode_value_json, 0); }

const qc_chat_ops qc_lfm3_chat_ops = {
    .format = QT_FORMAT_LFM3,
    .effort = lfm3_effort,
    .stop_ids = lfm3_stop_ids,
    .reasoning_close_id = lfm3_reasoning_close_id,
    .render = lfm3_render,
    .parser_init = lfm3_parser_init,
    .parser_push = qc_parser_push_default,
    .read_call = lfm3_read_call,
};
