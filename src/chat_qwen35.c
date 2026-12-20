// Qwen3.5 / Qwen3.8 text chat template and XML tool-call wiring.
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

static int q35_arg_value(qc_buf *b, const json_t *v, int qwen38) {
  if (json_is_string(v))
    return qc_buf_put(b, json_string_value(v), json_string_length(v));
  if (qwen38)
    return qc_dumps(v, b);
  if (json_is_boolean(v))
    return qc_buf_puts(b, json_is_true(v) ? "True" : "False");
  if (!v || json_is_null(v))
    return qc_buf_puts(b, "None");
  return qc_dumps(v, b);
}

static int q35_validate_tools(qc_segments *s, const json_t *tools) {
  if (!tools || json_is_null(tools))
    return 0;
  if (!json_is_array(tools))
    return qc_seg_bad(s, "tools must be a list");
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    if (!json_is_object(tool))
      return qc_seg_bad(s, "invalid tool specification");
    const json_t *fn = json_object_get(tool, "function");
    const json_t *target = fn ? fn : tool;
    if (!json_is_object(target))
      return qc_seg_bad(s, "invalid tool function specification");
    const json_t *name = json_object_get(target, "name");
    if (!json_is_string(name) || !json_string_length(name))
      return qc_seg_bad(s, "tool specification requires a function name");
  }
  return 0;
}

static int q35_render_tools(qc_segments *s, qc_buf *b, const json_t *tools) {
  if (qc_buf_puts(b, "# Tools\n\nYou have access to the following functions:\n\n<tools>"))
    return qc_seg_bad(s, "out of memory");
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    if (qc_buf_puts(b, "\n") || qc_dumps(tool, b))
      return qc_seg_bad(s, "out of memory");
  }
  return qc_buf_puts(
      b,
      "\n</tools>"
      "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
      "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
      "value_1\n</parameter>\n<parameter=example_parameter_2>\n"
      "This is the value for the second parameter\nthat can span\nmultiple lines\n"
      "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
      "- Required parameters MUST be specified\n"
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
}

static int q35_render_tool_calls(qc_segments *s, qc_buf *b, const json_t *calls,
                                 int has_content, int qwen38) {
  size_t i;
  json_t *call;
  json_array_foreach((json_t *)calls, i, call) {
    if (!json_is_object(call))
      return qc_seg_bad(s, "tool_calls entry must be an object");
    const json_t *fn = json_object_get(call, "function");
    const json_t *src = fn ? fn : call;
    if (!json_is_object(src))
      return qc_seg_bad(s, "tool call function must be an object");
    const json_t *name_v = json_object_get(src, "name");
    if (!json_is_string(name_v) || !json_string_length(name_v))
      return qc_seg_bad(s, "a tool call requires a function name");
    const json_t *args = json_object_get(src, "arguments");
    json_t *parsed = NULL;
    if (json_is_string(args)) {
      if (json_string_length(args) == 0) {
        args = NULL;
      } else {
        parsed = json_loadb(json_string_value(args), json_string_length(args),
                            JSON_ALLOW_NUL, NULL);
        if (!parsed || !json_is_object(parsed)) {
          json_decref(parsed);
          return qc_seg_bad(s, "tool arguments must be a JSON object");
        }
        args = parsed;
      }
    } else if (args && !json_is_null(args) && !json_is_object(args)) {
      return qc_seg_bad(s, "tool arguments must be an object");
    }
    const char *prefix = i == 0
                             ? (has_content ? "\n\n<tool_call>\n<function="
                                            : "<tool_call>\n<function=")
                             : "\n<tool_call>\n<function=";
    int st = qc_buf_puts(b, prefix) ||
             qc_buf_put(b, json_string_value(name_v), json_string_length(name_v)) ||
             qc_buf_puts(b, ">\n");
    if (!st && args && json_is_object(args)) {
      const char *key;
      json_t *val;
      json_object_foreach((json_t *)args, key, val) {
        st = st || qc_buf_puts(b, "<parameter=") || qc_buf_puts(b, key) ||
             qc_buf_puts(b, ">\n") || q35_arg_value(b, val, qwen38) ||
             qc_buf_puts(b, "\n</parameter>\n");
      }
    }
    st = st || qc_buf_puts(b, "</function>\n</tool_call>");
    json_decref(parsed);
    if (st)
      return qc_seg_bad(s, "out of memory");
  }
  return 0;
}

static const char *qwen38_reasoning_note(int effort) {
  switch (effort) {
  case QC_EFFORT_OFF:
  case QC_EFFORT_MEDIUM:
    return "";
  case QC_EFFORT_MINIMAL:
  case QC_EFFORT_LOW:
    return "Reasoning effort is set to low. Keep your thinking brief and focused, "
           "moving directly to the conclusion without unnecessary elaboration.";
  default:
    return "Reasoning effort is set to xhigh. Please think carefully through the task, "
           "validate key assumptions, consider plausible alternatives, and prioritize "
           "correctness, consistency, and clarity in the final answer.";
  }
}

static int q35_is_tool_response_user(qc_segments *s, const json_t *content) {
  qc_buf raw = {0}, text = {0};
  int st = qc_content_parts(s, content, &raw, 1);
  if (!st)
    qc_strip_copy(raw.data ? raw.data : "", raw.len, &text, s);
  int is_tr = 0;
  if (!st && !s->failed && text.len >= 30) {
    static const char open_tag[] = "<tool_response>";
    static const char close_tag[] = "</tool_response>";
    is_tr = !strncmp(text.data, open_tag, sizeof open_tag - 1) &&
            !strcmp(text.data + text.len - (sizeof close_tag - 1), close_tag);
  }
  qc_buf_free(&raw);
  qc_buf_free(&text);
  return is_tr;
}

// Qwen3.5 drops reasoning through the last non-tool-response user query;
// Qwen3.8 preserves reasoning when preserve_thinking is true and supports
// reasoning_effort instructions in the system turn.
static int encode_qwen35(qc_segments *s, const json_t *messages,
                         const json_t *tools, const qc_options *o, qc_buf *b,
                         int dust, int qwen38) {
  if (!json_is_array(messages) || !json_array_size(messages))
    return qc_seg_bad(s, "expected an optional leading system message and user or assistant text");
  if (dust) {
    if (tools && !json_is_null(tools) && (!json_is_array(tools) || json_array_size(tools)))
      return qc_seg_bad(s, "Dust does not support tools");
    size_t last = SIZE_MAX, i;
    json_t *m;
    json_array_foreach((json_t *)messages, i, m) {
      const char *role = qc_role_of(m);
      if (!role || (strcmp(role, "user") && (i || strcmp(role, "system"))))
        return qc_seg_bad(s, "Dust expects a single user message");
      if (!strcmp(role, "user"))
        last = i;
      json_t *calls = json_object_get(m, "tool_calls");
      if (calls && !json_is_null(calls) && (!json_is_array(calls) || json_array_size(calls)))
        return qc_seg_bad(s, "Dust does not support tool calls");
    }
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

  if (q35_validate_tools(s, tools))
    return -1;
  size_t n = json_array_size(messages), last = SIZE_MAX;
  for (size_t i = 0; i < n; ++i) {
    const json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    if (!role || (strcmp(role, "user") && strcmp(role, "assistant") &&
                  strcmp(role, "tool") && (i || strcmp(role, "system"))))
      return qc_seg_bad(s, "expected an optional leading system message and user, assistant or tool turns");
    json_t *calls = json_object_get(m, "tool_calls");
    if (calls && !json_is_null(calls) && !json_is_array(calls))
      return qc_seg_bad(s, "tool_calls must be a list");
  }
  for (size_t i = n; i-- > 0;) {
    const json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    if (role && !strcmp(role, "user")) {
      int is_tr = q35_is_tool_response_user(s, json_object_get(m, "content"));
      if (s->failed)
        return -1;
      if (!is_tr) {
        last = i;
        break;
      }
    }
  }
  if (last == SIZE_MAX)
    return qc_seg_bad(s, "Qwen3.5 requires a user query");

  const char *note = qwen38 ? qwen38_reasoning_note(o->effort) : "";
  int has_tools = json_is_array(tools) && json_array_size(tools) > 0;
  const json_t *m0 = json_array_get(messages, 0);
  int m0_sys = !strcmp(qc_role_of(m0), "system");
  qc_buf sys_raw = {0}, sys_text = {0};
  if (m0_sys) {
    int st = qc_content_parts(s, json_object_get(m0, "content"), &sys_raw, 0);
    if (!st && sys_raw.len && memchr(sys_raw.data, 0, sys_raw.len))
      st = qc_seg_bad(s, "embedded NUL in Qwen3.5 message");
    if (!st)
      qc_strip_copy(sys_raw.data ? sys_raw.data : "", sys_raw.len, &sys_text, s);
    qc_buf_free(&sys_raw);
    if (st || s->failed) {
      qc_buf_free(&sys_text);
      return -1;
    }
  }
  int sys_st = 0;
  if (has_tools) {
    sys_st = qc_buf_puts(b, "<|im_start|>system\n") ||
             (note[0] && (qc_buf_puts(b, note) || qc_buf_puts(b, "\n\n"))) ||
             q35_render_tools(s, b, tools) ||
             (m0_sys && sys_text.len &&
              (qc_buf_puts(b, "\n\n") || qc_buf_put(b, sys_text.data, sys_text.len))) ||
             qc_buf_puts(b, "<|im_end|>\n");
  } else if (m0_sys && (!qwen38 || sys_text.len || note[0])) {
    sys_st = qc_buf_puts(b, "<|im_start|>system\n") ||
             (note[0] && qc_buf_puts(b, note)) ||
             (note[0] && sys_text.len && qc_buf_puts(b, "\n\n")) ||
             (sys_text.len && qc_buf_put(b, sys_text.data, sys_text.len)) ||
             qc_buf_puts(b, "<|im_end|>\n");
  } else if (note[0]) {
    sys_st = qc_buf_puts(b, "<|im_start|>system\n") ||
             qc_buf_puts(b, note) || qc_buf_puts(b, "<|im_end|>\n");
  }
  qc_buf_free(&sys_text);
  if (sys_st || s->failed)
    return -1;

  for (size_t i = m0_sys ? 1 : 0; i < n; ++i) {
    const json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    const char *prev_role = i > 0 ? qc_role_of(json_array_get(messages, i - 1)) : NULL;
    const char *next_role = i + 1 < n ? qc_role_of(json_array_get(messages, i + 1)) : NULL;
    qc_buf raw = {0}, text = {0}, thought = {0};
    int st = qc_content_parts(s, json_object_get(m, "content"), &raw, !strcmp(role, "user"));
    if (!st && raw.len && memchr(raw.data, 0, raw.len))
      st = qc_seg_bad(s, "embedded NUL in Qwen3.5 message");
    if (!st)
      qc_strip_copy(raw.data ? raw.data : "", raw.len, &text, s);
    const char *content = text.data ? text.data : "";
    if (!strcmp(role, "user")) {
      st = st || s->failed || qc_buf_puts(b, "<|im_start|>user\n") ||
           qc_buf_puts(b, content) || qc_buf_puts(b, "<|im_end|>\n");
    } else if (!strcmp(role, "tool")) {
      int open_user = prev_role && strcmp(prev_role, "tool") != 0;
      int close_user = !next_role || strcmp(next_role, "tool") != 0;
      st = st || s->failed ||
           (open_user && qc_buf_puts(b, "<|im_start|>user")) ||
           qc_buf_puts(b, "\n<tool_response>\n") ||
           qc_buf_puts(b, content) ||
           qc_buf_puts(b, "\n</tool_response>") ||
           (close_user && qc_buf_puts(b, "<|im_end|>\n"));
    } else {
      const json_t *rc = json_object_get(m, "reasoning_content");
      const char *r = json_string_value(rc);
      const char *end = !qwen38 ? strstr(content, "</think>") : NULL;
      if (r) {
        if (strlen(r) != json_string_length(rc))
          st = qc_seg_bad(s, "embedded NUL in Qwen3.5 reasoning");
        else
          qc_strip_copy(r, strlen(r), &thought, s);
      } else if (end) {
        const char *start = strstr(content, "<think>");
        start = start && start < end ? start + 7 : content;
        qc_strip_copy(start, (size_t)(end - start), &thought, s);
        content = end + 8;
        while (*content == '\n')
          ++content;
      }
      int show_think = (qwen38 && o->preserve_thinking) || i > last;
      st = st || s->failed || qc_buf_puts(b, "<|im_start|>assistant\n") ||
           (show_think && (qc_buf_puts(b, "<think>\n") ||
                           qc_buf_puts(b, thought.data ? thought.data : "") ||
                           qc_buf_puts(b, "\n</think>\n\n"))) ||
           qc_buf_puts(b, content);
      const json_t *calls = json_object_get(m, "tool_calls");
      if (!st && json_is_array(calls) && json_array_size(calls) > 0)
        st = q35_render_tool_calls(s, b, calls, content[0] != 0, qwen38);
      st = st || s->failed || qc_buf_puts(b, "<|im_end|>\n");
    }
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
  int level = -1;
  if (effort) {
    static const struct { const char *name; int value; } map[] = {
        {"off", QC_EFFORT_OFF},
        {"low", QC_EFFORT_LOW},
        {"medium", QC_EFFORT_MEDIUM},
        {"high", QC_EFFORT_HIGH},
        {"xhigh", QC_EFFORT_XHIGH}};
    for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
      if (!strcmp(effort, map[i].name))
        level = map[i].value;
    if (level < 0)
      return qc_fail(error, size,
                     "unsupported reasoning_effort value: '%s', expected one of "
                     "xhigh, high, medium, low, off",
                     effort);
  }
  if (enable_thinking < 0)
    *out = level < 0 ? QC_EFFORT_HIGH : level;
  else if (!enable_thinking && (level < 0 || level == QC_EFFORT_OFF))
    *out = QC_EFFORT_OFF;
  else if (enable_thinking && level != QC_EFFORT_OFF)
    *out = level < 0 ? QC_EFFORT_HIGH : level;
  else
    return qc_fail(error, size,
                   "conflicting thinking settings: enable_thinking=%s "
                   "reasoning_effort=%s",
                   enable_thinking ? "True" : "False", effort ? effort : "None");
  return 0;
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
  uint32_t quirks = qt_quirks(t);
  int st = encode_qwen35(s, messages, tools, o, &prompt,
                         (quirks & QD_TOK_DUST) != 0,
                         (quirks & QD_TOK_QWEN38_TEMPLATE) != 0) ||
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
