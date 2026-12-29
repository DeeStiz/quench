// Nemotron-H chat template and Python-typed XML tool call parser.
#include "chat_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Nemotron-H chat_template.jinja -------------------------------------

static int nh_tag(qc_buf *b, const char *tag, const char *value, size_t len) {
  return qc_buf_puts(b, "\n<") || qc_buf_puts(b, tag) || qc_buf_puts(b, ">") ||
         qc_buf_put(b, value, len) || qc_buf_puts(b, "</") ||
         qc_buf_puts(b, tag) || qc_buf_puts(b, ">");
}

// In the template, arrays and objects use tojson; scalar values use str().
static int nh_str(qc_buf *b, const json_t *value) {
  if (json_is_string(value))
    return qc_buf_put(b, json_string_value(value), json_string_length(value));
  if (json_is_boolean(value))
    return qc_buf_puts(b, json_is_true(value) ? "True" : "False");
  return !value || json_is_null(value) ? qc_buf_puts(b, "None")
                                       : qc_dumps(value, b);
}

static int nh_field(qc_buf *b, const char *tag, const json_t *value,
                    int trim, int as_json) {
  qc_buf v = {0};
  int st = as_json ? qc_dumps(value, &v) : nh_str(&v, value);
  if (!st && trim && v.len) {
    qc_segment g = {.text = v.data, .len = v.len};
    qc_lstrip(&g);
    v.len = qc_rstripped(g.text, g.len);
  }
  if (!st)
    st = nh_tag(b, tag, v.data, v.len);
  qc_buf_free(&v);
  return st;
}

static int nh_extra(qc_buf *b, const json_t *obj, const char *const *handled) {
  const char *key;
  json_t *value;
  json_object_foreach((json_t *)obj, key, value) {
    size_t i = 0;
    while (handled[i] && strcmp(key, handled[i]))
      ++i;
    if (!handled[i] && nh_field(b, key, value, 0, 0))
      return -1;
  }
  return 0;
}

static int nh_type(qc_buf *b, const json_t *v) {
  if (!json_is_array(v))
    return nh_field(b, "type", v, 0, 0);
  // JSON Schema permits an array of type names. Jinja's string filter uses
  // Python's list spelling, including single quotes around the names.
  if (qc_buf_puts(b, "\n<type>["))
    return -1;
  size_t i;
  json_t *item;
  json_array_foreach((json_t *)v, i, item) {
    const char *name = json_string_value(item);
    if (!name || (i && qc_buf_puts(b, ", ")) || qc_buf_puts(b, "'") ||
        qc_buf_puts(b, name) || qc_buf_puts(b, "'"))
      return -1;
  }
  return qc_buf_puts(b, "]</type>");
}

static int nh_tools(qc_buf *b, const json_t *tools) {
  if (qc_buf_puts(b, "# Tools\n\nYou have access to the following functions:\n\n<tools>"))
    return -1;
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    const json_t *f = json_object_get(tool, "function");
    if (!f)
      f = tool;
    const json_t *desc = json_object_get(f, "description");
    const json_t *params = json_object_get(f, "parameters");
    if (qc_buf_puts(b, "\n<function>") ||
        nh_field(b, "name", json_object_get(f, "name"), 0, 0) ||
        (desc && nh_field(b, "description", desc, 1, 0)) ||
        qc_buf_puts(b, "\n<parameters>"))
      return -1;
    const char *key;
    json_t *fields;
    json_object_foreach(json_object_get(params, "properties"), key, fields) {
      const json_t *type = json_object_get(fields, "type");
      const json_t *d = json_object_get(fields, "description");
      const json_t *values = json_object_get(fields, "enum");
      if (qc_buf_puts(b, "\n<parameter>") || nh_tag(b, "name", key, strlen(key)) ||
          (type && nh_type(b, type)) || (d && nh_field(b, "description", d, 1, 0)) ||
          (values && nh_field(b, "enum", values, 0, 1)) ||
          nh_extra(b, fields, (const char *const[]){"name", "type", "description", "enum", NULL}) ||
          qc_buf_puts(b, "\n</parameter>"))
        return -1;
    }
    const json_t *required = json_object_get(params, "required");
    if (nh_extra(b, params, (const char *const[]){"type", "properties", "required", NULL}) ||
        (required && nh_field(b, "required", required, 0, 1)) ||
        qc_buf_puts(b, "\n</parameters>") ||
        nh_extra(b, f, (const char *const[]){"type", "name", "description", "parameters", NULL}) ||
        qc_buf_puts(b, "\n</function>"))
      return -1;
  }
  return qc_buf_puts(b,
      "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
      "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
      "value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
      "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
      "- Required parameters MUST be specified\n"
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
}

static int nh_call(qc_segments *s, qc_buf *b, const json_t *call) {
  const json_t *f = json_object_get(call, "function");
  if (!f)
    f = call;
  const char *name = json_string_value(json_object_get(f, "name"));
  const json_t *args = json_object_get(f, "arguments");
  json_t *parsed = NULL;
  if (json_is_string(args)) {
    parsed = json_loadb(json_string_value(args), json_string_length(args),
                        JSON_ALLOW_NUL, NULL);
    if (!parsed)
      return qc_seg_bad(s, "tool arguments must be a JSON object");
    args = parsed;
  }
  int st = 0;
  if (!name || (args && !json_is_null(args) && !json_is_object(args))) {
    st = qc_seg_bad(s, "a tool call requires a name and object arguments");
  } else {
    st = qc_buf_puts(b, "<tool_call>\n<function=") || qc_buf_puts(b, name) ||
         qc_buf_puts(b, ">\n");
    const char *key;
    json_t *value;
    json_object_foreach((json_t *)args, key, value)
      st = st || qc_buf_puts(b, "<parameter=") || qc_buf_puts(b, key) ||
           qc_buf_puts(b, ">\n") || nh_str(b, value) ||
           qc_buf_puts(b, "\n</parameter>\n");
    st = st || qc_buf_puts(b, "</function>\n</tool_call>\n");
  }
  json_decref(parsed);
  return st;
}

static int nh_text(qc_segments *s, const json_t *value, qc_buf *b) {
  return qc_content_parts(s, value, b, 0);
}

static int nh_nonblank(const char *s, size_t len) {
  for (size_t i = 0; i < len;) {
    size_t w = qc_space_width((const unsigned char *)s + i, len - i);
    if (!w)
      return 1;
    i += w;
  }
  return 0;
}

static int nh_assistant(qc_segments *s, qc_buf *b, const json_t *m,
                        int truncate, int cascade3) {
  qc_buf body = {0}, content = {0};
  int st = nh_text(s, json_object_get(m, "content"), &content);
  const json_t *r = json_object_get(m, "reasoning_content");
  const char *reason = json_string_value(r);
  size_t n_reason = json_string_length(r);
  const char *open = content.len ? memmem(content.data, content.len, "<think>", 7) : NULL;
  const char *close = content.len ? memmem(content.data, content.len, "</think>", 8) : NULL;
  if (!st && reason && nh_nonblank(reason, n_reason)) {
    if (cascade3) {
      qc_segment rg = {.text = (char *)reason, .len = n_reason};
      qc_lstrip(&rg);
      rg.len = qc_rstripped(rg.text, rg.len);
      qc_segment cg = {.text = content.data ? content.data : "", .len = content.len};
      qc_lstrip(&cg);
      cg.len = qc_rstripped(cg.text, cg.len);
      st = qc_buf_puts(&body, "<think>") || qc_buf_put(&body, rg.text, rg.len) ||
           qc_buf_puts(&body, "</think>") || qc_buf_put(&body, cg.text, cg.len);
      content.len = 0;
    } else {
      st = qc_buf_puts(&body, "<think>\n") || qc_buf_put(&body, reason, n_reason) ||
           qc_buf_puts(&body, "</think>");
    }
  } else if (!st && !open && !close) {
    st = qc_buf_puts(&body, "<think></think>");
  }
  if (!st && content.len)
    st = qc_buf_put(&body, content.data, content.len);
  qc_buf_free(&content);
  if (st) {
    qc_buf_free(&body);
    return -1;
  }

  const json_t *calls = json_object_get(m, "tool_calls");
  if (calls && !json_is_null(calls) && !json_is_array(calls)) {
    qc_buf_free(&body);
    return qc_seg_bad(s, "tool_calls must be a list");
  }
  int has_calls = json_array_size(calls) > 0;
  const char *raw = body.data ? body.data : "";
  open = memmem(raw, body.len, "<think>", 7);
  close = memmem(raw, body.len, "</think>", 8);
  size_t offset = 0, len = body.len;
  st = qc_buf_puts(b, "<|im_start|>assistant\n");
  int strip_history = truncate && ((open && close) ||
                                    (has_calls && nh_nonblank(raw, body.len)));
  if (!st && strip_history) {
    if (close) {
      do {
        offset = (size_t)(close - body.data) + 8;
        close = memmem(body.data + offset, body.len - offset, "</think>", 8);
      } while (close);
    } else if (open) {
      len = (size_t)(open - body.data);
    }
    st = qc_buf_puts(b, "<think></think>");
  }
  qc_segment output = {.text = (char *)raw + offset, .len = len - offset};
  if (!strip_history) {
    qc_lstrip(&output);
    output.len = qc_rstripped(output.text, output.len);
  } else if (!has_calls) {
    output.len = qc_rstripped(output.text, output.len);
  }
  int blank_call = has_calls && !nh_nonblank(raw, body.len);
  if (!st && blank_call)
    st = qc_buf_puts(b, "<think></think>");
  else if (!st)
    st = qc_buf_put(b, output.text, output.len);
  qc_buf_free(&body);
  if (!st && has_calls && !blank_call)
    st = qc_buf_puts(b, "\n");
  size_t i;
  json_t *call;
  json_array_foreach((json_t *)calls, i, call)
    st = st || nh_call(s, b, call);
  return st || qc_buf_puts(b, "<|im_end|>\n");
}

static int encode_nemotron(qc_segments *s, const json_t *messages,
                           const json_t *tools, const qc_options *o, qc_buf *b,
                           int cascade3) {
  size_t n = json_array_size(messages);
  if (!n)
    return qc_seg_bad(s, "messages must be a nonempty list");
  size_t first = 0, last_user = 0;
  int found_user = 0;
  int st = qc_buf_puts(b, "<|im_start|>system\n");
  const json_t *m0 = json_array_get(messages, 0);
  const char *role = qc_role_of(m0);
  size_t system_start = b->len;
  if (!st && role && !strcmp(role, "system")) {
    st = nh_text(s, json_object_get(m0, "content"), b);
    first = 1;
  }
  if (!st && json_array_size(tools))
    st = (b->len > system_start && qc_buf_puts(b, "\n\n")) || nh_tools(b, tools);
  st = st || qc_buf_puts(b, "<|im_end|>\n");
  for (size_t i = first; i < n; ++i) {
    role = qc_role_of(json_array_get(messages, i));
    if (role && !strcmp(role, "user"))
      last_user = i, found_user = 1;
  }
  int prev_tool = 0;
  for (size_t i = first; i < n && !st; ++i) {
    const json_t *m = json_array_get(messages, i);
    role = qc_role_of(m);
    if (!role)
      return qc_seg_bad(s, "message role must be a string");
    if (!strcmp(role, "assistant")) {
      st = nh_assistant(s, b, m, !o->preserve_thinking && found_user && i < last_user,
                        cascade3);
    } else if (!strcmp(role, "tool")) {
      const char *next = qc_role_of(json_array_get(messages, i + 1));
      st = (i > first && !prev_tool &&
            qc_buf_puts(b, cascade3 ? "<|im_start|>tool\n" : "<|im_start|>user\n")) ||
           qc_buf_puts(b, "<tool_response>\n") ||
           nh_text(s, json_object_get(m, "content"), b) ||
           qc_buf_puts(b, "\n</tool_response>\n") ||
           ((!next || strcmp(next, "tool")) && qc_buf_puts(b, "<|im_end|>\n"));
    } else {
      st = qc_buf_puts(b, "<|im_start|>") || qc_buf_puts(b, role) ||
           qc_buf_puts(b, "\n") || nh_text(s, json_object_get(m, "content"), b) ||
           qc_buf_puts(b, "<|im_end|>\n");
    }
    prev_tool = !strcmp(role, "tool");
  }
  if (!st && o->generation_prompt)
    st = qc_buf_puts(b, o->effort == QC_EFFORT_OFF
                            ? "<|im_start|>assistant\n<think></think>"
                            : (cascade3 ? "<|im_start|>assistant\n<think>"
                                        : "<|im_start|>assistant\n<think>\n"));
  return st;
}

enum {
  NH_STRING = 1, NH_INTEGER = 2, NH_NUMBER = 4, NH_BOOLEAN = 8,
  NH_OBJECT = 16, NH_ARRAY = 32, NH_NULL = 64
};

static unsigned nh_value_type(const json_t *v) {
  return json_is_string(v) ? NH_STRING : json_is_integer(v) ? NH_INTEGER
         : json_is_real(v) ? NH_NUMBER : json_is_boolean(v) ? NH_BOOLEAN
         : json_is_object(v) ? NH_OBJECT : json_is_array(v) ? NH_ARRAY
         : json_is_null(v) ? NH_NULL : 0;
}

static unsigned nh_named_type(const json_t *v) {
  const char *name = json_string_value(v);
  if (!name)
    return 0;
  static const char *const names[] = {
      "string", "integer", "number", "boolean", "object", "array", "null"};
  for (unsigned i = 0; i < sizeof names / sizeof *names; ++i)
    if (!strcmp(name, names[i]))
      return 1u << i;
  return 0;
}

static unsigned nh_schema_types(const json_t *schema) {
  const json_t *type = json_object_get(schema, "type");
  unsigned mask = nh_named_type(type);
  size_t i;
  json_t *v;
  json_array_foreach((json_t *)type, i, v) mask |= nh_named_type(v);
  if (mask)
    return mask;
  json_array_foreach(json_object_get(schema, "anyOf"), i, v)
    mask |= nh_schema_types(v);
  json_array_foreach(json_object_get(schema, "oneOf"), i, v)
    mask |= nh_schema_types(v);
  if (mask)
    return mask;
  if (json_object_get(schema, "properties"))
    return NH_OBJECT;
  if (json_object_get(schema, "items"))
    return NH_ARRAY;
  json_array_foreach(json_object_get(schema, "enum"), i, v) mask |= nh_value_type(v);
  return mask;
}

// Nemotron's template spells booleans and None like Python. Trim only the
// typed interpretation; a text argument (even one that looks like JSON)
// retains its original bytes, including any surrounding whitespace.
json_t *qc_nemotron_decode(const char *raw, size_t n, const json_t *schema) {
  unsigned types = nh_schema_types(schema);
  if (types == NH_STRING)
    return json_stringn(raw, n);
  const char *text = raw;
  size_t len = n, w;
  while ((w = qc_space_width((const unsigned char *)text, len))) {
    text += w;
    len -= w;
  }
  len = qc_rstripped(text, len);
  if ((types & NH_BOOLEAN) && len == 4 && !memcmp(text, "True", 4))
    return json_true();
  if ((types & NH_BOOLEAN) && len == 5 && !memcmp(text, "False", 5))
    return json_false();
  if ((types & NH_NULL) && len == 4 && !memcmp(text, "None", 4))
    return json_null();
  json_t *v = json_loadb(text, len, JSON_DECODE_ANY | JSON_ALLOW_NUL, NULL);
  if (!v)
    return json_stringn(raw, n);
  unsigned actual = nh_value_type(v);
  if (!types || (actual != NH_STRING && (types & actual)) ||
      (actual == NH_INTEGER && (types & NH_NUMBER)))
    return v;
  if (actual == NH_NUMBER && (types & NH_INTEGER)) {
    double d = json_real_value(v);
    if (d == floor(d) && fabs(d) < 9.2e18) {
      json_decref(v);
      return json_integer((json_int_t)d);
    }
  }
  json_decref(v);
  return json_stringn(raw, n);
}

static uint32_t nemotron_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  uint32_t n = 0;
  int32_t a = qt_special(t, "<|im_end|>");
  int32_t b = qt_special(t, "</s>");
  if (a >= 0)
    stops[n++] = (uint32_t)a;
  if (b >= 0 && (!n || (uint32_t)b != stops[0]))
    stops[n++] = (uint32_t)b;
  return n;
}

static uint32_t nemotron_reasoning_close_id(const qt_tokenizer *t) {
  return qc_special_id(t, "</think>");
}

static int nemotron_render(const qt_tokenizer *t, qc_segments *s,
                           const json_t *messages, const json_t *tools,
                           const qc_options *o, qt_ids *ids, qc_buf *text) {
  qc_buf prompt = {0};
  int st = encode_nemotron(s, messages, tools, o, &prompt,
                           (qt_quirks(t) & QD_TOK_CASCADE3_TEMPLATE) != 0) ||
           qc_render_prompt_buf(t, s, &prompt, ids, text);
  qc_buf_free(&prompt);
  return st ? -1 : 0;
}

static void nemotron_parser_init(qc_parser *p, const qt_tokenizer *t,
                                 int in_reasoning) {
  qc_parser_init_xml(p, t, in_reasoning, "</s>");
}

static int nemotron_read_call(qc_parser *p) {
  return qc_xml_read_call(p, qc_nemotron_decode, 1);
}

const qc_chat_ops qc_nemotron_h_chat_ops = {
    .format = QT_FORMAT_NEMOTRON_H,
    .stop_ids = nemotron_stop_ids,
    .reasoning_close_id = nemotron_reasoning_close_id,
    .render = nemotron_render,
    .parser_init = nemotron_parser_init,
    .parser_push = qc_parser_push_default,
    .read_call = nemotron_read_call,
};

// Dory2.0's template writes the same prompts. Its medium_effort is not offered.
const qc_chat_ops qc_dory2_chat_ops = {
    .format = QD_ARCH_DORY2,
    .stop_ids = nemotron_stop_ids,
    .reasoning_close_id = nemotron_reasoning_close_id,
    .render = nemotron_render,
    .parser_init = nemotron_parser_init,
    .parser_push = qc_parser_push_default,
    .read_call = nemotron_read_call,
};
