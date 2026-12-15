// Inkling-2-Loop chat template and response parser.
#include "chat_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int inkling2_effort(int enable_thinking, const char *effort, int *out,
                           char *error, size_t size) {
  int level = -1;
  if (effort) {
    static const struct { const char *name; int value; } map[] = {
        {"none", QC_EFFORT_OFF},        {"off", QC_EFFORT_OFF},
        {"minimal", QC_EFFORT_MINIMAL}, {"low", QC_EFFORT_LOW},
        {"medium", QC_EFFORT_MEDIUM},   {"high", QC_EFFORT_HIGH},
        {"xhigh", QC_EFFORT_XHIGH},     {"max", QC_EFFORT_XHIGH}};
    for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
      if (!strcmp(effort, map[i].name))
        level = map[i].value;
    if (level < 0)
      return qc_fail(error, size,
                     "unsupported reasoning_effort value: '%s', expected one of "
                     "none, off, minimal, low, medium, high, xhigh, max",
                     effort);
  }
  if (enable_thinking < 0)
    *out = level < 0 ? QC_EFFORT_HIGH : level;
  else if (!enable_thinking && (level < 0 || level == QC_EFFORT_OFF))
    *out = QC_EFFORT_OFF;
  else if (enable_thinking && level != QC_EFFORT_OFF)
    *out = level < 0 ? QC_EFFORT_HIGH : level;
  else
    return qc_fail(error, size, "conflicting thinking settings: enable_thinking=%s "
                   "reasoning_effort=%s",
                   enable_thinking ? "True" : "False", effort ? effort : "None");
  return 0;
}

static uint32_t inkling2_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  uint32_t n = 0;
  int32_t a = qt_special(t, "<|content_model_end_sampling|>");
  int32_t b = qt_special(t, "<|endoftext|>");
  if (a >= 0)
    stops[n++] = (uint32_t)a;
  if (b >= 0 && (!n || (uint32_t)b != stops[0]))
    stops[n++] = (uint32_t)b;
  return n;
}

static uint32_t inkling2_reasoning_close_id(const qt_tokenizer *t) {
  return qc_special_id(t, "<|end_message|>");
}

// ---- Inkling-2 chat template (chat_template.jinja) ----------------------

static void ink_emit_effort(qc_segments *s, int effort) {
  static const char *const vals[] = {"0", "0.1", "0.2", "0.7", "0.9", "0.99"};
  char line[64];
  snprintf(line, sizeof line, "Thinking effort level: %s", vals[effort]);
  qc_seg_sp(s, "<|message_system|>");
  qc_seg_sp(s, "<|content_text|>");
  qc_seg_dt(s, line, strlen(line));
  qc_seg_sp(s, "<|end_message|>");
}

static void ink_emit_rtok(qc_segments *s, const char *role_tok, const char *name,
                          size_t name_len) {
  qc_seg_sp(s, role_tok);
  if (name_len)
    qc_seg_dt(s, name, name_len);
}

static void ink_emit_tools(qc_segments *s, const json_t *tools) {
  if (!tools || json_is_null(tools) || !json_is_array(tools) ||
      !json_array_size(tools))
    return;
  json_t *specs = json_array();
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    if (!json_is_object(t)) {
      qc_seg_bad(s, "unsupported tool spec");
      json_decref(specs);
      return;
    }
    json_t *fn = json_object_get(t, "function");
    if (!json_is_object(fn))
      fn = t;
    json_t *name = json_object_get(fn, "name");
    if (!json_is_string(name)) {
      qc_seg_bad(s, "tool name must be a string");
      json_decref(specs);
      return;
    }
    json_t *desc = json_object_get(fn, "description");
    if (!desc || json_is_null(desc) || json_is_false(desc) ||
        (json_is_string(desc) && !json_string_length(desc)))
      desc = NULL;
    json_t *params = json_object_get(fn, "parameters");
    int empty_params = !params || json_is_null(params) || json_is_false(params) ||
                       (json_is_object(params) && !json_object_size(params));
    json_t *type = json_object_get(t, "type");
    const char *type_s = (json_is_string(type) && json_string_length(type))
                             ? json_string_value(type)
                             : "function";
    json_t *spec = json_object();
    json_object_set_new(spec, "description",
                        desc ? json_incref(desc) : json_string(""));
    json_object_set(spec, "name", name);
    json_object_set_new(spec, "parameters",
                        empty_params ? json_object() : json_incref(params));
    json_object_set_new(spec, "type", json_string(type_s));
    json_array_append_new(specs, spec);
  }
  qc_buf b = {0};
  if (qc_dump_json(specs, &b, 1, 1))
    qc_seg_bad(s, "out of memory");
  qc_seg_sp(s, "<|message_system|>");
  qc_seg_dt(s, "tool_declare", 12);
  qc_seg_sp(s, "<|content_xml|>");
  qc_seg_dt(s, b.data, b.len);
  qc_seg_sp(s, "<|end_message|>");
  qc_buf_free(&b);
  json_decref(specs);
}

static void ink_emit_tool_call(qc_segments *s, const json_t *msg_name,
                               const json_t *tc) {
  const json_t *fn = json_object_get(tc, "function");
  if (!json_is_object(fn))
    fn = tc;
  const json_t *name = json_object_get(fn, "name");
  if (!json_is_string(name)) {
    qc_seg_bad(s, "tool call function name must be a string");
    return;
  }
  const char *fname = json_string_value(name);
  size_t flen = json_string_length(name);
  if (json_is_string(msg_name) && json_string_length(msg_name) &&
      (json_string_length(msg_name) != flen ||
       memcmp(json_string_value(msg_name), fname, flen) != 0)) {
    qc_seg_bad(s, "assistant name %s does not match its tool call %s",
        json_string_value(msg_name), fname);
    return;
  }
  const json_t *args = json_object_get(fn, "arguments");
  json_t *parsed = NULL;
  if (!args || json_is_null(args)) {
    parsed = json_object();
    args = parsed;
  } else if (json_is_string(args)) {
    qc_buf trimmed = {0};
    qc_strip_copy(json_string_value(args), json_string_length(args), &trimmed, s);
    if (s->failed) {
      qc_buf_free(&trimmed);
      return;
    }
    if (!trimmed.len) {
      parsed = json_object();
    } else {
      json_error_t e;
      parsed = json_loadb(trimmed.data, trimmed.len, JSON_ALLOW_NUL, &e);
      if (!parsed || !json_is_object(parsed)) {
        json_decref(parsed);
        qc_buf_free(&trimmed);
        qc_seg_bad(s, "tool call arguments must be a JSON object");
        return;
      }
    }
    qc_buf_free(&trimmed);
    args = parsed;
  } else if (!json_is_object(args)) {
    qc_seg_bad(s, "tool call arguments must be an object");
    return;
  }
  // {"name":<fn.name>,"args":{<top-level dictsort, values compact unsorted>}}
  qc_buf body = {0};
  int st = qc_buf_puts(&body, "{\"name\":") || qc_dump_string(fname, flen, &body) ||
           qc_buf_puts(&body, ",\"args\":{");
  size_t count = json_object_size(args);
  qc_json_kv stack[32];
  qc_json_kv *entries = count <= 32 ? stack : malloc(count * sizeof *entries);
  if (!entries) {
    st = -1;
  } else {
    size_t k = 0;
    const char *key;
    size_t key_len;
    json_t *val;
    json_object_keylen_foreach((json_t *)args, key, key_len, val)
      entries[k++] = (qc_json_kv){key, key_len, val};
    if (k > 1)
      qsort(entries, k, sizeof *entries, qc_cmp_json_kv);
    for (size_t i = 0; i < k && !st; ++i)
      st = (i && qc_buf_put(&body, ",", 1)) ||
           qc_dump_string(entries[i].key, entries[i].len, &body) ||
           qc_buf_put(&body, ":", 1) ||
           qc_dump_json(entries[i].val, &body, 1, 0);
    if (entries != stack)
      free(entries);
  }
  st = st || qc_buf_puts(&body, "}}");
  if (st)
    qc_seg_bad(s, "out of memory");
  qc_seg_sp(s, "<|message_model|>");
  qc_seg_dt(s, fname, flen);
  qc_seg_sp(s, "<|content_invoke_tool_json|>");
  qc_seg_dt(s, body.data, body.len);
  qc_seg_sp(s, "<|end_message|>");
  qc_buf_free(&body);
  json_decref(parsed);
}

static void encode_inkling2(qc_segments *s, const json_t *input,
                            const json_t *tools, const qc_options *o) {
  if (!json_is_array(input)) {
    qc_seg_bad(s, "messages must be a list");
    return;
  }
  json_t *messages = json_deep_copy(input);
  size_t n = json_array_size(messages);
  for (size_t i = 0; i < n; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = json_is_object(m) ? qc_role_of(m) : NULL;
    if (role && !strcmp(role, "developer")) {
      json_object_set_new(m, "role", json_string("system"));
      role = "system";
    }
    if (!role || (strcmp(role, "system") && strcmp(role, "user") &&
                  strcmp(role, "assistant") && strcmp(role, "tool"))) {
      qc_seg_bad(s, "Unknown message role: %s", role ? role : "None");
      json_decref(messages);
      return;
    }
    if (!json_object_get(m, "reasoning_content") && json_object_get(m, "reasoning")) {
      json_object_set(m, "reasoning_content", json_object_get(m, "reasoning"));
      json_object_del(m, "reasoning");
    }
  }
  if (!o->preserve_thinking) {
    size_t last_user = SIZE_MAX;
    for (size_t i = n; i-- > 0;)
      if (!strcmp(qc_role_of(json_array_get(messages, i)), "user")) {
        last_user = i;
        break;
      }
    for (size_t i = 0; last_user != SIZE_MAX && i < last_user; ++i) {
      json_t *m = json_array_get(messages, i);
      if (!strcmp(qc_role_of(m), "assistant"))
        json_object_del(m, "reasoning_content");
    }
  }
  ink_emit_tools(s, tools);
  int effort_emitted = 0;
  for (size_t i = 0; i < n && !s->failed; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    if (!effort_emitted && strcmp(role, "system") != 0) {
      ink_emit_effort(s, o->effort);
      effort_emitted = 1;
    }
    const char *role_tok = !strcmp(role, "user")      ? "<|message_user|>"
                         : !strcmp(role, "assistant") ? "<|message_model|>"
                         : !strcmp(role, "system")    ? "<|message_system|>"
                                                      : "<|message_tool|>";
    qc_buf hdr_name = {0};
    json_t *msg_name = json_object_get(m, "name");
    if (!strcmp(role, "tool")) {
      if (json_is_string(msg_name) && json_string_length(msg_name)) {
        qc_buf_put(&hdr_name, json_string_value(msg_name),
                   json_string_length(msg_name));
      } else {
        json_t *cid = json_object_get(m, "tool_call_id");
        if (cid && !json_is_null(cid) &&
            !(json_is_string(cid) && !json_string_length(cid))) {
          for (size_t p = 0; p < n; ++p) {
            json_t *prev = json_array_get(messages, p);
            if (strcmp(qc_role_of(prev), "assistant") != 0)
              continue;
            json_t *tcs = json_object_get(prev, "tool_calls");
            if (!json_is_array(tcs))
              continue;
            size_t j;
            json_t *tc;
            json_array_foreach(tcs, j, tc) {
              json_t *tid = json_object_get(tc, "id");
              if (!tid || !json_equal(tid, cid))
                continue;
              json_t *fn = json_object_get(tc, "function");
              json_t *fn_name = json_is_object(fn) ? json_object_get(fn, "name")
                                                   : json_object_get(tc, "name");
              if (json_is_string(fn_name))
                qc_buf_put(&hdr_name, json_string_value(fn_name),
                           json_string_length(fn_name));
            }
          }
        }
      }
    } else if (!strcmp(role, "assistant") && json_is_string(msg_name) &&
               json_string_length(msg_name)) {
      qc_buf_put(&hdr_name, json_string_value(msg_name),
                 json_string_length(msg_name));
    }

    int is_assistant = !strcmp(role, "assistant");
    json_t *tcs = is_assistant ? json_object_get(m, "tool_calls") : NULL;
    int has_tcs = json_is_array(tcs) && json_array_size(tcs) > 0;
    if (is_assistant && tcs && !json_is_null(tcs) && !json_is_array(tcs)) {
      qc_seg_bad(s, "tool_calls must be a list");
      qc_buf_free(&hdr_name);
      break;
    }

    qc_buf rc = {0};
    if (is_assistant)
      qc_reasoning_text(s, json_object_get(m, "reasoning_content"), &rc);
    if (rc.len) {
      ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
      qc_seg_sp(s, "<|content_thinking|>");
      qc_seg_dt(s, rc.data, rc.len);
      qc_seg_sp(s, "<|end_message|>");
    }

    json_t *content = json_object_get(m, "content");
    if (json_is_string(content)) {
      if (json_string_length(content) || !(is_assistant && (has_tcs || rc.len))) {
        ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
        qc_seg_sp(s, "<|content_text|>");
        qc_seg_dt(s, json_string_value(content), json_string_length(content));
        qc_seg_sp(s, "<|end_message|>");
      }
    } else if (json_is_array(content) && json_array_size(content) > 0) {
      size_t j;
      json_t *part;
      json_array_foreach(content, j, part) {
        if (json_is_string(part)) {
          ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
          qc_seg_sp(s, "<|content_text|>");
          qc_seg_dt(s, json_string_value(part), json_string_length(part));
          qc_seg_sp(s, "<|end_message|>");
          continue;
        }
        if (!json_is_object(part)) {
          qc_seg_bad(s, "unsupported content part");
          break;
        }
        const char *type = json_string_value(json_object_get(part, "type"));
        if (!type || !strcmp(type, "text") || !strcmp(type, "input_text")) {
          json_t *txt = json_object_get(part, "text");
          ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
          qc_seg_sp(s, "<|content_text|>");
          if (json_is_string(txt))
            qc_seg_dt(s, json_string_value(txt), json_string_length(txt));
          qc_seg_sp(s, "<|end_message|>");
        } else if (!strcmp(type, "image") || !strcmp(type, "input_image") ||
                   !strcmp(type, "image_url")) {
          if (strcmp(role, "user") && strcmp(role, "tool")) {
            qc_seg_bad(s, "Image content is only supported for user and tool messages");
            break;
          }
          ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
          qc_seg_sp(s, "<|content_image|><|unused_200054|><|end_message|>");
        } else if (!strcmp(type, "audio") || !strcmp(type, "input_audio") ||
                   !strcmp(type, "audio_url")) {
          qc_seg_bad(s, "Inkling 2 does not accept audio input");
          break;
        } else {
          qc_seg_bad(s, "Unsupported content part type: %s", type);
          break;
        }
      }
    } else if (content && !json_is_null(content) && !json_is_array(content)) {
      ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
      qc_seg_sp(s, "<|content_text|>");
      qc_seg_dt_value(s, content);
      qc_seg_sp(s, "<|end_message|>");
    }

    if (has_tcs && !s->failed) {
      size_t j;
      json_t *tc;
      json_array_foreach(tcs, j, tc) ink_emit_tool_call(s, msg_name, tc);
    }
    if (is_assistant && !s->failed)
      qc_seg_sp(s, "<|content_model_end_sampling|>");

    qc_buf_free(&rc);
    qc_buf_free(&hdr_name);
  }
  if (!effort_emitted && !s->failed)
    ink_emit_effort(s, o->effort);
  json_decref(messages);
}

// Inkling-2 JSON tool call: {"name": "...", "args": {...}}.
static int read_call_inkling(qc_parser *p) {
  if (!p->call.len)
    return -1;
  json_error_t e;
  json_t *obj = json_loadb(p->call.data, p->call.len, JSON_ALLOW_NUL, &e);
  if (!json_is_object(obj)) {
    json_decref(obj);
    return -1;
  }
  const json_t *name = json_object_get(obj, "name");
  if (!json_is_string(name) || !json_string_length(name)) {
    json_decref(obj);
    return -1;
  }
  const json_t *args = json_object_get(obj, "args");
  qc_buf out = {0};
  if (!args || json_is_null(args)) {
    qc_buf_puts(&out, "{}");
  } else if (json_is_string(args)) {
    qc_buf_put(&out, json_string_value(args), json_string_length(args));
  } else {
    qc_dump_json(args, &out, 1, 0);
  }
  if (p->sink.tool_call)
    p->sink.tool_call(p->sink.context, json_string_value(name),
                      out.data ? out.data : "{}");
  ++p->calls;
  qc_buf_free(&out);
  json_decref(obj);
  return 0;
}

static int push_inkling(qc_parser *p, uint32_t id) {
  if (id == p->im_end || id == p->eos)
    return 1;
  if (id == p->end_msg) {
    if (p->state == QC_REASONING || p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    else if (p->state == QC_CALL && read_call_inkling(p))
      fprintf(stderr, "quench: dropped a malformed tool call\n");
    p->state = QC_INK_IDLE;
    return 0;
  }
  if (id == p->msg_model) {
    if (p->state == QC_REASONING || p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    p->state = QC_INK_HEADER;
    return 0;
  }
  if (id == p->think_open) {
    if (p->state == QC_REASONING || p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    p->state = QC_REASONING;
    return 0;
  }
  if (id == p->text_open || id == p->tool_err_open || id == p->tool_text_open) {
    if (p->state == QC_REASONING || p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    p->state = QC_CONTENT;
    return 0;
  }
  if (id == p->call_open) {
    if (p->state == QC_REASONING || p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    p->state = QC_CALL;
    p->call.len = 0;
    return 0;
  }
  if (p->state == QC_INK_IDLE || p->state == QC_INK_HEADER)
    return 0;
  size_t len;
  const uint8_t *bytes = qt_bytes(p->t, id, &len);
  if (!bytes)
    return -1;
  if (p->state == QC_CALL)
    return qc_buf_put(&p->call, bytes, len);
  if (p->state == QC_REASONING)
    ++p->reasoning_tokens;
  if (qc_buf_put(&p->held, bytes, len))
    return -1;
  qc_parser_flush(p, 0);
  return 0;
}

static int inkling2_render(const qt_tokenizer *t, qc_segments *s,
                           const json_t *messages, const json_t *tools,
                           const qc_options *o, qt_ids *ids, qc_buf *text) {
  encode_inkling2(s, messages, tools, o);
  return qc_render_segments(t, s, ids, text);
}

static void inkling2_parser_init(qc_parser *p, const qt_tokenizer *t,
                                 int in_reasoning) {
  (void)in_reasoning;
  p->state = QC_INK_IDLE;
  p->im_end = qc_special_id(t, "<|content_model_end_sampling|>");
  p->eos = qc_special_id(t, "<|endoftext|>");
  p->msg_model = qc_special_id(t, "<|message_model|>");
  p->think_open = qc_special_id(t, "<|content_thinking|>");
  p->text_open = qc_special_id(t, "<|content_text|>");
  p->tool_err_open = qc_special_id(t, "<|content_tool_error|>");
  p->tool_text_open = qc_special_id(t, "<|content_invoke_tool_text|>");
  p->call_open = qc_special_id(t, "<|content_invoke_tool_json|>");
  p->end_msg = qc_special_id(t, "<|end_message|>");
  p->think_close = p->end_msg;
  p->call_close = p->end_msg;
}

const qc_chat_ops qc_inkling2_chat_ops = {
    .format = QT_FORMAT_INKLING2,
    .effort = inkling2_effort,
    .stop_ids = inkling2_stop_ids,
    .reasoning_close_id = inkling2_reasoning_close_id,
    .render = inkling2_render,
    .parser_init = inkling2_parser_init,
    .parser_push = push_inkling,
    .read_call = read_call_inkling,
};
