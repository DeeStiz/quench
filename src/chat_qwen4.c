// Qwen4 chat template and tool detector.
#include "chat_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void render_content(qc_segments *s, const json_t *content) {
  if (!content || json_is_null(content))
    return;
  if (json_is_string(content)) {
    qc_seg_dt(s, json_string_value(content), json_string_length(content));
    return;
  }
  if (json_is_array(content)) {
    size_t i;
    json_t *part;
    json_array_foreach((json_t *)content, i, part) {
      if (json_is_string(part)) {
        qc_seg_dt(s, json_string_value(part), json_string_length(part));
        continue;
      }
      if (!json_is_object(part)) {
        qc_seg_bad(s, "unsupported content part");
        return;
      }
      const char *type = json_string_value(json_object_get(part, "type"));
      if (type && !strcmp(type, "text")) {
        json_t *text = json_object_get(part, "text");
        if (text && !json_is_string(text)) {
          qc_seg_bad(s, "a text part's text must be a string");
          return;
        }
        if (text)
          qc_seg_dt(s, json_string_value(text), json_string_length(text));
      } else if (type && (!strcmp(type, "image") || !strcmp(type, "image_url"))) {
        qc_seg_sp(s, "<|vision_start|><|image_pad|><|vision_end|>");
      } else if (type && (!strcmp(type, "video") || !strcmp(type, "video_url"))) {
        qc_seg_sp(s, "<|vision_start|><|video_pad|><|vision_end|>");
      } else if (type && (!strcmp(type, "audio") || !strcmp(type, "audio_url"))) {
        qc_seg_sp(s, "<|audio_start|><|audio_pad|><|audio_end|>");
      } else {
        qc_seg_bad(s, "unsupported content part type: '%s'", type ? type : "None");
        return;
      }
    }
    return;
  }
  qc_seg_dt_value(s, content);
}

// _normalize_arguments, appending "<parameter=k>\nv\n</parameter>\n" pairs.
static void tool_arguments(qc_segments *s, const json_t *arguments, qc_buf *body) {
  json_t *parsed = NULL;
  if (!arguments || json_is_null(arguments))
    return;
  if (json_is_string(arguments)) {
    qc_buf trimmed = {0};
    qc_strip_copy(json_string_value(arguments), json_string_length(arguments),
               &trimmed, s);
    if (!trimmed.len) {
      qc_buf_free(&trimmed);
      return;
    }
    json_error_t e;
    parsed = json_loadb(trimmed.data, trimmed.len,
                        JSON_DECODE_ANY | JSON_ALLOW_NUL, &e);
    qc_buf_free(&trimmed);
    if (!parsed) {
      qc_seg_bad(s, "tool arguments not valid JSON: %s", json_string_value(arguments));
      return;
    }
    arguments = parsed;
  }
  const json_t *objects[1] = {arguments};
  const json_t *const *list = objects;
  size_t count = 1;
  if (json_is_array(arguments)) {
    count = json_array_size(arguments);
    list = NULL;
  } else if (!json_is_object(arguments)) {
    qc_seg_bad(s, "unsupported arguments type");
  }
  for (size_t i = 0; i < count && !s->failed; ++i) {
    const json_t *object = list ? list[i] : json_array_get(arguments, i);
    if (!json_is_object(object)) {
      qc_seg_bad(s, "list argument element must be dict");
      break;
    }
    const char *key;
    size_t key_len;
    json_t *value;
    json_object_keylen_foreach((json_t *)object, key, key_len, value) {
      if (qc_buf_puts(body, "<parameter=") || qc_buf_put(body, key, key_len) ||
          qc_buf_puts(body, ">\n"))
        qc_seg_bad(s, "out of memory");
      qc_seg_as_text(s, value, body);
      if (qc_buf_puts(body, "\n</parameter>\n"))
        qc_seg_bad(s, "out of memory");
    }
  }
  json_decref(parsed);
}

static void tool_call(qc_segments *s, const json_t *tc) {
  const json_t *source = tc, *function = json_object_get(tc, "function");
  if (json_is_object(function))
    source = function;
  const json_t *name = json_object_get(source, "name");
  if (name && !json_is_string(name)) {
    qc_seg_bad(s, "a tool call's name must be a string");
    return;
  }
  qc_buf body = {0};
  if (qc_buf_puts(&body, "<function=") ||
      (name && qc_buf_put(&body, json_string_value(name), json_string_length(name))) ||
      qc_buf_puts(&body, ">\n"))
    qc_seg_bad(s, "out of memory");
  tool_arguments(s, json_object_get(source, "arguments"), &body);
  if (qc_buf_puts(&body, "</function>\n"))
    qc_seg_bad(s, "out of memory");
  qc_seg_sp(s, "<tool_call>\n");
  qc_seg_dt(s, body.data, body.len);
  qc_seg_sp(s, "</tool_call>");
  qc_buf_free(&body);
}

static void render_assistant(qc_segments *s, const json_t *m, int thinking_off) {
  (void)thinking_off;
  qc_seg_sp(s, "<|im_start|>assistant\n");
  size_t start = s->count;
  render_content(s, json_object_get(m, "content"));
  size_t end = s->count;
  if (s->failed)
    return;
  for (size_t i = start; i < end; ++i) {
    qc_segment *g = &s->items[i];
    if (g->special)
      break;
    qc_lstrip(g);
    if (g->len)
      break;
  }
  for (size_t i = end; i-- > start;) {
    qc_segment *g = &s->items[i];
    if (g->special)
      break;
    qc_rstrip(g);
    if (g->len)
      break;
  }
  // The content qc_segments move after the think block.
  size_t moved = end - start;
  qc_segment *content = malloc((moved ? moved : 1) * sizeof *content);
  if (!content) {
    qc_seg_bad(s, "out of memory");
    return;
  }
  memcpy(content, s->items + start, moved * sizeof *content);
  s->count = start;
  qc_buf r = {0}, stripped = {0};
  qc_reasoning_text(s, json_object_get(m, "reasoning_content"), &r);
  if (r.len)
    qc_strip_copy(r.data, r.len, &stripped, s);
  qc_seg_sp(s, "<think>");
  qc_seg_dt(s, stripped.data, stripped.len);
  qc_seg_sp(s, "</think>");
  qc_buf_free(&r);
  qc_buf_free(&stripped);
  for (size_t i = 0; i < moved; ++i) {
    // Emptied qc_segments render nothing.
    if (content[i].len)
      qc_seg_add(s, content[i].text, content[i].len, content[i].special);
    free(content[i].text);
  }
  free(content);
  json_t *calls = json_object_get(m, "tool_calls");
  if (json_is_array(calls)) {
    size_t i;
    json_t *tc;
    json_array_foreach(calls, i, tc) tool_call(s, tc);
  } else if (calls && !json_is_null(calls) &&
             !(json_is_array(calls) && !json_array_size(calls))) {
    qc_seg_bad(s, "tool_calls must be a list");
  }
  qc_seg_sp(s, "<|im_end|>");
  qc_seg_sp(s, "\n");
}

static void render_tools(qc_segments *s, const json_t *tools) {
  qc_seg_sp(s, "# Tools\n\nYou may call one or more functions to assist with the user "
        "query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>\n");
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    qc_buf b = {0};
    if (qc_dumps(t, &b))
      qc_seg_bad(s, "out of memory");
    qc_seg_dt(s, b.data, b.len);
    qc_buf_free(&b);
    qc_seg_sp(s, "\n");
  }
  qc_seg_sp(s, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
  qc_seg_sp(s, "<tool_call>\n");
  const char *example = "<function={function-name}>\n<parameter={parameter-name}>\n"
                        "{parameter-value}\n</parameter>\n</function>\n";
  qc_seg_dt(s, example, strlen(example));
  qc_seg_sp(s, "</tool_call>");
}

// _normalize_tools: a new array of {"type": "function", "function": ...}.
static json_t *normalize_tools(qc_segments *s, const json_t *tools) {
  if (!tools || json_is_null(tools) || !json_array_size(tools))
    return NULL;
  json_t *out = json_array();
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    if (!json_is_object(t)) {
      qc_seg_bad(s, "unsupported tool spec");
      break;
    }
    json_t *function = json_object_get(t, "function");
    const char *type = json_string_value(json_object_get(t, "type"));
    if (type && !strcmp(type, "function") && function) {
      json_array_append(out, t);
    } else if (function) {
      json_array_append_new(out, json_pack("{s:s,s:O}", "type", "function",
                                           "function", function));
    } else {
      json_array_append_new(out, json_pack("{s:s,s:O}", "type", "function",
                                           "function", t));
    }
  }
  return out;
}

// _tool_call_id_index: call id -> (1-based position, function name).
static json_t *call_index(const json_t *calls) {
  json_t *index = json_object();
  if (!json_is_array(calls))
    return index;
  size_t i;
  json_t *tc;
  json_array_foreach((json_t *)calls, i, tc) {
    if (!json_is_object(tc))
      continue;
    json_t *id = json_object_get(tc, "id");
    if (!id || json_is_null(id))
      continue;
    qc_buf key = {0};
    if (json_is_string(id))
      qc_buf_put(&key, json_string_value(id), json_string_length(id));
    else
      qc_dumps(id, &key); // str() of a non-string id
    if (key.data && !json_object_getn(index, key.data, key.len)) {
      json_t *function = json_object_get(tc, "function");
      json_t *name = json_is_object(function) ? json_object_get(function, "name")
                                              : json_object_get(tc, "name");
      json_object_setn_new(index, key.data, key.len,
                           json_pack("[I,O]", (json_int_t)(i + 1),
                                     name ? name : json_null()));
    }
    qc_buf_free(&key);
  }
  return index;
}

static int position_order(const void *a, const void *b) {
  const json_int_t *x = a, *y = b;
  return x[0] != y[0] ? (x[0] < y[0] ? -1 : 1) : (x[1] < y[1] ? -1 : x[1] > y[1]);
}

// _reorder_tool_results on a deep copy (messages is modified in place).
static void reorder_tools(json_t *messages) {
  json_t *index = json_object();
  size_t n = json_array_size(messages);
  for (size_t i = 0; i < n;) {
    json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    if (role && !strcmp(role, "assistant")) {
      json_decref(index);
      index = call_index(json_object_get(m, "tool_calls"));
      ++i;
      continue;
    }
    if (!role || strcmp(role, "tool")) {
      ++i;
      continue;
    }
    size_t first = i;
    int unresolved = 0;
    for (; i < n; ++i) {
      json_t *tm = json_array_get(messages, i);
      const char *r = qc_role_of(tm);
      if (!r || strcmp(r, "tool"))
        break;
      json_t *cid = json_object_get(tm, "tool_call_id");
      if (!cid)
        cid = json_object_get(tm, "id");
      json_t *matched = NULL;
      if (cid && !json_is_null(cid)) {
        qc_buf key = {0};
        if (json_is_string(cid))
          qc_buf_put(&key, json_string_value(cid), json_string_length(cid));
        else
          qc_dumps(cid, &key);
        if (key.data)
          matched = json_object_getn(index, key.data, key.len);
        qc_buf_free(&key);
      }
      if (!matched)
        unresolved = 1;
    }
    if (unresolved || i - first < 1)
      continue;
    size_t run = i - first;
    json_int_t (*order)[3] = malloc(run * sizeof *order);
    json_t **copies = malloc(run * sizeof *copies);
    if (!order || !copies) {
      free(order);
      free(copies);
      continue;
    }
    for (size_t k = 0; k < run; ++k) {
      json_t *tm = json_array_get(messages, first + k);
      json_t *cid = json_object_get(tm, "tool_call_id");
      if (!cid)
        cid = json_object_get(tm, "id");
      qc_buf key = {0};
      if (json_is_string(cid))
        qc_buf_put(&key, json_string_value(cid), json_string_length(cid));
      else
        qc_dumps(cid, &key);
      json_t *matched = json_object_getn(index, key.data, key.len);
      qc_buf_free(&key);
      order[k][0] = json_integer_value(json_array_get(matched, 0));
      order[k][1] = (json_int_t)k;
      order[k][2] = (json_int_t)k;
      json_t *copy = json_copy(tm);
      json_t *name = json_array_get(matched, 1);
      if (!json_is_null(name)) {
        json_object_set(copy, "tool", name);
        if (json_object_get(copy, "name"))
          json_object_set(copy, "name", name);
      }
      copies[k] = copy;
    }
    qsort(order, run, sizeof *order, position_order);
    for (size_t k = 0; k < run; ++k)
      json_array_set(messages, first + k, copies[order[k][2]]);
    for (size_t k = 0; k < run; ++k)
      json_decref(copies[k]);
    free(order);
    free(copies);
  }
  json_decref(index);
}

static void encode(qc_segments *s, const json_t *input, const json_t *tools,
                   const qc_options *o) {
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
      qc_seg_bad(s, "unsupported message role: '%s', expected ('system', 'user', "
             "'assistant', 'tool')",
          role ? role : "None");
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
        json_object_set_new(m, "reasoning_content", json_array());
    }
  }
  reorder_tools(messages);
  json_t *normalized = normalize_tools(s, tools);
  static const char *const efforts[] = {"off", "low", "low", "high", "high", "xhigh"};
  char instruction[64];
  snprintf(instruction, sizeof instruction, "Reasoning effort is set to %s.",
           efforts[o->effort]);
  json_array_insert_new(messages, 0,
                        json_pack("{s:s,s:s}", "role", "system", "content",
                                  instruction));
  // The tools join the leading system turn, which is always the effort's.
  n = json_array_size(messages);
  for (size_t i = 0; i < n && !s->failed; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    if (!strcmp(role, "system")) {
      qc_seg_sp(s, "<|im_start|>system\n");
      size_t before = s->count;
      render_content(s, json_object_get(m, "content"));
      int has_text = 0;
      for (size_t k = before; k < s->count; ++k)
        has_text |= s->items[k].len > 0;
      if (i == 0 && normalized) {
        if (has_text)
          qc_seg_sp(s, "\n\n");
        render_tools(s, normalized);
      }
      qc_seg_sp(s, "<|im_end|>\n");
    } else if (!strcmp(role, "user")) {
      qc_seg_sp(s, "<|im_start|>user\n");
      render_content(s, json_object_get(m, "content"));
      qc_seg_sp(s, "<|im_end|>\n");
    } else if (!strcmp(role, "assistant")) {
      render_assistant(s, m, o->effort == QC_EFFORT_OFF);
    } else {
      qc_seg_sp(s, "<|im_start|>tool\n");
      render_content(s, json_object_get(m, "content"));
      qc_seg_sp(s, "\n<|im_end|>\n");
    }
  }
  if (o->generation_prompt) {
    qc_seg_sp(s, "<|im_start|>assistant\n");
    qc_seg_sp(s, "<think>");
    if (o->effort == QC_EFFORT_OFF)
      qc_seg_sp(s, "</think>");
  }
  json_decref(normalized);
  json_decref(messages);
}

static uint32_t qwen4_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  uint32_t n = 0;
  int32_t a = qt_special(t, "<|im_end|>");
  int32_t b = qt_special(t, "<|endoftext|>");
  if (a >= 0)
    stops[n++] = (uint32_t)a;
  if (b >= 0 && (!n || (uint32_t)b != stops[0]))
    stops[n++] = (uint32_t)b;
  return n;
}

static uint32_t qwen4_reasoning_close_id(const qt_tokenizer *t) {
  return qc_special_id(t, "</think>");
}

static int qwen4_render(const qt_tokenizer *t, qc_segments *s,
                        const json_t *messages, const json_t *tools,
                        const qc_options *o, qt_ids *ids, qc_buf *text) {
  encode(s, messages, tools, o);
  return qc_render_segments(t, s, ids, text);
}

static void qwen4_parser_init(qc_parser *p, const qt_tokenizer *t,
                              int in_reasoning) {
  qc_parser_init_xml(p, t, in_reasoning, "<|endoftext|>");
}

static int qwen4_read_call(qc_parser *p) {
  return qc_xml_read_call(p, qc_decode_value_json, 0);
}

const qc_chat_ops qc_qwen4_chat_ops = {
    .format = QT_FORMAT_QWEN4,
    .stop_ids = qwen4_stop_ids,
    .reasoning_close_id = qwen4_reasoning_close_id,
    .render = qwen4_render,
    .parser_init = qwen4_parser_init,
    .parser_push = qc_parser_push_default,
    .read_call = qwen4_read_call,
};

const qc_chat_ops qc_qwen4_exp_chat_ops = {
    .format = QT_FORMAT_QWEN4_EXP,
    .stop_ids = qwen4_stop_ids,
    .reasoning_close_id = qwen4_reasoning_close_id,
    .render = qwen4_render,
    .parser_init = qwen4_parser_init,
    .parser_push = qc_parser_push_default,
    .read_call = qwen4_read_call,
};
