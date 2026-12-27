// Thin pure-C23 translator for Anthropic Messages API (/v1/messages).
#include "api_anthropic.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int qa_fail(char *err, size_t err_size, const char *fmt, ...) {
  if (err && err_size) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(err, err_size, fmt, args);
    va_end(args);
  }
  return -1;
}

static int append_text_buf(char **buf, size_t *len, size_t *cap,
                           const char *src, size_t n) {
  if (!n)
    return 0;
  if (*len + n + 1 > *cap) {
    size_t ncap = *cap ? *cap * 2 : 128;
    while (ncap < *len + n + 1)
      ncap *= 2;
    char *grown = realloc(*buf, ncap);
    if (!grown)
      return -1;
    *buf = grown;
    *cap = ncap;
  }
  memcpy(*buf + *len, src, n);
  *len += n;
  (*buf)[*len] = 0;
  return 0;
}

static int flatten_text_blocks(const json_t *val, char **out, size_t *out_len,
                               const char *field, char *err, size_t err_size) {
  *out = NULL;
  *out_len = 0;
  if (!val)
    return 0;
  if (json_is_string(val)) {
    const char *s = json_string_value(val);
    size_t n = json_string_length(val);
    size_t cap = 0;
    if (n && append_text_buf(out, out_len, &cap, s, n))
      return qa_fail(err, err_size, "out of memory");
    if (!*out) {
      *out = calloc(1, 1);
      if (!*out)
        return qa_fail(err, err_size, "out of memory");
    }
    return 0;
  }
  if (!json_is_array(val))
    return qa_fail(err, err_size, "%s must be a string or array of text blocks",
                   field);
  size_t cap = 0, i;
  json_t *blk;
  json_array_foreach(val, i, blk) {
    if (!json_is_object(blk))
      return free(*out), *out = NULL,
             qa_fail(err, err_size, "%s[%zu] must be an object", field, i);
    const char *type = json_string_value(json_object_get(blk, "type"));
    if (!type || strcmp(type, "text") != 0)
      return free(*out), *out = NULL,
             qa_fail(err, err_size, "%s[%zu] only supports type \"text\"",
                     field, i);
    json_t *txt = json_object_get(blk, "text");
    if (!json_is_string(txt))
      return free(*out), *out = NULL,
             qa_fail(err, err_size, "%s[%zu].text must be a string", field, i);
    if (append_text_buf(out, out_len, &cap, json_string_value(txt),
                        json_string_length(txt)))
      return free(*out), *out = NULL, qa_fail(err, err_size, "out of memory");
  }
  if (!*out) {
    *out = calloc(1, 1);
    if (!*out)
      return qa_fail(err, err_size, "out of memory");
  }
  return 0;
}

static json_t *image_block_to_openai(const json_t *blk, char *err,
                                     size_t err_size) {
  const json_t *src = json_object_get(blk, "source");
  if (!json_is_object(src)) {
    qa_fail(err, err_size, "image block missing source object");
    return NULL;
  }
  const char *stype = json_string_value(json_object_get(src, "type"));
  if (!stype || strcmp(stype, "base64") != 0) {
    qa_fail(err, err_size, "only base64 image sources are supported");
    return NULL;
  }
  const char *media = json_string_value(json_object_get(src, "media_type"));
  const char *data = json_string_value(json_object_get(src, "data"));
  size_t dlen = data ? json_string_length(json_object_get(src, "data")) : 0;
  if (!media || !*media || !data || !dlen) {
    qa_fail(err, err_size, "base64 image source needs media_type and data");
    return NULL;
  }
  size_t mlen = strlen(media);
  size_t url_len = 5 + mlen + 8 + dlen;
  char *url = malloc(url_len + 1);
  if (!url) {
    qa_fail(err, err_size, "out of memory");
    return NULL;
  }
  memcpy(url, "data:", 5);
  memcpy(url + 5, media, mlen);
  memcpy(url + 5 + mlen, ";base64,", 8);
  memcpy(url + 5 + mlen + 8, data, dlen);
  url[url_len] = 0;
  json_t *part = json_pack("{s:s,s:{s:s%}}", "type", "image_url", "image_url",
                           "url", url, url_len);
  free(url);
  if (!part)
    qa_fail(err, err_size, "out of memory");
  return part;
}

// available: tool name -> whether the next reply may call it. A tool declared
// with defer_loading stays out of the prompt until a message brings it in.
// NULL checks the name without changing its availability.
static int set_available(json_t *available, const char *name, json_t *on, char *err,
                         size_t err_size) {
  if (!name || !json_object_get(available, name))
    return qa_fail(err, err_size, "tool '%s' is not declared in tools", name ? name : "");
  return on && json_object_set(available, name, on)
             ? qa_fail(err, err_size, "out of memory")
             : 0;
}

static json_t *declared_tools(const json_t *tools) {
  json_t *available = json_object(), *tool;
  size_t i;
  json_array_foreach(tools, i, tool) {
    const char *name = json_string_value(json_object_get(tool, "name"));
    if (name)
      json_object_set_new(available, name,
                          json_boolean(!json_is_true(json_object_get(tool, "defer_loading"))));
  }
  return available;
}

// A successful tool search can load deferred tools. A failed search can
// mention a declared name without changing which tools the model can use.
static json_t *load_references(const json_t *content, json_t *available, int failed,
                               char *err, size_t err_size) {
  if (!json_is_array(content))
    return json_incref((json_t *)content);
  json_t *out = json_array(), *blk;
  if (!out)
    goto oom;
  size_t i;
  json_array_foreach(content, i, blk) {
    const char *type = json_string_value(json_object_get(blk, "type"));
    if (!type || strcmp(type, "tool_reference")) {
      if (json_array_append(out, blk))
        goto oom;
      continue;
    }
    const char *name = json_string_value(json_object_get(blk, "tool_name"));
    if (set_available(available, name, failed ? NULL : json_true(), err, err_size)) {
      json_decref(out);
      return NULL;
    }
    json_t *text = json_sprintf("%s%s: %s", i ? "\n" : "",
                                failed ? "Tool reference" : "Loaded tool", name);
    if (json_array_append_new(out, json_pack("{s:s,s:o}", "type", "text", "text", text)))
      goto oom;
  }
  return out;
oom:
  json_decref(out);
  qa_fail(err, err_size, "out of memory");
  return NULL;
}

static int add_tool_result(const json_t *blk, json_t *available, json_t *out_msgs,
                           char *err, size_t err_size) {
  json_t *id = json_object_get(blk, "tool_use_id"), *flag = json_object_get(blk, "is_error");
  if (!json_string_length(id) || strlen(json_string_value(id)) != json_string_length(id))
    return qa_fail(err, err_size, "tool_result requires tool_use_id without NUL");
  if (flag && !json_is_boolean(flag))
    return qa_fail(err, err_size, "tool_result.is_error must be boolean");

  int failed = json_is_true(flag);
  json_t *given = json_object_get(blk, "content");
  json_t *result = given ? load_references(given, available, failed, err, err_size) : NULL;
  char *text = NULL;
  size_t len = 0;
  int bad = (given && !result) ||
            flatten_text_blocks(result, &text, &len, "tool_result.content", err, err_size);
  json_decref(result);
  if (bad)
    return -1;

  // Keep the status for the step budget and show it inside the family's
  // usual tool result, even if the tool supplied no error description.
  json_t *m = failed
      ? json_pack("{s:s,s:O,s:b,s:s+%}", "role", "tool", "tool_call_id", id, "is_error", 1,
                  "content", len ? "[Tool error]\n" : "[Tool error]", text ? text : "", len)
      : json_pack("{s:s,s:O,s:s%}", "role", "tool", "tool_call_id", id,
                  "content", text ? text : "", len);
  free(text);
  return json_array_append_new(out_msgs, m) ? qa_fail(err, err_size, "out of memory") : 0;
}

static int convert_user_message(const json_t *content, json_t *available, json_t *out_msgs,
                                char *err, size_t err_size) {
  if (json_is_string(content)) {
    json_t *m = json_pack("{s:s,s:O}", "role", "user", "content", content);
    if (!m || json_array_append_new(out_msgs, m))
      return json_decref(m), qa_fail(err, err_size, "out of memory");
    return 0;
  }
  if (!json_is_array(content))
    return qa_fail(err, err_size,
                   "user message content must be a string or array");
  json_t *parts = json_array();
  if (!parts)
    return qa_fail(err, err_size, "out of memory");
  size_t i;
  json_t *blk;
  json_array_foreach(content, i, blk) {
    if (!json_is_object(blk)) {
      json_decref(parts);
      return qa_fail(err, err_size, "user content[%zu] must be an object", i);
    }
    const char *type = json_string_value(json_object_get(blk, "type"));
    if (!type) {
      json_decref(parts);
      return qa_fail(err, err_size, "user content[%zu] missing type", i);
    }
    if (!strcmp(type, "text")) {
      json_t *txt = json_object_get(blk, "text");
      if (!json_is_string(txt)) {
        json_decref(parts);
        return qa_fail(err, err_size, "user text block requires string text");
      }
      json_t *p = json_pack("{s:s,s:O}", "type", "text", "text", txt);
      if (!p || json_array_append_new(parts, p)) {
        json_decref(p);
        json_decref(parts);
        return qa_fail(err, err_size, "out of memory");
      }
    } else if (!strcmp(type, "image")) {
      json_t *p = image_block_to_openai(blk, err, err_size);
      if (!p || json_array_append_new(parts, p)) {
        json_decref(p);
        json_decref(parts);
        return -1;
      }
    } else if (!strcmp(type, "tool_result")) {
      if (add_tool_result(blk, available, out_msgs, err, err_size)) {
        json_decref(parts);
        return -1;
      }
    } else {
      json_decref(parts);
      return qa_fail(err, err_size, "unsupported user content block type '%s'",
                     type);
    }
  }
  if (json_array_size(parts) > 0) {
    json_t *m = json_pack("{s:s,s:o}", "role", "user", "content", parts);
    if (!m || json_array_append_new(out_msgs, m)) {
      json_decref(m);
      return qa_fail(err, err_size, "out of memory");
    }
    return 0;
  }
  json_decref(parts);
  return 0;
}

static int convert_assistant_message(const json_t *content, json_t *out_msgs,
                                     char *err, size_t err_size) {
  if (json_is_string(content)) {
    json_t *m = json_pack("{s:s,s:O}", "role", "assistant", "content", content);
    if (!m || json_array_append_new(out_msgs, m))
      return json_decref(m), qa_fail(err, err_size, "out of memory");
    return 0;
  }
  if (!json_is_array(content))
    return qa_fail(err, err_size,
                   "assistant message content must be a string or array");
  char *text = NULL, *think = NULL;
  size_t text_len = 0, text_cap = 0, think_len = 0, think_cap = 0;
  json_t *calls = json_array();
  if (!calls)
    return qa_fail(err, err_size, "out of memory");
  size_t i;
  json_t *blk;
  json_array_foreach(content, i, blk) {
    if (!json_is_object(blk))
      goto oom_or_err;
    const char *type = json_string_value(json_object_get(blk, "type"));
    if (!type) {
      qa_fail(err, err_size, "assistant content[%zu] missing type", i);
      goto fail;
    }
    if (!strcmp(type, "text")) {
      json_t *t = json_object_get(blk, "text");
      if (!json_is_string(t)) {
        qa_fail(err, err_size, "assistant text block requires string text");
        goto fail;
      }
      if (append_text_buf(&text, &text_len, &text_cap, json_string_value(t),
                          json_string_length(t)))
        goto oom;
    } else if (!strcmp(type, "thinking")) {
      json_t *t = json_object_get(blk, "thinking");
      if (!json_is_string(t)) {
        qa_fail(err, err_size, "thinking block requires string thinking");
        goto fail;
      }
      if (append_text_buf(&think, &think_len, &think_cap, json_string_value(t),
                          json_string_length(t)))
        goto oom;
    } else if (!strcmp(type, "tool_use")) {
      const char *id = json_string_value(json_object_get(blk, "id"));
      const char *name = json_string_value(json_object_get(blk, "name"));
      json_t *input = json_object_get(blk, "input");
      if (!id || !*id || !name || !*name) {
        qa_fail(err, err_size, "tool_use requires nonempty id and name");
        goto fail;
      }
      char *args = NULL;
      if (input) {
        if (!json_is_object(input)) {
          qa_fail(err, err_size, "tool_use.input must be a JSON object");
          goto fail;
        }
        args = json_dumps(input, JSON_COMPACT);
      } else {
        args = strdup("{}");
      }
      if (!args)
        goto oom;
      json_t *tc = json_pack("{s:s,s:s,s:{s:s,s:s}}", "id", id, "type",
                             "function", "function", "name", name, "arguments",
                             args);
      free(args);
      if (!tc || json_array_append_new(calls, tc)) {
        json_decref(tc);
        goto oom;
      }
    } else {
      qa_fail(err, err_size, "unsupported assistant content block type '%s'",
              type);
      goto fail;
    }
  }
  json_t *m = json_pack("{s:s}", "role", "assistant");
  if (!m)
    goto oom;
  if (text_len)
    json_object_set_new(m, "content", json_stringn(text, text_len));
  else if (json_array_size(calls))
    json_object_set_new(m, "content", json_null());
  else
    json_object_set_new(m, "content", json_string(""));
  if (think_len)
    json_object_set_new(m, "reasoning_content", json_stringn(think, think_len));
  if (json_array_size(calls))
    json_object_set_new(m, "tool_calls", calls);
  else
    json_decref(calls);
  free(text);
  free(think);
  if (json_array_append_new(out_msgs, m)) {
    json_decref(m);
    return qa_fail(err, err_size, "out of memory");
  }
  return 0;

oom_or_err:
  qa_fail(err, err_size, "assistant content[%zu] must be an object", i);
  goto fail;
oom:
  qa_fail(err, err_size, "out of memory");
fail:
  free(text);
  free(think);
  json_decref(calls);
  return -1;
}

static int has_role(const json_t *msgs, size_t i, const char *role) {
  const char *r = json_string_value(json_object_get(json_array_get(msgs, i), "role"));
  return r && !strcmp(r, role);
}

// The effort of the next reply. A change right after new user input holds for
// the reply to it, and one anywhere else from the next new input on.
typedef struct {
  const char *now, *next;
  int new_input; // the last turn is a user turn with more than tool results
} effort_state;

static int read_effort(const json_t *config, const char **level, char *err, size_t err_size) {
  static const char *const levels[] = {"low", "medium", "high", "xhigh", "max"};
  const json_t *v = json_object_get(config, "effort");
  if (!v || json_is_null(v))
    return 0;
  for (size_t i = 0; json_is_string(v) && i < sizeof levels / sizeof *levels; ++i)
    if (!strcmp(json_string_value(v), levels[i])) {
      *level = levels[i];
      return 0;
    }
  return qa_fail(err, err_size, "output_config.effort must be low, medium, high, xhigh or max");
}

static void effort_after_user(effort_state *e, const json_t *content) {
  size_t i;
  json_t *blk;
  e->new_input = json_is_string(content);
  json_array_foreach(content, i, blk) {
    const char *type = json_string_value(json_object_get(blk, "type"));
    e->new_input |= !type || strcmp(type, "tool_result");
  }
  if (e->new_input && e->next) {
    e->now = e->next;
    e->next = NULL;
  }
}

// {"role": "system"} inside messages: an instruction from the operator that
// holds from its place on. Beside text it can add and remove tools or change
// the effort. qc_place_system (src/chat_late_system.c) then finds it a place
// in the model's own format.
static int convert_system_message(const json_t *msgs, size_t at, json_t *available,
                                  effort_state *effort, json_t *out_msgs, char *err,
                                  size_t err_size) {
  const json_t *msg = json_array_get(msgs, at), *content = json_object_get(msg, "content");
  const json_t *config = json_object_get(msg, "output_config");
  const json_t *clear = json_object_get(msg, "clear_at");
  if (!json_is_string(content) && !json_is_array(content))
    return qa_fail(err, err_size, "messages[%zu].content must be a string or array", at);
  size_t n = json_array_size(msgs), size = json_is_string(content) ? json_string_length(content)
                                                                    : json_array_size(content);
  const char *level = NULL;
  if (read_effort(config, &level, err, err_size))
    return -1;
  if (!size && !level)
    return qa_fail(err, err_size, "messages[%zu]: a system message needs content", at);
  if (level)
    *(effort->new_input ? &effort->now : &effort->next) = level;
  if (level && effort->new_input)
    effort->next = NULL;

  int cleared = 0;
  if (clear && !json_is_null(clear)) {
    const char *when = json_string_value(clear);
    if (!when || (strcmp(when, "never") && strcmp(when, "next_user_message")))
      return qa_fail(err, err_size,
                     "messages[%zu].clear_at must be \"never\" or \"next_user_message\"", at);
    if (!strcmp(when, "next_user_message")) {
      if (level)
        return qa_fail(err, err_size, "messages[%zu]: clear_at can't be used with output_config", at);
      for (size_t i = at + 1; i < n; ++i)
        cleared |= has_role(msgs, i, "user");
    }
  }
  if (!size)
    return 0;

  // Neighbouring system messages stand or fall together.
  size_t first = at, last = at;
  while (first && has_role(msgs, first - 1, "system"))
    --first;
  while (last + 1 < n && has_role(msgs, last + 1, "system"))
    ++last;
  if (!first || !has_role(msgs, first - 1, "user") ||
      (last + 1 < n && !has_role(msgs, last + 1, "assistant")))
    return qa_fail(err, err_size,
                   "messages[%zu]: a system message must come right after a user message, and "
                   "be the last message or come before an assistant message", at);

  json_t *texts = json_is_string(content) ? json_incref((json_t *)content) : json_array(), *blk;
  size_t i;
  json_array_foreach(content, i, blk) {
    const char *type = json_string_value(json_object_get(blk, "type"));
    int adds = type && !strcmp(type, "tool_addition");
    if (!adds && (!type || strcmp(type, "tool_removal"))) {
      json_array_append(texts, blk); // flatten_text_blocks refuses anything but text
      continue;
    }
    const json_t *tool = json_object_get(blk, "tool");
    const char *kind = json_string_value(json_object_get(tool, "type"));
    int st = clear && !json_is_null(clear) && strcmp(json_string_value(clear), "never")
                 ? qa_fail(err, err_size, "messages[%zu]: clear_at takes text only", at)
             : !kind || strcmp(kind, "tool_reference")
                 ? qa_fail(err, err_size,
                           "messages[%zu].content[%zu].tool must be a tool_reference to a tool "
                           "declared in tools", at, i)
                 : set_available(available, json_string_value(json_object_get(tool, "name")),
                                 json_boolean(adds), err, err_size);
    if (st) {
      json_decref(texts);
      return -1;
    }
  }
  char field[48], *text = NULL;
  size_t len = 0;
  snprintf(field, sizeof field, "messages[%zu].content", at);
  int st = flatten_text_blocks(texts, &text, &len, field, err, err_size);
  json_decref(texts);
  if (!st && len && !cleared &&
      json_array_append_new(out_msgs, json_pack("{s:s,s:s%}", "role", "system", "content", text,
                                                len)))
    st = qa_fail(err, err_size, "out of memory");
  free(text);
  return st;
}

int qa_to_openai_request(const json_t *in, json_t **openai_out, char *err,
                         size_t err_size) {
  *openai_out = NULL;
  if (!json_is_object(in))
    return qa_fail(err, err_size, "the body is not a JSON object");

  json_t *max_tok = json_object_get(in, "max_tokens");
  if (!json_is_integer(max_tok) || json_integer_value(max_tok) <= 0)
    return qa_fail(err, err_size, "max_tokens must be a positive integer");

  json_t *in_msgs = json_object_get(in, "messages");
  if (!json_is_array(in_msgs) || json_array_size(in_msgs) == 0)
    return qa_fail(err, err_size, "messages must be a nonempty array");

  json_t *out = json_object();
  json_t *out_msgs = json_array();
  if (!out || !out_msgs) {
    json_decref(out);
    json_decref(out_msgs);
    return qa_fail(err, err_size, "out of memory");
  }
  json_object_set_new(out, "messages", out_msgs);
  json_object_set(out, "max_tokens", max_tok);

  json_t *model = json_object_get(in, "model");
  if (model) {
    if (!json_is_string(model))
      return json_decref(out), qa_fail(err, err_size, "model must be a string");
    json_object_set(out, "model", model);
  }

  json_t *sys = json_object_get(in, "system");
  if (sys) {
    char *stext = NULL;
    size_t slen = 0;
    if (flatten_text_blocks(sys, &stext, &slen, "system", err, err_size))
      return json_decref(out), -1;
    if (slen) {
      json_t *sm = json_pack("{s:s,s:s%}", "role", "system", "content", stext,
                             slen);
      if (!sm || json_array_append_new(out_msgs, sm)) {
        free(stext);
        json_decref(sm);
        json_decref(out);
        return qa_fail(err, err_size, "out of memory");
      }
    }
    free(stext);
  }

  effort_state effort = {0};
  if (read_effort(json_object_get(in, "output_config"), &effort.now, err, err_size))
    return json_decref(out), -1;
  // Kept in out until the tools are written, so that every return frees it.
  json_t *available = declared_tools(json_object_get(in, "tools"));
  if (!available || json_object_set_new(out, "tools", available))
    return json_decref(out), qa_fail(err, err_size, "out of memory");

  size_t i;
  json_t *msg;
  json_array_foreach(in_msgs, i, msg) {
    if (!json_is_object(msg))
      return json_decref(out),
             qa_fail(err, err_size, "messages[%zu] must be an object", i);
    const char *role = json_string_value(json_object_get(msg, "role"));
    json_t *content = json_object_get(msg, "content");
    if (!role || !content)
      return json_decref(out),
             qa_fail(err, err_size, "messages[%zu] needs role and content", i);
    if (!strcmp(role, "user")) {
      if (convert_user_message(content, available, out_msgs, err, err_size))
        return json_decref(out), -1;
      effort_after_user(&effort, content);
    } else if (!strcmp(role, "assistant")) {
      if (convert_assistant_message(content, out_msgs, err, err_size))
        return json_decref(out), -1;
      effort.new_input = 0;
    } else if (!strcmp(role, "system")) {
      if (convert_system_message(in_msgs, i, available, &effort, out_msgs, err, err_size))
        return json_decref(out), -1;
    } else {
      return json_decref(out),
             qa_fail(err, err_size,
                     "messages[%zu].role must be \"user\", \"assistant\" or \"system\"", i);
    }
  }

  json_t *stream = json_object_get(in, "stream");
  if (stream) {
    if (!json_is_boolean(stream))
      return json_decref(out),
             qa_fail(err, err_size, "stream must be a boolean");
    json_object_set(out, "stream", stream);
    if (json_is_true(stream))
      json_object_set_new(out, "stream_options",
                          json_pack("{s:b}", "include_usage", 1));
  }

  static const char *const passthrough[] = {"temperature", "top_p", "top_k",
                                           "quench_schema_prompt"};
  for (size_t k = 0; k < sizeof passthrough / sizeof *passthrough; ++k) {
    json_t *v = json_object_get(in, passthrough[k]);
    if (v && json_object_set(out, passthrough[k], v))
      return json_decref(out), qa_fail(err, err_size, "out of memory");
  }

  json_t *stops = json_object_get(in, "stop_sequences");
  if (stops) {
    if (!json_is_array(stops))
      return json_decref(out),
             qa_fail(err, err_size, "stop_sequences must be an array");
    if (json_array_size(stops) > 0)
      json_object_set(out, "stop", stops);
  }

  json_t *meta = json_object_get(in, "metadata");
  if (json_is_object(meta)) {
    json_t *uid = json_object_get(meta, "user_id");
    if (json_is_string(uid) && json_string_length(uid) > 0)
      json_object_set(out, "user", uid);
  }

  json_t *thinking = json_object_get(in, "thinking");
  if (thinking) {
    if (!json_is_object(thinking))
      return json_decref(out),
             qa_fail(err, err_size, "thinking must be an object");
    const char *ttype = json_string_value(json_object_get(thinking, "type"));
    if (!ttype)
      return json_decref(out),
             qa_fail(err, err_size, "thinking.type is required");
    if (!strcmp(ttype, "disabled")) {
      json_object_set_new(out, "enable_thinking", json_false());
      effort.now = NULL; // it has nothing left to set
    } else if (!strcmp(ttype, "adaptive")) {
      json_object_set_new(out, "enable_thinking", json_true());
    } else if (!strcmp(ttype, "enabled")) {
      json_object_set_new(out, "enable_thinking", json_true());
      json_t *bt = json_object_get(thinking, "budget_tokens");
      if (bt) {
        if (!json_is_integer(bt) || json_integer_value(bt) <= 0)
          return json_decref(out),
                 qa_fail(err, err_size,
                         "thinking.budget_tokens must be a positive integer");
        json_object_set(out, "reasoning_budget", bt);
      }
    } else {
      return json_decref(out),
             qa_fail(err, err_size,
                     "thinking.type must be \"adaptive\", \"enabled\" or \"disabled\"");
    }
  }
  if (effort.now)
    json_object_set_new(out, "reasoning_effort", json_string(effort.now));

  json_t *tools = json_object_get(in, "tools");
  if (tools) {
    if (!json_is_array(tools))
      return json_decref(out),
             qa_fail(err, err_size, "tools must be an array");
    if (json_array_size(tools) > 0) {
      json_t *otools = json_array();
      if (!otools)
        return json_decref(out), qa_fail(err, err_size, "out of memory");
      json_t *t;
      json_array_foreach(tools, i, t) {
        if (!json_is_object(t)) {
          json_decref(otools);
          json_decref(out);
          return qa_fail(err, err_size, "tools[%zu] must be an object", i);
        }
        // Claude Code offers the provider's web search in a request of its own.
        // There is none here, so the model isn't shown it.
        const json_t *kind = json_object_get(t, "type");
        const char *type = json_string_value(kind);
        if (type && !strncmp(type, "web_search", 10))
          continue;
        if (kind && !json_is_null(kind) && (!type || strcmp(type, "custom"))) {
          qa_fail(err, err_size,
                  "tools[%zu]: tools of type \"%.64s\" are not supported, only \"custom\"", i,
                  type ? type : "");
          json_decref(otools);
          json_decref(out);
          return -1;
        }
        const char *name = json_string_value(json_object_get(t, "name"));
        if (!name || !*name) {
          json_decref(otools);
          json_decref(out);
          return qa_fail(err, err_size, "tools[%zu] requires name", i);
        }
        if (!json_is_true(json_object_get(available, name)))
          continue;
        json_t *fn = json_pack("{s:s}", "name", name);
        json_t *desc = json_object_get(t, "description");
        if (json_is_string(desc))
          json_object_set(fn, "description", desc);
        json_t *schema = json_object_get(t, "input_schema");
        if (schema)
          json_object_set(fn, "parameters", schema);
        else
          json_object_set_new(fn, "parameters",
                              json_pack("{s:s,s:{}}", "type", "object",
                                        "properties"));
        if (json_is_true(json_object_get(t, "strict")))
          json_object_set_new(fn, "strict", json_true());
        json_t *ot = json_pack("{s:s,s:o}", "type", "function", "function", fn);
        if (!ot || json_array_append_new(otools, ot)) {
          json_decref(ot);
          json_decref(otools);
          json_decref(out);
          return qa_fail(err, err_size, "out of memory");
        }
      }
      json_object_set_new(out, "tools", otools); // frees available
    }
  }
  if (!json_array_size(json_object_get(out, "tools")))
    json_object_del(out, "tools");

  json_t *format = json_object_get(json_object_get(in, "output_config"), "format");
  if (format && !json_is_null(format)) {
    const char *type = json_string_value(json_object_get(format, "type"));
    json_t *schema = json_object_get(format, "schema");
    if (!type || strcmp(type, "json_schema") || !json_is_object(schema))
      return json_decref(out),
             qa_fail(err, err_size,
                     "output_config.format needs type \"json_schema\" and a schema object");
    json_object_set_new(out, "response_format",
                        json_pack("{s:s,s:{s:s,s:O}}", "type", "json_schema",
                                  "json_schema", "name", "output", "schema", schema));
  }

  json_t *tc = json_object_get(in, "tool_choice");
  if (tc) {
    const char *tct = json_is_object(tc)
                          ? json_string_value(json_object_get(tc, "type"))
                          : json_string_value(tc);
    if (!tct)
      return json_decref(out),
             qa_fail(err, err_size, "invalid tool_choice");
    if (json_is_true(json_object_get(tc, "disable_parallel_tool_use")))
      json_object_set_new(out, "parallel_tool_calls", json_false());
    if (!strcmp(tct, "none"))
      json_object_set_new(out, "tool_choice", json_string("none"));
    else if (!strcmp(tct, "any"))
      json_object_set_new(out, "tool_choice", json_string("required"));
    else if (!strcmp(tct, "tool"))
      json_object_set_new(out, "tool_choice",
                          json_pack("{s:s,s:{s:O?}}", "type", "function", "function",
                                    "name", json_object_get(tc, "name")));
    else if (strcmp(tct, "auto"))
      return json_decref(out),
             qa_fail(err, err_size, "unsupported tool_choice type '%s'", tct);
  }

  *openai_out = out;
  return 0;
}

size_t qa_ignored_fields(const json_t *in, char *out, size_t size) {
  static const char *const read[] = {
      "model", "messages", "max_tokens", "system", "stream", "temperature", "top_p", "top_k",
      "stop_sequences", "metadata", "thinking", "tools", "tool_choice", "output_config",
      "quench_schema_prompt"};
  size_t len = 0, count = 0;
  const char *name;
  json_t *value;
  if (size)
    out[0] = 0;
  json_object_foreach((json_t *)in, name, value) {
    size_t k = 0;
    while (k < sizeof read / sizeof *read && strcmp(name, read[k]))
      ++k;
    if (k < sizeof read / sizeof *read || json_is_null(value))
      continue;
    // The names are the client's: print them as plain text, cut short.
    char shown[65];
    snprintf(shown, sizeof shown, "%s", name);
    for (char *p = shown; *p; ++p)
      if (*p < 0x21 || *p > 0x7e)
        *p = '?';
    if (len < size)
      len += (size_t)snprintf(out + len, size - len, "%s%s", count ? ", " : "", shown);
    ++count;
  }
  return count;
}

const char *qa_map_stop_reason(const char *finish_reason, int saw_tool_use,
                               int stopped_by_sequence) {
  if (saw_tool_use || (finish_reason && !strcmp(finish_reason, "tool_calls")))
    return "tool_use";
  if (stopped_by_sequence ||
      (finish_reason && !strcmp(finish_reason, "stop_sequence")))
    return "stop_sequence";
  if (finish_reason && !strcmp(finish_reason, "length"))
    return "max_tokens";
  return "end_turn";
}

static json_t *parse_tool_input(const char *arguments_json) {
  if (!arguments_json || !*arguments_json)
    return json_object();
  json_error_t je;
  json_t *parsed = json_loads(arguments_json, 0, &je);
  if (json_is_object(parsed))
    return parsed;
  json_decref(parsed);
  return json_object();
}

// Anthropic counts cached input apart from the rest, OpenAI within it.
static json_t *usage_json(uint32_t prompt, uint32_t output, uint32_t cached) {
  return json_pack("{s:I,s:I,s:I}", "input_tokens",
                   (json_int_t)(prompt > cached ? prompt - cached : 0),
                   "cache_read_input_tokens", (json_int_t)cached, "output_tokens",
                   (json_int_t)output);
}

json_t *qa_build_response(const char *msg_id, const char *model,
                          const char *reasoning, size_t reasoning_len,
                          const char *content, size_t content_len,
                          const json_t *tool_calls, const char *stop_reason,
                          const char *stop_sequence, uint32_t prompt_tokens,
                          uint32_t output_tokens, uint32_t cached_tokens) {
  json_t *blocks = json_array();
  if (!blocks)
    return NULL;
  if (reasoning && reasoning_len)
    json_array_append_new(
        blocks, json_pack("{s:s,s:s%}", "type", "thinking", "thinking",
                          reasoning, reasoning_len));
  if (content && content_len)
    json_array_append_new(blocks, json_pack("{s:s,s:s%}", "type", "text",
                                            "text", content, content_len));
  if (json_is_array(tool_calls)) {
    size_t i;
    json_t *call;
    json_array_foreach(tool_calls, i, call) {
      const char *id = json_string_value(json_object_get(call, "id"));
      const json_t *fn = json_object_get(call, "function");
      const char *name = json_string_value(json_object_get(fn, "name"));
      const char *args = json_string_value(json_object_get(fn, "arguments"));
      if (!id || !name)
        continue;
      json_array_append_new(blocks,
                            json_pack("{s:s,s:s,s:s,s:o}", "type", "tool_use",
                                      "id", id, "name", name, "input",
                                      parse_tool_input(args)));
    }
  }
  json_t *usage = usage_json(prompt_tokens, output_tokens, cached_tokens);
  return json_pack("{s:s,s:s,s:s,s:s,s:o,s:s,s:s?,s:o}", "id",
                   msg_id ? msg_id : "msg_quench", "type", "message", "role",
                   "assistant", "model", model ? model : "", "content", blocks,
                   "stop_reason", stop_reason ? stop_reason : "end_turn",
                   "stop_sequence", stop_sequence, "usage", usage);
}

json_t *qa_error_json(int http_status, const char *type, const char *message) {
  const char *atype = "api_error";
  if (http_status == 400)
    atype = "invalid_request_error";
  else if (http_status == 401)
    atype = "authentication_error";
  else if (http_status == 403)
    atype = "permission_error";
  else if (http_status == 404)
    atype = "not_found_error";
  else if (http_status == 429)
    atype = "rate_limit_error";
  else if (http_status == 503)
    atype = "overloaded_error";
  else if (type && (!strcmp(type, "invalid_request_error") ||
                    !strcmp(type, "authentication_error") ||
                    !strcmp(type, "not_found_error") ||
                    !strcmp(type, "rate_limit_error") ||
                    !strcmp(type, "overloaded_error")))
    atype = type;
  return json_pack("{s:s,s:{s:s,s:s}}", "type", "error", "error", "type", atype,
                   "message", message ? message : "error");
}

static int emit_event(qa_stream *st, const char *event, json_t *payload) {
  if (!payload || st->failed) {
    json_decref(payload);
    st->failed = 1;
    return -1;
  }
  char *body = json_dumps(payload, JSON_COMPACT);
  json_decref(payload);
  if (!body) {
    st->failed = 1;
    return -1;
  }
  size_t elen = strlen(event), blen = strlen(body);
  size_t total = 7 + elen + 7 + blen + 2;
  char *frame = malloc(total + 1);
  if (!frame) {
    free(body);
    st->failed = 1;
    return -1;
  }
  int n = snprintf(frame, total + 1, "event: %s\ndata: %s\n\n", event, body);
  free(body);
  int rc = n > 0 ? st->emit(st->ctx, frame, (size_t)n) : -1;
  free(frame);
  if (rc)
    st->failed = 1;
  return rc;
}

static int close_open_block(qa_stream *st) {
  if (st->block_kind == QA_BLOCK_NONE)
    return 0;
  int idx = st->next_index - 1;
  st->block_kind = QA_BLOCK_NONE;
  return emit_event(
      st, "content_block_stop",
      json_pack("{s:s,s:i}", "type", "content_block_stop", "index", idx));
}

void qa_stream_init(qa_stream *st, qa_emit_fn emit, void *ctx) {
  memset(st, 0, sizeof *st);
  st->emit = emit;
  st->ctx = ctx;
}

int qa_stream_start(qa_stream *st, const char *msg_id, const char *model,
                    uint32_t prompt_tokens) {
  if (st->started)
    return 0;
  st->started = 1;
  json_t *usage = usage_json(prompt_tokens, 0, 0);
  return emit_event(st, "message_start",
                    json_pack("{s:s,s:{s:s,s:s,s:s,s:s,s:[],s:n,s:n,s:o}}",
                              "type", "message_start", "message", "id",
                              msg_id ? msg_id : "msg_quench", "type", "message",
                              "role", "assistant", "model", model ? model : "",
                              "content", "stop_reason", "stop_sequence",
                              "usage", usage));
}

int qa_stream_push_thinking(qa_stream *st, const char *text, size_t len) {
  if (!len || st->finished || st->failed)
    return st->failed ? -1 : 0;
  if (st->block_kind != QA_BLOCK_THINKING) {
    if (close_open_block(st))
      return -1;
    int idx = st->next_index++;
    st->block_kind = QA_BLOCK_THINKING;
    if (emit_event(st, "content_block_start",
                   json_pack("{s:s,s:i,s:{s:s,s:s}}", "type",
                             "content_block_start", "index", idx,
                             "content_block", "type", "thinking", "thinking",
                             "")))
      return -1;
  }
  return emit_event(st, "content_block_delta",
                    json_pack("{s:s,s:i,s:{s:s,s:s%}}", "type",
                              "content_block_delta", "index",
                              st->next_index - 1, "delta", "type",
                              "thinking_delta", "thinking", text, len));
}

int qa_stream_push_text(qa_stream *st, const char *text, size_t len) {
  if (!len || st->finished || st->failed)
    return st->failed ? -1 : 0;
  if (st->block_kind != QA_BLOCK_TEXT) {
    if (close_open_block(st))
      return -1;
    int idx = st->next_index++;
    st->block_kind = QA_BLOCK_TEXT;
    if (emit_event(st, "content_block_start",
                   json_pack("{s:s,s:i,s:{s:s,s:s}}", "type",
                             "content_block_start", "index", idx,
                             "content_block", "type", "text", "text", "")))
      return -1;
  }
  return emit_event(st, "content_block_delta",
                    json_pack("{s:s,s:i,s:{s:s,s:s%}}", "type",
                              "content_block_delta", "index",
                              st->next_index - 1, "delta", "type", "text_delta",
                              "text", text, len));
}

int qa_stream_push_tool_use(qa_stream *st, const char *id, const char *name,
                            const char *arguments_json) {
  if (st->finished || st->failed)
    return st->failed ? -1 : 0;
  if (close_open_block(st))
    return -1;
  int idx = st->next_index++;
  st->saw_tool_use = 1;
  if (emit_event(st, "content_block_start",
                 json_pack("{s:s,s:i,s:{s:s,s:s,s:s,s:{}}}", "type",
                           "content_block_start", "index", idx, "content_block",
                           "type", "tool_use", "id", id ? id : "", "name",
                           name ? name : "", "input")))
    return -1;
  const char *args = arguments_json && *arguments_json ? arguments_json : "{}";
  if (emit_event(st, "content_block_delta",
                 json_pack("{s:s,s:i,s:{s:s,s:s}}", "type",
                           "content_block_delta", "index", idx, "delta", "type",
                           "input_json_delta", "partial_json", args)))
    return -1;
  return emit_event(
      st, "content_block_stop",
      json_pack("{s:s,s:i}", "type", "content_block_stop", "index", idx));
}

int qa_stream_finish(qa_stream *st, const char *stop_reason,
                     const char *stop_sequence, uint32_t prompt_tokens,
                     uint32_t output_tokens, uint32_t cached_tokens) {
  if (st->finished || st->failed)
    return st->failed ? -1 : 0;
  st->finished = 1;
  if (close_open_block(st))
    return -1;
  if (emit_event(st, "message_delta",
                 json_pack("{s:s,s:{s:s,s:s?},s:o}", "type",
                           "message_delta", "delta", "stop_reason",
                           stop_reason ? stop_reason : "end_turn",
                           "stop_sequence", stop_sequence, "usage",
                           usage_json(prompt_tokens, output_tokens, cached_tokens))))
    return -1;
  return emit_event(st, "message_stop",
                    json_pack("{s:s}", "type", "message_stop"));
}

int qa_stream_error(qa_stream *st, const char *type, const char *message) {
  st->finished = 1;
  return emit_event(st, "error", qa_error_json(500, type, message));
}
