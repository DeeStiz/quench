// Muse Glimmer 1.5 chat template renderer and ATEM streaming response parser.
// Matches meta-models/Muse-Glimmer-1.5-30B-INT4/chat_template.jinja.
#include "chat_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static int mg_effort(int enable_thinking, const char *effort, int *out,
                     char *error, size_t size) {
  int level = QC_EFFORT_XHIGH;
  if (enable_thinking == 0)
    return qc_fail(error, size,
                   "Muse Glimmer 1.5 always reasons; enable_thinking=false is "
                   "not supported (use reasoning_effort='low')");
  if (effort) {
    if (!strcmp(effort, "low"))
      level = QC_EFFORT_LOW;
    else if (!strcmp(effort, "medium"))
      level = QC_EFFORT_MEDIUM;
    else if (!strcmp(effort, "high"))
      level = QC_EFFORT_HIGH;
    else if (!strcmp(effort, "xhigh") || !strcmp(effort, "max"))
      level = QC_EFFORT_XHIGH;
    else if (!strcmp(effort, "minimal"))
      level = QC_EFFORT_LOW;
    else
      return qc_fail(error, size,
                     "unsupported reasoning_effort '%s'; expected one of: "
                     "low, medium, high, xhigh",
                     effort);
  }
  *out = level;
  return 0;
}

static uint32_t mg_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  uint32_t n = 0;
  int32_t eot = qt_special(t, "<|eot|>");
  int32_t eos = qt_special(t, "<|end_of_text|>");
  if (eot >= 0)
    stops[n++] = (uint32_t)eot;
  if (eos >= 0 && (!n || (uint32_t)eos != stops[0]))
    stops[n++] = (uint32_t)eos;
  return n;
}

static uint32_t mg_reasoning_close_id(const qt_tokenizer *t) {
  return qc_special_id(t, "<|eom|>");
}

// ---- Template escaping helpers --------------------------------------------

static int buf_put_esc(qc_buf *b, const char *s, size_t n) {
  for (size_t i = 0; i < n;) {
    if (i + 1 < n && s[i] == '<' && s[i + 1] == '|') {
      if (qc_buf_puts(b, "< |"))
        return -1;
      i += 2;
    } else if (i + 7 <= n && !memcmp(s + i, "<image>", 7)) {
      if (qc_buf_puts(b, "< image>"))
        return -1;
      i += 7;
    } else if (i + 7 <= n && !memcmp(s + i, "<video>", 7)) {
      if (qc_buf_puts(b, "< video>"))
        return -1;
      i += 7;
    } else {
      if (qc_buf_put(b, s + i, 1))
        return -1;
      ++i;
    }
  }
  return 0;
}

static int buf_put_esc_header(qc_buf *b, const char *s, size_t n) {
  qc_buf tmp = {0};
  int st = buf_put_esc(&tmp, s, n);
  for (size_t i = 0; !st && i < tmp.len; ++i) {
    char c = tmp.data[i];
    if (c == '\r' || c == '\n')
      c = ' ';
    st = qc_buf_put(b, &c, 1);
  }
  qc_buf_free(&tmp);
  return st;
}

static int buf_put_esc_attr(qc_buf *b, const char *s, size_t n) {
  qc_buf tmp = {0};
  int st = buf_put_esc_header(&tmp, s, n);
  for (size_t i = 0; !st && i < tmp.len; ++i) {
    char c = tmp.data[i];
    if (c == '&')
      st = qc_buf_puts(b, "&amp;");
    else if (c == '"')
      st = qc_buf_puts(b, "&quot;");
    else if (c == '\'')
      st = qc_buf_puts(b, "&#39;");
    else if (c == '<')
      st = qc_buf_puts(b, "&lt;");
    else if (c == '>')
      st = qc_buf_puts(b, "&gt;");
    else
      st = qc_buf_put(b, &c, 1);
  }
  qc_buf_free(&tmp);
  return st;
}

static int buf_put_replaced(qc_buf *b, const char *s, size_t n,
                            const char *from, const char *to) {
  size_t fl = strlen(from);
  for (size_t i = 0; i < n;) {
    if (i + fl <= n && !memcmp(s + i, from, fl)) {
      if (qc_buf_puts(b, to))
        return -1;
      i += fl;
    } else {
      if (qc_buf_put(b, s + i, 1))
        return -1;
      ++i;
    }
  }
  return 0;
}

static int replace_reasoning_effort(qc_buf *b) {
  static const char *const pairs[4][2] = {
      {"Reasoning effort", "Reasoning strength"},
      {"Reasoning Effort", "Reasoning Strength"},
      {"reasoning effort", "reasoning strength"},
      {"REASONING EFFORT", "REASONING STRENGTH"},
  };
  for (int i = 0; i < 4; ++i) {
    qc_buf next = {0};
    if (buf_put_replaced(&next, b->data ? b->data : "", b->len, pairs[i][0],
                         pairs[i][1])) {
      qc_buf_free(&next);
      return -1;
    }
    qc_buf_free(b);
    *b = next;
  }
  return 0;
}

static int contains_ci(const char *hay, size_t n, const char *needle) {
  size_t m = strlen(needle);
  if (m > n)
    return 0;
  for (size_t i = 0; i + m <= n; ++i) {
    size_t j = 0;
    for (; j < m; ++j)
      if (tolower((unsigned char)hay[i + j]) !=
          tolower((unsigned char)needle[j]))
        break;
    if (j == m)
      return 1;
  }
  return 0;
}

static int render_content_buf(qc_segments *s, const json_t *content,
                              qc_buf *out) {
  if (!content || json_is_null(content))
    return 0;
  if (json_is_string(content))
    return buf_put_esc(out, json_string_value(content),
                       json_string_length(content));
  if (!json_is_array(content))
    return qc_seg_bad(s, "message content must be a string or part array");
  size_t i;
  json_t *part;
  json_array_foreach((json_t *)content, i, part) {
    if (!json_is_object(part))
      return qc_seg_bad(s, "content part must be an object");
    const char *type = json_string_value(json_object_get(part, "type"));
    if (!type)
      continue;
    if (!strcmp(type, "image") || !strcmp(type, "input_image") ||
        !strcmp(type, "image_url"))
      return qc_seg_bad(s,
                        "Muse Glimmer 1.5 image inputs are not supported yet");
    if (!strcmp(type, "video") || !strcmp(type, "input_video") ||
        !strcmp(type, "video_url"))
      return qc_seg_bad(s,
                        "Muse Glimmer 1.5 video inputs are not supported yet");
    if (!strcmp(type, "text") || !strcmp(type, "input_text") ||
        !strcmp(type, "output_text")) {
      const json_t *text = json_object_get(part, "text");
      if (json_is_string(text) &&
          buf_put_esc(out, json_string_value(text), json_string_length(text)))
        return qc_seg_bad(s, "out of memory");
    }
  }
  return 0;
}

static int dump_json_esc(qc_buf *out, const json_t *v) {
  qc_buf raw = {0};
  int st = qc_dumps(v, &raw) || buf_put_esc(out, raw.data ? raw.data : "", raw.len);
  qc_buf_free(&raw);
  return st;
}

static int emit_fn_line(qc_buf *out, const char *name, const json_t *fn,
                        int deferred) {
  const json_t *dj = json_object_get(fn, "description");
  const char *desc = json_is_string(dj) ? json_string_value(dj) : "";
  const json_t *p = json_object_get(fn, "parameters");
  if (deferred) {
    qc_buf full_desc = {0};
    int st = qc_buf_puts(&full_desc, desc) ||
             qc_buf_puts(&full_desc,
                         " [deferred: use tool_search to load full schema]");
    json_t *jn = json_string(name);
    json_t *jd = json_string(full_desc.data ? full_desc.data : "");
    qc_buf_free(&full_desc);
    st = st || !jn || !jd || qc_buf_puts(out, "\n{\"name\": ") ||
         dump_json_esc(out, jn) || qc_buf_puts(out, ", \"description\": ") ||
         dump_json_esc(out, jd) || qc_buf_puts(out, ", \"defer_loading\": true}");
    json_decref(jn);
    json_decref(jd);
    return st;
  }
  qc_buf pbuf = {0};
  int st = 0;
  if (!p || json_is_null(p) || (json_is_object(p) && !json_object_size(p))) {
    st = qc_buf_puts(
        &pbuf,
        "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
  } else if (json_is_object(p) && !json_object_get(p, "additionalProperties")) {
    qc_buf raw = {0};
    st = qc_dumps(p, &raw);
    if (!st && raw.len >= 1)
      st = qc_buf_put(&pbuf, raw.data, raw.len - 1) ||
           qc_buf_puts(&pbuf, ", \"additionalProperties\": false}");
    qc_buf_free(&raw);
  } else {
    st = qc_dumps(p, &pbuf);
  }
  json_t *jn = json_string(name);
  json_t *jd = json_string(desc);
  st = st || !jn || !jd || qc_buf_puts(out, "\n{\"name\": ") ||
       dump_json_esc(out, jn) || qc_buf_puts(out, ", \"description\": ") ||
       dump_json_esc(out, jd) || qc_buf_puts(out, ", \"parameters\": ") ||
       buf_put_esc(out, pbuf.data ? pbuf.data : "", pbuf.len) ||
       qc_buf_puts(out, "}");
  json_decref(jn);
  json_decref(jd);
  qc_buf_free(&pbuf);
  return st;
}

static int render_tool_defs(qc_segments *s, const json_t *tools, qc_buf *out) {
  static const char prefix[] =
      "In this environment you have access to a set of tools you can use to "
      "answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block "
      "like the following:\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
      "...\n"
      "</atem:invoke>\n"
      "</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and "
      "objects should use JSON format. Note that spaces for string values are "
      "not stripped. The output is not expected to be valid XML and is parsed "
      "with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n";
  static const char suffix[] =
      "\n\nHere are examples of how to call functions in the tool set. To make "
      "parallel tool calls, emit each call as its own message (one tool call "
      "per message) in consecutive messages, as shown below:\n"
      "(If the tool namespace is not specified, invoke the function directly "
      "as `example_function_name_1` rather than "
      "`example_tool_name_1.example_function_name_1`)\n\n"
      "to=example_tool_name_1.example_function_name_1\n\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls>\n\n"
      "to=example_tool_name_2.example_function_name_2\n\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the "
      "second parameter\n"
      "that can span\n"
      "\"multiple\" lines\n"
      "</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls>\n\n"
      "Tool Use Constraints:\n"
      "You can only invoke one tool call in a single message. To invoke "
      "multiple tools in parallel, emit them across separate messages in the "
      "same assistant turn, one per message.";

  qc_buf meta = {0}, fns = {0};
  int loose = 0, st = 0;
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    if (!json_is_object(tool)) {
      st = qc_seg_bad(s, "unsupported tool spec");
      break;
    }
    const char *type = json_string_value(json_object_get(tool, "type"));
    if (type && !strcmp(type, "namespace")) {
      int ns_def = json_is_true(json_object_get(tool, "defer_loading"));
      const char *ns_name = json_string_value(json_object_get(tool, "name"));
      if (!ns_name) {
        st = qc_seg_bad(s, "namespace tool missing name");
        break;
      }
      const json_t *dj = json_object_get(tool, "description");
      const char *ns_desc = json_is_string(dj) ? json_string_value(dj) : "";
      const json_t *members = json_object_get(tool, "tools");
      int any_t = 0, any_f = 0;
      size_t j;
      json_t *m;
      json_array_foreach((json_t *)members, j, m) {
        const json_t *mfn = json_object_get(m, "function");
        if (!json_is_object(mfn))
          mfn = m;
        const json_t *df = json_object_get(mfn, "defer_loading");
        if (json_is_false(df))
          any_f = 1;
        else
          any_t = 1;
      }
      qc_buf dbuf = {0};
      if (ns_def) {
        if (*ns_desc)
          st = st || qc_buf_puts(&dbuf, ns_desc) || qc_buf_puts(&dbuf, " ");
        st = st || qc_buf_puts(&dbuf,
                               "[deferred: use tool_search to discover functions]");
      } else {
        st = st || qc_buf_puts(&dbuf, ns_desc);
      }
      json_t *jn = json_string(ns_name);
      json_t *jd = json_string(dbuf.data ? dbuf.data : "");
      qc_buf_free(&dbuf);
      st = st || !jn || !jd || qc_buf_puts(&meta, "\n{\"name\": ") ||
           dump_json_esc(&meta, jn) || qc_buf_puts(&meta, ", \"description\": ") ||
           dump_json_esc(&meta, jd) ||
           qc_buf_puts(&meta,
                       ns_def ? ", \"has_deferred_functions\": true}" : "}");
      json_decref(jn);
      json_decref(jd);
      json_array_foreach((json_t *)members, j, m) {
        const json_t *mfn = json_object_get(m, "function");
        if (!json_is_object(mfn))
          mfn = m;
        const char *mname = json_string_value(json_object_get(mfn, "name"));
        if (!mname) {
          st = qc_seg_bad(s, "namespace member missing name");
          break;
        }
        const json_t *df = json_object_get(mfn, "defer_loading");
        int eager = any_t && any_f && json_is_false(df);
        if (!ns_def || eager) {
          qc_buf full = {0};
          st = st || qc_buf_puts(&full, ns_name) || qc_buf_puts(&full, ".") ||
               qc_buf_puts(&full, mname) ||
               emit_fn_line(&fns, full.data, mfn,
                            ns_def ? !eager : json_is_true(df));
          qc_buf_free(&full);
        }
      }
    } else {
      const json_t *fn = json_object_get(tool, "function");
      if (!json_is_object(fn))
        fn = tool;
      const char *name = json_string_value(json_object_get(fn, "name"));
      if (!name) {
        st = qc_seg_bad(s, "tool missing name");
        break;
      }
      if (!loose) {
        st = st || qc_buf_puts(&meta, "\n{\"name\": \"\", \"description\": \"\"}");
        loose = 1;
      }
      st = st || emit_fn_line(&fns, name, fn,
                              json_is_true(json_object_get(fn, "defer_loading")));
    }
    if (st)
      break;
  }
  st = st || qc_buf_puts(out, prefix) || qc_buf_puts(out, "// Tool metadata") ||
       qc_buf_put(out, meta.data ? meta.data : "", meta.len) ||
       qc_buf_puts(out, "\n// Function schemas") ||
       qc_buf_put(out, fns.data ? fns.data : "", fns.len) ||
       qc_buf_puts(out, suffix);
  qc_buf_free(&meta);
  qc_buf_free(&fns);
  return st;
}

static int cmp_strp(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int render_valid_recipients(const json_t *tools, qc_buf *out) {
  int st = qc_buf_puts(
      out,
      "Use the appropriate recipient for each message:\n\n"
      "- \"self\": private reasoning and tool planning.\n"
      "- \"commentary\": user-visible intermediate updates while the assistant "
      "will continue working, including messages sent to the user before or "
      "between tool calls.\n");
  qc_buf recips = {0};
  st = st || qc_buf_puts(&recips, "\"self\", \"commentary\"");
  if (!st && tools && json_is_array(tools) && json_array_size(tools)) {
    size_t n = json_array_size(tools);
    char **names = calloc(n, sizeof *names);
    size_t count = 0;
    int saw_loose = 0;
    size_t i;
    json_t *tool;
    json_array_foreach((json_t *)tools, i, tool) {
      const char *type = json_string_value(json_object_get(tool, "type"));
      qc_buf nm = {0};
      if (type && !strcmp(type, "namespace")) {
        const char *ns = json_string_value(json_object_get(tool, "name"));
        if (ns && !qc_buf_puts(&nm, ns) && !qc_buf_puts(&nm, ".*"))
          names[count++] = strdup(nm.data);
      } else if (!saw_loose) {
        const json_t *fn = json_object_get(tool, "function");
        if (!json_is_object(fn))
          fn = tool;
        const char *fn_name = json_string_value(json_object_get(fn, "name"));
        if (fn_name && !qc_buf_puts(&nm, "[func_name] (e.g., ") &&
            !qc_buf_puts(&nm, fn_name) && !qc_buf_puts(&nm, ")")) {
          names[count++] = strdup(nm.data);
          saw_loose = 1;
        }
      }
      qc_buf_free(&nm);
    }
    if (count > 1)
      qsort(names, count, sizeof *names, cmp_strp);
    for (size_t k = 0; !st && k < count; ++k) {
      if (k && !strcmp(names[k], names[k - 1]))
        continue;
      st = qc_buf_puts(&recips, ", \"") ||
           buf_put_esc_header(&recips, names[k], strlen(names[k])) ||
           qc_buf_puts(&recips, "\"");
    }
    for (size_t k = 0; k < count; ++k)
      free(names[k]);
    free(names);
    st = st || qc_buf_puts(&recips, ", \"user\"") ||
         qc_buf_puts(out,
                     "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
  } else {
    st = st || qc_buf_puts(&recips, ", \"user\"");
  }
  st = st ||
       qc_buf_puts(
           out,
           "- \"user\": messages that end the assistant turn, such as a "
           "completed response or clarification question that waits for the "
           "user's reply; do not use for pre-tool updates or partial responses.\n\n"
           "# Valid recipients: ") ||
       qc_buf_put(out, recips.data ? recips.data : "", recips.len) ||
       qc_buf_puts(out, ".");
  qc_buf_free(&recips);
  return st;
}

static int render_atem_call(qc_segments *s, const json_t *tc, qc_buf *out) {
  const json_t *fn = json_object_get(tc, "function");
  if (!json_is_object(fn))
    return qc_seg_bad(s, "tool call missing function object");
  const char *name = json_string_value(json_object_get(fn, "name"));
  if (!name)
    return qc_seg_bad(s, "tool call missing function.name");
  const json_t *args = json_object_get(fn, "arguments");
  json_t *parsed = NULL;
  if (json_is_string(args)) {
    json_error_t je;
    parsed = json_loadb(json_string_value(args), json_string_length(args), 0, &je);
    if (!json_is_object(parsed)) {
      json_decref(parsed);
      return qc_seg_bad(s, "tool call arguments must be a JSON object");
    }
    args = parsed;
  } else if (!args || json_is_null(args)) {
    parsed = json_object();
    args = parsed;
  } else if (!json_is_object(args)) {
    return qc_seg_bad(s, "tool call arguments must be an object");
  }
  int st = qc_buf_puts(out, "<atem:function_calls>\n<atem:invoke name=\"") ||
           buf_put_esc_attr(out, name, strlen(name)) || qc_buf_puts(out, "\">\n");
  const char *key;
  json_t *val;
  json_object_foreach((json_t *)args, key, val) {
    st = st || qc_buf_puts(out, "<atem:parameter name=\"") ||
         buf_put_esc_attr(out, key, strlen(key)) || qc_buf_puts(out, "\">");
    if (json_is_boolean(val))
      st = st || qc_buf_puts(out, json_is_true(val) ? "true" : "false");
    else if (json_is_null(val))
      st = st || qc_buf_puts(out, "null");
    else if (json_is_object(val) || json_is_array(val))
      st = st || dump_json_esc(out, val);
    else if (json_is_string(val))
      st = st || buf_put_esc(out, json_string_value(val), json_string_length(val));
    else {
      qc_buf nb = {0};
      st = st || qc_dumps(val, &nb) ||
           buf_put_esc(out, nb.data ? nb.data : "", nb.len);
      qc_buf_free(&nb);
    }
    st = st || qc_buf_puts(out, "</atem:parameter>\n");
    if (st)
      break;
  }
  st = st || qc_buf_puts(out, "</atem:invoke>\n</atem:function_calls>");
  json_decref(parsed);
  return st;
}

static int effort_budget(int effort) {
  switch (effort) {
  case QC_EFFORT_LOW:
  case QC_EFFORT_MINIMAL:
    return 8;
  case QC_EFFORT_MEDIUM:
    return 32;
  case QC_EFFORT_HIGH:
    return 256;
  case QC_EFFORT_XHIGH:
  default:
    return 512;
  }
}

static const char *lookup_tool_name(const json_t *messages, const char *tcid) {
  size_t i;
  json_t *m;
  json_array_foreach((json_t *)messages, i, m) {
    const json_t *calls = json_object_get(m, "tool_calls");
    size_t j;
    json_t *tc;
    json_array_foreach((json_t *)calls, j, tc) {
      const char *id = json_string_value(json_object_get(tc, "id"));
      if (id && !strcmp(id, tcid)) {
        const char *name =
            json_string_value(json_object_get(json_object_get(tc, "function"), "name"));
        if (name)
          return name;
      }
    }
  }
  return tcid;
}

static int mg_render(const qt_tokenizer *t, qc_segments *s,
                     const json_t *messages, const json_t *tools,
                     const qc_options *o, qt_ids *ids, qc_buf *text) {
  int effort = o ? o->effort : QC_EFFORT_XHIGH;
  int gen_prompt = o ? o->generation_prompt : 1;
  size_t n_msg = json_array_size(messages);
  size_t start = 0;
  qc_buf instructions = {0};
  if (n_msg) {
    const json_t *m0 = json_array_get(messages, 0);
    const char *r0 = qc_role_of(m0);
    if (r0 && (!strcmp(r0, "system") || !strcmp(r0, "developer"))) {
      if (render_content_buf(s, json_object_get(m0, "content"), &instructions) ||
          replace_reasoning_effort(&instructions)) {
        qc_buf_free(&instructions);
        return s->failed ? -1 : qc_seg_bad(s, "out of memory");
      }
      start = 1;
    }
  }

  qc_buf sys = {0};
  int st = qc_buf_puts(
      &sys,
      "You are an open source large language model trained by Meta "
      "Superintelligence Labs\n\n"
      "Knowledge cutoff: 2026-02-28.");
  if (!st && instructions.len)
    st = qc_buf_puts(&sys, "\n\n") ||
         qc_buf_put(&sys, instructions.data, instructions.len);
  if (!st && tools && json_is_array(tools) && json_array_size(tools)) {
    qc_buf td = {0};
    st = render_tool_defs(s, tools, &td) || qc_buf_puts(&sys, "\n\n") ||
         qc_buf_put(&sys, td.data ? td.data : "", td.len);
    qc_buf_free(&td);
  }
  if (!st && !contains_ci(instructions.data ? instructions.data : "",
                          instructions.len, "reasoning strength:")) {
    char line[64];
    snprintf(line, sizeof line, "\n\nReasoning strength: %d.",
             effort_budget(effort));
    st = qc_buf_puts(&sys, line);
  }
  if (!st) {
    qc_buf rec = {0};
    st = render_valid_recipients(tools, &rec) || qc_buf_puts(&sys, "\n\n") ||
         qc_buf_put(&sys, rec.data ? rec.data : "", rec.len);
    qc_buf_free(&rec);
  }
  qc_buf_free(&instructions);
  if (st || s->failed) {
    qc_buf_free(&sys);
    return -1;
  }

  qc_seg_sp(s, "<|begin_of_text|>");
  qc_seg_sp(s, "<|start|>");
  qc_seg_dt(s, "system", 6);
  qc_seg_sp(s, "<|message|>");
  qc_seg_dt(s, sys.data, sys.len);
  qc_seg_sp(s, "<|eot|>");
  qc_buf_free(&sys);

  for (size_t i = start; i < n_msg && !s->failed; ++i) {
    const json_t *m = json_array_get(messages, i);
    const char *role = qc_role_of(m);
    if (!role) {
      qc_seg_bad(s, "message missing role");
      break;
    }
    const char *next_role =
        i + 1 < n_msg ? qc_role_of(json_array_get(messages, i + 1)) : NULL;
    const char *end_tok =
        (next_role && !strcmp(next_role, role)) ? "<|eom|>" : "<|eot|>";

    if (!strcmp(role, "system") || !strcmp(role, "developer")) {
      qc_buf c = {0};
      render_content_buf(s, json_object_get(m, "content"), &c);
      qc_seg_sp(s, "<|start|>");
      qc_seg_dt(s, role, strlen(role));
      qc_seg_sp(s, "<|message|>");
      if (c.len)
        qc_seg_dt(s, c.data, c.len);
      qc_seg_sp(s, "<|eot|>");
      qc_buf_free(&c);
    } else if (!strcmp(role, "user")) {
      qc_buf c = {0};
      const json_t *ts = json_object_get(m, "timestamp");
      if (json_is_true(json_object_get(m, "render_timestamp")) &&
          json_is_string(ts) && json_string_length(ts)) {
        qc_buf_puts(&c, "[");
        buf_put_esc_header(&c, json_string_value(ts), json_string_length(ts));
        qc_buf_puts(&c, "] ");
      }
      render_content_buf(s, json_object_get(m, "content"), &c);
      qc_seg_sp(s, "<|start|>");
      qc_seg_dt(s, "user", 4);
      qc_seg_sp(s, "<|message|>");
      if (c.len)
        qc_seg_dt(s, c.data, c.len);
      qc_seg_sp(s, "<|eot|>");
      qc_buf_free(&c);
    } else if (!strcmp(role, "tool")) {
      const char *tname = json_string_value(json_object_get(m, "name"));
      if (!tname || !*tname) {
        const char *tcid =
            json_string_value(json_object_get(m, "tool_call_id"));
        if (tcid && *tcid)
          tname = lookup_tool_name(messages, tcid);
      }
      if (!tname || !*tname) {
        qc_seg_bad(s, "tool message has no name and no matching tool_call_id");
        break;
      }
      qc_buf hdr = {0}, body = {0};
      qc_buf_puts(&hdr, "tool ");
      buf_put_esc_header(&hdr, tname, strlen(tname));
      qc_buf_puts(&body, "<tool_output name=\"");
      buf_put_esc_attr(&body, tname, strlen(tname));
      qc_buf_puts(&body, "\">\n");
      render_content_buf(s, json_object_get(m, "content"), &body);
      qc_buf_puts(&body, "\n</tool_output>");
      qc_seg_sp(s, "<|start|>");
      qc_seg_dt(s, hdr.data, hdr.len);
      qc_seg_sp(s, "<|message|>");
      qc_seg_dt(s, body.data, body.len);
      qc_seg_sp(s, "<|eot|>");
      qc_buf_free(&hdr);
      qc_buf_free(&body);
    } else if (!strcmp(role, "assistant")) {
      qc_buf rbuf = {0};
      const json_t *rj = json_object_get(m, "reasoning_content");
      if (!rj || json_is_null(rj))
        rj = json_object_get(m, "reasoning");
      if (rj && !json_is_null(rj)) {
        qc_buf raw = {0};
        qc_reasoning_text(s, rj, &raw);
        if (raw.len)
          buf_put_esc(&rbuf, raw.data, raw.len);
        qc_buf_free(&raw);
      }
      if (rbuf.len) {
        qc_seg_sp(s, "<|start|>");
        qc_seg_dt(s, "assistant to=self", 17);
        qc_seg_sp(s, "<|message|>");
        qc_seg_dt(s, rbuf.data, rbuf.len);
        qc_seg_sp(s, "<|eom|>");
      }
      qc_buf body = {0};
      render_content_buf(s, json_object_get(m, "content"), &body);
      const json_t *calls = json_object_get(m, "tool_calls");
      if (json_is_array(calls) && json_array_size(calls)) {
        if (body.len) {
          qc_seg_sp(s, "<|start|>");
          qc_seg_dt(s, "assistant to=commentary", 23);
          qc_seg_sp(s, "<|message|>");
          qc_seg_dt(s, body.data, body.len);
          qc_seg_sp(s, "<|eom|>");
        }
        size_t j, nc = json_array_size(calls);
        json_t *tc;
        json_array_foreach((json_t *)calls, j, tc) {
          const char *fn_name = json_string_value(
              json_object_get(json_object_get(tc, "function"), "name"));
          if (!fn_name) {
            qc_seg_bad(s, "tool call missing function.name");
            break;
          }
          qc_buf hdr = {0}, call_xml = {0};
          qc_buf_puts(&hdr, "assistant to=");
          buf_put_esc_header(&hdr, fn_name, strlen(fn_name));
          if (render_atem_call(s, tc, &call_xml)) {
            qc_buf_free(&hdr);
            qc_buf_free(&call_xml);
            break;
          }
          qc_seg_sp(s, "<|start|>");
          qc_seg_dt(s, hdr.data, hdr.len);
          qc_seg_sp(s, "<|message|>");
          qc_seg_dt(s, call_xml.data, call_xml.len);
          qc_seg_sp(s, j + 1 == nc ? end_tok : "<|eom|>");
          qc_buf_free(&hdr);
          qc_buf_free(&call_xml);
        }
      } else if (body.len || !rbuf.len) {
        const char *recip = json_string_value(json_object_get(m, "recipient"));
        if (!recip || !*recip)
          recip = "user";
        int end_turn = 0;
        if (!strcmp(recip, "user"))
          end_turn = 1;
        else if (!strcmp(recip, "self") || !strcmp(recip, "commentary"))
          end_turn = 0;
        else if (json_is_boolean(json_object_get(m, "end_turn")))
          end_turn = json_is_true(json_object_get(m, "end_turn"));
        qc_buf hdr = {0};
        qc_buf_puts(&hdr, "assistant to=");
        buf_put_esc_header(&hdr, recip, strlen(recip));
        qc_seg_sp(s, "<|start|>");
        qc_seg_dt(s, hdr.data, hdr.len);
        qc_seg_sp(s, "<|message|>");
        if (body.len)
          qc_seg_dt(s, body.data, body.len);
        qc_seg_sp(s, end_turn ? "<|eot|>" : "<|eom|>");
        qc_buf_free(&hdr);
      }
      qc_buf_free(&rbuf);
      qc_buf_free(&body);
    } else {
      qc_seg_bad(s, "unsupported message role '%s'", role);
      break;
    }
  }
  if (!s->failed && gen_prompt) {
    qc_seg_sp(s, "<|start|>");
    qc_seg_dt(s, "assistant", 9);
  }
  if (s->failed)
    return -1;
  return qc_render_segments(t, s, ids, text);
}

// ---- Streaming parser -----------------------------------------------------

static int unesc_attr(const char *s, size_t n, qc_buf *out) {
  for (size_t i = 0; i < n;) {
    if (s[i] == '&') {
      if (i + 4 <= n && !memcmp(s + i, "&lt;", 4)) {
        if (qc_buf_put(out, "<", 1)) return -1;
        i += 4;
      } else if (i + 4 <= n && !memcmp(s + i, "&gt;", 4)) {
        if (qc_buf_put(out, ">", 1)) return -1;
        i += 4;
      } else if (i + 6 <= n && !memcmp(s + i, "&quot;", 6)) {
        if (qc_buf_put(out, "\"", 1)) return -1;
        i += 6;
      } else if (i + 5 <= n && !memcmp(s + i, "&#39;", 5)) {
        if (qc_buf_put(out, "'", 1)) return -1;
        i += 5;
      } else if (i + 5 <= n && !memcmp(s + i, "&amp;", 5)) {
        if (qc_buf_put(out, "&", 1)) return -1;
        i += 5;
      } else {
        if (qc_buf_put(out, s + i, 1)) return -1;
        ++i;
      }
    } else {
      if (qc_buf_put(out, s + i, 1)) return -1;
      ++i;
    }
  }
  return 0;
}

static int mg_read_call(qc_parser *p) {
  const char *s = p->call.data ? p->call.data : "";
  size_t n = p->call.len;
  const char *inv = qc_str_find(s, n, "<atem:invoke name=\"");
  if (!inv)
    return -1;
  const char *name_s = inv + 19;
  const char *name_e = qc_str_find(name_s, n - (size_t)(name_s - s), "\">");
  if (!name_e)
    return -1;
  qc_buf nm = {0};
  if (unesc_attr(name_s, (size_t)(name_e - name_s), &nm) || !nm.len) {
    qc_buf_free(&nm);
    return -1;
  }
  const char *body_end = s + n;
  const json_t *schemas = qc_tool_properties(p->tools, nm.data);
  json_t *args_obj = json_object();
  const char *cur = name_e + 2;
  while (cur < body_end) {
    const char *open =
        qc_str_find(cur, (size_t)(body_end - cur), "<atem:parameter name=\"");
    // The call ends at this tag, unless it is part of a value.
    const char *close = qc_str_find(cur, (size_t)(body_end - cur), "</atem:invoke>");
    if (!open || (close && close < open))
      break;
    const char *k_s = open + 22;
    const char *k_e = qc_str_find(k_s, (size_t)(body_end - k_s), "\">");
    if (!k_e)
      break;
    const char *v_s = k_e + 2;
    const char *v_e =
        qc_str_find(v_s, (size_t)(body_end - v_s), "</atem:parameter>");
    if (!v_e)
      break;
    qc_buf k = {0};
    unesc_attr(k_s, (size_t)(k_e - k_s), &k);
    json_object_set_new(
        args_obj, k.data ? k.data : "",
        qc_decode_value_json(v_s, (size_t)(v_e - v_s),
                             json_object_get(schemas, k.data ? k.data : "")));
    qc_buf_free(&k);
    cur = v_e + 17;
  }
  qc_buf args = {0};
  qc_dumps(args_obj, &args);
  if (p->sink.tool_call)
    p->sink.tool_call(p->sink.context, nm.data, args.data ? args.data : "{}");
  ++p->calls;
  qc_buf_free(&args);
  json_decref(args_obj);
  qc_buf_free(&nm);
  return 0;
}

static void mg_parser_init(qc_parser *p, const qt_tokenizer *t,
                           int in_reasoning) {
  (void)in_reasoning;
  p->call_open = qc_special_id(t, "<|start|>");
  p->text_open = qc_special_id(t, "<|message|>");
  p->end_msg = qc_special_id(t, "<|eom|>");
  p->im_end = qc_special_id(t, "<|eot|>");
  p->eos = qc_special_id(t, "<|end_of_text|>");
  // Prompt ends with <|start|>assistant, so generation begins in the header.
  p->state = QC_INK_HEADER;
}

static void finish_header(qc_parser *p) {
  const char *s = p->held.data ? p->held.data : "";
  size_t n = p->held.len;
  const char *to = qc_str_find(s, n, "to=");
  const char *recip = to ? to + 3 : s;
  size_t rlen = (size_t)(s + n - recip);
  while (rlen && isspace((unsigned char)recip[rlen - 1]))
    --rlen;
  while (rlen && isspace((unsigned char)*recip)) {
    ++recip;
    --rlen;
  }
  if (rlen == 4 && !memcmp(recip, "self", 4)) {
    p->state = QC_REASONING;
  } else if ((rlen == 4 && !memcmp(recip, "user", 4)) ||
             (rlen == 10 && !memcmp(recip, "commentary", 10))) {
    p->state = QC_CONTENT;
  } else {
    p->state = QC_CALL;
    p->call.len = 0;
    if (p->call.data)
      p->call.data[0] = 0;
  }
  p->held.len = 0;
  if (p->held.data)
    p->held.data[0] = 0;
}

static int mg_parser_push(qc_parser *p, uint32_t id) {
  if (id == p->eos || id == p->im_end) {
    if (p->state == QC_REASONING || p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    else if (p->state == QC_CALL)
      mg_read_call(p);
    p->state = QC_INK_IDLE;
    return 1;
  }
  if (id == p->end_msg) {
    if (p->state == QC_REASONING || p->state == QC_CONTENT)
      qc_parser_flush(p, 1);
    else if (p->state == QC_CALL)
      mg_read_call(p);
    p->held.len = 0;
    if (p->held.data)
      p->held.data[0] = 0;
    p->state = QC_INK_IDLE;
    return 0;
  }
  if (p->state == QC_INK_IDLE) {
    if (id == p->call_open) {
      p->held.len = 0;
      if (p->held.data)
        p->held.data[0] = 0;
      p->state = QC_INK_HEADER;
    }
    return 0;
  }
  if (p->state == QC_INK_HEADER) {
    if (id == p->text_open) {
      finish_header(p);
      return 0;
    }
    size_t len;
    const uint8_t *bytes = qt_bytes(p->t, id, &len);
    if (bytes && len)
      return qc_buf_put(&p->held, bytes, len);
    return 0;
  }
  size_t len;
  const uint8_t *bytes = qt_bytes(p->t, id, &len);
  if (!bytes || !len)
    return 0;
  if (p->state == QC_CALL)
    return qc_buf_put(&p->call, bytes, len);
  if (p->state == QC_REASONING)
    ++p->reasoning_tokens;
  if (qc_buf_put(&p->held, bytes, len))
    return -1;
  qc_parser_flush(p, 0);
  return 0;
}

const qc_chat_ops qc_muse_glimmer_chat_ops = {
    .format = QT_FORMAT_MUSE_GLIMMER,
    .effort = mg_effort,
    .stop_ids = mg_stop_ids,
    .reasoning_close_id = mg_reasoning_close_id,
    .render = mg_render,
    .parser_init = mg_parser_init,
    .parser_push = mg_parser_push,
    .read_call = mg_read_call,
};
