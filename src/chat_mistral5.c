// Mistral 5 chat format (mistral-common InstructTokenizerV15 with the V15
// request normalizer and validator), for tekken.json checkpoints such as
// NemoChonk Nano. Written from the mistral-common sources; checked against
// them by tests/mistral5_chat_test.py.
//
//   <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]                 system, in place
//   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]               before the first
//   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]  user turn
//   [INST]user[/INST]
//   [THINK]reasoning[/THINK]answer</s>                      assistant
//   [TOOL_CALLS]name[ARGS]{"a": 1}</s>                      tool calls
//   [TOOL_RESULTS]3[/TOOL_RESULTS]                          tool results
//
// There is no generation header: the model starts right after [/INST] or
// [/TOOL_RESULTS], opening [THINK] itself.
#include "chat_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { M5_SYSTEM, M5_USER, M5_ASSISTANT, M5_TOOL };
static const char *const k_role[] = {"system", "user", "assistant", "tool"};

static int m5_effort(int enable_thinking, const char *effort, int *out, char *error,
                     size_t size) {
  int level = QC_EFFORT_HIGH; // tekken.json model_settings_builder default
  if (effort) {
    if (!strcmp(effort, "low"))
      level = QC_EFFORT_LOW;
    else if (!strcmp(effort, "high"))
      level = QC_EFFORT_HIGH;
    else if (!strcmp(effort, "max") || !strcmp(effort, "xhigh"))
      level = QC_EFFORT_XHIGH;
    else
      return qc_fail(error, size,
                     "unsupported reasoning_effort value: '%s'; this model accepts low, high "
                     "or max (xhigh means max) and always reasons",
                     effort);
  }
  if (enable_thinking == 0)
    return qc_fail(error, size, "this model cannot turn reasoning off (enable_thinking=False); "
                                "use reasoning_effort=low");
  *out = level;
  return 0;
}

static const char *effort_value(int effort) {
  return effort == QC_EFFORT_LOW    ? "low"
         : effort == QC_EFFORT_HIGH ? "high"
         : effort == QC_EFFORT_XHIGH ? "max"
                                     : NULL;
}

static uint32_t m5_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  int32_t eos = qt_special(t, "</s>");
  if (eos < 0)
    return 0;
  stops[0] = (uint32_t)eos;
  return 1;
}

static uint32_t m5_reasoning_close_id(const qt_tokenizer *t) {
  return qc_special_id(t, "[/THINK]");
}

// ---- Messages as mistral-common sees them -----------------------------------------

typedef struct {
  int think;
  const char *text;
  size_t len;
} m5_part;

typedef struct {
  int role;
  int is_list; // content was a list of chunks (or gained a ThinkChunk)
  m5_part *parts;
  size_t count;
  const json_t *calls;   // assistant: tool_calls array, or NULL
  const char *call_id;   // tool: tool_call_id
} m5_raw;

typedef struct {
  int think;
  qc_buf text;
} m5_chunk;

typedef struct {
  int role;
  m5_chunk *chunks;
  size_t count;
  // assistant: the run's tool calls; tool: one message
  const json_t **calls;
  size_t call_count;
  const char *call_id;
} m5_msg;

static int name_ok(const char *name) {
  size_t n = name ? strlen(name) : 0;
  if (n < 1 || n > 64)
    return 0;
  for (size_t i = 0; i < n; ++i) {
    char c = name[i];
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
          c == '_' || c == '-'))
      return 0;
  }
  return 1;
}

static int add_part(qc_segments *s, m5_raw *r, int think, const char *text, size_t len) {
  m5_part *p = realloc(r->parts, (r->count + 1) * sizeof *p);
  if (!p)
    return qc_seg_bad(s, "out of memory");
  r->parts = p;
  p[r->count++] = (m5_part){think, text, len};
  return 0;
}

// _content_from_openai for the chunk types this build reads.
static int read_content(qc_segments *s, m5_raw *r, const json_t *content, int index) {
  if (!content || json_is_null(content))
    return 0;
  if (json_is_string(content))
    return add_part(s, r, 0, json_string_value(content), json_string_length(content));
  if (!json_is_array(content))
    return qc_seg_bad(s, "messages[%d].content must be a string or a list of parts", index);
  r->is_list = 1;
  size_t i;
  const json_t *part;
  json_array_foreach((json_t *)content, i, part) {
    const char *type = json_string_value(json_object_get(part, "type"));
    const json_t *text = json_object_get(part, "text");
    if (type && !strcmp(type, "text") && json_is_string(text)) {
      if (add_part(s, r, 0, json_string_value(text), json_string_length(text)))
        return -1;
    } else if (type && (strstr(type, "image") || strstr(type, "audio"))) {
      return qc_seg_bad(s, "messages[%d] has %s input; Mistral 5 NemoChonk in Quench reads text "
                           "only (its vision encoder has no engine yet)",
                        index, type);
    } else {
      return qc_seg_bad(s, "messages[%d].content[%zu] has unsupported type '%s'", index, i,
                        type ? type : "");
    }
  }
  return 0;
}

static int read_message(qc_segments *s, const json_t *m, int index, m5_raw *r) {
  const char *role = qc_role_of(m);
  r->role = -1;
  for (int k = 0; role && k < 4; ++k)
    if (!strcmp(role, k_role[k]))
      r->role = k;
  if (role && !strcmp(role, "developer")) // OpenAI's name for a system message
    r->role = M5_SYSTEM;
  if (r->role < 0)
    return qc_seg_bad(s, "messages[%d] has unsupported role '%s' (system, developer, user, "
                         "assistant or tool)",
                      index, role ? role : "");
  const json_t *content = json_object_get(m, "content");
  if (r->role != M5_ASSISTANT && (!content || json_is_null(content)))
    return qc_seg_bad(s, "content must be provided for %s messages", role);
  if (r->role == M5_ASSISTANT) {
    const char *rc = json_string_value(json_object_get(m, "reasoning_content"));
    const char *rs = json_string_value(json_object_get(m, "reasoning"));
    if (rc && rs && strcmp(rc, rs))
      return qc_seg_bad(s, "reasoning_content and reasoning should be equal");
    const char *think = rs ? rs : rc;
    if (think && *think) {
      r->is_list = 1;
      if (add_part(s, r, 1, think, strlen(think)))
        return -1;
    }
    const json_t *calls = json_object_get(m, "tool_calls");
    if (calls && !json_is_null(calls) && !json_is_array(calls))
      return qc_seg_bad(s, "tool_calls must be a list");
    r->calls = json_array_size(calls) ? calls : NULL;
  }
  if (r->role == M5_TOOL) {
    r->call_id = json_string_value(json_object_get(m, "tool_call_id"));
    if (!r->call_id)
      r->call_id = ""; // the validator refuses it after normalizing
    if (!json_object_get(m, "tool_call_id"))
      return qc_seg_bad(s, "tool_call_id must be provided for tool messages");
    const char *name = json_string_value(json_object_get(m, "name"));
    if (name && !name_ok(name))
      return qc_seg_bad(s, "Function name must be a-z, A-Z, 0-9, or contain underscores and "
                           "dashes, with a maximum length of 64.");
  }
  return read_content(s, r, content, index);
}

// _aggregate_content_chunks_impl with msg_join "\n\n" and chunk_join "".
static int aggregate(qc_segments *s, const m5_raw *r, size_t n, m5_msg *out) {
  qc_buf cur = {0};
  int have = 0; // cur_text_parts is non-empty (it may hold only empty strings: never)
  for (size_t i = 0; i < n; ++i) {
    int needs_sep = have;
    if (!r[i].is_list) {
      if (!r[i].count || !r[i].parts[0].len)
        continue;
      if (needs_sep && qc_buf_puts(&cur, "\n\n"))
        goto oom;
      if (qc_buf_put(&cur, r[i].parts[0].text, r[i].parts[0].len))
        goto oom;
      have = 1;
      continue;
    }
    for (size_t k = 0; k < r[i].count; ++k) {
      const m5_part *p = &r[i].parts[k];
      if (!p->think) {
        if (!p->len)
          continue;
        if (have && needs_sep && qc_buf_puts(&cur, "\n\n"))
          goto oom;
        if (qc_buf_put(&cur, p->text, p->len))
          goto oom;
        have = 1;
        needs_sep = 0;
        continue;
      }
      m5_chunk *c = realloc(out->chunks, (out->count + 2) * sizeof *c);
      if (!c)
        goto oom;
      out->chunks = c;
      if (have) {
        c[out->count++] = (m5_chunk){0, cur};
        cur = (qc_buf){0};
        have = 0;
      }
      c[out->count] = (m5_chunk){1, {0}};
      if (qc_buf_put(&c[out->count].text, p->text, p->len))
        goto oom;
      ++out->count;
    }
  }
  if (have) {
    m5_chunk *c = realloc(out->chunks, (out->count + 1) * sizeof *c);
    if (!c)
      goto oom;
    out->chunks = c;
    c[out->count++] = (m5_chunk){0, cur};
  }
  return 0;
oom:
  qc_buf_free(&cur);
  return qc_seg_bad(s, "out of memory");
}

static void free_msgs(m5_msg *m, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    for (size_t k = 0; k < m[i].count; ++k)
      qc_buf_free(&m[i].chunks[k].text);
    free(m[i].chunks);
    free(m[i].calls);
  }
  free(m);
}

// InstructRequestNormalizerV15._aggregate_messages: runs of one role become
// one message (system and tool messages stay one each; tool results follow
// the order of the latest tool calls).
static int normalize(qc_segments *s, const m5_raw *r, size_t n, m5_msg **out, size_t *count) {
  m5_msg *m = calloc(n + 1, sizeof *m);
  const char **latest = calloc(1, sizeof *latest);
  size_t latest_n = 0, k = 0;
  if (!m || !latest) {
    free(m);
    free(latest);
    return qc_seg_bad(s, "out of memory");
  }
  int st = 0;
  for (size_t i = 0; i < n && !st;) {
    size_t j = i;
    while (j < n && r[j].role == r[i].role)
      ++j;
    if (r[i].role == M5_USER || r[i].role == M5_ASSISTANT) {
      m[k].role = r[i].role;
      st = aggregate(s, r + i, j - i, &m[k]);
      if (!st && r[i].role == M5_ASSISTANT) {
        size_t total = 0;
        for (size_t a = i; a < j; ++a)
          total += json_array_size(r[a].calls);
        m[k].calls = calloc(total + 1, sizeof *m[k].calls);
        const char **grown = realloc(latest, (latest_n + total + 1) * sizeof *latest);
        if (!m[k].calls || !grown) {
          if (grown)
            latest = grown;
          st = qc_seg_bad(s, "out of memory");
          break;
        }
        latest = grown;
        for (size_t a = i; a < j; ++a)
          for (size_t c = 0; c < json_array_size(r[a].calls); ++c) {
            const json_t *call = json_array_get(r[a].calls, c);
            m[k].calls[m[k].call_count++] = call;
            latest[latest_n++] = json_string_value(json_object_get(call, "id"));
          }
      }
      ++k;
    } else if (r[i].role == M5_SYSTEM) {
      for (size_t a = i; a < j && !st; ++a) {
        m[k].role = M5_SYSTEM;
        st = aggregate(s, r + a, 1, &m[k]);
        ++k;
      }
    } else {
      // Tool results: key (index of the call id among the latest calls, or
      // past the end; index of the last result with this id); stable.
      size_t first = k;
      for (size_t a = i; a < j && !st; ++a) {
        m[k].role = M5_TOOL;
        m[k].call_id = r[a].call_id;
        st = aggregate(s, r + a, 1, &m[k]);
        ++k;
      }
      size_t count_tool = k - first;
      size_t *key0 = calloc(count_tool + 1, 2 * sizeof *key0);
      if (!key0) {
        st = qc_seg_bad(s, "out of memory");
        break;
      }
      for (size_t a = 0; a < count_tool; ++a) {
        size_t call_index = SIZE_MAX, result_index = a;
        for (size_t c = 0; c < latest_n; ++c)
          if (latest[c] && !strcmp(latest[c], m[first + a].call_id))
            call_index = c; // the dict keeps the last index
        for (size_t b = 0; b < count_tool; ++b)
          if (!strcmp(m[first + b].call_id, m[first + a].call_id))
            result_index = b;
        key0[2 * a] = call_index;
        key0[2 * a + 1] = result_index;
      }
      for (size_t a = 1; a < count_tool; ++a) // insertion sort is stable
        for (size_t b = a; b > 0; --b) {
          size_t *x = &key0[2 * (b - 1)], *y = &key0[2 * b];
          if (x[0] < y[0] || (x[0] == y[0] && x[1] <= y[1]))
            break;
          size_t t0 = x[0], t1 = x[1];
          x[0] = y[0], x[1] = y[1], y[0] = t0, y[1] = t1;
          m5_msg tmp = m[first + b - 1];
          m[first + b - 1] = m[first + b];
          m[first + b] = tmp;
        }
      free(key0);
      latest_n = 0; // reordering only depends on the latest assistant turns
    }
    i = j;
  }
  free(latest);
  if (st) {
    free_msgs(m, k);
    return -1;
  }
  *out = m;
  *count = k;
  return 0;
}

// MistralRequestValidatorV15 in test mode, which mistral-common runs on the
// normalized request (consecutive messages of one role already merged).
static const char *call_id(const json_t *call) {
  return json_string_value(json_object_get(call, "id"));
}

static int validate(qc_segments *s, const m5_msg *m, size_t n) {
  if (!n)
    return qc_seg_bad(s, "Conversation must have at least one message");
  if ((n == 1 && m[0].role != M5_USER && m[0].role != M5_SYSTEM) || m[0].role == M5_TOOL)
    return qc_seg_bad(s, "Conversation must start with a user message or system message");
  // mistral-common 2.0.0rc1 refuses only a final assistant (without prefix,
  // which Quench does not offer): a final system message renders, as served.
  if (m[n - 1].role == M5_ASSISTANT)
    return qc_seg_bad(s, "Expected last role User or Tool (or Assistant with prefix) for serving "
                         "but got %s",
                      k_role[m[n - 1].role]);
  static const unsigned allowed[4] = {
      [M5_SYSTEM] = 1u << M5_USER | 1u << M5_ASSISTANT | 1u << M5_SYSTEM,
      [M5_USER] = 1u << M5_ASSISTANT | 1u << M5_SYSTEM | 1u << M5_USER,
      [M5_ASSISTANT] = 1u << M5_ASSISTANT | 1u << M5_USER | 1u << M5_TOOL,
      [M5_TOOL] = 1u << M5_ASSISTANT | 1u << M5_TOOL | 1u << M5_USER,
  };
  for (size_t i = 1; i < n; ++i)
    if (!(allowed[m[i - 1].role] & 1u << m[i].role))
      return qc_seg_bad(s, "Unexpected role '%s' after role '%s'%s", k_role[m[i].role],
                        k_role[m[i - 1].role],
                        m[i].role == M5_TOOL
                            ? ": tool messages must come right after the assistant message that "
                              "made the tool calls (or after another tool message). Send all "
                              "tool results first, then any user message."
                            : "");
  for (size_t i = 0; i < n; ++i) {
    if (m[i].role == M5_ASSISTANT) {
      if (!m[i].count && !m[i].call_count)
        return qc_seg_bad(s, "Assistant message must have either content or tool_calls, but "
                             "not none.");
      for (size_t k = 0; k < m[i].call_count; ++k) {
        const json_t *fn = json_object_get(m[i].calls[k], "function");
        const char *id = call_id(m[i].calls[k]);
        if (!json_is_object(fn) || !json_is_string(json_object_get(fn, "name")))
          return qc_seg_bad(s, "a tool call has no function name");
        if (!id || !*id || !strcmp(id, "null"))
          return qc_seg_bad(s, "Tool call id has to be defined and not 'null'.");
        if (!name_ok(json_string_value(json_object_get(fn, "name"))))
          return qc_seg_bad(s, "Function name must be a-z, A-Z, 0-9, or contain underscores "
                               "and dashes, with a maximum length of 64.");
      }
    } else if (m[i].role == M5_TOOL &&
               (!m[i].call_id || !*m[i].call_id || !strcmp(m[i].call_id, "null"))) {
      return qc_seg_bad(s, "Tool call id has to be defined and not 'null'.");
    }
  }
  // Tool results pair with the latest assistant's calls by id (V13).
  const m5_msg *expected = NULL;
  size_t observed = 0;
  const char **seen = calloc(n + 1, sizeof *seen);
  if (!seen)
    return qc_seg_bad(s, "out of memory");
  int st = 0;
  for (size_t i = 0; i < n && !st; ++i) {
    if (m[i].role == M5_TOOL) {
      int found = 0;
      for (size_t k = 0; k < observed; ++k)
        if (!strcmp(seen[k], m[i].call_id))
          st = qc_seg_bad(s, "Duplicate tool call id in tool results");
      for (size_t k = 0; !st && expected && k < expected->call_count; ++k)
        if (!strcmp(call_id(expected->calls[k]), m[i].call_id))
          found = 1;
      if (!st && !found)
        st = qc_seg_bad(s, "Unexpected tool call id in tool results");
      if (!st)
        seen[observed++] = m[i].call_id;
    } else if (m[i].role == M5_ASSISTANT) {
      if ((expected ? expected->call_count : 0) != observed)
        st = qc_seg_bad(s, "Not the same number of function calls and responses");
      expected = &m[i];
      observed = 0;
      for (size_t a = 0; !st && a < m[i].call_count; ++a)
        for (size_t b = 0; !st && b < a; ++b)
          if (!strcmp(call_id(m[i].calls[a]), call_id(m[i].calls[b])))
            st = qc_seg_bad(s, "Duplicate tool call id in assistant message");
    }
  }
  free(seen);
  return st;
}

// ---- Rendering --------------------------------------------------------------------------

// The tool call arguments as InstructTokenizerV13 writes them: JSON is
// re-serialized by json.dumps(ensure_ascii=False); anything else becomes a
// JSON string. None or "" is {}.
static int call_arguments(const json_t *fn, qc_buf *out) {
  const json_t *args = json_object_get(fn, "arguments");
  json_t *parsed = NULL;
  int own = 0;
  if (!args || json_is_null(args) || (json_is_string(args) && !json_string_length(args))) {
    parsed = json_object();
    own = 1;
  } else if (json_is_string(args)) {
    parsed = json_loadb(json_string_value(args), json_string_length(args),
                        JSON_DECODE_ANY | JSON_ALLOW_NUL, NULL);
    own = 1;
    if (!parsed)
      parsed = json_incref((json_t *)args); // not JSON: written as a string
  } else {
    parsed = (json_t *)args;
  }
  int st = qc_dumps(parsed, out);
  if (own)
    json_decref(parsed);
  return st;
}

// Tool.model_dump(exclude={"function": {"strict"}}) for an OpenAI tool.
static int tools_json(qc_segments *s, const json_t *tools, qc_buf *out) {
  json_t *list = json_array();
  size_t i;
  const json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    const json_t *fn = json_object_get(tool, "function");
    const char *type = json_string_value(json_object_get(tool, "type"));
    const char *name = json_string_value(json_object_get(fn, "name"));
    if (!json_is_object(fn) || !name || (type && strcmp(type, "function"))) {
      json_decref(list);
      return qc_seg_bad(s, "tools[%zu] is not a function tool with a name", i);
    }
    if (!name_ok(name)) {
      json_decref(list);
      return qc_seg_bad(s, "tools[%zu]: Function name must be a-z, A-Z, 0-9, or contain "
                           "underscores and dashes, with a maximum length of 64.",
                        i);
    }
    const json_t *description = json_object_get(fn, "description");
    const json_t *parameters = json_object_get(fn, "parameters");
    json_t *f = json_object();
    json_object_set_new(f, "name", json_string(name));
    json_object_set_new(f, "description", json_is_string(description)
                                              ? json_incref((json_t *)description)
                                              : json_string(""));
    // mistral-common requires parameters; an absent schema is written as {}.
    json_object_set_new(f, "parameters", json_is_object(parameters)
                                             ? json_incref((json_t *)parameters)
                                             : json_object());
    json_t *t = json_object();
    json_object_set_new(t, "type", json_string("function"));
    json_object_set_new(t, "function", f);
    json_array_append_new(list, t);
  }
  int st = qc_dumps(list, out);
  json_decref(list);
  return st ? qc_seg_bad(s, "out of memory") : 0;
}

static int encode(const qt_tokenizer *t, qc_segments *s, const m5_msg *m, size_t n,
                  const json_t *tools, const qc_options *o) {
  size_t first_user = SIZE_MAX;
  for (size_t i = 0; i < n && first_user == SIZE_MAX; ++i)
    if (m[i].role == M5_USER)
      first_user = i;
  const char *effort = effort_value(o->effort);
  if (!effort)
    return qc_seg_bad(s, "unsupported reasoning effort for this model (low, high or max)");
  int settings = qt_tekken_settings(t);
  if (!settings && o->effort != QC_EFFORT_HIGH)
    return qc_seg_bad(s, "this tekken.json has no reasoning_effort setting");
  if (settings && !qt_tekken_accepts_effort(t, effort))
    return qc_seg_bad(s, "this tekken.json does not accept reasoning_effort '%s'", effort);
  qc_seg_sp(s, "<s>");
  for (size_t i = 0; i < n && !s->failed; ++i) {
    const m5_msg *g = &m[i];
    switch (g->role) {
    case M5_SYSTEM:
      qc_seg_sp(s, "[SYSTEM_PROMPT]");
      for (size_t k = 0; k < g->count; ++k)
        qc_seg_dt(s, g->chunks[k].text.data, g->chunks[k].text.len);
      qc_seg_sp(s, "[/SYSTEM_PROMPT]");
      break;
    case M5_USER:
      if (i == first_user) {
        if (json_array_size(tools)) {
          qc_buf b = {0};
          if (tools_json(s, tools, &b))
            return -1;
          qc_seg_sp(s, "[AVAILABLE_TOOLS]");
          qc_seg_dt(s, b.data, b.len);
          qc_seg_sp(s, "[/AVAILABLE_TOOLS]");
          qc_buf_free(&b);
        }
        if (settings) {
          char json[96];
          snprintf(json, sizeof json, "{\"reasoning_effort\": \"%s\"}", effort);
          qc_seg_sp(s, "[MODEL_SETTINGS]");
          qc_seg_dt(s, json, strlen(json));
          qc_seg_sp(s, "[/MODEL_SETTINGS]");
        }
      }
      qc_seg_sp(s, "[INST]");
      for (size_t k = 0; k < g->count; ++k)
        qc_seg_dt(s, g->chunks[k].text.data, g->chunks[k].text.len);
      qc_seg_sp(s, "[/INST]");
      break;
    case M5_ASSISTANT:
      if (!g->count && !g->call_count)
        return qc_seg_bad(s, "Invalid assistant message: must have non-empty content or "
                             "tool_calls.");
      for (size_t k = 0; k < g->count; ++k) {
        if (g->chunks[k].think)
          qc_seg_sp(s, "[THINK]");
        qc_seg_dt(s, g->chunks[k].text.data, g->chunks[k].text.len);
        if (g->chunks[k].think)
          qc_seg_sp(s, "[/THINK]");
      }
      for (size_t k = 0; k < g->call_count; ++k) {
        const json_t *fn = json_object_get(g->calls[k], "function");
        const char *name = json_string_value(json_object_get(fn, "name"));
        qc_buf args = {0};
        if (call_arguments(fn, &args))
          return qc_seg_bad(s, "out of memory");
        qc_seg_sp(s, "[TOOL_CALLS]");
        qc_seg_dt(s, name, strlen(name));
        qc_seg_sp(s, "[ARGS]");
        qc_seg_dt(s, args.data, args.len);
        qc_buf_free(&args);
      }
      qc_seg_sp(s, "</s>");
      break;
    default:
      qc_seg_sp(s, "[TOOL_RESULTS]");
      for (size_t k = 0; k < g->count; ++k)
        qc_seg_dt(s, g->chunks[k].text.data, g->chunks[k].text.len);
      qc_seg_sp(s, "[/TOOL_RESULTS]");
      break;
    }
  }
  return s->failed;
}

static int m5_render(const qt_tokenizer *t, qc_segments *s, const json_t *messages,
                     const json_t *tools, const qc_options *o, qt_ids *ids, qc_buf *text) {
  if (!json_is_array(messages))
    return qc_seg_bad(s, "messages must be a list");
  if (tools && !json_is_null(tools) && !json_is_array(tools))
    return qc_seg_bad(s, "tools must be a list");
  size_t n = json_array_size(messages);
  m5_raw *r = calloc(n + 1, sizeof *r);
  if (!r)
    return qc_seg_bad(s, "out of memory");
  int st = 0;
  for (size_t i = 0; i < n && !st; ++i)
    st = read_message(s, json_array_get(messages, i), (int)i, &r[i]);
  m5_msg *m = NULL;
  size_t count = 0;
  if (!st)
    st = normalize(s, r, n, &m, &count);
  if (!st)
    st = validate(s, m, count);
  if (!st)
    st = encode(t, s, m, count, tools, o);
  if (!st)
    st = qc_render_segments(t, s, ids, text);
  if (m)
    free_msgs(m, count);
  for (size_t i = 0; i < n; ++i)
    free(r[i].parts);
  free(r);
  return st ? -1 : 0;
}

// ---- Output parser ----------------------------------------------------------------------
//
// [THINK]reasoning[/THINK]content</s>, or [TOOL_CALLS]name[ARGS]{json} once
// per call (calls run until the next [TOOL_CALLS] or </s>). call_close holds
// the [ARGS] ID.

static void m5_parser_init(qc_parser *p, const qt_tokenizer *t, int in_reasoning) {
  (void)in_reasoning; // the prompt never ends inside [THINK]
  p->state = QC_CONTENT;
  p->think_open = qc_special_id(t, "[THINK]");
  p->think_close = qc_special_id(t, "[/THINK]");
  p->call_open = qc_special_id(t, "[TOOL_CALLS]");
  p->call_close = qc_special_id(t, "[ARGS]");
  p->im_end = UINT32_MAX;
  p->eos = qc_special_id(t, "</s>");
  p->call_split = SIZE_MAX;
}

static int m5_read_call(qc_parser *p) {
  if (p->call_split == SIZE_MAX)
    return -1;
  const char *s = p->call.data ? p->call.data : "";
  size_t split = p->call_split;
  while (split && (s[split - 1] == ' ' || s[split - 1] == '\n'))
    --split;
  size_t begin = 0;
  while (begin < split && (s[begin] == ' ' || s[begin] == '\n'))
    ++begin;
  if (begin == split)
    return -1;
  json_t *args = json_loadb(s + p->call_split, p->call.len - p->call_split,
                            JSON_DECODE_ANY | JSON_ALLOW_NUL, NULL);
  if (!args)
    return -1;
  char *name = strndup(s + begin, split - begin);
  qc_buf text = {0};
  int st = !name || qc_dumps(args, &text) ? -1 : 0;
  if (!st && p->sink.tool_call)
    p->sink.tool_call(p->sink.context, name, text.data ? text.data : "{}");
  if (!st)
    ++p->calls;
  qc_buf_free(&text);
  free(name);
  json_decref(args);
  return st;
}

static void end_call(qc_parser *p) {
  if (m5_read_call(p))
    fprintf(stderr, "quench: dropped a malformed tool call\n");
  p->state = QC_AFTER_CALL;
}

static int m5_parser_push(qc_parser *p, uint32_t id) {
  if (id == p->eos) {
    if (p->state == QC_CALL)
      end_call(p);
    return 1;
  }
  if (id == p->call_open) {
    if (p->state == QC_CALL)
      end_call(p);
    else if (p->state != QC_AFTER_CALL)
      qc_parser_flush(p, 1);
    p->state = QC_CALL;
    p->call.len = 0;
    p->call_split = SIZE_MAX;
    return 0;
  }
  if (p->state == QC_CALL && id == p->call_close && p->call_split == SIZE_MAX) {
    p->call_split = p->call.len;
    return 0;
  }
  if (p->state == QC_CONTENT && id == p->think_open) {
    qc_parser_flush(p, 1);
    p->state = QC_REASONING;
    return 0;
  }
  if (p->state == QC_REASONING && id == p->think_close) {
    qc_parser_flush(p, 1);
    p->state = QC_CONTENT;
    return 0;
  }
  if (qt_is_control(p->t, id)) // other control tokens carry no text
    return 0;
  size_t len;
  const uint8_t *bytes = qt_bytes(p->t, id, &len);
  if (!bytes)
    return -1;
  if (p->state == QC_CALL)
    return qc_buf_put(&p->call, bytes, len);
  if (p->state == QC_AFTER_CALL)
    return 0;
  if (p->state == QC_REASONING)
    ++p->reasoning_tokens;
  if (qc_buf_put(&p->held, bytes, len))
    return -1;
  qc_parser_flush(p, 0);
  return 0;
}

const qc_chat_ops qc_mistral5_chat_ops = {
    .format = QT_FORMAT_MISTRAL5,
    .effort = m5_effort,
    .stop_ids = m5_stop_ids,
    .reasoning_close_id = m5_reasoning_close_id,
    .render = m5_render,
    .parser_init = m5_parser_init,
    .parser_push = m5_parser_push,
    .read_call = m5_read_call,
};
