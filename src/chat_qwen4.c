// Qwen4 chat template, tool detector, compact tools and reasoning budgets.
#include "chat_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Unknown work has no additional limit. Match entire requests, never a
// keyword in a discussion, code snippet or tool result.
// The previous call must be an unambiguous, completed transaction. Tool
// output is data: never search a long log for a substring like "passed".
static int exact(const json_t *v, const char *s) {
  return json_is_string(v) && json_string_length(v) == strlen(s) &&
         !memcmp(json_string_value(v), s, strlen(s));
}

// OpenCode 2.5.1 fingerprints cover the complete description, including
// whitespace. Leave custom text, other versions and all schemas untouched.
int qc_compact_tools(json_t *tools) {
  static const struct {
    const char *name;
    size_t bytes;
    uint64_t hash;
    const char *brief;
  } known[] = {
    {"question", 596, 0x7c485a5d42b69f08ULL,
     "Ask the user for clarification, preferences or decisions. Free text is automatic. "
     "Set multiple for multi-select. Put any recommended choice first with (Recommended) suffix."},
    {"subagent", 1380, 0x2a1d4e7e8810e2efULL,
     "Start a background child with full instructions and fresh context or pass sessionID "
     "to resume or join. Returns sessionID immediately and sends a subagent background-result "
     "each time idle. Work independently or announce launch and end turn. Never sleep, poll "
     "or proactively check. Use explore for files, keywords and code questions with quick, "
     "medium or very thorough scope. Use general for complex research and parallel multi-step tasks."},
    {"execute", 1025, 0x3e3d8ea6c99adea9ULL,
     "Send plain JavaScript without wrappers. Fresh Code Mode per call. Use fetch for HTTP. "
     "No imports, direct files, timers or sleep. Otherwise only tools from Code Mode catalog "
     "or search, with exact paths and signatures including bracket notation. Ignore outside "
     "tools. Await calls before exit or pending work is interrupted. Batch independent calls "
     "with Promise.allSettled, dependent ones in order. Prefer explicit return, else last expression."},
  };
  size_t i;
  json_t *tool;
  json_array_foreach(tools, i, tool) {
    json_t *fn = json_object_get(tool, "function");
    json_t *desc = json_object_get(fn, "description");
    for (size_t j = 0; j < sizeof known / sizeof *known; ++j) {
      if (json_string_length(desc) != known[j].bytes ||
          !exact(json_object_get(fn, "name"), known[j].name)) continue;
      const unsigned char *s = (const unsigned char *)json_string_value(desc);
      uint64_t hash = 1469598103934665603ULL;
      for (size_t k = 0; k < known[j].bytes; k++)
        hash = (hash ^ s[k]) * 1099511628211ULL;
      if (hash == known[j].hash &&
          json_object_set_new(fn, "description", json_string(known[j].brief))) return -1;
      break;
    }
  }
  return 0;
}

static int file_list(const char *s) {
  unsigned paths = 0;
  while (*s) {
    size_t n = strspn(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-");
    if (!n || n > 256 || !memchr(s, '.', n) || ++paths > 32) return 0;
    s += n;
    if (*s && *s++ != '\n') return 0;
  }
  return paths > 0;
}

static int passed_summary(const char *s) {
  // Accept only the complete result line, without warnings or mixed outcomes.
  if (!strcmp(s, "PASS") || !strcmp(s, "PASS\n")) return 1;
  size_t n = strspn(s, "0123456789");
  if (!n || *s == '0') return 0;
  s += n;
  if (!strncmp(s, " tests passed", 13)) s += 13;
  else if (!strncmp(s, " passed", 7)) s += 7;
  else return 0;
  if (!strncmp(s, " in ", 4)) {
    s += 4;
    n = strspn(s, "0123456789");
    if (!n) return 0;
    s += n;
    if (*s == '.') {
      s++;
      n = strspn(s, "0123456789");
      if (!n) return 0;
      s += n;
    }
    if (*s++ != 's') return 0;
  }
  return !*s || !strcmp(s, "\n");
}

static int test_command(const json_t *fn) {
  if (exact(json_object_get(fn, "name"), "run_tests")) return 1;
  if (!exact(json_object_get(fn, "name"), "shell") &&
      !exact(json_object_get(fn, "name"), "bash")) return 0;
  json_t *args = json_object_get(fn, "arguments");
  json_t *parsed = json_is_string(args)
      ? json_loadb(json_string_value(args), json_string_length(args), JSON_REJECT_DUPLICATES, NULL)
      : NULL;
  json_t *cmd = json_object_get(parsed ? parsed : args, "command");
  int ok = exact(cmd, "pytest -q") || exact(cmd, "python -m pytest -q") ||
           exact(cmd, "python3.15 -m pytest -q") || exact(cmd, "make test");
  json_decref(parsed);
  return ok;
}

// Mixed catalogs permit writes. Only shorten the first lookup of one
// user-named source file, before any code, decisions or edits in history.
static int first_lookup(const json_t *messages, const json_t *fn, const char *path) {
  size_t user = json_array_size(messages) - 3;
  for (size_t i = 0; i < user; i++) {
    json_t *role = json_object_get(json_array_get(messages, i), "role");
    if (!exact(role, "system") && !exact(role, "developer")) return 0;
  }
  json_t *m = json_array_get(messages, user);
  json_t *content = json_object_get(m, "content");
  if (!exact(json_object_get(m, "role"), "user") || !json_is_string(content) ||
      !file_list(path) || strstr(path, "..")) return 0;
  size_t n = strcspn(path, "\n");
  if (path[n] && path[n + 1]) return 0;
  const char *base = strrchr(path, '/');
  base = base ? base + 1 : path;
  size_t len = n - (size_t)(base - path);
  if (!len || !isalpha((unsigned char)*base) || !memchr(base, '.', len)) return 0;
  char file[257];
  memcpy(file, base, len);
  file[len] = 0;
  const char *s = json_string_value(content);
  const char *hit = strstr(s, file);
  const char *chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-";
  if (!hit || (hit != s && strchr(chars, hit[-1]))) return 0;
  const char *end = hit + len;
  if (*end == '.' && (!end[1] || isspace((unsigned char)end[1]))) end++;
  if (*end && strchr(chars, *end)) return 0;

  json_t *args = json_object_get(fn, "arguments");
  json_t *parsed = json_is_string(args)
      ? json_loadb(json_string_value(args), json_string_length(args), JSON_REJECT_DUPLICATES, NULL)
      : NULL;
  if (parsed) args = parsed;
  json_t *name = json_object_get(fn, "name");
  char expected[288];
  int match = 0;
  if (exact(name, "glob")) {
    snprintf(expected, sizeof expected, "**/%s", file);
    json_t *pattern = json_object_get(args, "pattern");
    match = exact(pattern, expected) || exact(pattern, file);
  } else if (exact(name, "shell") || exact(name, "bash")) {
    snprintf(expected, sizeof expected, "rg --files -g %s", file);
    match = exact(json_object_get(args, "command"), expected);
  }
  json_decref(parsed);
  return match;
}

uint32_t qc_step_budget(const json_t *messages, const json_t *tools,
                        const char **step) {
  *step = "full";
  size_t n = json_array_size(messages);
  if (n < 3) return 0;
  json_t *result = json_array_get(messages, n - 1);
  json_t *prev = json_array_get(messages, n - 2);
  json_t *calls = json_object_get(prev, "tool_calls");
  json_t *call = json_array_get(calls, 0);
  json_t *id = json_object_get(call, "id");
  json_t *text = json_object_get(result, "content");
  json_t *status = json_object_get(result, "status");
  json_t *exit_code = json_object_get(result, "exit_code");
  if (!exact(json_object_get(result, "role"), "tool") ||
      !exact(json_object_get(prev, "role"), "assistant") ||
      json_array_size(calls) != 1 || !json_string_length(id) ||
      !json_equal(id, json_object_get(result, "tool_call_id")) ||
      json_object_get(result, "error") || json_is_true(json_object_get(result, "is_error")) ||
      (status && !exact(status, "completed")) ||
      (exit_code && (!json_is_integer(exit_code) || json_integer_value(exit_code))) ||
      !json_is_string(text) || json_string_length(text) > 4096 ||
      json_string_length(text) != strlen(json_string_value(text))) return 0;

  // Treat unknown tools as write-capable.
  size_t i;
  json_t *tool;
  int can_read = 0, mixed = 0, path_read = 0;
  json_array_foreach(tools, i, tool) {
    json_t *name = json_object_get(json_object_get(tool, "function"), "name");
    if (exact(name, "read")) {
      can_read = 1;
      json_t *params = json_object_get(json_object_get(tool, "function"), "parameters");
      path_read = json_object_get(json_object_get(params, "properties"), "path") != NULL;
    } else if (!exact(name, "glob") && !exact(name, "grep") && !exact(name, "list"))
      mixed = 1;
  }
  json_t *fn = json_object_get(call, "function");
  json_t *name = json_object_get(fn, "name");
  if (mixed) {
    if (!path_read || !first_lookup(messages, fn, json_string_value(text))) return 0;
    *step = "lookup";
    return 96;
  }
  if (can_read && (exact(name, "glob") || exact(name, "list")) &&
      file_list(json_string_value(text))) {
    *step = "navigation";
    return 96;
  }
  if (test_command(fn) && passed_summary(json_string_value(text))) {
    *step = "tests_passed";
    return 256;
  }
  return 0;
}

static inline int qc_simple_sum(const char *s) {
  if (!strncasecmp(s, "what is ", 8))
    s += 8;
  for (int i = 0; i < 2; ++i) {
    size_t digits = strspn(s, "0123456789");
    if (!digits || digits > 3)
      return 0;
    s += digits;
    if (!i) {
      if (!strncasecmp(s, " plus ", 6))
        s += 6;
      else if (!strncmp(s, " + ", 3))
        s += 3;
      else if (*s == '+')
        ++s;
      else
        return 0;
    }
  }
  if (*s == '?')
    ++s;
  return !*s || !strcasecmp(s, " Return just the number.");
}

uint32_t qc_auto_budget(const json_t *messages, const json_t *tools) {
  size_t n = json_array_size(messages);
  if (!n)
    return 0;
  for (size_t i = 0; i + 1 < n; ++i) {
    const json_t *m = json_array_get(messages, i);
    const char *r = json_string_value(json_object_get(m, "role"));
    if (!r || (strcmp(r, "system") && strcmp(r, "developer")))
      return 0;
  }
  json_t *user = json_array_get(messages, n - 1);
  json_t *v = json_object_get(user, "content");
  const char *s = json_string_value(v);
  const char *role = json_string_value(json_object_get(user, "role"));
  if (!role || strcmp(role, "user") || !s || json_string_length(v) > 160 ||
      json_string_length(v) != strlen(s))
    return 0;
  // A single explicit file lookup can have a large tool catalog. Never
  // budget the analysis that follows the read, or any other tool history.
  if (json_array_size(tools) && !strncasecmp(s, "Read file ", 10)) {
    const char *path = s + 10;
    size_t len = strspn(
        path,
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-./");
    if (!len || path[len] || !strchr(path, '.') || strstr(path, "..") ||
        path[0] == '/')
      return 0;
    size_t i;
    json_t *tool;
    json_array_foreach(tools, i, tool) {
      json_t *fn = json_object_get(tool, "function");
      const char *name = json_string_value(json_object_get(fn, "name"));
      if (name && !strcmp(name, "read") &&
          json_object_get(
              json_object_get(json_object_get(fn, "parameters"), "properties"),
              "path"))
        return 96;
    }
  }
  if (!strcasecmp(s, "hi") || !strcasecmp(s, "hello") ||
      !strcasecmp(s, "hello!"))
    return 16;
  if (qc_simple_sum(s))
    return 32;
  const char prefix[] = "Reply only with ";
  if (!strncasecmp(s, prefix, sizeof prefix - 1)) {
    const char *word = s + sizeof prefix - 1;
    size_t len = strspn(word, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-");
    if (len && len <= 24 && !word[len])
      return 16;
  }
  return 0;
}

int qc_effort(int enable_thinking, const char *effort, int *out, char *error,
              size_t size) {
  int level = -1;
  if (effort) {
    static const struct { const char *name; int value; } map[] = {
        {"off", QC_EFFORT_OFF}, {"low", QC_EFFORT_LOW},
        {"high", QC_EFFORT_HIGH}, {"xhigh", QC_EFFORT_XHIGH}};
    for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
      if (!strcmp(effort, map[i].name))
        level = map[i].value;
    if (level < 0)
      return qc_fail(error, size,
                  "unsupported reasoning_effort value: '%s', expected one of "
                  "xhigh, high, low, off",
                  effort);
  }
  // THINKING_MAPPING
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
    .effort = qc_effort,
    .stop_ids = qwen4_stop_ids,
    .reasoning_close_id = qwen4_reasoning_close_id,
    .render = qwen4_render,
    .parser_init = qwen4_parser_init,
    .parser_push = qc_parser_push_default,
    .read_call = qwen4_read_call,
};
