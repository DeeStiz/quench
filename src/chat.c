// Native chat protocols. See chat.h.
#include "chat.h"

#include <math.h>
#include <stdarg.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

int qc_buf_put(qc_buf *b, const void *data, size_t len) {
  if (b->len + len + 1 > b->capacity) {
    size_t capacity = b->capacity ? b->capacity : 256;
    while (capacity < b->len + len + 1)
      capacity *= 2;
    char *p = realloc(b->data, capacity);
    if (!p)
      return -1;
    b->data = p;
    b->capacity = capacity;
  }
  if (len)
    memcpy(b->data + b->len, data, len);
  b->len += len;
  b->data[b->len] = 0;
  return 0;
}

int qc_buf_puts(qc_buf *b, const char *s) { return qc_buf_put(b, s, strlen(s)); }

void qc_buf_free(qc_buf *b) {
  free(b->data);
  b->data = NULL;
  b->len = b->capacity = 0;
}

// ---- json.dumps ---------------------------------------------------------

static int dump_string(const char *s, size_t n, qc_buf *out) {
  int status = qc_buf_put(out, "\"", 1);
  size_t start = 0;
  for (size_t i = 0; i < n && !status; ++i) {
    unsigned char c = (unsigned char)s[i];
    const char *escape = NULL;
    char hex[8];
    switch (c) {
    case '"': escape = "\\\""; break;
    case '\\': escape = "\\\\"; break;
    case '\n': escape = "\\n"; break;
    case '\r': escape = "\\r"; break;
    case '\t': escape = "\\t"; break;
    case '\b': escape = "\\b"; break;
    case '\f': escape = "\\f"; break;
    default:
      if (c < 0x20) {
        snprintf(hex, sizeof hex, "\\u%04x", c);
        escape = hex;
      }
    }
    if (escape) {
      status = qc_buf_put(out, s + start, i - start) || qc_buf_puts(out, escape);
      start = i + 1;
    }
  }
  return status || qc_buf_put(out, s + start, n - start) ||
         qc_buf_put(out, "\"", 1);
}

// repr(float): the shortest digits that read back, fixed notation when the
// decimal exponent is in [-4, 16), else d.ddde+XX.
static int dump_real(double v, qc_buf *out) {
  if (isnan(v))
    return qc_buf_puts(out, "NaN");
  if (isinf(v))
    return qc_buf_puts(out, v > 0 ? "Infinity" : "-Infinity");
  char e[40];
  for (int p = 0; p < 17; ++p) {
    snprintf(e, sizeof e, "%.*e", p, v);
    if (strtod(e, NULL) == v)
      break;
  }
  // e: [-]d[.ddd]e[+-]XX
  const char *s = e;
  int negative = *s == '-';
  if (negative)
    ++s;
  char digits[24];
  size_t nd = 0;
  for (; *s && *s != 'e'; ++s)
    if (*s != '.')
      digits[nd++] = *s;
  int exponent = atoi(s + 1);
  while (nd > 1 && digits[nd - 1] == '0')
    --nd;
  char text[64];
  size_t k = 0;
  if (negative)
    text[k++] = '-';
  int point = exponent + 1; // digits before the decimal point
  if (point > -4 && point <= 16) {
    if (point <= 0) {
      text[k++] = '0';
      text[k++] = '.';
      for (int i = 0; i < -point; ++i)
        text[k++] = '0';
      for (size_t i = 0; i < nd; ++i)
        text[k++] = digits[i];
    } else {
      for (int i = 0; i < point; ++i)
        text[k++] = (size_t)i < nd ? digits[i] : '0';
      text[k++] = '.';
      if ((size_t)point < nd)
        for (size_t i = (size_t)point; i < nd; ++i)
          text[k++] = digits[i];
      else
        text[k++] = '0';
    }
    text[k] = 0;
  } else {
    text[k++] = digits[0];
    if (nd > 1) {
      text[k++] = '.';
      for (size_t i = 1; i < nd; ++i)
        text[k++] = digits[i];
    }
    snprintf(text + k, sizeof text - k, "e%c%02d", exponent < 0 ? '-' : '+',
             exponent < 0 ? -exponent : exponent);
  }
  return qc_buf_puts(out, text);
}

typedef struct {
  const char *key;
  size_t len;
  const json_t *val;
} json_kv;

static int cmp_json_kv(const void *a, const void *b) {
  const json_kv *x = a, *y = b;
  size_t n = x->len < y->len ? x->len : y->len;
  int c = n ? memcmp(x->key, y->key, n) : 0;
  if (c)
    return c;
  return x->len < y->len ? -1 : (x->len > y->len ? 1 : 0);
}

static int dump_json(const json_t *v, qc_buf *out, int compact, int sort_keys) {
  char number[32];
  const char *comma = compact ? "," : ", ";
  size_t comma_len = compact ? 1 : 2;
  const char *colon = compact ? ":" : ": ";
  size_t colon_len = compact ? 1 : 2;
  switch (json_typeof(v)) {
  case JSON_OBJECT: {
    int status = qc_buf_put(out, "{", 1);
    if (sort_keys) {
      size_t count = json_object_size(v);
      json_kv stack[32];
      json_kv *entries = count <= 32 ? stack : malloc(count * sizeof *entries);
      if (!entries)
        return -1;
      size_t k = 0;
      const char *key;
      size_t key_len;
      json_t *item;
      json_object_keylen_foreach((json_t *)v, key, key_len, item)
        entries[k++] = (json_kv){key, key_len, item};
      if (k > 1)
        qsort(entries, k, sizeof *entries, cmp_json_kv);
      for (size_t i = 0; i < k && !status; ++i)
        status = (i && qc_buf_put(out, comma, comma_len)) ||
                 dump_string(entries[i].key, entries[i].len, out) ||
                 qc_buf_put(out, colon, colon_len) ||
                 dump_json(entries[i].val, out, compact, sort_keys);
      if (entries != stack)
        free(entries);
    } else {
      int first = 1;
      const char *key;
      size_t key_len;
      json_t *item;
      json_object_keylen_foreach((json_t *)v, key, key_len, item) {
        status = status || (!first && qc_buf_put(out, comma, comma_len)) ||
                 dump_string(key, key_len, out) ||
                 qc_buf_put(out, colon, colon_len) ||
                 dump_json(item, out, compact, 0);
        first = 0;
      }
    }
    return status || qc_buf_put(out, "}", 1);
  }
  case JSON_ARRAY: {
    int status = qc_buf_put(out, "[", 1);
    size_t i;
    json_t *item;
    json_array_foreach((json_t *)v, i, item)
      status = status || (i && qc_buf_put(out, comma, comma_len)) ||
               dump_json(item, out, compact, sort_keys);
    return status || qc_buf_put(out, "]", 1);
  }
  case JSON_STRING:
    return dump_string(json_string_value(v), json_string_length(v), out);
  case JSON_INTEGER:
    snprintf(number, sizeof number, "%lld", (long long)json_integer_value(v));
    return qc_buf_puts(out, number);
  case JSON_REAL:
    return dump_real(json_real_value(v), out);
  case JSON_TRUE:
    return qc_buf_puts(out, "true");
  case JSON_FALSE:
    return qc_buf_puts(out, "false");
  case JSON_NULL:
    return qc_buf_puts(out, "null");
  }
  return -1;
}

int qc_dumps(const json_t *v, qc_buf *out) { return dump_json(v, out, 0, 0); }

// ---- Rendering ----------------------------------------------------------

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
      return fail(error, size,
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
    return fail(error, size, "conflicting thinking settings: enable_thinking=%s "
                "reasoning_effort=%s",
                enable_thinking ? "True" : "False", effort ? effort : "None");
  return 0;
}

int qc_effort_for(const qt_tokenizer *t, int enable_thinking,
                  const char *effort, int *out, char *error, size_t size) {
  if (t && (qt_format(t) == QT_FORMAT_QWEN35 || qt_format(t) == QT_FORMAT_GEMMA4) && enable_thinking < 0 && !effort)
    enable_thinking = 0;
  if (!t || qt_format(t) != QT_FORMAT_INKLING2)
    return qc_effort(enable_thinking, effort, out, error, size);
  int level = -1;
  if (effort) {
    static const struct { const char *name; int value; } map[] = {
        {"none", QC_EFFORT_OFF},       {"off", QC_EFFORT_OFF},
        {"minimal", QC_EFFORT_MINIMAL}, {"low", QC_EFFORT_LOW},
        {"medium", QC_EFFORT_MEDIUM},  {"high", QC_EFFORT_HIGH},
        {"xhigh", QC_EFFORT_XHIGH},    {"max", QC_EFFORT_XHIGH}};
    for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
      if (!strcmp(effort, map[i].name))
        level = map[i].value;
    if (level < 0)
      return fail(error, size,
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
    return fail(error, size, "conflicting thinking settings: enable_thinking=%s "
                "reasoning_effort=%s",
                enable_thinking ? "True" : "False", effort ? effort : "None");
  return 0;
}

uint32_t qc_stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  if (qt_format(t) == QT_FORMAT_GEMMA4) {
    stops[0] = 1;
    stops[1] = 106;
    stops[2] = 50;
    return 3;
  }
  uint32_t n = 0;
  int32_t a = qt_format(t) == QT_FORMAT_INKLING2
                  ? qt_special(t, "<|content_model_end_sampling|>")
                  : qt_special(t, "<|im_end|>");
  int32_t b = qt_special(t, qt_format(t) == QT_FORMAT_NEMOTRON_H
                               ? "</s>" : "<|endoftext|>");
  if (a >= 0)
    stops[n++] = (uint32_t)a;
  if (b >= 0 && (!n || (uint32_t)b != stops[0]))
    stops[n++] = (uint32_t)b;
  return n;
}

uint32_t qc_reasoning_close_id(const qt_tokenizer *t) {
  if (qt_format(t) == QT_FORMAT_GEMMA4)
    return 101;
  int32_t id = qt_format(t) == QT_FORMAT_INKLING2
                   ? qt_special(t, "<|end_message|>")
                   : qt_special(t, "</think>");
  return id >= 0 ? (uint32_t)id : UINT32_MAX;
}

typedef struct {
  char *text;
  size_t len;
  int special;
} segment;

typedef struct {
  segment *items;
  size_t count, capacity;
  char *error;
  size_t error_size;
  int failed;
} segments;

static void add(segments *s, const char *text, size_t len, int special) {
  if (s->failed || !len)
    return;
  if (s->count == s->capacity) {
    size_t capacity = s->capacity ? s->capacity * 2 : 64;
    segment *items = realloc(s->items, capacity * sizeof *items);
    if (!items) {
      s->failed = fail(s->error, s->error_size, "out of memory");
      return;
    }
    s->items = items;
    s->capacity = capacity;
  }
  char *copy = malloc(len + 1);
  if (!copy) {
    s->failed = fail(s->error, s->error_size, "out of memory");
    return;
  }
  memcpy(copy, text, len);
  copy[len] = 0;
  s->items[s->count++] = (segment){copy, len, special};
}

static void sp(segments *s, const char *text) { add(s, text, strlen(text), 1); }
static void dt(segments *s, const char *text, size_t len) { add(s, text, len, 0); }

static int bad(segments *s, const char *format, ...) {
  if (!s->failed) {
    va_list args;
    va_start(args, format);
    vsnprintf(s->error, s->error_size, format, args);
    va_end(args);
  }
  s->failed = -1;
  return -1;
}

// _as_text: strings as they are, anything else as json.dumps.
static void as_text(segments *s, const json_t *v, qc_buf *out) {
  if (json_is_string(v)) {
    if (qc_buf_put(out, json_string_value(v), json_string_length(v)))
      bad(s, "out of memory");
  } else if (qc_dumps(v, out)) {
    bad(s, "out of memory");
  }
}

static void dt_value(segments *s, const json_t *v) {
  qc_buf b = {0};
  as_text(s, v, &b);
  dt(s, b.data, b.len);
  qc_buf_free(&b);
}

static const char *role_of(const json_t *m) {
  return json_string_value(json_object_get(m, "role"));
}

static void render_content(segments *s, const json_t *content) {
  if (!content || json_is_null(content))
    return;
  if (json_is_string(content)) {
    dt(s, json_string_value(content), json_string_length(content));
    return;
  }
  if (json_is_array(content)) {
    size_t i;
    json_t *part;
    json_array_foreach((json_t *)content, i, part) {
      if (json_is_string(part)) {
        dt(s, json_string_value(part), json_string_length(part));
        continue;
      }
      if (!json_is_object(part)) {
        bad(s, "unsupported content part");
        return;
      }
      const char *type = json_string_value(json_object_get(part, "type"));
      if (type && !strcmp(type, "text")) {
        json_t *text = json_object_get(part, "text");
        if (text && !json_is_string(text)) {
          bad(s, "a text part's text must be a string");
          return;
        }
        if (text)
          dt(s, json_string_value(text), json_string_length(text));
      } else if (type && (!strcmp(type, "image") || !strcmp(type, "image_url"))) {
        sp(s, "<|vision_start|><|image_pad|><|vision_end|>");
      } else if (type && (!strcmp(type, "video") || !strcmp(type, "video_url"))) {
        sp(s, "<|vision_start|><|video_pad|><|vision_end|>");
      } else if (type && (!strcmp(type, "audio") || !strcmp(type, "audio_url"))) {
        sp(s, "<|audio_start|><|audio_pad|><|audio_end|>");
      } else {
        bad(s, "unsupported content part type: '%s'", type ? type : "None");
        return;
      }
    }
    return;
  }
  dt_value(s, content);
}

// str.isspace() for the code point starting at p (len bytes left); returns
// its byte width or 0.
static size_t space_width(const unsigned char *p, size_t len) {
  if (!len)
    return 0;
  unsigned c = p[0];
  if ((c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20))
    return 1;
  if (c == 0xC2 && len >= 2 && (p[1] == 0x85 || p[1] == 0xA0))
    return 2;
  if (c == 0xE1 && len >= 3 && p[1] == 0x9A && p[2] == 0x80)
    return 3; // U+1680
  if (c == 0xE2 && len >= 3) {
    unsigned v = (unsigned)(p[1] & 0x3F) << 6 | (p[2] & 0x3F);
    unsigned cp = 0x2000 | v;
    if (p[1] == 0x80 && ((cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
                         cp == 0x2029 || cp == 0x202F))
      return 3;
    if (p[1] == 0x81 && p[2] == 0x9F)
      return 3; // U+205F
  }
  if (c == 0xE3 && len >= 3 && p[1] == 0x80 && p[2] == 0x80)
    return 3; // U+3000
  return 0;
}

static void lstrip(segment *g) {
  size_t i = 0, w;
  while ((w = space_width((unsigned char *)g->text + i, g->len - i)))
    i += w;
  memmove(g->text, g->text + i, g->len - i + 1);
  g->len -= i;
}

// The length without trailing whitespace.
static size_t rstripped(const char *text, size_t len) {
  size_t end = len;
  for (;;) {
    size_t back = 0;
    for (size_t k = 1; k <= 3 && k <= end; ++k) {
      unsigned char c = (unsigned char)text[end - k];
      if ((c & 0xC0) != 0x80) {
        if (space_width((const unsigned char *)text + end - k, k) == k)
          back = k;
        break;
      }
    }
    if (!back)
      return end;
    end -= back;
  }
}

static void rstrip(segment *g) {
  g->len = rstripped(g->text, g->len);
  g->text[g->len] = 0;
}

static void strip_copy(const char *text, size_t len, qc_buf *out, segments *s) {
  size_t i = 0, w;
  while ((w = space_width((const unsigned char *)text + i, len - i)))
    i += w;
  size_t end = rstripped(text + i, len - i);
  if (qc_buf_put(out, text + i, end))
    bad(s, "out of memory");
}

static void reasoning_text(segments *s, const json_t *r, qc_buf *out) {
  if (!r || json_is_null(r))
    return;
  if (json_is_array(r)) {
    size_t i;
    json_t *part;
    json_array_foreach((json_t *)r, i, part) {
      json_t *type = json_object_get(part, "type");
      if (json_is_string(part)) {
        as_text(s, part, out);
      } else if (json_is_object(part) &&
                 (!type || json_is_null(type) ||
                  (json_is_string(type) && !strcmp(json_string_value(type), "text")))) {
        json_t *text = json_object_get(part, "text");
        if (text)
          as_text(s, text, out);
      } else {
        as_text(s, part, out);
      }
    }
    return;
  }
  as_text(s, r, out);
}

// _normalize_arguments, appending "<parameter=k>\nv\n</parameter>\n" pairs.
static void tool_arguments(segments *s, const json_t *arguments, qc_buf *body) {
  json_t *parsed = NULL;
  if (!arguments || json_is_null(arguments))
    return;
  if (json_is_string(arguments)) {
    qc_buf trimmed = {0};
    strip_copy(json_string_value(arguments), json_string_length(arguments),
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
      bad(s, "tool arguments not valid JSON: %s", json_string_value(arguments));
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
    bad(s, "unsupported arguments type");
  }
  for (size_t i = 0; i < count && !s->failed; ++i) {
    const json_t *object = list ? list[i] : json_array_get(arguments, i);
    if (!json_is_object(object)) {
      bad(s, "list argument element must be dict");
      break;
    }
    const char *key;
    size_t key_len;
    json_t *value;
    json_object_keylen_foreach((json_t *)object, key, key_len, value) {
      if (qc_buf_puts(body, "<parameter=") || qc_buf_put(body, key, key_len) ||
          qc_buf_puts(body, ">\n"))
        bad(s, "out of memory");
      as_text(s, value, body);
      if (qc_buf_puts(body, "\n</parameter>\n"))
        bad(s, "out of memory");
    }
  }
  json_decref(parsed);
}

static void tool_call(segments *s, const json_t *tc) {
  const json_t *source = tc, *function = json_object_get(tc, "function");
  if (json_is_object(function))
    source = function;
  const json_t *name = json_object_get(source, "name");
  if (name && !json_is_string(name)) {
    bad(s, "a tool call's name must be a string");
    return;
  }
  qc_buf body = {0};
  if (qc_buf_puts(&body, "<function=") ||
      (name && qc_buf_put(&body, json_string_value(name), json_string_length(name))) ||
      qc_buf_puts(&body, ">\n"))
    bad(s, "out of memory");
  tool_arguments(s, json_object_get(source, "arguments"), &body);
  if (qc_buf_puts(&body, "</function>\n"))
    bad(s, "out of memory");
  sp(s, "<tool_call>\n");
  dt(s, body.data, body.len);
  sp(s, "</tool_call>");
  qc_buf_free(&body);
}

static void render_assistant(segments *s, const json_t *m, int thinking_off) {
  (void)thinking_off;
  sp(s, "<|im_start|>assistant\n");
  size_t start = s->count;
  render_content(s, json_object_get(m, "content"));
  size_t end = s->count;
  if (s->failed)
    return;
  for (size_t i = start; i < end; ++i) {
    segment *g = &s->items[i];
    if (g->special)
      break;
    lstrip(g);
    if (g->len)
      break;
  }
  for (size_t i = end; i-- > start;) {
    segment *g = &s->items[i];
    if (g->special)
      break;
    rstrip(g);
    if (g->len)
      break;
  }
  // The content segments move after the think block.
  size_t moved = end - start;
  segment *content = malloc((moved ? moved : 1) * sizeof *content);
  if (!content) {
    bad(s, "out of memory");
    return;
  }
  memcpy(content, s->items + start, moved * sizeof *content);
  s->count = start;
  qc_buf r = {0}, stripped = {0};
  reasoning_text(s, json_object_get(m, "reasoning_content"), &r);
  if (r.len)
    strip_copy(r.data, r.len, &stripped, s);
  sp(s, "<think>");
  dt(s, stripped.data, stripped.len);
  sp(s, "</think>");
  qc_buf_free(&r);
  qc_buf_free(&stripped);
  for (size_t i = 0; i < moved; ++i) {
    // Emptied segments render nothing.
    if (content[i].len)
      add(s, content[i].text, content[i].len, content[i].special);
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
    bad(s, "tool_calls must be a list");
  }
  sp(s, "<|im_end|>");
  sp(s, "\n");
}

static void render_tools(segments *s, const json_t *tools) {
  sp(s, "# Tools\n\nYou may call one or more functions to assist with the user "
        "query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>\n");
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    qc_buf b = {0};
    if (qc_dumps(t, &b))
      bad(s, "out of memory");
    dt(s, b.data, b.len);
    qc_buf_free(&b);
    sp(s, "\n");
  }
  sp(s, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
  sp(s, "<tool_call>\n");
  const char *example = "<function={function-name}>\n<parameter={parameter-name}>\n"
                        "{parameter-value}\n</parameter>\n</function>\n";
  dt(s, example, strlen(example));
  sp(s, "</tool_call>");
}

// _normalize_tools: a new array of {"type": "function", "function": ...}.
static json_t *normalize_tools(segments *s, const json_t *tools) {
  if (!tools || json_is_null(tools) || !json_array_size(tools))
    return NULL;
  json_t *out = json_array();
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    if (!json_is_object(t)) {
      bad(s, "unsupported tool spec");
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
    const char *role = role_of(m);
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
      const char *r = role_of(tm);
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

static void encode(segments *s, const json_t *input, const json_t *tools,
                   const qc_options *o) {
  if (!json_is_array(input)) {
    bad(s, "messages must be a list");
    return;
  }
  json_t *messages = json_deep_copy(input);
  size_t n = json_array_size(messages);
  for (size_t i = 0; i < n; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = json_is_object(m) ? role_of(m) : NULL;
    if (role && !strcmp(role, "developer")) {
      json_object_set_new(m, "role", json_string("system"));
      role = "system";
    }
    if (!role || (strcmp(role, "system") && strcmp(role, "user") &&
                  strcmp(role, "assistant") && strcmp(role, "tool"))) {
      bad(s, "unsupported message role: '%s', expected ('system', 'user', "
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
      if (!strcmp(role_of(json_array_get(messages, i)), "user")) {
        last_user = i;
        break;
      }
    for (size_t i = 0; last_user != SIZE_MAX && i < last_user; ++i) {
      json_t *m = json_array_get(messages, i);
      if (!strcmp(role_of(m), "assistant"))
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
    const char *role = role_of(m);
    if (!strcmp(role, "system")) {
      sp(s, "<|im_start|>system\n");
      size_t before = s->count;
      render_content(s, json_object_get(m, "content"));
      int has_text = 0;
      for (size_t k = before; k < s->count; ++k)
        has_text |= s->items[k].len > 0;
      if (i == 0 && normalized) {
        if (has_text)
          sp(s, "\n\n");
        render_tools(s, normalized);
      }
      sp(s, "<|im_end|>\n");
    } else if (!strcmp(role, "user")) {
      sp(s, "<|im_start|>user\n");
      render_content(s, json_object_get(m, "content"));
      sp(s, "<|im_end|>\n");
    } else if (!strcmp(role, "assistant")) {
      render_assistant(s, m, o->effort == QC_EFFORT_OFF);
    } else {
      sp(s, "<|im_start|>tool\n");
      render_content(s, json_object_get(m, "content"));
      sp(s, "\n<|im_end|>\n");
    }
  }
  if (o->generation_prompt) {
    sp(s, "<|im_start|>assistant\n");
    sp(s, "<think>");
    if (o->effort == QC_EFFORT_OFF)
      sp(s, "</think>");
  }
  json_decref(normalized);
  json_decref(messages);
}

// ---- Inkling-2 chat template (chat_template.jinja) ----------------------

static void ink_emit_effort(segments *s, int effort) {
  static const char *const vals[] = {"0", "0.1", "0.2", "0.7", "0.9", "0.99"};
  char line[64];
  snprintf(line, sizeof line, "Thinking effort level: %s", vals[effort]);
  sp(s, "<|message_system|>");
  sp(s, "<|content_text|>");
  dt(s, line, strlen(line));
  sp(s, "<|end_message|>");
}

static void ink_emit_rtok(segments *s, const char *role_tok, const char *name,
                          size_t name_len) {
  sp(s, role_tok);
  if (name_len)
    dt(s, name, name_len);
}

static void ink_emit_tools(segments *s, const json_t *tools) {
  if (!tools || json_is_null(tools) || !json_is_array(tools) ||
      !json_array_size(tools))
    return;
  json_t *specs = json_array();
  size_t i;
  json_t *t;
  json_array_foreach((json_t *)tools, i, t) {
    if (!json_is_object(t)) {
      bad(s, "unsupported tool spec");
      json_decref(specs);
      return;
    }
    json_t *fn = json_object_get(t, "function");
    if (!json_is_object(fn))
      fn = t;
    json_t *name = json_object_get(fn, "name");
    if (!json_is_string(name)) {
      bad(s, "tool name must be a string");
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
  if (dump_json(specs, &b, 1, 1))
    bad(s, "out of memory");
  sp(s, "<|message_system|>");
  dt(s, "tool_declare", 12);
  sp(s, "<|content_xml|>");
  dt(s, b.data, b.len);
  sp(s, "<|end_message|>");
  qc_buf_free(&b);
  json_decref(specs);
}

static void ink_emit_tool_call(segments *s, const json_t *msg_name,
                               const json_t *tc) {
  const json_t *fn = json_object_get(tc, "function");
  if (!json_is_object(fn))
    fn = tc;
  const json_t *name = json_object_get(fn, "name");
  if (!json_is_string(name)) {
    bad(s, "tool call function name must be a string");
    return;
  }
  const char *fname = json_string_value(name);
  size_t flen = json_string_length(name);
  if (json_is_string(msg_name) && json_string_length(msg_name) &&
      (json_string_length(msg_name) != flen ||
       memcmp(json_string_value(msg_name), fname, flen) != 0)) {
    bad(s, "assistant name %s does not match its tool call %s",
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
    strip_copy(json_string_value(args), json_string_length(args), &trimmed, s);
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
        bad(s, "tool call arguments must be a JSON object");
        return;
      }
    }
    qc_buf_free(&trimmed);
    args = parsed;
  } else if (!json_is_object(args)) {
    bad(s, "tool call arguments must be an object");
    return;
  }
  // {"name":<fn.name>,"args":{<top-level dictsort, values compact unsorted>}}
  qc_buf body = {0};
  int st = qc_buf_puts(&body, "{\"name\":") || dump_string(fname, flen, &body) ||
           qc_buf_puts(&body, ",\"args\":{");
  size_t count = json_object_size(args);
  json_kv stack[32];
  json_kv *entries = count <= 32 ? stack : malloc(count * sizeof *entries);
  if (!entries) {
    st = -1;
  } else {
    size_t k = 0;
    const char *key;
    size_t key_len;
    json_t *val;
    json_object_keylen_foreach((json_t *)args, key, key_len, val)
      entries[k++] = (json_kv){key, key_len, val};
    if (k > 1)
      qsort(entries, k, sizeof *entries, cmp_json_kv);
    for (size_t i = 0; i < k && !st; ++i)
      st = (i && qc_buf_put(&body, ",", 1)) ||
           dump_string(entries[i].key, entries[i].len, &body) ||
           qc_buf_put(&body, ":", 1) ||
           dump_json(entries[i].val, &body, 1, 0);
    if (entries != stack)
      free(entries);
  }
  st = st || qc_buf_puts(&body, "}}");
  if (st)
    bad(s, "out of memory");
  sp(s, "<|message_model|>");
  dt(s, fname, flen);
  sp(s, "<|content_invoke_tool_json|>");
  dt(s, body.data, body.len);
  sp(s, "<|end_message|>");
  qc_buf_free(&body);
  json_decref(parsed);
}

static void encode_inkling2(segments *s, const json_t *input,
                            const json_t *tools, const qc_options *o) {
  if (!json_is_array(input)) {
    bad(s, "messages must be a list");
    return;
  }
  json_t *messages = json_deep_copy(input);
  size_t n = json_array_size(messages);
  for (size_t i = 0; i < n; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = json_is_object(m) ? role_of(m) : NULL;
    if (role && !strcmp(role, "developer")) {
      json_object_set_new(m, "role", json_string("system"));
      role = "system";
    }
    if (!role || (strcmp(role, "system") && strcmp(role, "user") &&
                  strcmp(role, "assistant") && strcmp(role, "tool"))) {
      bad(s, "Unknown message role: %s", role ? role : "None");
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
      if (!strcmp(role_of(json_array_get(messages, i)), "user")) {
        last_user = i;
        break;
      }
    for (size_t i = 0; last_user != SIZE_MAX && i < last_user; ++i) {
      json_t *m = json_array_get(messages, i);
      if (!strcmp(role_of(m), "assistant"))
        json_object_del(m, "reasoning_content");
    }
  }
  ink_emit_tools(s, tools);
  int effort_emitted = 0;
  for (size_t i = 0; i < n && !s->failed; ++i) {
    json_t *m = json_array_get(messages, i);
    const char *role = role_of(m);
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
            if (strcmp(role_of(prev), "assistant") != 0)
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
      bad(s, "tool_calls must be a list");
      qc_buf_free(&hdr_name);
      break;
    }

    qc_buf rc = {0};
    if (is_assistant)
      reasoning_text(s, json_object_get(m, "reasoning_content"), &rc);
    if (rc.len) {
      ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
      sp(s, "<|content_thinking|>");
      dt(s, rc.data, rc.len);
      sp(s, "<|end_message|>");
    }

    json_t *content = json_object_get(m, "content");
    if (json_is_string(content)) {
      if (json_string_length(content) || !(is_assistant && (has_tcs || rc.len))) {
        ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
        sp(s, "<|content_text|>");
        dt(s, json_string_value(content), json_string_length(content));
        sp(s, "<|end_message|>");
      }
    } else if (json_is_array(content) && json_array_size(content) > 0) {
      size_t j;
      json_t *part;
      json_array_foreach(content, j, part) {
        if (json_is_string(part)) {
          ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
          sp(s, "<|content_text|>");
          dt(s, json_string_value(part), json_string_length(part));
          sp(s, "<|end_message|>");
          continue;
        }
        if (!json_is_object(part)) {
          bad(s, "unsupported content part");
          break;
        }
        const char *type = json_string_value(json_object_get(part, "type"));
        if (!type || !strcmp(type, "text") || !strcmp(type, "input_text")) {
          json_t *txt = json_object_get(part, "text");
          ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
          sp(s, "<|content_text|>");
          if (json_is_string(txt))
            dt(s, json_string_value(txt), json_string_length(txt));
          sp(s, "<|end_message|>");
        } else if (!strcmp(type, "image") || !strcmp(type, "input_image") ||
                   !strcmp(type, "image_url")) {
          if (strcmp(role, "user") && strcmp(role, "tool")) {
            bad(s, "Image content is only supported for user and tool messages");
            break;
          }
          ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
          sp(s, "<|content_image|><|unused_200054|><|end_message|>");
        } else if (!strcmp(type, "audio") || !strcmp(type, "input_audio") ||
                   !strcmp(type, "audio_url")) {
          bad(s, "Inkling 2 does not accept audio input");
          break;
        } else {
          bad(s, "Unsupported content part type: %s", type);
          break;
        }
      }
    } else if (content && !json_is_null(content) && !json_is_array(content)) {
      ink_emit_rtok(s, role_tok, hdr_name.data, hdr_name.len);
      sp(s, "<|content_text|>");
      dt_value(s, content);
      sp(s, "<|end_message|>");
    }

    if (has_tcs && !s->failed) {
      size_t j;
      json_t *tc;
      json_array_foreach(tcs, j, tc) ink_emit_tool_call(s, msg_name, tc);
    }
    if (is_assistant && !s->failed)
      sp(s, "<|content_model_end_sampling|>");

    qc_buf_free(&rc);
    qc_buf_free(&hdr_name);
  }
  if (!effort_emitted && !s->failed)
    ink_emit_effort(s, o->effort);
  json_decref(messages);
}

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
    segment g = {.text = v.data, .len = v.len};
    lstrip(&g);
    v.len = rstripped(g.text, g.len);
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

static int nh_call(segments *s, qc_buf *b, const json_t *call) {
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
      return bad(s, "tool arguments must be a JSON object");
    args = parsed;
  }
  int st = 0;
  if (!name || (args && !json_is_null(args) && !json_is_object(args))) {
    st = bad(s, "a tool call requires a name and object arguments");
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

static int content_parts(segments *s, const json_t *value, qc_buf *b, int images) {
  if (json_is_string(value))
    return qc_buf_put(b, json_string_value(value), json_string_length(value));
  if (!value || json_is_null(value))
    return 0;
  if (!json_is_array(value))
    return bad(s, "message content must be text");
  // Normalize OpenAI text parts to the model's text-only template.
  size_t i;
  json_t *part;
  json_array_foreach((json_t *)value, i, part) {
    const char *type = json_string_value(json_object_get(part, "type"));
    const json_t *text = json_object_get(part, "text");
    if (images && type && (!strcmp(type, "image_url") || !strcmp(type, "image")) &&
        json_object_get(part, type)) {
      if (qc_buf_puts(b, "<|vision_start|><|image_pad|><|vision_end|>")) return -1;
      continue;
    }
    if (!type || strcmp(type, "text") || !json_is_string(text))
      return bad(s, "only text content parts are supported");
    if (qc_buf_put(b, json_string_value(text), json_string_length(text)))
      return -1;
  }
  return 0;
}

static int nh_text(segments *s, const json_t *value, qc_buf *b) {
  return content_parts(s, value, b, 0);
}

static int nh_nonblank(const char *s, size_t len) {
  for (size_t i = 0; i < len;) {
    size_t w = space_width((const unsigned char *)s + i, len - i);
    if (!w)
      return 1;
    i += w;
  }
  return 0;
}

static int nh_assistant(segments *s, qc_buf *b, const json_t *m, int truncate) {
  qc_buf body = {0}, content = {0};
  int st = nh_text(s, json_object_get(m, "content"), &content);
  const json_t *r = json_object_get(m, "reasoning_content");
  const char *reason = json_string_value(r);
  size_t n_reason = json_string_length(r);
  const char *open = content.len ? memmem(content.data, content.len, "<think>", 7) : NULL;
  const char *close = content.len ? memmem(content.data, content.len, "</think>", 8) : NULL;
  if (!st && reason && nh_nonblank(reason, n_reason))
    st = qc_buf_puts(&body, "<think>\n") || qc_buf_put(&body, reason, n_reason) ||
         qc_buf_puts(&body, "</think>");
  else if (!st && !open && !close)
    st = qc_buf_puts(&body, "<think></think>");
  if (!st)
    st = qc_buf_put(&body, content.data, content.len);
  qc_buf_free(&content);
  if (st) {
    qc_buf_free(&body);
    return -1;
  }

  const json_t *calls = json_object_get(m, "tool_calls");
  if (calls && !json_is_null(calls) && !json_is_array(calls)) {
    qc_buf_free(&body);
    return bad(s, "tool_calls must be a list");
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
  segment output = {.text = (char *)raw + offset, .len = len - offset};
  if (!strip_history) {
    lstrip(&output);
    output.len = rstripped(output.text, output.len);
  } else if (!has_calls) {
    output.len = rstripped(output.text, output.len);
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

static int encode_nemotron(segments *s, const json_t *messages,
                           const json_t *tools, const qc_options *o, qc_buf *b) {
  size_t n = json_array_size(messages);
  if (!n)
    return bad(s, "messages must be a nonempty list");
  size_t first = 0, last_user = 0;
  int found_user = 0;
  int st = qc_buf_puts(b, "<|im_start|>system\n");
  const json_t *m0 = json_array_get(messages, 0);
  const char *role = role_of(m0);
  size_t system_start = b->len;
  if (!st && role && !strcmp(role, "system")) {
    st = nh_text(s, json_object_get(m0, "content"), b);
    first = 1;
  }
  if (!st && json_array_size(tools))
    st = (b->len > system_start && qc_buf_puts(b, "\n\n")) || nh_tools(b, tools);
  st = st || qc_buf_puts(b, "<|im_end|>\n");
  for (size_t i = first; i < n; ++i) {
    role = role_of(json_array_get(messages, i));
    if (role && !strcmp(role, "user"))
      last_user = i, found_user = 1;
  }
  int prev_tool = 0;
  for (size_t i = first; i < n && !st; ++i) {
    const json_t *m = json_array_get(messages, i);
    role = role_of(m);
    if (!role)
      return bad(s, "message role must be a string");
    if (!strcmp(role, "assistant")) {
      st = nh_assistant(s, b, m, !o->preserve_thinking && found_user && i < last_user);
    } else if (!strcmp(role, "tool")) {
      const char *next = role_of(json_array_get(messages, i + 1));
      st = (i > first && !prev_tool && qc_buf_puts(b, "<|im_start|>user\n")) ||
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
                            : "<|im_start|>assistant\n<think>\n");
  return st;
}

// Gemma's template uses bare keys and a reserved string delimiter. JSON
// strings from OpenAI call history must be parsed before formatting.
#define GQUOTE "<|\"|>"
static int gem_key(const char *p) {
  if (!p || !*p)
    return 0;
  for (; *p; p++)
    if (!isalnum((unsigned char)*p) && !strchr("_-.", *p))
      return 0;
  return 1;
}
static int gem_compare(const void *a, const void *b) {
  const char *x = *(const char *const *)a, *y = *(const char *const *)b;
  return strcasecmp(x, y) ? strcasecmp(x, y) : strcmp(x, y);
}
static int gem_string(qc_buf *b, const char *s) {
  return !s || strstr(s, GQUOTE) || qc_buf_puts(b, GQUOTE) ||
         qc_buf_puts(b, s) || qc_buf_puts(b, GQUOTE);
}
enum gem_style { VALUE, PROPERTIES, SCHEMA, ITEMS };
static int gem_value(qc_buf *b, json_t *v, enum gem_style style, int depth);
static int gem_schema(qc_buf *b, json_t *v, int depth) {
  if (!json_is_object(v))
    return -1;
  const char *type = json_string_value(json_object_get(v, "type"));
  if (!type || !*type || qc_buf_puts(b, "{"))
    return -1;
  const char *fields[] = {"description", "enum",     "items", "nullable",
                          "properties",  "required", "type"};
  int comma = 0;
  for (size_t i = 0; i < 7; i++) {
    json_t *x = json_object_get(v, fields[i]);
    if ((i == 0 && !json_string_length(x)) ||
        (i == 1 && (strcasecmp(type, "string") || !json_array_size(x))) ||
        (i == 2 && (strcasecmp(type, "array") || !json_object_size(x))) ||
        (i == 3 && !json_is_true(x)) ||
        (i == 4 && strcasecmp(type, "object")) ||
        (i == 5 && (strcasecmp(type, "object") || !json_array_size(x))))
      continue;
    if ((comma && qc_buf_puts(b, ",")) || qc_buf_puts(b, fields[i]) ||
        qc_buf_puts(b, ":"))
      return -1;
    comma = 1;
    if (i == 4 && !x) {
      if (qc_buf_puts(b, "{}"))
        return -1;
    } else if (gem_value(b, x,
                         i == 2   ? ITEMS
                         : i == 4 ? PROPERTIES
                         : i == 6 ? SCHEMA
                                  : VALUE,
                         depth + 1))
      return -1;
  }
  return qc_buf_puts(b, "}");
}
static int gem_value(qc_buf *b, json_t *v, enum gem_style style, int depth) {
  if (!v || depth > 40)
    return -1;
  if (json_is_string(v)) {
    const char *s = json_string_value(v);
    if (strlen(s) != json_string_length(v))
      return -1;
    if (style != SCHEMA)
      return gem_string(b, s);
    char name[32];
    if (strlen(s) >= sizeof name)
      return -1;
    size_t i = 0;
    for (; s[i]; i++)
      name[i] = toupper((unsigned char)s[i]);
    name[i] = 0;
    return gem_string(b, name);
  }
  if (json_is_array(v)) {
    if (qc_buf_puts(b, "["))
      return -1;
    size_t i;
    json_t *x;
    json_array_foreach(v, i,
                       x) if ((i && qc_buf_puts(b, ",")) ||
                              gem_value(b, x, style, depth + 1)) return -1;
    return qc_buf_puts(b, "]");
  }
  if (!json_is_object(v))
    return qc_dumps(v, b);
  if (qc_buf_puts(b, "{"))
    return -1;
  size_t n = 0;
  const char **keys = calloc(json_object_size(v) + 1, sizeof *keys);
  if (!keys)
    return -1;
  const char *k;
  json_t *x;
  json_object_foreach(v, k, x) if (style != ITEMS || !json_is_null(x))
      keys[n++] = k;
  qsort(keys, n, sizeof *keys, gem_compare);
  int rc = 0;
  for (size_t i = 0; !rc && i < n; i++) {
    k = keys[i];
    x = json_object_get(v, k);
    enum gem_style sub = VALUE;
    if (style == ITEMS && !strcmp(k, "properties"))
      sub = PROPERTIES;
    if (style == ITEMS && !strcmp(k, "type"))
      sub = SCHEMA;
    rc = !gem_key(k) || (i && qc_buf_puts(b, ",")) || qc_buf_puts(b, k) ||
         qc_buf_puts(b, ":") ||
         (style == PROPERTIES ? gem_schema(b, x, depth + 1)
                              : gem_value(b, x, sub, depth + 1));
  }
  free(keys);
  return rc || qc_buf_puts(b, "}");
}
static int gem_tools(qc_buf *b, const json_t *tools) {
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    json_t *fn = json_object_get(tool, "function"),
           *params = json_object_get(fn, "parameters");
    const char *name = json_string_value(json_object_get(fn, "name"));
    const char *description =
        json_string_value(json_object_get(fn, "description"));
    json_t *kind = json_object_get(tool, "type");
    if ((kind && (!json_is_string(kind) || strcmp(json_string_value(kind), "function"))) ||
        !gem_key(name) || qc_buf_puts(b, "<|tool>declaration:") ||
        qc_buf_puts(b, name) || qc_buf_puts(b, "{description:") ||
        gem_string(b, description ? description : ""))
      return -1;
    if (params && !json_is_object(params))
      return -1;
    if (json_object_size(params)) {
      json_t *props = json_object_get(params, "properties"),
             *required = json_object_get(params, "required");
      const char *type = json_string_value(json_object_get(params, "type"));
      if ((type && strcasecmp(type, "object")) ||
          (props && !json_is_object(props)) ||
          (required && !json_is_array(required)) ||
          qc_buf_puts(b, ",parameters:{"))
        return -1;
      if (json_object_size(props) &&
          (qc_buf_puts(b, "properties:") ||
           gem_value(b, props, PROPERTIES, 0) || qc_buf_puts(b, ",")))
        return -1;
      if (json_array_size(required) &&
          (qc_buf_puts(b, "required:") || gem_value(b, required, VALUE, 0) ||
           qc_buf_puts(b, ",")))
        return -1;
      if (qc_buf_puts(b, "type:" GQUOTE "OBJECT" GQUOTE "}"))
        return -1;
    }
    if (qc_buf_puts(b, "}<tool|>"))
      return -1;
  }
  return 0;
}
static int gem_history(qc_buf *b, json_t *calls) {
  size_t i;
  json_t *call;
  json_array_foreach(calls, i, call) {
    json_t *fn = json_object_get(call, "function"),
           *args = json_object_get(fn, "arguments");
    const char *name = json_string_value(json_object_get(fn, "name"));
    json_t *obj =
        json_is_string(args)
            ? json_loads(json_string_value(args), JSON_REJECT_DUPLICATES, NULL)
            : json_incref(args);
    int rc = !gem_key(name) || !json_is_object(obj) ||
             qc_buf_puts(b, "<|tool_call>call:") || qc_buf_puts(b, name) ||
             gem_value(b, obj, VALUE, 0) || qc_buf_puts(b, "<tool_call|>");
    json_decref(obj);
    if (rc)
      return -1;
  }
  return 0;
}
static int gem_response(qc_buf *b, json_t *calls, json_t *result) {
  size_t i;
  json_t *call, *content = json_object_get(result, "content");
  const char *name = NULL;
  json_t *id = json_object_get(result, "tool_call_id");
  if (!json_string_length(id))
    return -1;
  json_array_foreach(calls, i, call) {
    if (json_equal(json_object_get(call, "id"), id))
      name = json_string_value(json_object_get(json_object_get(call, "function"), "name"));
  }
  if (!gem_key(name) || qc_buf_puts(b, "<|tool_response>response:") ||
      qc_buf_puts(b, name))
    return -1;
  if (json_is_object(content)) {
    if (gem_value(b, content, VALUE, 0))
      return -1;
  } else {
    if (qc_buf_puts(b, "{value:"))
      return -1;
    if (json_is_array(content)) {
      size_t j;
      json_t *item;
      if (qc_buf_puts(b, GQUOTE))
        return -1;
      json_array_foreach(content, j, item) {
        const char *text = json_string_value(json_object_get(item, "text"));
        if (!text || strstr(text, GQUOTE) || qc_buf_puts(b, text))
          return -1;
      }
      if (qc_buf_puts(b, GQUOTE))
        return -1;
    } else if (gem_value(b, content, VALUE, 0))
      return -1;
    if (qc_buf_puts(b, "}"))
      return -1;
  }
  return qc_buf_puts(b, "<tool_response|>");
}
static int gemma_text(segments *s, qc_buf *out, json_t *value, int model,
                      int system) {
  int parts = json_is_array(value);
  for (size_t i = 0; i < (parts ? json_array_size(value) : 1); ++i) {
    json_t *v = parts ? json_array_get(value, i) : value;
    if (parts) {
      const char *type = json_string_value(json_object_get(v, "type"));
      if (!type)
        return bad(s, "missing part type");
      if (strcmp(type, "text") && strcmp(type, "input_text")) {
        if (model || system)
          return bad(s, "Gemma media requires a user message");
        const char *marker =
            (!strcmp(type, "image_url") || !strcmp(type, "image")) ? "<|image|>"
            : (!strcmp(type, "input_audio") || !strcmp(type, "audio"))
                ? "<|audio|>"
            : (!strcmp(type, "video_url") || !strcmp(type, "video"))
                ? "<|video|>"
                : NULL;
        if (!marker || !json_object_get(v, type))
          return bad(s, "unsupported or missing Gemma attachment");
        if (qc_buf_puts(out, marker))
          return -1;
        continue;
      }
      v = json_object_get(v, "text");
    }
    const char *p = json_string_value(v);
    if (!p || strlen(p) != json_string_length(v))
      return bad(s, "expected Gemma 4 message text without embedded NUL");
    qc_buf clean = {0};
    if (model) {
      // Drop prior thought channels, including an unfinished final one.
      for (;;) {
        const char *end = strstr(p, "<channel|>");
        const char *open = strstr(p, "<|channel>");
        const char *until = end ? end : p + strlen(p);
        if (open && open < until)
          until = open;
        if (qc_buf_put(&clean, p, (size_t)(until - p))) {
          qc_buf_free(&clean);
          return -1;
        }
        if (!end)
          break;
        p = end + strlen("<channel|>");
      }
      p = clean.data ? clean.data : "";
    }
    strip_copy(p, strlen(p), out, s);
    qc_buf_free(&clean);
    if (s->failed || (parts && system && qc_buf_puts(out, " ")))
      return -1;
  }
  return 0;
}

static int encode_gemma(segments *s, const json_t *messages,
                        const json_t *tools, const qc_options *o, qc_buf *b) {
  if (tools && !json_is_null(tools) && !json_is_array(tools))
    return bad(s, "expected a tools array");
  int pending = 0;
  size_t last_user = 0;
  for (size_t j = 0; j < json_array_size(messages); j++) {
    const char *r = role_of(json_array_get(messages, j));
    if (r && !strcmp(r, "user"))
      last_user = j;
  }
  int thinking = o->effort != QC_EFFORT_OFF;
  if (qc_buf_puts(b, "<bos>"))
    return -1;
  int user = 0, previous_model = 0;
  size_t i;
  json_t *m;
  json_array_foreach((json_t *)messages, i, m) {
    const char *role = role_of(m);
    if (!role)
      return bad(s, "missing Gemma 4 role");
    int system = !i && (!strcmp(role, "system") || !strcmp(role, "developer"));
    int model = !strcmp(role, "assistant");
    if (!system && !model && strcmp(role, "user"))
      return bad(s, "expected optional leading system or developer, user and "
                    "assistant text");
    json_t *calls = json_object_get(m, "tool_calls");
    if ((calls && !json_is_null(calls) && (!model || !json_is_array(calls))) ||
        json_object_get(m, "tool_responses"))
      return bad(s, "invalid Gemma tool history");
    if (!i && (system || thinking || json_array_size(tools))) {
      if (qc_buf_puts(b, "<|turn>system\n") ||
          (thinking && qc_buf_puts(b, "<|think|>\n")) ||
          (system && gemma_text(s, b, json_object_get(m, "content"), 0, 1)) ||
          gem_tools(b, tools) || qc_buf_puts(b, "<turn|>\n"))
        return bad(s, "invalid Gemma system message or function declaration");
      if (system)
        continue;
    }
    if (!model)
      user = 1;
    if ((!(model && previous_model) &&
         qc_buf_puts(b, model ? "<|turn>model\n" : "<|turn>user\n")))
      return -1;
    pending = json_array_size(calls) > 0;
    json_t *content = json_object_get(m, "content");
    if (pending) {
      const char *thought = json_string_value(json_object_get(m, "reasoning"));
      if (!thought)
        thought = json_string_value(json_object_get(m, "reasoning_content"));
      if (i > last_user && thought && *thought &&
          (qc_buf_puts(b, "<|channel>thought\n") || qc_buf_puts(b, thought) ||
           qc_buf_puts(b, "\n<channel|>")))
        return -1;
      if (gem_history(b, calls))
        return bad(s, "invalid Gemma function call");
      int replies = 0;
      while (i + 1 < json_array_size(messages)) {
        json_t *result = json_array_get(messages, i + 1);
        const char *next = role_of(result);
        if (!next || strcmp(next, "tool"))
          break;
        if (gem_response(b, calls, result))
          return bad(s, "invalid or unmatched tool result");
        replies++;
        i++;
      }
      if (!replies && qc_buf_puts(b, "<|tool_response>"))
        return -1;
    }
    size_t start = b->len;
    if ((!pending || (content && !json_is_null(content))) &&
        gemma_text(s, b, content, model, 0))
      return -1;
    if ((!pending || b->len > start) && qc_buf_puts(b, "<turn|>\n"))
      return -1;
    previous_model = model;
  }
  if (!user)
    return bad(s, "Gemma 4 requires a user query");
  return o->generation_prompt && !pending &&
         (qc_buf_puts(b, "<|turn>model\n") ||
          (!thinking && qc_buf_puts(b, "<|channel>thought\n<channel|>")));
}

// Qwen3.5 drops reasoning through the last user query and preserves
// assistant thoughts on subsequent turns when requested.
static int encode_qwen35(segments *s, const json_t *messages,
                         const json_t *tools, const qc_options *o, qc_buf *b) {
  if (tools && !json_is_null(tools) && (!json_is_array(tools) || json_array_size(tools)))
    return bad(s, "Qwen3.5 chat does not support tools");
  size_t last = SIZE_MAX, i;
  json_t *m;
  json_array_foreach((json_t *)messages, i, m) {
    const char *role = role_of(m);
    if (!role || (strcmp(role, "user") && strcmp(role, "assistant") &&
                  (i || strcmp(role, "system"))))
      return bad(s, "expected an optional leading system message and user or assistant text");
    if (!strcmp(role, "user"))
      last = i;
    json_t *calls = json_object_get(m, "tool_calls");
    if (calls && !json_is_null(calls) && (!json_is_array(calls) || json_array_size(calls)))
      return bad(s, "Qwen3.5 chat does not support tool calls");
  }
  if (last == SIZE_MAX)
    return bad(s, "Qwen3.5 requires a user query");
  json_array_foreach((json_t *)messages, i, m) {
    const char *role = role_of(m);
    qc_buf raw = {0}, text = {0}, thought = {0};
    int st = content_parts(s, json_object_get(m, "content"), &raw, !strcmp(role, "user"));
    if (!st && raw.len && memchr(raw.data, 0, raw.len))
      st = bad(s, "embedded NUL in Qwen3.5 message");
    if (!st)
      strip_copy(raw.data ? raw.data : "", raw.len, &text, s);
    const char *content = text.data ? text.data : "";
    if (!strcmp(role, "assistant")) {
      const char *r = json_string_value(json_object_get(m, "reasoning_content"));
      const char *end = strstr(content, "</think>");
      if (r) {
        if (strlen(r) != json_string_length(json_object_get(m, "reasoning_content")))
          st = bad(s, "embedded NUL in Qwen3.5 reasoning");
        strip_copy(r, strlen(r), &thought, s);
      } else if (end) {
        const char *start = strstr(content, "<think>");
        start = start && start < end ? start + 7 : content;
        strip_copy(start, (size_t)(end - start), &thought, s);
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

int qc_render(const qt_tokenizer *t, const json_t *messages,
              const json_t *tools, const qc_options *o, qt_ids *ids,
              qc_buf *text, char *error, size_t error_size) {
  segments s = {.error = error, .error_size = error_size};
  if (o->effort < QC_EFFORT_OFF || o->effort > QC_EFFORT_XHIGH)
    return fail(error, error_size, "invalid reasoning effort");
  int q35 = qt_format(t) == QT_FORMAT_QWEN35;
  int gemma = qt_format(t) == QT_FORMAT_GEMMA4;
  if (q35 || gemma || qt_format(t) == QT_FORMAT_NEMOTRON_H) {
    // HF tokenizes the completed template in one pass, including added tokens.
    qc_buf prompt = {0};
    int st = (gemma ? encode_gemma : q35 ? encode_qwen35 : encode_nemotron)(&s, messages, tools, o, &prompt) ||
             qt_encode(t, prompt.data, prompt.len, 1, ids) ||
             (text && qc_buf_put(text, prompt.data, prompt.len));
    qc_buf_free(&prompt);
    if (st && !s.failed)
      return fail(error, error_size, "cannot render chat prompt");
    return st ? -1 : 0;
  }
  if (qt_format(t) == QT_FORMAT_INKLING2)
    encode_inkling2(&s, messages, tools, o);
  else
    encode(&s, messages, tools, o);
  int status = s.failed;
  for (size_t i = 0; i < s.count; ++i) {
    segment *g = &s.items[i];
    if (!status && qt_encode(t, g->text, g->len, g->special, ids))
      status = fail(error, error_size, "out of memory");
    if (!status && text && qc_buf_put(text, g->text, g->len))
      status = fail(error, error_size, "out of memory");
    free(g->text);
  }
  free(s.items);
  return status ? -1 : 0;
}

// ---- Reading generated IDs ----------------------------------------------

enum { REASONING, CONTENT, CALL, AFTER_CALL, INK_IDLE, INK_HEADER };

struct qc_parser {
  const qt_tokenizer *t;
  json_t *tools;
  qc_sink sink;
  int state, inkling, gemma_header;
  uint32_t think_open, think_close, call_open, call_close, im_end, eos;
  uint32_t msg_model, text_open, tool_err_open, tool_text_open, end_msg;
  qc_buf held; // undelivered bytes of the current channel
  qc_buf call; // the current tool call's text
  uint32_t calls, reasoning_tokens;
};

static uint32_t special_id(const qt_tokenizer *t, const char *name) {
  int32_t id = qt_special(t, name);
  return id >= 0 ? (uint32_t)id : UINT32_MAX;
}

qc_parser *qc_parser_new(const qt_tokenizer *t, const json_t *tools,
                         int in_reasoning, qc_sink sink) {
  qc_parser *p = calloc(1, sizeof *p);
  if (!p)
    return NULL;
  p->t = t;
  p->tools = tools ? json_incref((json_t *)tools) : NULL;
  p->sink = sink;
  p->inkling = qt_format(t) == QT_FORMAT_INKLING2;
  if (qt_format(t) == QT_FORMAT_GEMMA4) {
    p->state = CONTENT;
    p->think_open = 100;
    p->think_close = 101;
    p->im_end = 106;
    p->eos = 1;
    p->call_open = 48;
    p->call_close = 49;
  } else if (p->inkling) {
    p->state = INK_IDLE;
    p->im_end = special_id(t, "<|content_model_end_sampling|>");
    p->eos = special_id(t, "<|endoftext|>");
    p->msg_model = special_id(t, "<|message_model|>");
    p->think_open = special_id(t, "<|content_thinking|>");
    p->text_open = special_id(t, "<|content_text|>");
    p->tool_err_open = special_id(t, "<|content_tool_error|>");
    p->tool_text_open = special_id(t, "<|content_invoke_tool_text|>");
    p->call_open = special_id(t, "<|content_invoke_tool_json|>");
    p->end_msg = special_id(t, "<|end_message|>");
    p->think_close = p->end_msg;
    p->call_close = p->end_msg;
  } else {
    p->state = in_reasoning ? REASONING : CONTENT;
    p->think_open = special_id(t, "<think>");
    p->think_close = special_id(t, "</think>");
    p->call_open = special_id(t, "<tool_call>");
    p->call_close = special_id(t, "</tool_call>");
    p->im_end = special_id(t, "<|im_end|>");
    p->eos = special_id(t, qt_format(t) == QT_FORMAT_NEMOTRON_H
                              ? "</s>" : "<|endoftext|>");
  }
  return p;
}

void qc_parser_free(qc_parser *p) {
  if (!p)
    return;
  json_decref(p->tools);
  qc_buf_free(&p->held);
  qc_buf_free(&p->call);
  free(p);
}

int qc_parser_in_call(const qc_parser *p) { return p->state == CALL; }

uint32_t qc_parser_reasoning_tokens(const qc_parser *p) { return p->reasoning_tokens; }

int qc_parser_in_reasoning(const qc_parser *p) { return p->state == REASONING; }

static void loop_sentence(qc_loop *l) {
  char words[512];
  size_t n = 0;
  uint32_t count = 0;
  for (size_t i = 0; i < l->len; ++i) {
    unsigned char c = (unsigned char)l->sentence[i];
    if (c < 128 && isalnum(c)) {
      if (!n || words[n - 1] == ' ')
        ++count;
      words[n++] = (char)tolower(c);
    } else if (n && words[n - 1] != ' ') {
      words[n++] = ' ';
    }
  }
  // Detect three or more whole repetitions before the 40-sentence guard.
  // Ignore code, numbers, truncated lines and short phrases.
  if (l->detect_cycles && l->len) {
    if (l->nonprose || count < 5 || l->len >= sizeof l->sentence) {
      l->recent_count = 0;
    } else {
      uint64_t hash = 1469598103934665603ull;
      for (size_t i = 0; i < l->len; ++i)
        hash = (hash ^ (unsigned char)l->sentence[i]) * 1099511628211ull;
      unsigned cap = sizeof l->recent / sizeof *l->recent;
      l->recent[l->recent_count++ % cap] = hash;
      for (unsigned period = 1; period <= 8; period++) {
        unsigned window = period <= 4 ? 12 : 3 * period;
        if (l->recent_count < window) break;
        unsigned j = period;
        for (; j < window; j++) {
          unsigned pos = l->recent_count - window + j;
          if (l->recent[pos % cap] != l->recent[(pos - period) % cap]) break;
        }
        if (j == window) l->cycle = 1;
      }
    }
    l->nonprose = 0;
  }
  l->len = 0;
  if (count < 2)
    return;
  while (n && words[n - 1] == ' ')
    --n;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i)
    h = (h ^ (unsigned char)words[i]) * 1099511628211ull;
  h |= 1; // 0 marks an empty slot
  int seen = 0;
  uint32_t slot = (uint32_t)(h >> 40) % QC_LOOP_SET;
  while (l->set[slot] && !(seen = l->set[slot] == h))
    slot = (slot + 1) % QC_LOOP_SET;
  if (!seen && l->set_count < QC_LOOP_SET * 3 / 4)
    l->set[slot] = h, ++l->set_count;
  uint32_t at = l->sentences++ % QC_LOOP_WINDOW;
  if (l->sentences > QC_LOOP_WINDOW)
    l->repeats -= l->ring[at];
  l->ring[at] = (uint8_t)seen;
  l->repeats += (uint32_t)seen;
  if (l->sentences >= QC_LOOP_WINDOW && l->repeats >= QC_LOOP_REPEATS)
    l->looping = 1;
}

int qc_loop_feed(qc_loop *l, const char *text, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    char c = text[i];
    if (c == '\n' || ((c == ' ' || c == '\t' || c == '\r') &&
                      (l->last == '.' || l->last == '!' || l->last == '?'))) {
      loop_sentence(l);
    } else if (l->len < sizeof l->sentence) {
      if (l->detect_cycles && !isalpha((unsigned char)c) &&
          !strchr(" .,!?'-", c)) l->nonprose = 1;
      l->sentence[l->len++] = c;
    }
    l->last = c;
  }
  return l->looping;
}

int qc_loop_feed_id(qc_loop *l, uint32_t id, int in_reasoning) {
  if (!l)
    return 0;
  l->tok_ring[l->tok_count & 511u] = id;
  uint32_t n = ++l->tok_count;
  uint32_t min_win = in_reasoning ? 128u : 384u;
  uint32_t min_reps = in_reasoning ? 6u : 8u;
  if (n < min_win)
    return 0;
  uint32_t last = n - 1u;
  for (uint32_t p = 1u; p <= 64u; ++p) {
    uint32_t w = p * min_reps;
    if (w < min_win)
      w = min_win;
    if (w > 512u || n < w)
      continue;
    if (l->tok_ring[last & 511u] != l->tok_ring[(last - p) & 511u])
      continue;
    uint32_t ok = 1u;
    for (uint32_t k = 1u; k < w - p; ++k) {
      if (l->tok_ring[(last - k) & 511u] !=
          l->tok_ring[(last - k - p) & 511u]) {
        ok = 0u;
        break;
      }
    }
    if (ok) {
      l->tok_loop = 1;
      return 1;
    }
  }
  return 0;
}

// The length of the longest prefix of s that ends on a whole UTF-8 character.
static size_t complete(const char *s, size_t n) {
  size_t i = n;
  for (size_t back = 1; back <= 3 && back <= n; ++back) {
    unsigned char c = (unsigned char)s[n - back];
    if ((c & 0xC0) == 0x80)
      continue;
    size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    if (need > back)
      i = n - back;
    break;
  }
  return i;
}

// Replaces invalid UTF-8 with U+FFFD so the text can go into JSON.
static void deliver(qc_parser *p, const char *s, size_t n) {
  if (!n)
    return;
  void (*to)(void *, const char *, size_t) =
      p->state == REASONING ? p->sink.reasoning : p->sink.content;
  if (!to)
    return;
  qc_buf clean = {0};
  for (size_t i = 0; i < n;) {
    unsigned char c = (unsigned char)s[i];
    size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3
                 : (c & 0xF8) == 0xF0 ? 4 : 0;
    int ok = need && i + need <= n;
    for (size_t k = 1; ok && k < need; ++k)
      ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
    if (ok && need > 1 && c < 0xC2)
      ok = 0;
    if (ok) {
      qc_buf_put(&clean, s + i, need);
      i += need;
    } else {
      qc_buf_puts(&clean, "\xEF\xBF\xBD");
      ++i;
    }
  }
  to(p->sink.context, clean.data, clean.len);
  qc_buf_free(&clean);
}

static void flush(qc_parser *p, int all) {
  size_t n = all ? p->held.len : complete(p->held.data, p->held.len);
  deliver(p, p->held.data, n);
  memmove(p->held.data, p->held.data + n, p->held.len - n);
  p->held.len -= n;
}

static int prefix(const char *s, size_t n, const char *word) {
  size_t k = strlen(word);
  return n >= k && !memcmp(s, word, k);
}

// _schema_type
static const char *schema_type(const json_t *schema) {
  if (!json_is_object(schema))
    return NULL;
  static char lowered[32];
  const json_t *direct = json_object_get(schema, "type");
  if (json_is_string(direct)) {
    snprintf(lowered, sizeof lowered, "%s", json_string_value(direct));
    for (char *c = lowered; *c; ++c)
      if (*c >= 'A' && *c <= 'Z')
        *c = (char)(*c + 32);
    return lowered;
  }
  if (json_is_array(direct)) {
    size_t i;
    json_t *item;
    json_array_foreach((json_t *)direct, i, item) {
      if (json_is_string(item) && strcmp(json_string_value(item), "null")) {
        snprintf(lowered, sizeof lowered, "%s", json_string_value(item));
        for (char *c = lowered; *c; ++c)
          if (*c >= 'A' && *c <= 'Z')
            *c = (char)(*c + 32);
        return lowered;
      }
    }
    return "null";
  }
  static const char *const unions[] = {"anyOf", "oneOf"};
  for (int u = 0; u < 2; ++u) {
    const json_t *choices = json_object_get(schema, unions[u]);
    if (json_is_array(choices)) {
      size_t i;
      json_t *choice;
      json_array_foreach((json_t *)choices, i, choice) {
        const char *k = schema_type(choice);
        if (k && strcmp(k, "null"))
          return k;
      }
      return NULL;
    }
  }
  if (json_object_get(schema, "properties"))
    return "object";
  if (json_object_get(schema, "items"))
    return "array";
  const json_t *values = json_object_get(schema, "enum");
  if (json_is_array(values)) {
    int any = 0, strings = 1, bools = 1, ints = 1, numbers = 1;
    size_t i;
    json_t *v;
    json_array_foreach((json_t *)values, i, v) {
      if (json_is_null(v))
        continue;
      any = 1;
      strings &= json_is_string(v);
      bools &= json_is_boolean(v);
      ints &= json_is_integer(v);
      numbers &= json_is_number(v);
    }
    if (!any)
      return "null";
    return strings ? "string" : bools ? "boolean" : ints ? "integer"
           : numbers ? "number" : NULL;
  }
  return NULL;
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
static json_t *nh_decode_value(const char *raw, size_t n, const json_t *schema) {
  unsigned types = nh_schema_types(schema);
  if (types == NH_STRING)
    return json_stringn(raw, n);
  const char *text = raw;
  size_t len = n, w;
  while ((w = space_width((const unsigned char *)text, len))) {
    text += w;
    len -= w;
  }
  len = rstripped(text, len);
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

// _decode_value: a new reference.
static json_t *decode_value(const char *raw, size_t n, const json_t *schema,
                            int nemotron) {
  if (nemotron)
    return nh_decode_value(raw, n, schema);
  const char *kind = schema_type(schema);
  if (kind && !strcmp(kind, "string"))
    return json_stringn(raw, n);
  json_error_t e;
  json_t *v = json_loadb(raw, n, JSON_DECODE_ANY | JSON_ALLOW_NUL, &e);
  if (!v)
    return json_stringn(raw, n);
  int keep = 1;
  if (!kind) {
  } else if (!strcmp(kind, "integer")) {
    if (json_is_real(v)) {
      double d = json_real_value(v);
      if (d == floor(d) && fabs(d) < 9.2e18) {
        json_decref(v);
        return json_integer((json_int_t)d);
      }
      keep = 0;
    } else {
      keep = json_is_integer(v);
    }
  } else if (!strcmp(kind, "number")) {
    keep = json_is_number(v);
  } else if (!strcmp(kind, "boolean")) {
    keep = json_is_boolean(v);
  } else if (!strcmp(kind, "object")) {
    keep = json_is_object(v);
  } else if (!strcmp(kind, "array")) {
    keep = json_is_array(v);
  } else if (!strcmp(kind, "null")) {
    keep = json_is_null(v);
  }
  if (keep)
    return v;
  json_decref(v);
  return json_stringn(raw, n);
}

static const json_t *properties(const json_t *tools, const char *name) {
  size_t i;
  json_t *tool;
  json_array_foreach((json_t *)tools, i, tool) {
    const char *type = json_string_value(json_object_get(tool, "type"));
    if (!type || strcmp(type, "function"))
      continue;
    json_t *function = json_object_get(tool, "function");
    const char *fname = json_string_value(json_object_get(function, "name"));
    if (!fname || strcmp(fname, name))
      continue;
    json_t *props = json_object_get(json_object_get(function, "parameters"),
                                    "properties");
    return json_is_object(props) ? props : NULL;
  }
  return NULL;
}

static const char *find(const char *s, size_t n, const char *word) {
  size_t k = strlen(word);
  for (size_t i = 0; i + k <= n; ++i)
    if (!memcmp(s + i, word, k))
      return s + i;
  return NULL;
}

// Map successive offsets in the LF-normalized markup back to the original
// buffer. A CRLF maps to the start of its CR, so it is excluded when it is
// the separator after a value and preserved when it is inside a value.
static size_t xml_source_offset(const qc_buf *source, size_t target,
                                size_t *normalized, size_t *original) {
  while (*normalized < target && *original < source->len) {
    if (source->data[*original] == '\r' && *original + 1 < source->len &&
        source->data[*original + 1] == '\n')
      ++*original;
    ++*original;
    ++*normalized;
  }
  return *original;
}

// One call's text between the control IDs, as _CALL_RE and _decode_call read
// it. Returns 0 and calls the sink, or -1 when the markup does not match.
// Convert Gemma's bare object keys and delimiter-quoted strings to JSON.
// Jansson then validates nesting, numbers, booleans and duplicate keys.
static int gem_read_call(qc_parser *p) {
  char *s = p->call.data;
  if (!s || strncmp(s, "call:", 5) || strlen(s) != p->call.len)
    return -1;
  char *start = strchr(s + 5, '{');
  if (!start)
    return -1;
  *start = 0;
  const char *name = s + 5;
  int known = 0;
  size_t i;
  json_t *tool;
  json_array_foreach(p->tools, i, tool) {
    const char *fn = json_string_value(
        json_object_get(json_object_get(tool, "function"), "name"));
    if (fn && !strcmp(fn, name))
      known = 1;
  }
  if (!known || !gem_key(name))
    return -1;
  *start = '{';
  qc_buf json = {0};
  int rc = -1;
  for (const char *c = start; *c;) {
    if (!strncmp(c, GQUOTE, 5)) {
      c += 5;
      const char *end = strstr(c, GQUOTE);
      if (!end)
        goto done;
      json_t *v = json_stringn(c, end - c);
      if (!v)
        goto done;
      int st = qc_dumps(v, &json);
      json_decref(v);
      if (st)
        goto done;
      c = end + 5;
    } else if (isalnum((unsigned char)*c) || *c == '_' || *c == '-' ||
               *c == '.') {
      const char *a = c;
      while (*c && (isalnum((unsigned char)*c) || strchr("_-.", *c)))
        ++c;
      const char *z = c;
      while (isspace((unsigned char)*z))
        ++z;
      if ((*z == ':' && qc_buf_puts(&json, "\"")) ||
          qc_buf_put(&json, a, c - a) ||
          (*z == ':' && qc_buf_puts(&json, "\"")))
        goto done;
    } else if (*c == '"' || qc_buf_put(&json, c++, 1))
      goto done;
  }
  json_t *obj = json_loadb(json.data, json.len, JSON_REJECT_DUPLICATES, NULL);
  if (json_is_object(obj)) {
    *start = 0;
    if (p->sink.tool_call)
      p->sink.tool_call(p->sink.context, name, json.data);
    ++p->calls;
    rc = 0;
  }
  json_decref(obj);
done:
  qc_buf_free(&json);
  return rc;
}
#undef GQUOTE
static int read_call(qc_parser *p) {
  if (qt_format(p->t) == QT_FORMAT_GEMMA4)
    return gem_read_call(p);
  int nemotron = qt_format(p->t) == QT_FORMAT_NEMOTRON_H;
  // Normalize markup for matching, but take Nemotron's values from the source.
  qc_buf text = {0};
  for (size_t i = 0; i < p->call.len; ++i) {
    if (p->call.data[i] == '\r' && i + 1 < p->call.len && p->call.data[i + 1] == '\n')
      continue;
    if (qc_buf_put(&text, p->call.data + i, 1)) {
      qc_buf_free(&text);
      return -1;
    }
  }
  size_t normalized = 0, original = 0;
  const char *s = text.data ? text.data : "";
  size_t n = text.len;
  int status = -1;
  // \r?\n<function=NAME>\r?\nBODY</function>\r?\n
  if (!prefix(s, n, "\n<function=")) {
    qc_buf_free(&text);
    return -1;
  }
  const char *name = s + 11, *name_end = find(name, n - 11, ">\n");
  const char *close = NULL;
  if (name_end) {
    // The last "</function>\n" that ends the text.
    if (n >= 12 && !memcmp(s + n - 12, "</function>\n", 12))
      close = s + n - 12;
  }
  if (name_end && close && close >= name_end + 2) {
    const char *body = name_end + 2;
    size_t body_len = (size_t)(close - body);
    qc_buf nm = {0};
    strip_copy(name, (size_t)(name_end - name), &nm, &(segments){0});
    if (nm.len) {
      const json_t *schemas = properties(p->tools, nm.data);
      json_t *arguments = json_object();
      // (?:^|\n)<parameter=KEY>\nVALUE\n</parameter>
      for (size_t i = 0; i < body_len;) {
        const char *open = find(body + i, body_len - i, "<parameter=");
        if (!open)
          break;
        size_t at = (size_t)(open - body);
        if (at && body[at - 1] != '\n') {
          i = at + 1;
          continue;
        }
        const char *key = open + 11;
        const char *key_end = find(key, body_len - (size_t)(key - body), ">\n");
        if (!key_end)
          break;
        const char *value = key_end + 2;
        const char *value_end =
            find(value, body_len - (size_t)(value - body), "\n</parameter>");
        if (!value_end) {
          i = at + 1;
          continue;
        }
        qc_buf k = {0};
        qc_buf_put(&k, key, (size_t)(key_end - key));
        const char *raw = value;
        size_t raw_len = (size_t)(value_end - value);
        if (nemotron) {
          size_t begin = xml_source_offset(&p->call, (size_t)(value - s),
                                           &normalized, &original);
          size_t end = xml_source_offset(&p->call, (size_t)(value_end - s),
                                         &normalized, &original);
          raw = p->call.data + begin;
          raw_len = end - begin;
        }
        json_object_set_new(arguments, k.data ? k.data : "",
                            decode_value(raw, raw_len,
                                         json_object_get(schemas, k.data ? k.data : ""),
                                         nemotron));
        qc_buf_free(&k);
        i = (size_t)(value_end - body) + 13;
      }
      qc_buf args = {0};
      qc_dumps(arguments, &args);
      if (p->sink.tool_call)
        p->sink.tool_call(p->sink.context, nm.data, args.data ? args.data : "{}");
      ++p->calls;
      qc_buf_free(&args);
      json_decref(arguments);
      status = 0;
    }
    qc_buf_free(&nm);
  }
  qc_buf_free(&text);
  return status;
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
    dump_json(args, &out, 1, 0);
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
    if (p->state == REASONING || p->state == CONTENT)
      flush(p, 1);
    else if (p->state == CALL && read_call_inkling(p))
      fprintf(stderr, "quench: dropped a malformed tool call\n");
    p->state = INK_IDLE;
    return 0;
  }
  if (id == p->msg_model) {
    if (p->state == REASONING || p->state == CONTENT)
      flush(p, 1);
    p->state = INK_HEADER;
    return 0;
  }
  if (id == p->think_open) {
    if (p->state == REASONING || p->state == CONTENT)
      flush(p, 1);
    p->state = REASONING;
    return 0;
  }
  if (id == p->text_open || id == p->tool_err_open || id == p->tool_text_open) {
    if (p->state == REASONING || p->state == CONTENT)
      flush(p, 1);
    p->state = CONTENT;
    return 0;
  }
  if (id == p->call_open) {
    if (p->state == REASONING || p->state == CONTENT)
      flush(p, 1);
    p->state = CALL;
    p->call.len = 0;
    return 0;
  }
  if (p->state == INK_IDLE || p->state == INK_HEADER)
    return 0;
  size_t len;
  const uint8_t *bytes = qt_bytes(p->t, id, &len);
  if (!bytes)
    return -1;
  if (p->state == CALL)
    return qc_buf_put(&p->call, bytes, len);
  if (p->state == REASONING)
    ++p->reasoning_tokens;
  if (qc_buf_put(&p->held, bytes, len))
    return -1;
  flush(p, 0);
  return 0;
}

int qc_parser_push(qc_parser *p, uint32_t id) {
  if (p->inkling)
    return push_inkling(p, id);
  if (id == p->im_end || id == p->eos)
    return 1;
  if (qt_format(p->t) == QT_FORMAT_GEMMA4 && p->state != CALL) {
    if (id == 50)
      return 1;
    if (id == p->think_open || id == p->think_close) {
      if (p->held.len)
        flush(p, 1);
      p->gemma_header = id == p->think_open;
      p->state = p->gemma_header ? REASONING : CONTENT;
      return 0;
    }
    if (p->gemma_header) {
      size_t len;
      const uint8_t *b = qt_bytes(p->t, id, &len);
      if (!b || qc_buf_put(&p->held, b, len))
        return -1;
      ++p->reasoning_tokens;
      if (p->held.len < 8 && !memcmp(p->held.data, "thought\n", p->held.len))
        return 0;
      if (p->held.len >= 8 && !memcmp(p->held.data, "thought\n", 8)) {
        p->held.len -= 8;
        memmove(p->held.data, p->held.data + 8, p->held.len);
      }
      p->gemma_header = 0;
      flush(p, 0);
      return 0;
    }
  }
  if (p->state == REASONING && id == p->think_close) {
    flush(p, 1);
    p->state = CONTENT;
    return 0;
  }
  if ((p->state == CONTENT || p->state == AFTER_CALL) && id == p->call_open) {
    if (p->state == CONTENT)
      flush(p, 1);
    p->state = CALL;
    p->call.len = 0;
    return 0;
  }
  if (p->state == CALL && id == p->call_close) {
    if (read_call(p))
      fprintf(stderr, "quench: dropped a malformed tool call\n");
    p->state = AFTER_CALL;
    return 0;
  }
  size_t len;
  const uint8_t *bytes = qt_bytes(p->t, id, &len);
  if (!bytes)
    return -1;
  if (p->state == CALL)
    return qc_buf_put(&p->call, bytes, len);
  if (p->state == AFTER_CALL)
    return 0;
  if (p->state == REASONING)
    ++p->reasoning_tokens;
  if (qc_buf_put(&p->held, bytes, len))
    return -1;
  flush(p, 0);
  return 0;
}

uint32_t qc_parser_finish(qc_parser *p) {
  if (p->state == REASONING || p->state == CONTENT)
    flush(p, 1);
  else if (p->state == CALL)
    fprintf(stderr, "quench: generation ended inside a tool call\n");
  return p->calls;
}
