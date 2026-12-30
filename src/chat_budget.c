// Qwen4 reasoning budgets for chat requests.
#include "chat_budget.h"
#include "engine.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

// Unknown work has no additional limit. Match entire requests, never a
// keyword in a discussion, code snippet or tool result.
// The previous call must be an unambiguous, completed transaction. Tool
// output is data: never search a long log for a substring like "passed".
static int exact(const json_t *v, const char *s) {
  return json_is_string(v) && json_string_length(v) == strlen(s) &&
         !memcmp(json_string_value(v), s, strlen(s));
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

const char *qc_plan_budget(qc_budget_options options, const json_t *value,
                           const json_t *messages, const json_t *tools, qc_budget *out) {
  *out = (qc_budget){0};
  if (!options.supported) {
    // Clients can supply a Messages thinking budget without knowing the model.
    if (value && !options.messages_api)
      return "reasoning_budget requires Qwen4";
    return NULL;
  }
  if (!value && !options.explicit_effort && options.thinking && options.default_limit) {
    out->limit = options.default_limit;
    out->report = 1;
    return NULL;
  }
  int steps = options.steps, adaptive = options.adaptive;
  if (value) {
    steps = exact(value, "steps");
    adaptive = exact(value, "auto");
    if (json_is_integer(value) && json_integer_value(value) > 0 &&
        json_integer_value(value) <= QD_ENGINE_MAX_CAPACITY) {
      if (options.thinking)
        out->limit = (uint32_t)json_integer_value(value);
    } else if (!steps && !adaptive && !exact(value, "unlimited")) {
      return "reasoning_budget must be steps, auto, unlimited or 1-1048576";
    }
  }
  out->report = value || adaptive || steps;
  if ((adaptive || steps) && !options.explicit_effort) {
    out->limit = qc_auto_budget(messages, tools);
    if (steps) {
      if (out->limit)
        out->step = "routine";
      else
        out->limit = qc_step_budget(messages, tools, &out->step);
    }
  }
  return NULL;
}

// Only a single plain read(path) function qualifies for the reminder.
static int read_path_tool(const json_t *tools) {
  if (json_array_size(tools) != 1)
    return 0;
  json_t *tool = json_array_get(tools, 0);
  json_t *fn = json_object_get(tool, "function");
  json_t *params = json_object_get(fn, "parameters");
  json_t *fields = json_object_get(params, "properties");
  json_t *required = json_object_get(params, "required");
  return exact(json_object_get(tool, "type"), "function") &&
         exact(json_object_get(fn, "name"), "read") && !json_is_true(json_object_get(fn, "strict")) &&
         exact(json_object_get(params, "type"), "object") && json_object_size(fields) == 1 &&
         exact(json_object_get(json_object_get(fields, "path"), "type"), "string") &&
         json_array_size(required) == 1 && exact(json_array_get(required, 0), "path");
}

// The server flag enables the same file-selection reminder with or without
// a cap. On a plain server the client must opt in with "steps".
int qc_guide_navigation(qc_budget_options options, const qc_budget *budget,
                        const json_t *body) {
  if (!options.supported || !options.thinking || options.explicit_effort ||
      json_object_get(body, "response_format") || json_object_get(body, "tool_choice") ||
      json_object_get(body, "parallel_tool_calls"))
    return 0;
  const char *step = budget->step;
  const json_t *tools = json_object_get(body, "tools");
  if (!step && options.steps && exact(json_object_get(body, "reasoning_budget"), "unlimited"))
    qc_step_budget(json_object_get(body, "messages"), tools, &step);
  return step && !strcmp(step, "navigation") && read_path_tool(tools);
}
