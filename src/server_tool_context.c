// Request-local prompt projections. The record, tool parser and reply grammar
// retain the original order, schemas and results.
#include "server_internal.h"

#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const char *text(const json_t *v) {
  size_t n = json_string_length(v);
  const char *s = json_string_value(v);
  return n && !memchr(s, 0, n) ? s : NULL;
}

static int is(const json_t *v, const char *expected) {
  const char *s = text(v);
  return s && !strcmp(s, expected);
}

typedef struct {
  const char *name;
  json_t *tool;
} entry;

static int by_name(const void *a, const void *b) {
  return strcmp(((const entry *)a)->name, ((const entry *)b)->name);
}

// Keep indentation, trailing spaces, lone CRs and the schema byte-for-byte.
// A Windows checkout can otherwise change the prefix on every tool switch.
static json_t *stable_definition(json_t *tool, int writable) {
  json_t *fn = json_object_get(tool, "function");
  const char *doc = text(json_object_get(fn, "description"));
  if (!doc || !strstr(doc, "\r\n"))
    return writable ? json_deep_copy(tool) : json_incref(tool);
  char *buf = malloc(strlen(doc));
  if (!buf)
    return NULL;
  size_t n = 0;
  for (const char *p = doc; *p; ++p)
    if (p[0] != '\r' || p[1] != '\n')
      buf[n++] = *p;
  json_t *copy = json_deep_copy(tool), *description = json_stringn(buf, n);
  free(buf);
  if (!copy || !description ||
      json_object_set(json_object_get(copy, "function"), "description", description)) {
    json_decref(copy);
    copy = NULL;
  }
  json_decref(description);
  return copy;
}

// Sort only a complete, unambiguous catalog. In particular, do not sort
// parameter properties, whose order can constrain structured replies.
json_t *qs_stable_tools(json_t *tools, int writable) {
  size_t n = json_array_size(tools);
  if (!n)
    return json_incref(tools);
  entry *order = calloc(n, sizeof *order);
  if (!order)
    return NULL;
  for (size_t i = 0; i < n; ++i) {
    json_t *tool = json_array_get(tools, i);
    json_t *fn = json_object_get(tool, "function");
    order[i] = (entry){text(json_object_get(fn, "name")), tool};
    if (!order[i].name || !is(json_object_get(tool, "type"), "function"))
      goto unchanged;
  }
  qsort(order, n, sizeof *order, by_name);
  for (size_t i = 1; i < n; ++i)
    if (!strcmp(order[i - 1].name, order[i].name))
      goto unchanged;
  json_t *sorted = json_array();
  for (size_t i = 0; sorted && i < n; ++i) {
    json_t *tool = stable_definition(order[i].tool, writable);
    if (!tool || json_array_append_new(sorted, tool)) {
      json_decref(sorted);
      sorted = NULL;
    }
  }
  free(order);
  return sorted;

unchanged:
  free(order);
  return writable ? json_deep_copy(tools) : json_incref(tools);
}

// A single path, with no offsets, ranges or other parameters. Keep the raw
// arguments as well: paths are for invalidation, never for fuzzy matching.
static json_t *full_read_path(json_t *args) {
  json_t *obj = json_is_string(args)
      ? json_loadb(json_string_value(args), json_string_length(args), JSON_REJECT_DUPLICATES, NULL)
      : json_incref(args);
  json_t *path = NULL;
  if (json_object_size(obj) == 1) {
    path = json_object_get(obj, "path");
    if (!path) path = json_object_get(obj, "filePath");
    if (!path) path = json_object_get(obj, "file_path");
  }
  path = text(path) ? json_incref(path) : NULL;
  json_decref(obj);
  return path;
}

static int plain_result(json_t *result, json_t *name) {
  json_t *content = json_object_get(result, "content");
  size_t n = json_string_length(content);
  if (n < 4096)
    return 0;
  const char *key;
  json_t *v;
  json_object_foreach(result, key, v) {
    if (!strcmp(key, "role") || !strcmp(key, "tool_call_id") || !strcmp(key, "content") ||
        (!strcmp(key, "name") && json_equal(v, name)) ||
        (!strcmp(key, "status") && is(v, "completed")) ||
        (!strcmp(key, "is_error") && json_is_false(v)) ||
        (!strcmp(key, "exit_code") && json_is_integer(v) && !json_integer_value(v)))
      continue;
    return 0; // errors, truncation indicators and unknown metadata
  }
  // Some clients provide no status and put diagnostics directly in content.
  // Skip common leading error labels without searching inside source files.
  const char *raw = json_string_value(content);
  const char *first = raw + strspn(raw, " \t\r\n");
  static const char *const errors[] = {
      "error:", "error reading ", "failed to read ", "[error]", "[tool error]",
      "filenotfounderror:", "permissionerror:", "traceback (most recent call last):"};
  for (size_t i = 0; i < sizeof errors / sizeof *errors; ++i)
    if (!strncasecmp(first, errors[i], strlen(errors[i])))
      return 0;
  const unsigned char *s = (const unsigned char *)raw;
  for (size_t i = 0; i < n; ++i)
    if (s[i] < 32 && s[i] != '\n' && s[i] != '\r' && s[i] != '\t')
      return 0;
  return 1;
}

static json_t *single_call(json_t *messages, size_t i) {
  return json_array_get(json_object_get(json_array_get(messages, i), "tool_calls"), 0);
}

int qs_stable_reads(json_t *messages, json_t **shown) {
  json_t *source = *shown ? *shown : messages;
  size_t n = json_array_size(source);
  if (n < 4)
    return 0;
  json_t *ids = json_object(), *latest = json_object(), *copy = NULL, *notice = NULL;
  int status = -1;
  if (!ids || !latest)
    goto done;
  for (size_t i = 0; i < n; ++i) {
    json_t *assistant = json_array_get(source, i);
    json_t *role = json_object_get(assistant, "role");
    if (is(role, "tool"))
      goto ambiguous; // orphaned result
    json_t *calls = json_object_get(assistant, "tool_calls");
    if (!json_array_size(calls))
      continue;
    if (!is(role, "assistant") || json_array_size(calls) != 1)
      goto ambiguous;
    json_t *call = single_call(source, i);
    json_t *id = json_object_get(call, "id");
    json_t *result = json_array_get(source, ++i);
    if (!text(id) || json_object_get(ids, text(id)) || !is(json_object_get(result, "role"), "tool") ||
        !json_equal(id, json_object_get(result, "tool_call_id")))
      goto ambiguous;
    if (json_object_set(ids, text(id), json_true()))
      goto done;
    json_t *fn = json_object_get(call, "function");
    json_t *name = json_object_get(fn, "name");
    json_t *path = NULL;
    if (is(json_object_get(call, "type"), "function") &&
        (is(name, "read") || is(name, "read_file")) && plain_result(result, name))
      path = full_read_path(json_object_get(fn, "arguments"));
    if (!path) {
      // An edit, failed or partial read, or unknown operation breaks the chain.
      json_object_clear(latest);
      continue;
    }
    size_t prev = (size_t)json_integer_value(json_object_get(latest, text(path)));
    json_t *position = json_integer((json_int_t)i);
    int failed = !position || json_object_set_new(latest, text(path), position);
    json_decref(path);
    if (failed)
      goto done;
    // Compare with the latest original result for this path. A -> B -> A
    // must show all three versions. A -> A -> A keeps just the first copy.
    if (!prev || !json_equal(fn, json_object_get(single_call(source, prev - 1), "function")) ||
        !json_equal(json_object_get(result, "content"),
                    json_object_get(json_array_get(source, prev), "content")))
      continue;
    if (!copy) {
      copy = json_copy(source);
      notice = json_string("[Unchanged since the earlier full read of this file.]");
    }
    json_t *marker = json_copy(result);
    failed = !copy || !marker || !notice || json_object_set(marker, "content", notice) ||
        json_array_set(copy, i, marker);
    json_decref(marker);
    if (failed)
      goto done;
  }
  if (copy) {
    json_decref(*shown);
    *shown = copy;
    copy = NULL;
  }
ambiguous:
  // Discard even earlier substitutions if the transaction IDs are ambiguous.
  status = 0;
done:
  json_decref(notice);
  json_decref(copy);
  json_decref(ids);
  json_decref(latest);
  return status;
}
