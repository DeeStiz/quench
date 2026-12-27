#include "chat_form.h"
#include "chat_grammar.h"
#include "chat_internal.h"
#include "json_grammar.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
  qc_reply_format f; // borrows from the request
  json_t *object;    // json_object's schema
  int held;          // the request asks for something that needs enforcing
  const char *param; // the field an error is about
} form;

static const json_t *field(const json_t *object, const char *name) {
  const json_t *v = json_object_get(object, name);
  return json_is_null(v) ? NULL : v;
}

static int is(const json_t *v, const char *text) {
  const char *s = json_string_value(v);
  return s && !strcmp(s, text);
}

static const char *function_name(const json_t *tool) {
  return json_string_value(json_object_get(json_object_get(tool, "function"), "name"));
}

static int read_format(const json_t *body, form *w, char *error, size_t size) {
  const json_t *v = field(body, w->param = "response_format"), *type = json_object_get(v, "type");
  if (!v || is(type, "text"))
    return 0;
  if (is(type, "json_object")) {
    w->f.schema = w->object = json_pack("{s:s}", "type", "object");
    w->held = 1;
    return w->object ? 0 : qc_fail(error, size, "out of memory");
  }
  if (!is(type, "json_schema"))
    return qc_fail(error, size,
                   "response_format.type must be \"text\", \"json_object\" or \"json_schema\"");
  const json_t *asked = json_object_get(v, "json_schema"), *strict = field(asked, "strict");
  w->f.schema = json_object_get(asked, "schema");
  if (!json_is_object(w->f.schema))
    return qc_fail(error, size, "response_format.json_schema.schema must be an object");
  if (strict && !json_is_boolean(strict))
    return qc_fail(error, size, "response_format.json_schema.strict must be boolean");
  w->f.relax = json_is_false(strict);
  w->held = 1;
  return 0;
}

static int read_choice(const json_t *body, const json_t *tools, form *w, char *error,
                       size_t size) {
  const json_t *v = field(body, w->param = "tool_choice"), *tool, *one;
  const json_t *name = json_object_get(json_object_get(v, "function"), "name");
  size_t i, functions = 0, found = 0;
  json_array_foreach((json_t *)tools, i, tool) {
    const char *known = function_name(tool);
    functions += known != NULL;
    found += known && is(name, known);
  }
  w->f.tools = tools;
  w->f.calls = functions ? QC_CALLS_AUTO : QC_CALLS_NONE;
  if (is(v, "none")) {
    w->f.calls = QC_CALLS_NONE;
  } else if (is(v, "required")) {
    if (!functions)
      return qc_fail(error, size, "tool_choice \"required\" needs a function in tools");
    w->f.calls = QC_CALLS_SOME;
    w->held = 1;
  } else if (json_is_object(v) && is(json_object_get(v, "type"), "function")) {
    if (!json_is_string(name))
      return qc_fail(error, size, "tool_choice.function.name must be a string");
    if (!found)
      return qc_fail(error, size, "tool_choice names the function \"%.64s\", which is not in tools",
                     json_string_value(name));
    w->f.function = json_string_value(name);
    w->f.calls = QC_CALLS_SOME;
    w->f.one_call = 1;
    w->held = 1;
  } else if (v && !is(v, "auto")) {
    return qc_fail(error, size,
                   "tool_choice must be \"none\", \"auto\", \"required\" or "
                   "{\"type\": \"function\", \"function\": {\"name\": \"...\"}}");
  }
  if ((one = field(body, w->param = "parallel_tool_calls")) && !json_is_boolean(one))
    return qc_fail(error, size, "parallel_tool_calls must be boolean");
  if (json_is_false(one) && w->f.calls != QC_CALLS_NONE)
    w->f.one_call = w->held = 1;
  w->param = "tools";
  if (w->f.calls != QC_CALLS_NONE)
    json_array_foreach((json_t *)tools, i, tool)
      if (json_is_true(json_object_get(json_object_get(tool, "function"), "strict")))
        w->held = 1;
  return 0;
}

static int read_form(const json_t *body, const json_t *tools, form *w, char *error, size_t size) {
  *w = (form){0};
  return read_format(body, w, error, size) || read_choice(body, tools, w, error, size) ? -1 : 0;
}

// The grammar can enforce the shape of a reply without teaching the model
// what its fields mean. Only the caller knows if that information is already
// in the conversation. Attach it to user content, never to system instructions.
int qc_schema_prompt(const json_t *body, json_t **out, char *error, size_t size) {
  const json_t *show = field(body, "quench_schema_prompt");
  if (out)
    *out = NULL;
  if (!show || json_is_false(show))
    return 0;
  if (!json_is_true(show))
    return qc_fail(error, size, "quench_schema_prompt must be boolean");
  const json_t *format = field(body, "response_format"), *choice = field(body, "tool_choice");
  const json_t *schema = field(field(format, "json_schema"), "schema");
  if (!is(field(format, "type"), "json_schema") || !json_is_object(schema))
    return qc_fail(error, size, "quench_schema_prompt needs a JSON Schema for the reply");
  if (is(choice, "required") || json_is_object(choice))
    return qc_fail(error, size, "quench_schema_prompt cannot be used with a forced tool call");
  json_t *messages = json_object_get(body, "messages");
  size_t i = json_array_size(messages);
  while (i && !is(field(json_array_get(messages, i - 1), "role"), "user"))
    --i;
  json_t *user = i ? json_array_get(messages, i - 1) : NULL;
  json_t *content = json_object_get(user, "content");
  if (!json_is_string(content) && !json_is_array(content))
    return qc_fail(error, size, "quench_schema_prompt needs a user message with content");
  if (!out)
    return 0;

  // Only the array, one message and its content change. Record and replay
  // the original request, so rendering it again adds the schema exactly once.
  qc_buf b = {0};
  json_t *copy = json_copy(messages), *turn = json_copy(user), *parts = NULL, *text = NULL;
  int failed = !copy || !turn ||
               (json_is_string(content) &&
                qc_buf_put(&b, json_string_value(content), json_string_length(content))) ||
               qc_buf_puts(&b, "\n\nUse this JSON Schema for the final answer.\n") ||
               qc_dump_json(schema, &b, 1, 0) || !(text = json_stringn(b.data, b.len));
  qc_buf_free(&b);
  if (!failed && json_is_array(content)) {
    parts = json_copy(content);
    failed = !parts || json_array_append_new(parts, json_pack("{s:s,s:O}", "type", "text",
                                                              "text", text));
  }
  failed = failed || json_object_set(turn, "content", parts ? parts : text) ||
           json_array_set(copy, i - 1, turn);
  json_decref(text);
  json_decref(parts);
  json_decref(turn);
  if (failed) {
    json_decref(copy);
    return -2;
  }
  *out = copy;
  return 0;
}

// Compiles one schema by itself: the content's, or a strict function's.
static int compiles(const json_t *schema, int content, int relax, char *why, size_t size) {
  qg_grammar *g = qg_new();
  qjs_builder *b = g ? qjs_new(g, QG_NONE, NULL) : NULL;
  uint32_t rule = QG_NONE;
  *why = 0;
  if (b)
    rule = content ? qjs_schema(b, schema, relax, why, size)
                   : qjs_object(b, schema, 0, relax, why, size);
  int ok = rule != QG_NONE && !qg_finish(g, rule, why, size);
  if (!ok && !*why)
    qc_fail(why, size, "out of memory");
  qjs_free(b);
  qg_free(g);
  return ok;
}

int qc_form_error(const json_t *body, const char **param, char *error, size_t size) {
  const json_t *tools = json_object_get(body, "tools"), *tool;
  char why[300];
  form w;
  size_t i;
  int status = read_form(body, tools, &w, error, size);
  if (!status && qc_schema_prompt(body, NULL, error, size)) {
    w.param = "quench_schema_prompt";
    status = -1;
  }
  if (!status && w.f.schema && w.f.calls != QC_CALLS_SOME &&
      !compiles(w.f.schema, 1, w.f.relax, why, sizeof why)) {
    w.param = "response_format";
    status = qc_fail(error, size, "response_format: %s", why);
  }
  json_array_foreach((json_t *)tools, i, tool) {
    const json_t *function = json_object_get(tool, "function");
    if (status || !w.held || w.f.calls == QC_CALLS_NONE)
      break;
    if (function_name(tool) && json_is_true(json_object_get(function, "strict")) &&
        !compiles(json_object_get(function, "parameters"), 0, 0, why, sizeof why))
      status = qc_fail(error, size, "function \"%.64s\": %s", function_name(tool), why);
  }
  json_decref(w.object);
  *param = w.param;
  return status;
}

int qc_form_guard(const json_t *body, const json_t *tools, const qt_tokenizer *t,
                  int in_reasoning, qg_vocab **vocab, qc_guard **guard, char *error,
                  size_t size) {
  form w;
  uint32_t stops[3];
  *guard = NULL;
  int status = read_form(body, tools, &w, error, size);
  if (!status && w.held) {
    w.f.in_reasoning = in_reasoning;
    qg_grammar *g = qc_reply_grammar(t, &w.f, error, size);
    status = g ? 0 : -1;
    if (g && !*vocab)
      *vocab = qc_reply_vocab(t);
    if (g && !(*guard = qc_guard_new(g, *vocab, stops, qc_stop_ids(t, stops))))
      status = qc_fail(error, size, "out of memory");
  }
  json_decref(w.object);
  return status;
}
