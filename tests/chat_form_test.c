// What response_format, tool_choice, parallel_tool_calls and strict functions
// ask of a reply, checked before a model is loaded (src/chat_form.c).
#include "../src/chat_form.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define FN(name, more) "{\"type\":\"function\",\"function\":{\"name\":\"" name "\"" more "}}"
#define TOOLS "\"tools\":[" FN("get", "") "," FN("put", ",\"parameters\":{\"type\":\"object\"}") "]"
#define SCHEMA(text) "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"a\"," text "}}"
#define CHOOSE(name) "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"" name "\"}}"
#define ODD ",\"parameters\":{\"type\":\"object\",\"properties\":{\"b\":{\"not\":{}}}}"

static void schema_prompt(void) {
  const char *param;
  char error[512];
  const char *shown = "\n\nUse this JSON Schema for the final answer.\n"
                      "{\"type\":\"string\",\"description\":\"Año \\\"X\\\"\"}";
  json_t *body = json_loads(
      "{\"messages\":[{\"role\":\"system\",\"content\":\"stay\"},"
      "{\"role\":\"user\",\"content\":\"first\"},"
      "{\"role\":\"user\",\"content\":\"last\"},"
      "{\"role\":\"tool\",\"content\":\"result\"}]," SCHEMA(
          "\"schema\":{\"type\":\"string\",\"description\":\"Año \\\"X\\\"\"}") "}",
      0, NULL);
  assert(body);
  json_t *original = json_object_get(body, "messages"), *messages;
  assert(!qc_schema_prompt(body, &messages, error, sizeof error) && !messages);
  json_object_set_new(body, "quench_schema_prompt", json_false());
  assert(!qc_schema_prompt(body, &messages, error, sizeof error) && !messages);
  json_object_set_new(body, "quench_schema_prompt", json_true());
  assert(!qc_form_error(body, &param, error, sizeof error));
  json_t *saved = json_deep_copy(body);
  for (int repeat = 0; repeat < 2; ++repeat) {
    assert(!qc_schema_prompt(body, &messages, error, sizeof error));
    assert(messages && messages != original && json_array_size(messages) == 4);
    for (size_t i = 0; i < 4; ++i)
      if (i != 2)
        assert(json_equal(json_array_get(original, i), json_array_get(messages, i)));
    const char *s = json_string_value(json_object_get(json_array_get(messages, 2), "content"));
    assert(s && !strncmp(s, "last", 4) && !strcmp(s + 4, shown));
    json_decref(messages);
    assert(json_equal(saved, body));
  }
  json_decref(saved);
  json_t *parts = json_loads("[{\"type\":\"text\",\"text\":\"first\"},"
                             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"test\"}}]", 0, NULL);
  json_object_set_new(json_array_get(original, 2), "content", parts);
  assert(!qc_schema_prompt(body, &messages, error, sizeof error));
  json_t *copy = json_object_get(json_array_get(messages, 2), "content");
  assert(json_array_size(parts) == 2 && json_array_size(copy) == 3);
  assert(json_equal(json_array_get(copy, 1), json_array_get(parts, 1)));
  json_t *part = json_array_get(copy, 2);
  assert(!strcmp(json_string_value(json_object_get(part, "type")), "text"));
  assert(!strcmp(json_string_value(json_object_get(part, "text")), shown));
  json_decref(messages);
  json_object_set_new(json_array_get(original, 2), "content", json_integer(1));
  assert(qc_form_error(body, &param, error, sizeof error) < 0 && !strcmp(param, "quench_schema_prompt"));
  json_decref(body);
}

int main(void) {
  schema_prompt();
  static const char *const good[] = {
      "",
      TOOLS,
      "\"response_format\":null,\"tool_choice\":null,\"parallel_tool_calls\":null",
      "\"response_format\":{\"type\":\"text\"},\"tools\":[],\"tool_choice\":\"auto\"",
      "\"tool_choice\":\"none\"",
      "\"response_format\":{\"type\":\"json_object\"}," TOOLS ",\"tool_choice\":\"none\"",
      SCHEMA("\"schema\":{\"type\":\"object\"}"),
      SCHEMA("\"strict\":true,\"schema\":{\"type\":\"string\",\"maxLength\":3}"),
      SCHEMA("\"strict\":false,\"schema\":{\"not\":{}}"),
      TOOLS ",\"tool_choice\":\"required\",\"parallel_tool_calls\":false",
      TOOLS "," CHOOSE("put"),
      "\"tools\":[" FN("get", ODD) "],\"tool_choice\":\"required\"",
      "\"tools\":[" FN("get", ODD ",\"strict\":false") "]",
      "\"tools\":[" FN("get", ODD ",\"strict\":true") "],\"tool_choice\":\"none\"",
      "\"tools\":[" FN("get", ",\"strict\":true") "]",
  };
  static const struct {
    const char *fields, *param, *message;
  } bad[] = {
      {"\"quench_schema_prompt\":1", "quench_schema_prompt", "quench_schema_prompt must be boolean"},
      {"\"quench_schema_prompt\":true", "quench_schema_prompt", "quench_schema_prompt needs a JSON"},
      {"\"quench_schema_prompt\":true,\"response_format\":{\"type\":\"json_object\"}",
       "quench_schema_prompt", "quench_schema_prompt needs a JSON"},
      {"\"quench_schema_prompt\":true," SCHEMA("\"schema\":{}"),
       "quench_schema_prompt", "quench_schema_prompt needs a user"},
      {"\"quench_schema_prompt\":true," SCHEMA("\"schema\":{}") "," TOOLS "," CHOOSE("put"),
       "quench_schema_prompt", "quench_schema_prompt cannot be used"},
      {"\"quench_schema_prompt\":true," SCHEMA("\"schema\":{}") "," TOOLS ",\"tool_choice\":\"required\"",
       "quench_schema_prompt", "quench_schema_prompt cannot be used"},
      {"\"response_format\":\"json\"", "response_format", "response_format.type must be \"text\", "},
      {"\"response_format\":{\"type\":\"grammar\"}", "response_format", "response_format.type must be"},
      {"\"response_format\":{\"type\":\"json_schema\"}", "response_format",
       "response_format.json_schema.schema must be an object"},
      {SCHEMA("\"schema\":[]"), "response_format", "response_format.json_schema.schema must be"},
      {SCHEMA("\"strict\":1,\"schema\":{}"), "response_format",
       "response_format.json_schema.strict must be boolean"},
      {SCHEMA("\"schema\":{\"properties\":{\"b\":{\"not\":{}}}}"), "response_format",
       "response_format: \"not\" is not supported (at #/properties/b)"},
      {"\"tool_choice\":\"any\"", "tool_choice", "tool_choice must be \"none\", \"auto\", "},
      {TOOLS ",\"tool_choice\":true", "tool_choice", "tool_choice must be"},
      {TOOLS ",\"tool_choice\":{\"type\":\"custom\",\"custom\":{\"name\":\"get\"}}", "tool_choice",
       "tool_choice must be"},
      {TOOLS ",\"tool_choice\":{\"type\":\"function\",\"name\":\"get\"}", "tool_choice",
       "tool_choice.function.name must be a string"},
      {TOOLS "," CHOOSE("pot"), "tool_choice",
       "tool_choice names the function \"pot\", which is not in tools"},
      {"\"tool_choice\":\"required\"", "tool_choice",
       "tool_choice \"required\" needs a function in tools"},
      {"\"tools\":[]," CHOOSE("get"), "tool_choice", "tool_choice names the function \"get\""},
      {TOOLS ",\"parallel_tool_calls\":0", "parallel_tool_calls",
       "parallel_tool_calls must be boolean"},
      {"\"tools\":[" FN("put", "") "," FN("get", ODD ",\"strict\":true") "]", "tools",
       "function \"get\": \"not\" is not supported (at #/properties/b)"},
  };
  size_t goods = sizeof good / sizeof *good, bads = sizeof bad / sizeof *bad;
  for (size_t i = 0; i < goods + bads; ++i) {
    const char *fields = i < goods ? good[i] : bad[i - goods].fields, *param = NULL;
    char text[1024], error[512] = "";
    snprintf(text, sizeof text, "{\"messages\":[]%s%s}", *fields ? "," : "", fields);
    json_t *body = json_loads(text, 0, NULL);
    assert(body);
    int status = qc_form_error(body, &param, error, sizeof error);
    int right = i < goods ? !status
                          : status < 0 && !strcmp(param, bad[i - goods].param) &&
                                !strncmp(error, bad[i - goods].message,
                                         strlen(bad[i - goods].message));
    if (!right)
      fprintf(stderr, "%s\n  gave %d %s: %s\n", text, status, param, error);
    assert(right);
    json_decref(body);
  }
  printf("reply form: %zu requests taken, %zu refused by name\n", goods, bads);
}
