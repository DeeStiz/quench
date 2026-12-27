// Pure-C23 tests for src/api_anthropic.c (no model, no GPU, no sockets).
#include "../src/api_anthropic.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char data[8192];
  size_t len;
  int fail_after;
  int calls;
} sink;

static int sink_emit(void *ctx, const char *buf, size_t len) {
  sink *s = ctx;
  s->calls++;
  if (s->fail_after && s->calls > s->fail_after)
    return -1;
  assert(s->len + len < sizeof s->data);
  memcpy(s->data + s->len, buf, len);
  s->len += len;
  s->data[s->len] = 0;
  return 0;
}

static void test_request_translation(void) {
  const char *raw =
      "{"
      "  \"model\": \"qwen4\","
      "  \"max_tokens\": 256,"
      "  \"stream\": true,"
      "  \"temperature\": 0.5,"
      "  \"top_p\": 0.9,"
      "  \"top_k\": 40,"
      "  \"stop_sequences\": [\"DONE\"],"
      "  \"metadata\": {\"user_id\": \"agent-a\"},"
      "  \"thinking\": {\"type\": \"enabled\", \"budget_tokens\": 128},"
      "  \"system\": [{\"type\": \"text\", \"text\": \"Be concise.\"}],"
      "  \"tools\": [{\"name\": \"lookup\", \"description\": \"Find item\","
      "               \"input_schema\": {\"type\": \"object\","
      "                                  \"properties\": {\"id\": {\"type\": \"integer\"}}}}],"
      "  \"tool_choice\": {\"type\": \"auto\"},"
      "  \"messages\": ["
      "    {\"role\": \"user\", \"content\": ["
      "      {\"type\": \"text\", \"text\": \"Look at this\"},"
      "      {\"type\": \"image\", \"source\": {\"type\": \"base64\","
      "                                        \"media_type\": \"image/png\","
      "                                        \"data\": \"QUJD\"}}"
      "    ]},"
      "    {\"role\": \"assistant\", \"content\": ["
      "      {\"type\": \"thinking\", \"thinking\": \"check tool\"},"
      "      {\"type\": \"tool_use\", \"id\": \"toolu_1\", \"name\": \"lookup\","
      "       \"input\": {\"id\": 7}}"
      "    ]},"
      "    {\"role\": \"user\", \"content\": ["
      "      {\"type\": \"tool_result\", \"tool_use_id\": \"toolu_1\","
      "       \"content\": [{\"type\": \"text\", \"text\": \"found\"}]},"
      "      {\"type\": \"text\", \"text\": \"Summarize.\"}"
      "    ]}"
      "  ]"
      "}";
  json_error_t je;
  json_t *in = json_loads(raw, 0, &je);
  assert(in);
  json_t *out = NULL;
  char err[256] = "";
  assert(qa_to_openai_request(in, &out, err, sizeof err) == 0);
  json_decref(in);

  assert(!strcmp(json_string_value(json_object_get(out, "model")), "qwen4"));
  assert(json_integer_value(json_object_get(out, "max_tokens")) == 256);
  assert(json_is_true(json_object_get(out, "stream")));
  assert(json_is_true(json_object_get(json_object_get(out, "stream_options"),
                                      "include_usage")));
  assert(!strcmp(json_string_value(json_object_get(out, "user")), "agent-a"));
  assert(json_is_true(json_object_get(out, "enable_thinking")));
  assert(json_integer_value(json_object_get(out, "reasoning_budget")) == 128);
  assert(!json_object_get(out, "tool_choice")); // auto keeps tools enabled

  json_t *msgs = json_object_get(out, "messages");
  assert(json_array_size(msgs) == 5); // system, user, assistant, tool, user
  assert(!strcmp(json_string_value(json_object_get(json_array_get(msgs, 0), "role")), "system"));
  assert(!strcmp(json_string_value(json_object_get(json_array_get(msgs, 0), "content")), "Be concise."));

  json_t *img = json_array_get(json_object_get(json_array_get(msgs, 1), "content"), 1);
  assert(!strcmp(json_string_value(json_object_get(json_object_get(img, "image_url"), "url")),
                 "data:image/png;base64,QUJD"));

  json_t *asst = json_array_get(msgs, 2);
  assert(!strcmp(json_string_value(json_object_get(asst, "reasoning_content")), "check tool"));
  assert(json_is_null(json_object_get(asst, "content")));
  json_t *tc0 = json_array_get(json_object_get(asst, "tool_calls"), 0);
  assert(!strcmp(json_string_value(json_object_get(tc0, "id")), "toolu_1"));
  assert(!strcmp(json_string_value(json_object_get(json_object_get(tc0, "function"), "arguments")),
                 "{\"id\":7}"));

  json_t *tres = json_array_get(msgs, 3);
  assert(!strcmp(json_string_value(json_object_get(tres, "role")), "tool"));
  assert(!strcmp(json_string_value(json_object_get(tres, "tool_call_id")), "toolu_1"));
  assert(!strcmp(json_string_value(json_object_get(tres, "content")), "found"));

  json_t *u2 = json_array_get(msgs, 4);
  assert(!strcmp(json_string_value(json_object_get(u2, "role")), "user"));
  json_decref(out);

  // What the reply must look like is passed on in OpenAI's words.
  static const struct {
    const char *said, *field, *passed;
  } forms[] = {
      {"\"quench_schema_prompt\":true", "quench_schema_prompt", "true"},
      {"\"tool_choice\":{\"type\":\"any\"}", "tool_choice", "\"required\""},
      {"\"tool_choice\":{\"type\":\"tool\",\"name\":\"a\"}", "tool_choice",
       "{\"function\":{\"name\":\"a\"},\"type\":\"function\"}"},
      {"\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":true}",
       "parallel_tool_calls", "false"},
      {"\"output_config\":{\"effort\":\"low\"}", "response_format", NULL},
      {"\"thinking\":{\"type\":\"adaptive\",\"display\":\"omitted\"}", "enable_thinking", "true"},
      {"\"output_config\":{\"format\":{\"type\":\"json_schema\",\"schema\":{\"type\":\"object\"}}}",
       "response_format",
       "{\"json_schema\":{\"name\":\"output\",\"schema\":{\"type\":\"object\"}},\"type\":\"json_schema\"}"},
      {"\"tools\":[{\"name\":\"a\",\"strict\":true,\"input_schema\":{}}]", "tools",
       "[{\"function\":{\"name\":\"a\",\"parameters\":{},\"strict\":true},\"type\":\"function\"}]"},
      {"\"output_config\":{\"format\":{\"type\":\"text\"}}", NULL, NULL}, // refused
  };
  for (size_t i = 0; i < sizeof forms / sizeof *forms; ++i) {
    char text[384];
    snprintf(text, sizeof text,
             "{\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],%s}",
             forms[i].said);
    json_t *in = json_loads(text, 0, NULL), *made = NULL;
    assert(in);
    int status = qa_to_openai_request(in, &made, err, sizeof err);
    json_decref(in);
    if (!forms[i].field) {
      assert(status && strstr(err, "output_config.format"));
      continue;
    }
    assert(!status);
    char *passed = json_dumps(json_object_get(made, forms[i].field),
                              JSON_ENCODE_ANY | JSON_SORT_KEYS | JSON_COMPACT);
    assert(forms[i].passed ? passed && !strcmp(passed, forms[i].passed) : !passed);
    free(passed);
    json_decref(made);
  }

  // tool_choice "none" and thinking disabled.
  in = json_loads("{\"max_tokens\":8,\"thinking\":{\"type\":\"disabled\"},"
                  "\"tool_choice\":{\"type\":\"none\"},"
                  "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                  0, &je);
  assert(in && qa_to_openai_request(in, &out, err, sizeof err) == 0);
  assert(json_is_false(json_object_get(out, "enable_thinking")));
  assert(!strcmp(json_string_value(json_object_get(out, "tool_choice")), "none"));
  json_decref(in);
  json_decref(out);

  // Invalid inputs.
  static const char *const bad[] = {
      "{}",
      "{\"max_tokens\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
      "{\"max_tokens\":8,\"messages\":[]}",
      "{\"max_tokens\":8,\"messages\":[{\"role\":\"system\",\"content\":\"x\"}]}",
      "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://x\"}}]}]}",
      "{\"max_tokens\":8,\"thinking\":{\"type\":\"maybe\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    in = json_loads(bad[i], 0, &je);
    assert(in);
    out = NULL;
    err[0] = 0;
    assert(qa_to_openai_request(in, &out, err, sizeof err) == -1);
    assert(!out && err[0]);
    json_decref(in);
  }
}

static void test_tool_results(void) {
  const char *request =
      "{\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":["
      "{\"type\":\"tool_result\",\"tool_use_id\":\"c\",\"is_error\":false,\"content\":\"ok\"},"
      "{\"type\":\"tool_result\",\"tool_use_id\":\"a\",\"is_error\":true,\"content\":["
          "{\"type\":\"text\",\"text\":\"read \"},{\"type\":\"text\",\"text\":\"A\\u0000B\"}]},"
      "{\"type\":\"tool_result\",\"tool_use_id\":\"b\",\"is_error\":true},"
      "{\"type\":\"tool_result\",\"tool_use_id\":\"d\",\"content\":\"ok\"},"
      "{\"type\":\"text\",\"text\":\"Summarize\"}]}]}";
  char err[256];
  json_t *in = json_loads(request, JSON_ALLOW_NUL, NULL), *out = NULL;
  assert(in && !qa_to_openai_request(in, &out, err, sizeof err));
  const char *expected =
      "[{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"ok\"},"
      "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"is_error\":true,"
          "\"content\":\"[Tool error]\\nread A\\u0000B\"},"
      "{\"role\":\"tool\",\"tool_call_id\":\"b\",\"is_error\":true,\"content\":\"[Tool error]\"},"
      "{\"role\":\"tool\",\"tool_call_id\":\"d\",\"content\":\"ok\"},"
      "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Summarize\"}]}]";
  json_t *want = json_loads(expected, JSON_ALLOW_NUL, NULL);
  assert(want && json_equal(json_object_get(out, "messages"), want));
  json_decref(want);
  json_decref(out);

  json_t *msg = json_array_get(json_object_get(in, "messages"), 0);
  json_t *first = json_array_get(json_object_get(msg, "content"), 0);
  json_object_set_new(first, "tool_use_id", json_stringn("c\0other", 7));
  assert(qa_to_openai_request(in, &out, err, sizeof err) && !out && strstr(err, "tool_use_id"));
  json_decref(in);
}

// System messages inside messages, and what else they carry. U and A are a user
// and an assistant turn, R a turn of tool results only, S(...) a system message.
#define U "{\"role\":\"user\",\"content\":\"u\"}"
#define A "{\"role\":\"assistant\",\"content\":\"a\"}"
#define R "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"1\"}]}"
#define S(rest) "{\"role\":\"system\"," rest "}"
#define EFFORT(level) S("\"content\":[],\"output_config\":{\"effort\":\"" level "\"}")
#define CHANGE(kind, name) \
  S("\"content\":[{\"type\":\"" kind "\",\"tool\":{\"type\":\"tool_reference\",\"name\":\"" name "\"}}]")
#define TOOLS "\"tools\":[{\"name\":\"now\"},{\"name\":\"later\",\"defer_loading\":true}],"

static void test_system_messages(void) {
  static const struct {
    const char *top, *messages, *want; // roles and texts, effort, tool names; or !part of the error
  } cases[] = {
      {"", U "," S("\"content\":\"s\""), "user:u system:s"},
      {"", U "," S("\"content\":[{\"type\":\"text\",\"text\":\"s\",\"cache_control\":{}}]"),
       "user:u system:s"},
      {"\"system\":\"top\",", U "," S("\"content\":\"s\"") "," A "," U,
       "system:top user:u system:s assistant:a user:u"},
      {"", U "," S("\"content\":\"s\"") "," S("\"content\":\"t\"") "," A "," U,
       "user:u system:s system:t assistant:a user:u"},
      {"", U "," A "," R "," S("\"content\":\"s\""), "user:u assistant:a tool: system:s"},
      // Only after a user turn, and only last or before an assistant turn.
      {"", S("\"content\":\"s\"") "," U, "!messages[0]: a system message must come right after"},
      {"", U "," A "," S("\"content\":\"s\""), "!messages[2]: a system message must"},
      {"", U "," S("\"content\":\"s\"") "," U, "!messages[1]: a system message must"},
      {"", U "," S("\"content\":\"\""), "!messages[1]: a system message needs content"},
      {"", U "," S("\"content\":[]"), "!messages[1]: a system message needs content"},
      {"", U "," S("\"content\":7"), "!messages[1].content must be"},
      {"", U "," S("\"content\":[{\"type\":\"image\"}]"), "!messages[1].content[0] only supports"},
      {"", U ",{\"role\":\"developer\",\"content\":\"s\"}", "!messages[1].role must be"},
      // clear_at: gone once a later user turn exists, one of tool results too.
      {"", U "," S("\"content\":\"s\",\"clear_at\":\"next_user_message\"") "," A, "user:u system:s assistant:a"},
      {"", U "," S("\"content\":\"s\",\"clear_at\":\"next_user_message\"") "," A "," R,
       "user:u assistant:a tool:"},
      {"", U "," S("\"content\":\"s\",\"clear_at\":\"never\"") "," A "," U,
       "user:u system:s assistant:a user:u"},
      {"", U "," S("\"content\":\"s\",\"clear_at\":\"soon\""), "!messages[1].clear_at must be"},
      {TOOLS, U "," S("\"clear_at\":\"next_user_message\",\"content\":[{\"type\":\"tool_removal\","
                      "\"tool\":{\"type\":\"tool_reference\",\"name\":\"now\"}}]"),
       "!clear_at takes text only"},
      // The effort of the next reply.
      {"\"output_config\":{\"effort\":\"high\"},", U, "user:u effort=high"},
      {"\"output_config\":{\"effort\":\"high\"},\"thinking\":{\"type\":\"disabled\"},", U, "user:u"},
      {"\"output_config\":{\"effort\":\"huge\"},", U, "!output_config.effort must be"},
      {"\"output_config\":{\"effort\":\"high\"},", U "," EFFORT("low"), "user:u effort=low"},
      {"\"output_config\":{\"effort\":\"high\"},", U "," A "," EFFORT("low") "," U,
       "user:u assistant:a user:u effort=low"},
      {"\"output_config\":{\"effort\":\"high\"},", U "," A "," R "," EFFORT("low"),
       "user:u assistant:a tool: effort=high"},
      {"\"output_config\":{\"effort\":\"high\"},", U "," A "," R "," EFFORT("low") "," A "," U,
       "user:u assistant:a tool: assistant:a user:u effort=low"},
      {"", U "," EFFORT("low") "," A "," EFFORT("max") "," U, "user:u assistant:a user:u effort=max"},
      {"", U "," EFFORT("huge"), "!output_config.effort must be"},
      // Deferred tools, and tools that come and go.
      {TOOLS, U, "user:u +now"},
      {TOOLS, U "," CHANGE("tool_addition", "later"), "user:u +now +later"},
      {TOOLS, U "," CHANGE("tool_removal", "now"), "user:u"},
      {TOOLS, U "," CHANGE("tool_addition", "later") "," A "," U "," CHANGE("tool_removal", "later"),
       "user:u assistant:a user:u +now"},
      {TOOLS, U "," CHANGE("tool_addition", "other"), "!tool 'other' is not declared"},
      {TOOLS, U "," S("\"content\":[{\"type\":\"tool_addition\",\"tool\":{\"type\":\"tool_definition\"}}]"),
       "!messages[1].content[0].tool must be a tool_reference"},
      {TOOLS, U "," A ",{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"1\","
              "\"content\":[{\"type\":\"tool_reference\",\"tool_name\":\"later\"}]}]}",
       "user:u assistant:a tool:Loaded tool: later +now +later"},
      {TOOLS, U "," A ",{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"1\","
              "\"is_error\":true,\"content\":[{\"type\":\"tool_reference\",\"tool_name\":\"later\"}]}]}",
       "user:u assistant:a tool:[Tool error]\nTool reference: later +now"},
      {"", U "," A ",{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"1\","
           "\"is_error\":\"false\"}]}",
       "!tool_result.is_error must be boolean"},
      {TOOLS, U "," A ",{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"1\","
              "\"content\":[{\"type\":\"tool_reference\",\"tool_name\":\"x\"}]}]}",
       "!tool 'x' is not declared"},
  };
  for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
    char text[2048], got[512] = "", err[256] = "";
    snprintf(text, sizeof text, "{\"max_tokens\":1,%s\"messages\":[%s]}", cases[i].top,
             cases[i].messages);
    json_t *in = json_loads(text, 0, NULL), *out = NULL, *v;
    assert(in);
    int status = qa_to_openai_request(in, &out, err, sizeof err);
    json_decref(in);
    size_t k, len = 0;
    json_array_foreach(json_object_get(out, "messages"), k, v)
      len += (size_t)snprintf(got + len, sizeof got - len, "%s%s:%s", k ? " " : "",
                              json_string_value(json_object_get(v, "role")),
                              json_string_value(json_object_get(v, "content")));
    const char *effort = json_string_value(json_object_get(out, "reasoning_effort"));
    if (effort)
      len += (size_t)snprintf(got + len, sizeof got - len, " effort=%s", effort);
    json_array_foreach(json_object_get(out, "tools"), k, v)
      len += (size_t)snprintf(got + len, sizeof got - len, " +%s",
                              json_string_value(json_object_get(json_object_get(v, "function"), "name")));
    int ok = *cases[i].want == '!' ? status && !out && strstr(err, cases[i].want + 1)
                                   : !status && !strcmp(got, cases[i].want);
    if (!ok)
      fprintf(stderr, "%s\n  want %s\n  got  %s%s\n", text, cases[i].want, got, err);
    assert(ok);
    json_decref(out);
  }
}
#undef U
#undef A
#undef R
#undef S

// Which kinds of tool reach the model, and which fields are only logged.
static void test_tool_types(void) {
  static const struct {
    const char *tools, *want; // names passed on; or !part of the error
  } cases[] = {
      {"{\"name\":\"a\"},{\"name\":\"b\",\"type\":\"custom\"},{\"name\":\"c\",\"type\":null}", " a b c"},
      {"{\"type\":\"web_search_20250305\",\"name\":\"web_search\",\"max_uses\":8}", ""},
      {"{\"type\":\"web_search_20250305\",\"name\":\"web_search\"},{\"name\":\"a\"}", " a"},
      {"{\"name\":\"web_search\"}", " web_search"}, // the client's own
      {"{\"name\":\"a\"},{\"type\":\"bash_20250124\",\"name\":\"bash\"}",
       "!tools[1]: tools of type \"bash_20250124\" are not supported"},
      {"{\"type\":7,\"name\":\"a\"}", "!tools[0]: tools of type"},
  };
  for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
    char text[512], got[128] = "", err[256] = "";
    snprintf(text, sizeof text,
             "{\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[%s]}",
             cases[i].tools);
    json_t *in = json_loads(text, 0, NULL), *out = NULL, *tool;
    assert(in);
    int status = qa_to_openai_request(in, &out, err, sizeof err);
    json_decref(in);
    size_t k, len = 0;
    json_array_foreach(json_object_get(out, "tools"), k, tool)
      len += (size_t)snprintf(got + len, sizeof got - len, " %s",
                              json_string_value(json_object_get(json_object_get(tool, "function"), "name")));
    assert(*cases[i].want == '!' ? status && !out && strstr(err, cases[i].want + 1)
                                 : !status && !strcmp(got, cases[i].want));
    assert(json_array_size(json_object_get(out, "tools")) || !json_object_get(out, "tools"));
    json_decref(out);
  }

  char names[64];
  json_t *in = json_loads("{\"model\":\"m\",\"service_tier\":\"auto\",\"container\":null,"
                          "\"a\\nb\":1,\"tools\":[],\"quench_schema_prompt\":true}", 0, NULL);
  assert(qa_ignored_fields(in, names, sizeof names) == 2 && !strcmp(names, "service_tier, a?b"));
  assert(qa_ignored_fields(in, names, 8) == 2 && !strcmp(names, "service"));
  json_decref(in);
}

static void test_response_and_errors(void) {
  assert(!strcmp(qa_map_stop_reason("tool_calls", 0, 0), "tool_use"));
  assert(!strcmp(qa_map_stop_reason("stop", 1, 0), "tool_use"));
  assert(!strcmp(qa_map_stop_reason("stop", 0, 1), "stop_sequence"));
  assert(!strcmp(qa_map_stop_reason("length", 0, 0), "max_tokens"));
  assert(!strcmp(qa_map_stop_reason("stop", 0, 0), "end_turn"));

  json_t *calls = json_pack("[{s:s,s:s,s:{s:s,s:s}}]", "id", "call_1", "type",
                            "function", "function", "name", "lookup",
                            "arguments", "{\"k\":\"v\"}");
  json_t *resp = qa_build_response("msg_1", "qwen4", "think", 5, "ok", 2, calls,
                                   "tool_use", NULL, 10, 4, 6);  // 6 of 10 were cached
  json_decref(calls);
  assert(!strcmp(json_string_value(json_object_get(resp, "type")), "message"));
  assert(!strcmp(json_string_value(json_object_get(resp, "stop_reason")), "tool_use"));
  json_t *content = json_object_get(resp, "content");
  assert(json_array_size(content) == 3);
  assert(!strcmp(json_string_value(json_object_get(json_array_get(content, 0), "type")), "thinking"));
  assert(!strcmp(json_string_value(json_object_get(json_array_get(content, 1), "text")), "ok"));
  json_t *tu = json_array_get(content, 2);
  assert(!strcmp(json_string_value(json_object_get(tu, "type")), "tool_use"));
  assert(!strcmp(json_string_value(json_object_get(json_object_get(tu, "input"), "k")), "v"));
  json_t *u = json_object_get(resp, "usage");
  assert(json_integer_value(json_object_get(u, "input_tokens")) == 4);
  assert(json_integer_value(json_object_get(u, "output_tokens")) == 4);
  assert(json_integer_value(json_object_get(u, "cache_read_input_tokens")) == 6);
  json_decref(resp);

  json_t *e = qa_error_json(503, "server_error", "busy");
  assert(!strcmp(json_string_value(json_object_get(e, "type")), "error"));
  assert(!strcmp(json_string_value(json_object_get(json_object_get(e, "error"), "type")),
                 "overloaded_error"));
  json_decref(e);
  // A page or host name the server refuses.
  e = qa_error_json(403, "invalid_request_error", "refused");
  assert(!strcmp(json_string_value(json_object_get(json_object_get(e, "error"), "type")),
                 "permission_error"));
  json_decref(e);
}

static void test_streaming(void) {
  sink s = {0};
  qa_stream st;
  qa_stream_init(&st, sink_emit, &s);
  assert(qa_stream_start(&st, "msg_42", "qwen4", 12) == 0);
  assert(qa_stream_push_thinking(&st, "hm", 2) == 0);
  assert(qa_stream_push_text(&st, "Hel", 3) == 0);
  assert(qa_stream_push_text(&st, "lo", 2) == 0);
  assert(qa_stream_push_tool_use(&st, "call_9", "lookup", "{\"a\":1}") == 0);
  assert(qa_stream_finish(&st, "tool_use", NULL, 12, 9, 4) == 0);

  assert(strstr(s.data, "event: message_start\n"));
  assert(strstr(s.data, "\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":0,\"output_tokens\":0}"));
  assert(strstr(s.data, "\"usage\":{\"input_tokens\":8,\"cache_read_input_tokens\":4,\"output_tokens\":9}"));
  assert(strstr(s.data, "\"thinking_delta\""));
  assert(strstr(s.data, "\"text_delta\""));
  assert(strstr(s.data, "\"input_json_delta\""));
  assert(strstr(s.data, "\"stop_reason\":\"tool_use\""));
  assert(strstr(s.data, "\"output_tokens\":9"));
  assert(strstr(s.data, "event: message_stop\n"));
  assert(st.next_index == 3);

  // Broken sink fails cleanly without crashing.
  sink broken = {.fail_after = 1};
  qa_stream_init(&st, sink_emit, &broken);
  assert(qa_stream_start(&st, "msg_1", "qwen4", 1) == 0);
  assert(qa_stream_push_text(&st, "x", 1) == -1);
  assert(st.failed == 1);
}

int main(void) {
  test_request_translation();
  test_tool_results();
  test_system_messages();
  test_tool_types();
  test_response_and_errors();
  test_streaming();
  puts("api_anthropic_test: ok");
  return 0;
}
