// Pure-C23 tests for src/api_responses.c (no model, no GPU, no sockets).
#undef NDEBUG
#include "../src/api_responses.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static json_t *parse(const char *text) {
  json_error_t error;
  json_t *v = json_loads(text, 0, &error);
  if (!v)
    fprintf(stderr, "%s: %s\n", error.text, text);
  assert(v);
  return v;
}

static int same(const json_t *got, const char *want) {
  json_t *v = parse(want);
  int equal = json_equal(got, v);
  if (!equal) {
    char *text = json_dumps(got, 0);
    printf("got  %s\nwant %s\n", text ? text : "nothing", want);
    free(text);
  }
  json_decref(v);
  return equal;
}

#define USER "{\"role\":\"user\",\"content\":\"Hi\"}"
#define CALL(id, name) \
  "{\"id\":\"" id "\",\"type\":\"function\",\"function\":{\"name\":\"" name "\",\"arguments\":\"{}\"}}"

// input -> the chat messages
static const char *const conversations[][2] = {
    {"\"Hi\"", "[" USER "]"},
    {"[{\"role\":\"user\",\"content\":\"Hi\"}]", "[" USER "]"},
    // Instructions at the start become one system message, and keep their
    // place later on. User messages stay apart.
    {"[{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"developer\",\"content\":[{\"type\":\"input_text\",\"text\":\"A\"}]},"
     "{\"type\":\"message\",\"role\":\"system\",\"content\":[{\"type\":\"input_text\",\"text\":\"B\"},"
     "{\"type\":\"input_text\",\"text\":\"C\"}]},"
     "{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"D\"}]},"
     "{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"E\"},"
     "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,QUJD\",\"detail\":\"high\"}]},"
     "{\"type\":\"message\",\"role\":\"developer\",\"content\":\"F\"}]",
     "[{\"role\":\"system\",\"content\":\"A\\n\\nB\\n\\nC\"},"
     "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"D\"}]},"
     "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"E\"},"
     "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,QUJD\"}}]},"
     "{\"role\":\"system\",\"content\":\"F\"}]"},
    // One turn of the assistant is one message.
    {"[{\"role\":\"user\",\"content\":\"Hi\"},"
     "{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[],\"encrypted_content\":\"quench-reasoning:hm\"},"
     "{\"type\":\"message\",\"role\":\"assistant\",\"phase\":\"commentary\",\"content\":[{\"type\":\"output_text\",\"text\":\"I look.\",\"annotations\":[]}]},"
     "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"get\",\"arguments\":\"{}\"},"
     "{\"type\":\"function_call\",\"call_id\":\"c2\",\"namespace\":\"mail\",\"name\":\"send\",\"arguments\":\"{}\"},"
     "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"one\"},"
     "{\"type\":\"function_call_output\",\"call_id\":\"c2\",\"output\":[{\"type\":\"input_text\",\"text\":\"two\"},"
     "{\"type\":\"input_text\",\"text\":\"three\"}]},"
     "{\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"ok\"}],\"encrypted_content\":null},"
     "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Done.\"}]},"
     "{\"role\":\"user\",\"content\":\"Hi\"}]",
     "[" USER ",{\"role\":\"assistant\",\"content\":\"I look.\",\"reasoning_content\":\"hm\",\"tool_calls\":["
     CALL("c1", "get") "," CALL("c2", "mail__send") "]},"
     "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"one\"},"
     "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"two\\nthree\"},"
     "{\"role\":\"assistant\",\"content\":\"Done.\",\"reasoning_content\":\"ok\"}," USER "]"},
    // An image that a tool returned goes after the last result.
    {"[{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"get\",\"arguments\":\"{}\"},"
     "{\"type\":\"function_call\",\"call_id\":\"c2\",\"name\":\"get\",\"arguments\":\"{}\"},"
     "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":[{\"type\":\"input_image\",\"image_url\":\"u\"}]},"
     "{\"type\":\"function_call_output\",\"call_id\":\"c2\",\"output\":\"two\"}," USER "]",
     "[{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[" CALL("c1", "get") "," CALL("c2", "get") "]},"
     "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"(The image is in the next message.)\"},"
     "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"two\"},"
     "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Returned by the tool:\"},"
     "{\"type\":\"image_url\",\"image_url\":{\"url\":\"u\"}}]}," USER "]"},
    // Text or reasoning after a call starts the next message.
    {"[{\"role\":\"user\",\"content\":\"Hi\"},"
     "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"get\",\"arguments\":\"{}\"},"
     "{\"type\":\"message\",\"role\":\"assistant\",\"content\":\"B\"},"
     "{\"type\":\"reasoning\",\"summary\":[],\"encrypted_content\":\"quench-reasoning:hm\"}]",
     "[" USER ",{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[" CALL("c1", "get") "]},"
     "{\"role\":\"assistant\",\"content\":\"B\"},"
     "{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"hm\"}]"},
};

// other request fields -> what the chat request then holds
static const char *const fields[][2] = {
    {"\"stream\":true,\"max_output_tokens\":9,\"temperature\":0,\"top_p\":0.5,\"parallel_tool_calls\":false",
     "{\"stream\":true,\"max_completion_tokens\":9,\"temperature\":0,\"top_p\":0.5,\"parallel_tool_calls\":false}"},
    {"\"reasoning\":{\"effort\":\"xhigh\",\"summary\":\"auto\",\"context\":null}", "{\"reasoning_effort\":\"xhigh\"}"},
    {"\"reasoning\":{\"summary\":\"auto\"},\"store\":false,\"include\":[\"reasoning.encrypted_content\"],"
     "\"prompt_cache_key\":\"k\",\"client_metadata\":{\"a\":\"b\"},\"metadata\":{},\"service_tier\":\"auto\","
     "\"previous_response_id\":null,\"background\":false,\"truncation\":\"disabled\",\"text\":{\"verbosity\":\"medium\"}",
     "{}"},
    {"\"quench_schema_prompt\":true", "{\"quench_schema_prompt\":true}"},
    {"\"text\":{\"format\":{\"type\":\"text\"}}", "{\"response_format\":{\"type\":\"text\"}}"},
    {"\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"n\",\"strict\":true,\"schema\":{\"type\":\"object\"}}}",
     "{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\",\"strict\":true,\"schema\":{\"type\":\"object\"}}}}"},
    {"\"tool_choice\":\"none\",\"tools\":[{\"type\":\"web_search\",\"external_web_access\":false}]",
     "{\"tool_choice\":\"none\"}"},
    {"\"tool_choice\":{\"type\":\"function\",\"name\":\"send\",\"namespace\":\"mail\"},\"tools\":["
     "{\"type\":\"function\",\"name\":\"get\",\"strict\":false,\"parameters\":null},"
     "{\"type\":\"namespace\",\"name\":\"mail\",\"description\":\"Mail.\",\"tools\":["
     "{\"type\":\"function\",\"name\":\"send\",\"description\":\"Sends.\",\"parameters\":{\"type\":\"object\"}},"
     "{\"type\":\"function\",\"name\":\"list\",\"description\":\"Lists.\"}]},"
     "{\"type\":\"namespace\",\"name\":\"mcp__a__\",\"tools\":[{\"type\":\"function\",\"name\":\"b\"}]}]",
     "{\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"mail__send\"}},\"tools\":["
     "{\"type\":\"function\",\"function\":{\"name\":\"get\",\"strict\":false,\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
     "{\"type\":\"function\",\"function\":{\"name\":\"mail__send\",\"description\":\"Mail.\\n\\nSends.\",\"parameters\":{\"type\":\"object\"}}},"
     "{\"type\":\"function\",\"function\":{\"name\":\"mail__list\",\"description\":\"Lists.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
     "{\"type\":\"function\",\"function\":{\"name\":\"mcp__a__b\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]}"},
};

// a request (its input is "Hi" unless given) -> what the refusal names
static const char *const refused[][2] = {
    {"\"input\":[]", "input"},
    {"\"input\":7", "input"},
    {"\"input\":[{\"type\":\"item_reference\",\"id\":\"msg_1\"}]", "input[0]: items of type \"item_reference\""},
    {"\"input\":[{\"type\":\"custom_tool_call\",\"call_id\":\"c\",\"name\":\"n\",\"input\":\"\"}]", "custom_tool_call"},
    {"\"input\":[7]", "input[0]"},
    {"\"input\":[{\"role\":\"robot\",\"content\":\"\"}]", "input[0].role"},
    {"\"input\":[{\"role\":\"user\",\"content\":[]}]", "input[0].content"},
    {"\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_file\",\"file_id\":\"f\"}]}]", "input[0].content[0]"},
    {"\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"file_id\":\"f\"}]}]", "image_url"},
    {"\"input\":[{\"type\":\"reasoning\",\"summary\":[],\"encrypted_content\":\"gAAAA\"}]", "another server"},
    {"\"input\":[{\"type\":\"reasoning\",\"summary\":[]}]", "input[0]"},
    {"\"input\":[{\"type\":\"function_call\",\"call_id\":\"c\",\"name\":\"n\"}]", "input[0]"},
    {"\"input\":[{\"type\":\"function_call_output\",\"output\":\"x\"}]", "input[0].call_id"},
    {"\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"c\"}]", "input[0].output"},
    {"\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"c\",\"output\":[{\"type\":\"input_image\",\"file_id\":\"f\"}]}]",
     "input[0].output[0]: content of type \"input_image\""},
    {"\"instructions\":[]", "instructions"},
    {"\"tools\":{}", "tools"},
    {"\"tools\":[{\"type\":\"custom\",\"name\":\"apply_patch\"}]", "tools[0]: tools of type \"custom\""},
    {"\"tools\":[{\"type\":\"function\"}]", "tools[0].name"},
    {"\"tools\":[{\"type\":\"function\",\"name\":\"a\",\"parameters\":[]}]", "tools[0]"},
    {"\"tools\":[{\"type\":\"function\",\"name\":\"a\"},{\"type\":\"function\",\"name\":\"a\"}]", "tools[1]"},
    {"\"tools\":[{\"type\":\"namespace\",\"name\":\"a\",\"tools\":[{\"type\":\"custom\",\"name\":\"b\"}]}]", "tools[0].tools[0]"},
    {"\"tools\":[{\"type\":\"namespace\",\"name\":\"a\"}]", "tools[0]"},
    {"\"tool_choice\":{\"type\":\"web_search\"}", "tool_choice"},
    {"\"previous_response_id\":\"resp_1\"", "previous_response_id"},
    {"\"conversation\":\"c\"", "conversation"},
    {"\"background\":true", "background"},
    {"\"store\":true", "store"},
    {"\"truncation\":\"auto\"", "truncation"},
    {"\"max_output_tokens\":0", "max_output_tokens"},
    {"\"include\":[\"message.output_text.logprobs\"]", "include[0]"},
    {"\"text\":{\"verbosity\":\"low\"}", "text.verbosity"},
    {"\"text\":{\"format\":{\"type\":\"grammar\"}}", "text.format.type"},
    {"\"reasoning\":{\"effort\":3}", "reasoning.effort"},
    {"\"reasoning\":{\"context\":\"current_turn\"}", "reasoning.context"},
    {"\"surprise\":1", "surprise"},
};

static int convert(const char *extra, json_t **chat, qr_request *request, char *error, size_t size) {
  char text[4096];
  snprintf(text, sizeof text, "{\"model\":\"m\"%s%s%s}", strstr(extra, "\"input\"") ? "" : ",\"input\":\"Hi\"",
           *extra ? "," : "", extra);
  json_t *in = parse(text);
  int status = qr_to_chat_request(in, chat, request, error, size);
  json_decref(in);
  return status;
}

static void test_requests(void) {
  char error[512], text[4096];
  json_t *chat;
  qr_request request;
  for (size_t i = 0; i < sizeof conversations / sizeof *conversations; ++i) {
    snprintf(text, sizeof text, "\"input\":%s", conversations[i][0]);
    int status = convert(text, &chat, &request, error, sizeof error);
    if (status)
      printf("conversation %zu: %s\n", i, error);
    assert(!status && same(json_object_get(chat, "messages"), conversations[i][1]));
    json_decref(chat);
    qr_request_free(&request);
  }
  assert(!convert("\"instructions\":\"A\",\"input\":[{\"role\":\"developer\",\"content\":\"B\"},{\"role\":\"user\",\"content\":\"Hi\"}]",
                  &chat, &request, error, sizeof error));
  assert(same(json_object_get(chat, "messages"), "[{\"role\":\"system\",\"content\":\"A\\n\\nB\"}," USER "]"));
  json_decref(chat);
  qr_request_free(&request);
  for (size_t i = 0; i < sizeof fields / sizeof *fields; ++i) {
    int status = convert(fields[i][0], &chat, &request, error, sizeof error);
    if (status)
      printf("fields %zu: %s\n", i, error);
    assert(!status);
    json_object_del(chat, "messages");
    json_object_del(chat, "model");
    assert(same(chat, fields[i][1]));
    json_decref(chat);
    qr_request_free(&request);
  }
  for (size_t i = 0; i < sizeof refused / sizeof *refused; ++i) {
    *error = 0;
    int status = convert(refused[i][0], &chat, &request, error, sizeof error);
    if (!status || !strstr(error, refused[i][1]))
      printf("%s: %s\n", refused[i][0], error);
    assert(status && !chat && strstr(error, refused[i][1]));
  }
}

typedef struct {
  json_t *events;
  int refuse;
} sink;

static int collect(void *context, const char *data, size_t len) {
  sink *s = context;
  char type[80], *copy = strndup(data, len), *body = strstr(copy, "\ndata: ");
  assert(copy && sscanf(copy, "event: %79s", type) == 1 && body && !strcmp(copy + len - 2, "\n\n"));
  json_t *event = parse(body + 7);
  assert(!strcmp(json_string_value(json_object_get(event, "type")), type));
  assert(json_integer_value(json_object_get(event, "sequence_number")) == (json_int_t)json_array_size(s->events));
  json_array_append_new(s->events, event);
  free(copy);
  return s->refuse && --s->refuse == 0;
}

static json_t *say(qr_reply *r, const qr_request *request, sink *s, const char *finish) {
  json_t *usage = parse("{\"prompt_tokens\":10,\"completion_tokens\":4,\"total_tokens\":14,"
                        "\"prompt_tokens_details\":{\"cached_tokens\":8},"
                        "\"completion_tokens_details\":{\"reasoning_tokens\":2}}");
  qr_start(r, request, "resp_ab", "m", 5, s ? collect : NULL, s);
  qr_push(r, 1, "h", 1);
  qr_push(r, 1, "m", 1);
  qr_push(r, 0, "Look", 4);
  if (strcmp(finish, "length")) {
    qr_push_call(r, "call_1", "mail__send", "{\"to\": 1}");
    qr_push_call(r, "call_2", "get", "{}");
  }
  json_t *whole = qr_finish(r, finish, usage);
  json_decref(usage);
  return whole;
}

#define REASONING \
  "{\"id\":\"rs_ab0\",\"type\":\"reasoning\",\"summary\":[],\"status\":\"completed\"," \
  "\"content\":[{\"type\":\"reasoning_text\",\"text\":\"hm\"}],\"encrypted_content\":\"quench-reasoning:hm\"}"
#define MESSAGE(status) \
  "{\"id\":\"msg_ab1\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"" status "\"," \
  "\"content\":[{\"type\":\"output_text\",\"text\":\"Look\",\"annotations\":[],\"logprobs\":[]}]}"

static void test_replies(void) {
  static const char *const order[] = {
      "created", "in_progress",
      "output_item.added", "content_part.added", "reasoning_text.delta", "reasoning_text.delta",
      "reasoning_text.done", "content_part.done", "output_item.done",
      "output_item.added", "content_part.added", "output_text.delta", "output_text.done",
      "content_part.done", "output_item.done",
      "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done",
      "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done",
      "completed"};
  char error[512];
  json_t *chat, *event, *again;
  qr_request request;
  assert(!convert("\"include\":[\"reasoning.encrypted_content\"],\"instructions\":\"Be brief\",\"tools\":["
                  "{\"type\":\"function\",\"name\":\"get\"},{\"type\":\"namespace\",\"name\":\"mail\",\"tools\":["
                  "{\"type\":\"function\",\"name\":\"send\"}]}]", &chat, &request, error, sizeof error));
  json_decref(chat);
  sink s = {.events = json_array()};
  qr_reply r;
  json_t *whole = say(&r, &request, &s, "tool_calls");
  assert(whole && !r.failed && json_array_size(s.events) == sizeof order / sizeof *order);
  size_t i;
  json_array_foreach(s.events, i, event)
    assert(!strcmp(json_string_value(json_object_get(event, "type")) + strlen("response."), order[i]));
  assert(same(json_object_get(whole, "output"),
              "[" REASONING "," MESSAGE("completed") ","
              "{\"id\":\"fc_ab2\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"send\",\"namespace\":\"mail\","
              "\"arguments\":\"{\\\"to\\\": 1}\",\"status\":\"completed\"},"
              "{\"id\":\"fc_ab3\",\"type\":\"function_call\",\"call_id\":\"call_2\",\"name\":\"get\","
              "\"arguments\":\"{}\",\"status\":\"completed\"}]"));
  assert(same(json_object_get(whole, "usage"),
              "{\"input_tokens\":10,\"input_tokens_details\":{\"cached_tokens\":8},\"output_tokens\":4,"
              "\"output_tokens_details\":{\"reasoning_tokens\":2},\"total_tokens\":14}"));
  // The last event holds the same response, the first one an empty one, and
  // each finished item is the one in it.
  assert(json_equal(json_object_get(json_array_get(s.events, i - 1), "response"), whole));
  event = json_object_get(json_array_get(s.events, 0), "response");
  assert(!json_array_size(json_object_get(event, "output")) &&
         !strcmp(json_string_value(json_object_get(event, "status")), "in_progress") &&
         !strcmp(json_string_value(json_object_get(event, "instructions")), "Be brief") &&
         json_array_size(json_object_get(event, "tools")) == 2);
  size_t item = 0;
  json_array_foreach(s.events, i, event)
    if (!strcmp(json_string_value(json_object_get(event, "type")), "response.output_item.done")) {
      assert(json_integer_value(json_object_get(event, "output_index")) == (json_int_t)item);
      assert(json_equal(json_object_get(event, "item"), json_array_get(json_object_get(whole, "output"), item++)));
    }
  assert(item == 4);
  qr_reply_free(&r);

  // What it returned can be sent back.
  json_t *in = json_pack("{s:s,s:O}", "model", "m", "input", json_object_get(whole, "output"));
  qr_request second;
  assert(!qr_to_chat_request(in, &again, &second, error, sizeof error));
  assert(same(json_object_get(again, "messages"),
              "[{\"role\":\"assistant\",\"reasoning_content\":\"hm\",\"content\":\"Look\",\"tool_calls\":["
              "{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"mail__send\",\"arguments\":\"{\\\"to\\\": 1}\"}},"
              CALL("call_2", "get") "]}]"));
  json_decref(in);
  json_decref(again);
  qr_request_free(&second);

  // Without a stream the object is the same.
  json_t *quiet = say(&r, &request, NULL, "tool_calls");
  assert(json_equal(quiet, whole));
  qr_reply_free(&r);
  json_decref(quiet);
  json_decref(whole);

  // Cut off by the limit.
  json_array_clear(s.events);
  whole = say(&r, &request, &s, "length");
  assert(same(json_object_get(whole, "output"), "[" REASONING "," MESSAGE("incomplete") "]"));
  assert(same(json_object_get(whole, "incomplete_details"), "{\"reason\":\"max_output_tokens\"}"));
  event = json_array_get(s.events, json_array_size(s.events) - 1);
  assert(!strcmp(json_string_value(json_object_get(event, "type")), "response.incomplete"));
  qr_reply_free(&r);
  json_decref(whole);

  // A failure in the middle, and a client that left.
  json_array_clear(s.events);
  qr_start(&r, &request, "resp_ab", "m", 5, collect, &s);
  qr_push(&r, 0, "Lo", 2);
  qr_fail(&r, NULL, "broke");
  event = json_array_get(s.events, json_array_size(s.events) - 1);
  assert(!strcmp(json_string_value(json_object_get(event, "type")), "response.failed"));
  assert(same(json_object_get(json_object_get(event, "response"), "error"),
              "{\"code\":\"server_error\",\"message\":\"broke\"}"));
  qr_reply_free(&r);
  json_array_clear(s.events);
  s.refuse = 4;
  json_decref(say(&r, &request, &s, "stop"));
  assert(r.failed && json_array_size(s.events) == 4);
  qr_reply_free(&r);
  json_decref(s.events);
  qr_request_free(&request);
}

int main(void) {
  test_requests();
  test_replies();
  puts("api_responses_test: ok");
}
