// Model-independent validation and stop matching across arbitrary chunks.
#include "../src/chat_request.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  char data[128];
  size_t len;
} buffer;

static void append(void *context, const char *text, size_t len) {
  buffer *b = context;
  assert(len && b->len + len <= sizeof b->data);
  memcpy(b->data + b->len, text, len);
  b->len += len;
}

static void requests(void) {
  const char *bad[] = {
      "\"messages\":[]", "\"messages\":null", "\"messages\":{}",
      "\"model\":\"other\\u0000tail\"", "\"n\":2", "\"n\":0", "\"n\":1.5",
      "\"stream\":1", "\"max_tokens\":0", "\"max_tokens\":-1",
      "\"max_completion_tokens\":0.5", "\"max_tokens\":\"10\"",
      "\"temperature\":-0.5", "\"temperature\":1e50", "\"temperature\":1e-50",
      "\"top_p\":1.1", "\"min_p\":-1", "\"presence_penalty\":-1e50",
      "\"repetition_penalty\":0.9", "\"repetition_penalty\":\"1.1\"",
      "\"top_k\":-2", "\"top_k\":4294967296", "\"top_k\":1.5",
      "\"seed\":false", "\"stop\":true", "\"stop\":\"\"", "\"stop\":[0]",
      "\"stop\":\"a\\u0000b\"", "\"stop\":[\"a\",\"\"]",
      "\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]"};
  const char *good[] = {
      "\"max_tokens\":9223372036854775807", "\"max_completion_tokens\":1",
      "\"n\":1,\"temperature\":0,\"top_p\":0,\"top_k\":-1,\"presence_penalty\":-2",
      "\"repetition_penalty\":1", "\"repetition_penalty\":1.1",
      "\"seed\":-1,\"min_p\":1,\"stream\":false,\"top_k\":4294967295",
      "\"stop\":null,\"max_tokens\":null,\"top_p\":null,\"temperature\":null",
      "\"stop\":[]", "\"stop\":\"abc\"", "\"stop\":[\"a\",\"b\",\"c\",\"d\"]"};
  for (int pass = 0; pass < 2; ++pass) {
    size_t count = pass ? sizeof good / sizeof *good : sizeof bad / sizeof *bad;
    for (size_t i = 0; i < count; ++i) {
      char json[1024];
      snprintf(json, sizeof json, "{%s%s}", (!pass && i < 3) ? "" : "\"messages\":[{}],",
               pass ? good[i] : bad[i]);
      json_t *body = json_loads(json, JSON_ALLOW_NUL, NULL);
      assert(body && (qc_request_error(body) == NULL) == pass);
      json_decref(body);
    }
  }
}

// Only a form of reply that needs no enforcing gets through.
static void forms(void) {
  static const struct {
    const char *fields, *param;
  } cases[] = {
      {"\"model\":\"a\"", NULL},
      {"\"response_format\":null,\"tool_choice\":null", NULL},
      {"\"response_format\":{\"type\":\"text\"},\"tool_choice\":\"auto\",\"tools\":[]", NULL},
      {"\"tool_choice\":\"none\"", NULL},
      {"\"response_format\":{\"type\":\"json_object\"}", "response_format"},
      {"\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{}}", "response_format"},
      {"\"response_format\":\"text\"", "response_format"},
      {"\"tool_choice\":\"required\"", "tool_choice"},
      {"\"tool_choice\":\"auto\\u0000\"", "tool_choice"},
      {"\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"a\"}}", "tool_choice"},
  };
  for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
    char json[256];
    const char *param = NULL;
    snprintf(json, sizeof json, "{%s}", cases[i].fields);
    json_t *body = json_loads(json, JSON_ALLOW_NUL, NULL);
    assert(body);
    const char *error = qc_form_error(body, &param);
    assert(!error == !cases[i].param);
    assert(!error || (!strcmp(param, cases[i].param) && strstr(error, param)));
    json_decref(body);
  }
}

// Independent reference scans for the first completed match. If several
// end at that byte, the longest one hides the most output.
static void splits(const char *patterns, const char *text, size_t n) {
  json_t *stop = json_loads(patterns, JSON_DECODE_ANY, NULL);
  assert(stop && n > 0 && n <= 15);
  size_t keep = n, end = n;
  size_t count = json_is_string(stop) ? 1 : json_array_size(stop);
  for (size_t i = 0; i < count; ++i) {
    json_t *p = json_is_string(stop) ? stop : json_array_get(stop, i);
    size_t len = json_string_length(p);
    for (size_t j = 0; j + len <= n; ++j)
      if (!memcmp(text + j, json_string_value(p), len) &&
          (j + len < end || (j + len == end && j < keep))) {
        keep = j;
        end = j + len;
      }
  }
  for (unsigned mask = 0; mask < (1u << (n - 1)); ++mask) {
    qc_stops s;
    buffer b = {0};
    assert(!qc_stops_init(&s, stop));
    size_t start = 0;
    for (size_t i = 0; i < n; ++i)
      if (i + 1 == n || (mask & (1u << i))) {
        qc_stops_push(&s, text + start, i + 1 - start, append, &b);
        start = i + 1;
      }
    qc_stops_flush(&s, append, &b);
    assert((s.sequence != NULL) == (keep != n));
    if (s.sequence) {
      assert(strlen(s.sequence) == end - keep);
      assert(!memcmp(s.sequence, text + keep, end - keep));
    }
    assert(b.len == keep && !memcmp(b.data, text, keep));
    qc_stops_free(&s);
  }
  json_decref(stop);
}

static void completion_limits(void) {
  json_t *body = json_pack("{s:[{}]}", "messages");
  assert(body && !qc_request_error(body));
  assert(qc_completion_limit(body, 102, 101) == 1);
  assert(qc_completion_limit(body, 102, 102) == 0);
  assert(qc_completion_limit(body, 102, 103) == 0);
  json_object_set_new(body, "max_tokens", json_integer(16));
  assert(qc_completion_limit(body, 102, 101) == 1);
  assert(qc_completion_limit(body, 102, 64) == 16);
  json_object_set_new(body, "max_completion_tokens", json_integer(2));
  assert(qc_completion_limit(body, 102, 101) == 1);
  assert(qc_completion_limit(body, 102, 64) == 2);
  json_object_set_new(body, "max_completion_tokens", json_integer(INT64_MAX));
  assert(!qc_request_error(body));
  assert(qc_completion_limit(body, 102, 64) == 38);
  json_object_set_new(body, "max_completion_tokens", json_null());
  assert(qc_completion_limit(body, 102, 64) == 16);
  json_decref(body);
}

static json_t *envelope(size_t size, const char *start, const char *end) {
  char buf[4096];
  assert(size <= sizeof buf && strlen(start) + strlen(end) <= size);
  memset(buf, ' ', size);
  memcpy(buf, start, strlen(start));
  memcpy(buf + size - strlen(end), end, strlen(end));
  return json_stringn(buf, size);
}

static void background(void) {
  json_t *body = json_pack("{s:[{s:s},{s:s,s:s}]}", "messages", "role", "system",
                           "role", "user", "content",
                           "Here is the first message of the conversation:\n\n<message>\n"
                           "Test\n</message>\n\nReply with only the title.");
  json_t *m = json_object_get(body, "messages"), *system = json_array_get(m, 0);
  json_t *user = json_array_get(m, 1);
  assert(!qc_opencode_background(body));
  json_object_set_new(system, "content", envelope(1806,
      "You name conversations so the user can find them later", "\"hey\" -> Greeting"));
  assert(qc_opencode_background(body));
  json_object_set_new(body, "tools", json_pack("[{}]"));
  assert(!qc_opencode_background(body));
  json_array_insert_new(m, 1, json_pack("{s:s,s:s}", "role", "assistant", "content", "a"));
  json_object_set_new(system, "content", json_string("You are an AI agent running in OpenCode, ..."));
  assert(!qc_opencode_background(body));
  const char *end = "Return only the structured summary in the requested format. "
                    "Do not include a preamble, explanation, or other commentary.";
  json_object_set_new(user, "content", envelope(2723,
      "You MUST summarize the conversation above into a structured summary", end));
  assert(qc_opencode_background(body));
  json_object_set_new(user, "content", envelope(3347,
      "Update the existing checkpoint in the conversation above", end));
  assert(qc_opencode_background(body));
  json_object_set_new(user, "role", json_string("tool"));
  assert(!qc_opencode_background(body));
  json_decref(body);
}

int main(void) {
  background();
  requests();
  forms();
  completion_limits();
#define SPLITS(p, t) splits((p), (t), sizeof(t) - 1)
  SPLITS("[\"o\",\"e\"]", "hello");
  SPLITS("[\"e\",\"o\"]", "hello");
  SPLITS("[\"ca\",\"abca\"]", "xxabcaZZ");
  SPLITS("[\"abca\",\"ca\"]", "xxabcaZZ");
  SPLITS("[\"ababa\",\"bab\",\"abaac\"]", "xabaababax");
  SPLITS("[\"abcdef\",\"bc\"]", "abcdef");
  SPLITS("[\"aab\",\"bbba\",\"abb\"]", "bbbdabaaac");
  SPLITS("\"aaaaab\"", "xaaaaaaabca");
  SPLITS("\"ababc\"", "ababababa");
  SPLITS("\"ok\"", "a\0bokx");
  SPLITS("[\"水草\",\"海\"]", "水面水草!");
  SPLITS("\"Øll\"", "pØlØll!");
  SPLITS("[\"cd\",\"bcde\",\"bcd\"]", "abcdef");
  SPLITS("[\"bcd\",\"cd\"]", "abcdef");
  SPLITS("[]", "hello");
  SPLITS("null", "hello");
#undef SPLITS
  qc_stops s;
  buffer b = {0};
  json_t *stop = json_string("abcd");
  assert(!qc_stops_init(&s, stop));
  qc_stops_push(&s, "abc", 3, append, &b);
  assert(!b.len);
  qc_stops_flush(&s, append, &b);
  qc_stops_push(&s, "d", 1, append, &b);
  assert(!s.sequence && b.len == 4 && !memcmp(b.data, "abcd", 4));
  qc_stops_free(&s);
  json_decref(stop);
  puts("chat request validation and stop matching passed");
}
