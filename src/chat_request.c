#include "chat_request.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const json_t *setting(const json_t *body, const char *name) {
  const json_t *v = json_object_get(body, name);
  return json_is_null(v) ? NULL : v;
}

// Only inspect the protocol wrappers. Do not scan tool outputs or
// search user messages for phrases that might occur in ordinary chat.
static int wrapped(const json_t *content, const char *prefix, const char *suffix) {
  const char *s = json_string_value(content);
  size_t n = json_string_length(content), a = strlen(prefix), b = strlen(suffix);
  return s && n >= a + b && !memcmp(s, prefix, a) && !memcmp(s + n - b, suffix, b);
}

static int role_is(const json_t *message, const char *role) {
  const json_t *v = json_object_get(message, "role");
  return json_string_length(v) == strlen(role) &&
         !memcmp(json_string_value(v), role, strlen(role));
}

int qc_opencode_background(const json_t *body) {
  const json_t *messages = json_object_get(body, "messages");
  size_t n = json_array_size(messages);
  if (n < 2)
    return 0;
  const json_t *a = json_array_get(messages, 0), *b = json_array_get(messages, n - 1);
  if (!role_is(a, "system") || !role_is(b, "user"))
    return 0;
  const json_t *system = json_object_get(a, "content"), *user = json_object_get(b, "content");
  if (n == 2 && !json_array_size(json_object_get(body, "tools")) &&
      json_string_length(system) == 1806 &&
      wrapped(system, "You name conversations so the user can find them later", "\"hey\" -> Greeting"))
    return wrapped(user, "Here is the first message of the conversation:\n\n<message>\n",
                    "\n</message>\n\nReply with only the title.");
  if (n < 3 || !wrapped(system, "You are an AI agent running in OpenCode,", ""))
    return 0;
  const char *end = "Return only the structured summary in the requested format. "
                    "Do not include a preamble, explanation, or other commentary.";
  return (json_string_length(user) == 2723 &&
          wrapped(user, "You MUST summarize the conversation above into a structured summary", end)) ||
         (json_string_length(user) == 3347 &&
          wrapped(user, "Update the existing checkpoint in the conversation above", end));
}

static int valid_stop(const json_t *v) {
  size_t n = json_string_length(v);
  return n && n <= UINT32_MAX && !memchr(json_string_value(v), 0, n);
}

static int number_in(const json_t *v, double lo, double hi) {
  if (!v)
    return 1;
  double n = json_number_value(v);
  return json_is_number(v) && n >= lo && n <= hi && (!n || (float)n != 0);
}

const char *qc_request_error(const json_t *body) {
  const json_t *v = setting(body, "messages");
  if (!json_is_array(v) || !json_array_size(v))
    return "messages must be a nonempty array";
  v = setting(body, "model");
  if (v && !json_is_string(v))
    return "model must be a string";
  if (json_is_string(v) && strlen(json_string_value(v)) != json_string_length(v))
    return "model must not contain a null byte";
  v = setting(body, "n");
  if (v && (!json_is_integer(v) || json_integer_value(v) != 1))
    return "only n = 1 is supported";
  v = setting(body, "stream");
  if (v && !json_is_boolean(v))
    return "stream must be boolean";
  v = setting(body, "max_tokens");
  if (v && (!json_is_integer(v) || json_integer_value(v) < 1))
    return "max_tokens must be a positive integer";
  v = setting(body, "max_completion_tokens");
  if (v && (!json_is_integer(v) || json_integer_value(v) < 1))
    return "max_completion_tokens must be a positive integer";
  v = setting(body, "top_k");
  if (v && (!json_is_integer(v) || json_integer_value(v) < -1 ||
            json_integer_value(v) > UINT32_MAX))
    return "top_k must be an integer from -1 to 4294967295";
  if (!number_in(setting(body, "temperature"), 0, FLT_MAX))
    return "temperature must be a nonnegative finite float";
  if (!number_in(setting(body, "top_p"), 0, 1) ||
      !number_in(setting(body, "min_p"), 0, 1))
    return "top_p and min_p must be numbers in [0, 1]";
  if (!number_in(setting(body, "presence_penalty"), -FLT_MAX, FLT_MAX))
    return "presence_penalty must be a finite float";
  if (!number_in(setting(body, "repetition_penalty"), 1, FLT_MAX))
    return "repetition_penalty must be a finite float of at least 1";
  v = setting(body, "seed");
  if (v && !json_is_integer(v))
    return "seed must be an integer";

  v = setting(body, "stop");
  if (v && !valid_stop(v)) {
    if (!json_is_array(v) || json_array_size(v) > QC_MAX_STOPS)
      return "stop must be a nonempty string or up to four nonempty strings";
    for (size_t i = 0; i < json_array_size(v); ++i)
      if (!valid_stop(json_array_get(v, i)))
        return "stop strings must be nonempty and contain no null bytes";
  }
  return NULL;
}

static int is(const json_t *v, const char *text) {
  return json_string_length(v) == strlen(text) && json_is_string(v) &&
         !memcmp(json_string_value(v), text, strlen(text));
}

const char *qc_form_error(const json_t *body, const char **param) {
  const json_t *v = setting(body, *param = "response_format");
  if (v && !is(json_object_get(v, "type"), "text"))
    return "response_format can only be {\"type\": \"text\"}: "
           "this server cannot hold a reply to JSON or to a schema yet";
  v = setting(body, *param = "tool_choice");
  if (v && !is(v, "auto") && !is(v, "none"))
    return "tool_choice can only be \"auto\" or \"none\": "
           "this server cannot force a tool call yet";
  return NULL;
}

uint32_t qc_completion_limit(const json_t *body, uint32_t capacity,
                             uint32_t prompt) {
  // The engine can predict an extra ID without feeding it back. HTTP counts
  // every generated ID in usage.total_tokens, including the last one.
  if (prompt >= capacity)
    return 0;
  uint32_t room = capacity - prompt;
  const json_t *v = setting(body, "max_completion_tokens");
  if (!v)
    v = setting(body, "max_tokens");
  json_int_t limit = json_integer_value(v);
  return limit > 0 && (uint64_t)limit < room ? (uint32_t)limit : room;
}

static uint32_t advance(const qc_pattern *p, uint32_t n, char byte) {
  while (n && p->text[n] != byte)
    n = p->prefix[n - 1];
  return n + (p->text[n] == byte);
}

void qc_stops_free(qc_stops *s) {
  for (uint32_t i = 0; i < s->count; ++i)
    free(s->patterns[i].prefix);
  *s = (qc_stops){0};
}

int qc_stops_init(qc_stops *s, const json_t *stop) {
  *s = (qc_stops){0};
  size_t count = json_is_string(stop) ? 1 : json_array_size(stop);
  if (count > QC_MAX_STOPS)
    return -1;
  for (size_t i = 0; i < count; ++i) {
    const json_t *v = json_is_string(stop) ? stop : json_array_get(stop, i);
    qc_pattern *p = &s->patterns[s->count++];
    p->text = json_string_value(v);
    p->len = (uint32_t)json_string_length(v);
    if (!p->len || !(p->prefix = calloc(p->len, sizeof *p->prefix))) {
      qc_stops_free(s);
      return -1;
    }
    for (uint32_t j = 1; j < p->len; ++j)
      p->prefix[j] = advance(p, p->prefix[j - 1], p->text[j]);
  }
  return 0;
}

void qc_stops_flush(qc_stops *s, qc_output emit, void *context) {
  if (s->held_len)
    emit(context, s->held, s->held_len);
  s->held_len = 0;
  for (uint32_t i = 0; i < s->count; ++i)
    s->patterns[i].matched = 0;
}

void qc_stops_push(qc_stops *s, const char *text, size_t len,
                   qc_output emit, void *context) {
  if (s->sequence || !len)
    return;
  if (!s->count) {
    emit(context, text, len);
    return;
  }
  // Advance all patterns together. Stop at the first complete match,
  // choosing the earliest start when two matches end at the same byte.
  size_t used = 0;
  uint32_t hold = 0;
  const qc_pattern *hit = NULL;
  const char *prefix = NULL;
  while (used < len && !hit) {
    hold = 0;
    for (uint32_t i = 0; i < s->count; ++i) {
      qc_pattern *p = &s->patterns[i];
      p->matched = advance(p, p->matched, text[used]);
      if (p->matched == p->len && (!hit || p->len > hit->len))
        hit = p;
      if (p->matched > hold) {
        hold = p->matched;
        prefix = p->text;
      }
    }
    ++used;
  }
  // The pending suffix is identical to a pattern prefix. Borrow those
  // bytes from the request instead of copying or rescanning a growing
  // buffer. The parser supplies whole UTF-8 characters per call.
  size_t release = s->held_len + used - (hit ? hit->len : hold);
  if (release && s->held_len)
    emit(context, s->held, release < s->held_len ? release : s->held_len);
  if (release > s->held_len)
    emit(context, text, release - s->held_len);
  s->sequence = hit ? hit->text : NULL;
  s->held = prefix;
  s->held_len = hit ? 0 : hold;
}
