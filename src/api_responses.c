#include "api_responses.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Starts the encrypted_content this server writes. The field is meant for
// text only the server can read. This server runs on the user's own machine and
// holds no key, so the reasoning follows as it is.
#define CARRIED "quench-reasoning:"
#define ENCRYPTED "reasoning.encrypted_content"

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

static int is(const json_t *v, const char *text) {
  const char *s = json_string_value(v);
  return s && !strcmp(s, text);
}

// A field's value, or NULL when it is absent or null.
static json_t *field(const json_t *object, const char *key) {
  json_t *v = json_object_get(object, key);
  return json_is_null(v) ? NULL : v;
}

static int put(qc_buf *b, const json_t *string) {
  return qc_buf_put(b, json_string_value(string), json_string_length(string));
}

// ---- Tools ----------------------------------------------------------------

// Chat formats know one flat list of functions. A function of a namespace is
// shown to the model as NAMESPACE__NAME. NULL when out of memory.
static json_t *flat_name(const char *space, const char *name) {
  size_t n = strlen(space);
  return json_sprintf("%s%s%s", space, n && space[n - 1] == '_' ? "" : "__", name);
}

// about: the namespace's description, which goes before that of its first function.
static int add_function(const json_t *tool, const char *space, const char *about, json_t *out,
                        json_t *names, const char *where, char *error, size_t size) {
  const char *name = json_string_value(field(tool, "name"));
  json_t *description = field(tool, "description"), *parameters = field(tool, "parameters");
  json_t *strict = field(tool, "strict");
  if (!name || !*name)
    return fail(error, size, "%s.name must be a string", where);
  if ((description && !json_is_string(description)) || (parameters && !json_is_object(parameters)))
    return fail(error, size, "%s needs a string as description and an object as parameters", where);
  if (strict && !json_is_boolean(strict))
    return fail(error, size, "%s.strict must be boolean", where);
  json_t *shown = space ? flat_name(space, name) : json_string(name);
  const char *key = json_string_value(shown);
  if (key && json_object_get(names, key)) {
    fail(error, size, "%s: tools has more than one function \"%s\"", where, key);
    json_decref(shown);
    return -1;
  }
  json_t *text = about && *about
                     ? json_sprintf("%s%s%s", about, description ? "\n\n" : "",
                                    description ? json_string_value(description) : "")
                     : json_incref(description);
  json_t *function = json_pack("{s:O,s:o*,s:o,s:O*}", "name", shown, "description", text,
                               "parameters",
                               parameters ? json_incref(parameters)
                                          : json_pack("{s:s,s:{}}", "type", "object", "properties"),
                               "strict", strict);
  int status = !key || !function ||
               json_object_set_new(names, key, json_pack("{s:s*,s:s}", "namespace", space, "name", name)) ||
               json_array_append_new(out, json_pack("{s:s,s:O}", "type", "function", "function", function));
  json_decref(function);
  json_decref(shown);
  return status ? fail(error, size, "out of memory") : 0;
}

static int read_tools(const json_t *in, json_t *chat, json_t *names, char *error, size_t size) {
  const json_t *tools = field(in, "tools"), *tool, *inner;
  json_t *out = json_array();
  size_t i, k;
  char where[96];
  if (tools && !json_is_array(tools)) {
    json_decref(out);
    return fail(error, size, "tools must be an array");
  }
  int status = 0;
  json_array_foreach(tools, i, tool) {
    const char *type = json_string_value(field(tool, "type"));
    snprintf(where, sizeof where, "tools[%zu]", i);
    if (type && !strcmp(type, "function")) {
      status = add_function(tool, NULL, NULL, out, names, where, error, size);
    } else if (type && !strcmp(type, "namespace")) {
      const char *space = json_string_value(field(tool, "name"));
      const char *about = json_string_value(field(tool, "description"));
      const json_t *list = field(tool, "tools");
      if (!space || !*space || !json_is_array(list))
        status = fail(error, size, "%s needs a name and an array of tools", where);
      json_array_foreach(list, k, inner) {
        if (status)
          break;
        snprintf(where, sizeof where, "tools[%zu].tools[%zu]", i, k);
        status = is(field(inner, "type"), "function")
                     ? add_function(inner, space, k ? NULL : about, out, names, where, error, size)
                     : fail(error, size, "%s.type must be \"function\"", where);
      }
    } else if (!type || strncmp(type, "web_search", 10)) {
      status = fail(error, size,
                    "%s: tools of type \"%.64s\" are not supported, only \"function\" and "
                    "\"namespace\"", where, type ? type : "");
    }
    // Codex always offers its provider's web search. The model isn't shown it,
    // so it never asks for one.
    if (status) {
      json_decref(out);
      return -1;
    }
  }
  if (json_array_size(out))
    return json_object_set_new(chat, "tools", out) ? fail(error, size, "out of memory") : 0;
  json_decref(out);
  return 0;
}

static int read_choice(const json_t *in, json_t *chat, char *error, size_t size) {
  json_t *choice = field(in, "tool_choice"), *name = field(choice, "name"), *out = NULL;
  if (!choice)
    return 0;
  if (json_is_string(choice)) {
    out = json_incref(choice); // the chat path checks which
  } else if (is(field(choice, "type"), "function") && json_is_string(name)) {
    const char *space = json_string_value(field(choice, "namespace"));
    out = json_pack("{s:s,s:{s:o}}", "type", "function", "function", "name",
                    space ? flat_name(space, json_string_value(name)) : json_incref(name));
  } else {
    return fail(error, size,
                "tool_choice must be \"none\", \"auto\", \"required\" or "
                "{\"type\": \"function\", \"name\": …}");
  }
  return json_object_set_new(chat, "tool_choice", out) ? fail(error, size, "out of memory") : 0;
}

// ---- Input ----------------------------------------------------------------

// The assistant's items of one turn become one chat message: reasoning, then
// text, then tool calls. An item that can't follow in that order starts the
// next message.
typedef struct {
  json_t *messages, *turn;
  json_t *images; // from the tool results since the last other item, or NULL
  int started;    // a user or assistant item came: later instructions keep their place
} history;

static json_t *assistant(history *h, const char *key) {
  int calls = json_object_get(h->turn, "tool_calls") != NULL;
  int text = json_string_length(json_object_get(h->turn, "content")) > 0;
  int adds_call = !strcmp(key, "tool_calls"), adds_text = !strcmp(key, "content");
  if (!h->turn || (calls && !adds_call) || (text && !adds_call && !adds_text)) {
    h->turn = json_pack("{s:s,s:s}", "role", "assistant", "content", "");
    if (!h->turn || json_array_append_new(h->messages, h->turn))
      h->turn = NULL;
  }
  h->started = 1;
  return h->turn;
}

// Adds text to a string of message, after a separator if it has some already.
static int extend(json_t *message, const char *key, const char *between, const char *text,
                  size_t len) {
  json_t *old = json_object_get(message, key);
  qc_buf b = {0};
  int status = !message || (json_string_length(old) && (put(&b, old) || qc_buf_puts(&b, between))) ||
               qc_buf_put(&b, text, len) || qc_buf_put(&b, "", 1) ||
               json_object_set_new(message, key, json_stringn(b.data, b.len - 1));
  qc_buf_free(&b);
  return status;
}

// Collects the text of content, a string or an array of parts of one of the
// given types (the second may be NULL).
static int read_text(const json_t *content, const char *one, const char *other, const char *between,
                     qc_buf *out, const char *where, char *error, size_t size) {
  size_t i;
  const json_t *part;
  if (json_is_string(content))
    return put(out, content) || qc_buf_put(out, "", 0) ? fail(error, size, "out of memory") : 0;
  if (!json_is_array(content))
    return fail(error, size, "%s must be a string or an array", where);
  json_array_foreach(content, i, part) {
    const char *type = json_string_value(field(part, "type"));
    const json_t *text = field(part, type && !strcmp(type, "refusal") ? "refusal" : "text");
    if (!type || (strcmp(type, one) && (!other || strcmp(type, other))))
      return fail(error, size, "%s[%zu]: content of type \"%.64s\" is not supported here", where, i,
                  type ? type : "");
    if (!json_is_string(text))
      return fail(error, size, "%s[%zu] needs a text", where, i);
    if ((i && qc_buf_puts(out, between)) || put(out, text))
      return fail(error, size, "out of memory");
  }
  return 0;
}

static json_t *image_part(const json_t *part) {
  json_t *url = field(part, "image_url");
  return json_is_string(url)
             ? json_pack("{s:s,s:{s:O}}", "type", "image_url", "image_url", "url", url)
             : NULL;
}

static int read_user(const json_t *content, history *h, const char *where, char *error,
                     size_t size) {
  json_t *parts;
  const json_t *part;
  size_t i;
  if (json_is_string(content)) {
    parts = json_incref((json_t *)content);
  } else if (json_is_array(content) && json_array_size(content)) {
    parts = json_array();
    json_array_foreach(content, i, part) {
      json_t *text = field(part, "text"), *made = NULL;
      const char *type = json_string_value(field(part, "type"));
      if (type && !strcmp(type, "input_text") && json_is_string(text))
        made = json_pack("{s:s,s:O}", "type", "text", "text", text);
      else if (type && !strcmp(type, "input_image"))
        made = image_part(part);
      if (!made || json_array_append_new(parts, made)) {
        json_decref(parts);
        return fail(error, size,
                    "%s[%zu] must be input_text with a text or input_image with an image_url", where,
                    i);
      }
    }
  } else {
    return fail(error, size, "%s must be a string or an array", where);
  }
  h->turn = NULL;
  h->started = 1;
  return json_array_append_new(h->messages,
                               json_pack("{s:s,s:o}", "role", "user", "content", parts))
             ? fail(error, size, "out of memory")
             : 0;
}

// Instructions at the start become one system message, and later ones keep
// their place (qc_place_system).
static int add_system(history *h, const qc_buf *text) {
  json_t *first = json_array_get(h->messages, 0);
  if (!h->started && first)
    return extend(first, "content", "\n\n", text->data ? text->data : "", text->len);
  h->turn = NULL;
  return json_array_append_new(h->messages, json_pack("{s:s,s:s%}", "role", "system", "content",
                                                      text->data ? text->data : "", text->len));
}

static int read_message(const json_t *item, history *h, const char *where, char *error,
                        size_t size) {
  const json_t *role = field(item, "role"), *content = field(item, "content");
  char at[96];
  snprintf(at, sizeof at, "%s.content", where);
  if (is(role, "user"))
    return read_user(content, h, at, error, size);
  int answer = is(role, "assistant");
  if (!answer && !is(role, "system") && !is(role, "developer"))
    return fail(error, size, "%s.role must be \"user\", \"assistant\", \"system\" or \"developer\"",
                where);
  qc_buf text = {0};
  int status = read_text(content, answer ? "output_text" : "input_text", answer ? "refusal" : NULL,
                         answer ? "" : "\n\n", &text, at, error, size);
  if (!status && (answer ? extend(assistant(h, "content"), "content", "\n\n",
                                  text.data ? text.data : "", text.len)
                         : add_system(h, &text)))
    status = fail(error, size, "out of memory");
  qc_buf_free(&text);
  return status;
}

static int read_reasoning(const json_t *item, history *h, const char *where, char *error,
                          size_t size) {
  const json_t *content = field(item, "content"), *carried = field(item, "encrypted_content");
  const char *text = json_string_value(carried);
  size_t len = json_string_length(carried), mark = strlen(CARRIED);
  qc_buf b = {0};
  int status = 0;
  if (json_array_size(content)) {
    char at[96];
    snprintf(at, sizeof at, "%s.content", where);
    status = read_text(content, "reasoning_text", "text", "\n\n", &b, at, error, size);
    text = b.data ? b.data : "";
    len = b.len;
  } else if (text && len >= mark && !memcmp(text, CARRIED, mark)) {
    text += mark;
    len -= mark;
  } else {
    return fail(error, size,
                "%s has no reasoning this server can read: %s", where,
                text ? "its encrypted_content comes from another server"
                     : "send back its content, or ask for " ENCRYPTED " in include");
  }
  if (!status && extend(assistant(h, "reasoning_content"), "reasoning_content", "\n\n", text, len))
    status = fail(error, size, "out of memory");
  qc_buf_free(&b);
  return status;
}

static int read_call(const json_t *item, history *h, const char *where, char *error, size_t size) {
  json_t *id = field(item, "call_id"), *name = field(item, "name"), *space = field(item, "namespace");
  json_t *arguments = field(item, "arguments");
  if (!json_is_string(id) || !json_is_string(name) || !json_is_string(arguments) ||
      (space && !json_is_string(space)))
    return fail(error, size, "%s needs call_id, name and arguments as strings", where);
  json_t *shown = space ? flat_name(json_string_value(space), json_string_value(name))
                        : json_incref(name);
  json_t *call = json_pack("{s:O,s:s,s:{s:o,s:O}}", "id", id, "type", "function", "function",
                           "name", shown, "arguments", arguments);
  json_t *turn = assistant(h, "tool_calls"), *calls = json_object_get(turn, "tool_calls");
  if (!calls && !json_object_set_new(turn, "tool_calls", json_array()))
    calls = json_object_get(turn, "tool_calls");
  return json_array_append_new(calls, call) ? fail(error, size, "out of memory") : 0;
}

// Chat formats take images in user turns only. Those that tools returned go
// into one after the last of the tool results.
static int show_images(history *h) {
  json_t *images = h->images;
  h->images = NULL;
  return images && json_array_append_new(h->messages, json_pack("{s:s,s:o}", "role", "user",
                                                                "content", images));
}

static int take_images(history *h, json_t *output, json_t **texts) {
  json_t *part;
  size_t i;
  *texts = json_array();
  json_array_foreach(output, i, part) {
    json_t *image = is(field(part, "type"), "input_image") ? image_part(part) : NULL;
    if (!image) { // read_text refuses an image without a URL
      json_array_append(*texts, part);
      continue;
    }
    if (!h->images)
      h->images = json_pack("[{s:s,s:s}]", "type", "text", "text", "Returned by the tool:");
    if (json_array_append_new(h->images, image) ||
        json_array_append_new(*texts, json_pack("{s:s,s:s}", "type", "input_text", "text",
                                                "(The image is in the next message.)")))
      return -1;
  }
  return 0;
}

static int read_output(const json_t *item, history *h, const char *where, char *error,
                       size_t size) {
  json_t *id = field(item, "call_id"), *output = field(item, "output"), *texts = NULL;
  char at[96];
  qc_buf text = {0};
  if (!json_is_string(id))
    return fail(error, size, "%s.call_id must be a string", where);
  snprintf(at, sizeof at, "%s.output", where);
  if (json_is_array(output) && take_images(h, output, &texts)) {
    json_decref(texts);
    return fail(error, size, "out of memory");
  }
  int status = read_text(texts ? texts : output, "input_text", "output_text", "\n", &text, at, error,
                         size);
  json_decref(texts);
  h->turn = NULL;
  h->started = 1;
  if (!status &&
      json_array_append_new(h->messages, json_pack("{s:s,s:O,s:s%}", "role", "tool", "tool_call_id",
                                                   id, "content", text.data ? text.data : "", text.len)))
    status = fail(error, size, "out of memory");
  qc_buf_free(&text);
  return status;
}

static int read_input(const json_t *in, json_t *messages, char *error, size_t size) {
  static const struct {
    const char *type;
    int (*read)(const json_t *, history *, const char *, char *, size_t);
  } kinds[] = {{"message", read_message},
               {"reasoning", read_reasoning},
               {"function_call", read_call},
               {"function_call_output", read_output}};
  const json_t *input = field(in, "input"), *rules = field(in, "instructions"), *item;
  history h = {.messages = messages};
  size_t i;
  if (rules && !json_is_string(rules))
    return fail(error, size, "instructions must be a string");
  if (json_string_length(rules) &&
      add_system(&h, &(qc_buf){.data = (char *)json_string_value(rules), .len = json_string_length(rules)}))
    return fail(error, size, "out of memory");
  if (json_is_string(input))
    return read_user(input, &h, "input", error, size);
  if (!json_array_size(input))
    return fail(error, size, "input must be a string or an array of items");
  json_array_foreach(input, i, item) {
    const json_t *given = field(item, "type");
    const char *type = given ? json_string_value(given) : field(item, "role") ? "message" : NULL;
    char where[48];
    size_t k = 0;
    snprintf(where, sizeof where, "input[%zu]", i);
    while (k < sizeof kinds / sizeof *kinds && (!type || strcmp(type, kinds[k].type)))
      ++k;
    if (k == sizeof kinds / sizeof *kinds)
      return fail(error, size, "%s: items of type \"%.64s\" are not supported", where, type ? type : "");
    int status = strcmp(kinds[k].type, "function_call_output") && show_images(&h)
                     ? fail(error, size, "out of memory")
                     : kinds[k].read(item, &h, where, error, size);
    if (status) {
      json_decref(h.images);
      return -1;
    }
  }
  return show_images(&h) ? fail(error, size, "out of memory") : 0;
}

// ---- The other fields -----------------------------------------------------

static int read_text_options(const json_t *in, json_t *chat, char *error, size_t size) {
  json_t *text = field(in, "text"), *format = field(text, "format"), *out;
  json_t *verbosity = field(text, "verbosity");
  if (text && !json_is_object(text))
    return fail(error, size, "text must be an object");
  if (verbosity && !is(verbosity, "medium"))
    return fail(error, size, "text.verbosity is not supported: ask for the length in the instructions");
  if (!format)
    return 0;
  if (is(field(format, "type"), "json_schema"))
    out = json_pack("{s:s,s:{s:O*,s:O*,s:O*}}", "type", "json_schema", "json_schema", "name",
                    field(format, "name"), "schema", field(format, "schema"), "strict",
                    field(format, "strict"));
  else if (is(field(format, "type"), "text") || is(field(format, "type"), "json_object"))
    out = json_incref(format);
  else
    return fail(error, size, "text.format.type must be \"text\", \"json_object\" or \"json_schema\"");
  return json_object_set_new(chat, "response_format", out) ? fail(error, size, "out of memory") : 0;
}

static int read_reasoning_options(const json_t *in, json_t *chat, char *error, size_t size) {
  json_t *reasoning = field(in, "reasoning"), *effort = field(reasoning, "effort"), *v;
  const char *key;
  if (reasoning && !json_is_object(reasoning))
    return fail(error, size, "reasoning must be an object");
  json_object_foreach(reasoning, key, v) {
    // A summary may be asked for. The server writes none and returns the
    // reasoning itself. The context "all_turns" is what it always does.
    int known = !strcmp(key, "effort") || !strcmp(key, "summary") ||
                (!strcmp(key, "context") && (is(v, "auto") || is(v, "all_turns")));
    if (!known && !json_is_null(v))
      return fail(error, size, "reasoning.%.64s is not supported%s", key,
                  strcmp(key, "context") ? "" : " with this value");
  }
  if (effort && !json_is_string(effort))
    return fail(error, size, "reasoning.effort must be a string");
  return effort && json_object_set(chat, "reasoning_effort", effort)
             ? fail(error, size, "out of memory")
             : 0;
}

static int read_include(const json_t *in, qr_request *request, char *error, size_t size) {
  const json_t *include = field(in, "include"), *one;
  size_t i;
  if (include && !json_is_array(include))
    return fail(error, size, "include must be an array");
  json_array_foreach(include, i, one) {
    if (!is(one, ENCRYPTED))
      return fail(error, size, "include[%zu]: only \"" ENCRYPTED "\" is supported", i);
    request->encrypted = 1;
  }
  return 0;
}

// Every field is followed, or changes nothing about the reply, or is refused.
static int check_fields(const json_t *in, char *error, size_t size) {
  static const char *const known[] = {
      // Read below or in the chat path.
      "model", "input", "instructions", "tools", "tool_choice", "parallel_tool_calls", "reasoning",
      "text", "include", "stream", "store", "max_output_tokens", "temperature", "top_p",
      "truncation", "quench_schema_prompt",
      // Labels and hints for a hosted service.
      "metadata", "client_metadata", "prompt_cache_key", "prompt_cache_options",
      "prompt_cache_retention", "safety_identifier", "service_tier", "stream_options", "user"};
  const char *key;
  json_t *v;
  json_object_foreach((json_t *)in, key, v) {
    size_t i = 0;
    while (i < sizeof known / sizeof *known && strcmp(key, known[i]))
      ++i;
    if (i == sizeof known / sizeof *known && !json_is_null(v) && !json_is_false(v))
      return fail(error, size, "%.64s is not supported by /v1/responses on this server", key);
  }
  if (json_is_true(json_object_get(in, "store")))
    return fail(error, size, "store must be false: this server keeps no responses");
  json_t *limit = field(in, "max_output_tokens");
  if (limit && (!json_is_integer(limit) || json_integer_value(limit) < 1))
    return fail(error, size, "max_output_tokens must be a positive integer");
  if (field(in, "truncation") && !is(field(in, "truncation"), "disabled"))
    return fail(error, size, "truncation must be \"disabled\"");
  return 0;
}

static json_t *response_object(const json_t *in) {
  static const char *const repeated[] = {"instructions", "max_output_tokens", "metadata",
                                         "parallel_tool_calls", "temperature", "text",
                                         "tool_choice", "tools", "top_p"};
  json_t *out = json_pack(
      "{s:s,s:s,s:i,s:s,s:b,s:n,s:n,s:n,s:n,s:{},s:s,s:[],s:b,s:n,s:{s:O?,s:n},s:s,s:b,s:n,"
      "s:{s:{s:s}},s:s,s:[],s:n,s:s,s:n}",
      "id", "", "object", "response", "created_at", 0, "status", "in_progress", "background", 0,
      "error", "incomplete_details", "instructions", "max_output_tokens", "metadata", "model", "",
      "output", "parallel_tool_calls", 1, "previous_response_id", "reasoning", "effort",
      field(field(in, "reasoning"), "effort"), "summary", "service_tier", "default", "store", 0,
      "temperature", "text", "format", "type", "text", "tool_choice", "auto", "tools", "top_p",
      "truncation", "disabled", "usage");
  for (size_t i = 0; out && i < sizeof repeated / sizeof *repeated; ++i)
    if (field(in, repeated[i]))
      json_object_set(out, repeated[i], field(in, repeated[i]));
  return out;
}

int qr_to_chat_request(const json_t *in, json_t **chat, qr_request *request, char *error,
                       size_t error_size) {
  static const struct {
    const char *from, *to;
  } same[] = {{"model", "model"},
              {"stream", "stream"},
              {"max_output_tokens", "max_completion_tokens"},
              {"temperature", "temperature"},
              {"top_p", "top_p"},
              {"parallel_tool_calls", "parallel_tool_calls"},
              {"quench_schema_prompt", "quench_schema_prompt"},
              {"user", "user"}};
  *request = (qr_request){.echo = response_object(in), .names = json_object()};
  *chat = json_pack("{s:[]}", "messages");
  int status = !*chat || !request->echo || !request->names ? fail(error, error_size, "out of memory") : 0;
  for (size_t i = 0; !status && i < sizeof same / sizeof *same; ++i)
    if (field(in, same[i].from) && json_object_set(*chat, same[i].to, field(in, same[i].from)))
      status = fail(error, error_size, "out of memory");
  if (status || check_fields(in, error, error_size) ||
      read_input(in, json_object_get(*chat, "messages"), error, error_size) ||
      read_tools(in, *chat, request->names, error, error_size) ||
      read_choice(in, *chat, error, error_size) || read_text_options(in, *chat, error, error_size) ||
      read_reasoning_options(in, *chat, error, error_size) ||
      read_include(in, request, error, error_size)) {
    json_decref(*chat);
    *chat = NULL;
    qr_request_free(request);
    return -1;
  }
  return 0;
}

void qr_request_free(qr_request *request) {
  json_decref(request->echo);
  json_decref(request->names);
  *request = (qr_request){0};
}

// ---- The reply ------------------------------------------------------------

// An item's ID: the response's, with the item's kind and place.
static json_t *new_id(const qr_reply *r, const char *kind) {
  const char *id = json_string_value(json_object_get(r->request->echo, "id")), *own = strchr(id, '_');
  return json_sprintf("%s_%s%zu", kind, own ? own + 1 : id, json_array_size(r->output));
}

// Takes event, a JSON object that starts with its type.
static int emit(qr_reply *r, json_t *event) {
  if (!event)
    return r->failed = 1;
  if (!r->emit || r->failed) {
    json_decref(event);
    return r->failed;
  }
  json_object_set_new(event, "sequence_number", json_integer(r->events++));
  char *text = json_dumps(event, JSON_COMPACT);
  qc_buf b = {0};
  r->failed = !text || qc_buf_puts(&b, "event: ") ||
              qc_buf_puts(&b, json_string_value(json_object_get(event, "type"))) ||
              qc_buf_puts(&b, "\ndata: ") || qc_buf_puts(&b, text) || qc_buf_puts(&b, "\n\n") ||
              r->emit(r->context, b.data, b.len);
  qc_buf_free(&b);
  free(text);
  json_decref(event);
  return r->failed;
}

static json_t *part(const qr_reply *r, const char *text, size_t len) {
  return r->reasoning ? json_pack("{s:s,s:s%}", "type", "reasoning_text", "text", text, len)
                      : json_pack("{s:s,s:s%,s:[],s:[]}", "type", "output_text", "text", text, len,
                                  "annotations", "logprobs");
}

// An event about the open item's only part. Takes value.
static int part_event(qr_reply *r, const char *type, const char *key, json_t *value) {
  json_t *event = json_pack("{s:s,s:O,s:I,s:i,s:o}", "type", type, "item_id",
                            json_object_get(r->item, "id"), "output_index",
                            (json_int_t)json_array_size(r->output), "content_index", 0, key, value);
  if (event && !r->reasoning && !strncmp(type, "response.output_text.", 21))
    json_object_set_new(event, "logprobs", json_array());
  return emit(r, event);
}

static int item_event(qr_reply *r, const char *type, json_t *item) {
  return emit(r, json_pack("{s:s,s:I,s:O}", "type", type, "output_index",
                           (json_int_t)json_array_size(r->output), "item", item));
}

static int close_item(qr_reply *r, const char *status) {
  if (!r->item)
    return r->failed;
  const char *text = r->text.data ? r->text.data : "";
  size_t len = r->text.len;
  part_event(r, r->reasoning ? "response.reasoning_text.done" : "response.output_text.done", "text",
             json_stringn(text, len));
  part_event(r, "response.content_part.done", "part", part(r, text, len));
  json_t *content = json_pack("[o]", part(r, text, len));
  if (json_object_set_new(r->item, "content", content) ||
      json_object_set_new(r->item, "status", json_string(status)))
    r->failed = 1;
  if (r->reasoning && r->request->encrypted) {
    qc_buf b = {0};
    if (qc_buf_puts(&b, CARRIED) || qc_buf_put(&b, text, len) ||
        json_object_set_new(r->item, "encrypted_content", json_stringn(b.data, b.len)))
      r->failed = 1;
    qc_buf_free(&b);
  }
  item_event(r, "response.output_item.done", r->item);
  if (json_array_append_new(r->output, r->item))
    r->failed = 1;
  r->item = NULL;
  r->text.len = 0;
  return r->failed;
}

// The response object as it stands. Its output is the finished items.
static json_t *response(const qr_reply *r, const char *status) {
  json_t *out = json_copy(r->request->echo);
  if (json_object_set_new(out, "status", json_string(status)) ||
      json_object_set(out, "output", r->output)) {
    json_decref(out);
    return NULL;
  }
  return out;
}

int qr_start(qr_reply *r, const qr_request *request, const char *id, const char *model,
             long created, qr_emit emit_fn, void *context) {
  *r = (qr_reply){.request = request, .emit = emit_fn, .context = context, .output = json_array()};
  if (!r->output || json_object_set_new(request->echo, "id", json_string(id)) ||
      json_object_set_new(request->echo, "model", json_string(model)) ||
      json_object_set_new(request->echo, "created_at", json_integer(created)))
    return r->failed = 1;
  if (!r->emit)
    return 0;
  emit(r, json_pack("{s:s,s:o}", "type", "response.created", "response", response(r, "in_progress")));
  return emit(r, json_pack("{s:s,s:o}", "type", "response.in_progress", "response",
                           response(r, "in_progress")));
}

int qr_push(qr_reply *r, int reasoning, const char *text, size_t len) {
  if (!len || r->failed)
    return r->failed;
  if (r->item && r->reasoning != reasoning)
    close_item(r, "completed");
  if (!r->item) {
    r->reasoning = reasoning;
    r->item = reasoning ? json_pack("{s:o,s:s,s:[],s:[],s:s}", "id", new_id(r, "rs"), "type", "reasoning",
                                    "summary", "content", "status", "in_progress")
                        : json_pack("{s:o,s:s,s:s,s:[],s:s}", "id", new_id(r, "msg"), "type", "message",
                                    "role", "assistant", "content", "status", "in_progress");
    if (!r->item)
      return r->failed = 1;
    item_event(r, "response.output_item.added", r->item);
    part_event(r, "response.content_part.added", "part", part(r, "", 0));
  }
  if (qc_buf_put(&r->text, text, len))
    return r->failed = 1;
  return part_event(r, reasoning ? "response.reasoning_text.delta" : "response.output_text.delta",
                    "delta", json_stringn(text, len));
}

int qr_push_call(qr_reply *r, const char *call_id, const char *name, const char *arguments) {
  close_item(r, "completed");
  const json_t *known = json_object_get(r->request->names, name);
  const char *given = json_string_value(json_object_get(known, "name"));
  json_t *item = json_pack("{s:o,s:s,s:s,s:s,s:s*,s:s,s:s}", "id", new_id(r, "fc"), "type",
                           "function_call", "call_id", call_id, "name", given ? given : name,
                           "namespace", json_string_value(json_object_get(known, "namespace")),
                           "arguments", "", "status", "in_progress");
  json_int_t index = (json_int_t)json_array_size(r->output);
  if (!item)
    return r->failed = 1;
  item_event(r, "response.output_item.added", item);
  static const char *const steps[][2] = {{"response.function_call_arguments.delta", "delta"},
                                         {"response.function_call_arguments.done", "arguments"}};
  for (int i = 0; i < 2; ++i)
    emit(r, json_pack("{s:s,s:O,s:I,s:s}", "type", steps[i][0], "item_id",
                      json_object_get(item, "id"), "output_index", index, steps[i][1], arguments));
  if (json_object_set_new(item, "arguments", json_string(arguments)) ||
      json_object_set_new(item, "status", json_string("completed")))
    r->failed = 1;
  item_event(r, "response.output_item.done", item);
  if (json_array_append_new(r->output, item))
    r->failed = 1;
  return r->failed;
}

json_t *qr_finish(qr_reply *r, const char *finish, const json_t *usage) {
  int cut = !strcmp(finish, "length");
  const char *status = cut ? "incomplete" : "completed";
  close_item(r, status);
  json_t *out = response(r, status);
  if (!out)
    return NULL;
  if (cut)
    json_object_set_new(out, "incomplete_details", json_pack("{s:s}", "reason", "max_output_tokens"));
  json_object_set_new(
      out, "usage",
      json_pack("{s:O,s:{s:O},s:O,s:{s:O},s:O}", "input_tokens", json_object_get(usage, "prompt_tokens"),
                "input_tokens_details", "cached_tokens",
                json_object_get(json_object_get(usage, "prompt_tokens_details"), "cached_tokens"),
                "output_tokens", json_object_get(usage, "completion_tokens"), "output_tokens_details",
                "reasoning_tokens",
                json_object_get(json_object_get(usage, "completion_tokens_details"), "reasoning_tokens"),
                "total_tokens", json_object_get(usage, "total_tokens")));
  emit(r, json_pack("{s:s,s:O}", "type", cut ? "response.incomplete" : "response.completed",
                    "response", out));
  return out;
}

int qr_fail(qr_reply *r, const char *code, const char *message) {
  json_t *out = response(r, "failed");
  json_object_set_new(out, "error", json_pack("{s:s,s:s}", "code", code ? code : "server_error",
                                              "message", message));
  r->failed = 0;
  return emit(r, json_pack("{s:s,s:o}", "type", "response.failed", "response", out));
}

void qr_reply_free(qr_reply *r) {
  json_decref(r->output);
  json_decref(r->item);
  qc_buf_free(&r->text);
  *r = (qr_reply){0};
}
