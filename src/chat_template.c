// Finds a checkpoint's chat template and gives it messages in the form that
// transformers and the servers built on it give them.
#include "chat_template.h"
#include "chat_internal.h"
#include "gguf_model.h"
#include "jinja.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_TEMPLATE = 1 << 20 };

// Some templates fail on messages that the API allows. The next form is tried
// when one fails: a message without content (as clients send with tool calls)
// gets an empty one, which Qwen3 needs, and then the arguments of calls stay
// JSON text instead of a mapping, which DeepSeek needs.
typedef enum { AS_GIVEN, EMPTY_CONTENT, TEXT_ARGUMENTS } qc_form;

typedef struct {
  qj_template *parsed;
  bool knows_developer; // the role; otherwise it is called system
} prompt_template;

struct qc_template {
  prompt_template usual;
  prompt_template for_tools; // empty unless requests with tools have their own
  json_t *tokens;            // bos_token and the other tokens a template can name
  json_t *text;              // the usual template's source
};

static int join_path(char path[4096], const char *directory, const char *name, char *error,
                     size_t size) {
  int n = snprintf(path, 4096, "%s/%s", directory, name);
  return n < 0 || n >= 4096 ? qc_fail(error, size, "the model's path is too long") : 0;
}

// Adds the template in directory/name to found, if there is such a file.
static int read_template(json_t *found, const char *key, const char *directory, const char *name,
                         char *error, size_t size) {
  char path[4096];
  if (join_path(path, directory, name, error, size))
    return -1;
  FILE *f = fopen(path, "rb");
  if (!f)
    return errno == ENOENT || errno == ENOTDIR ? 0 : qc_fail(error, size, "cannot read %s", path);
  char *text = malloc(MAX_TEMPLATE + 1);
  size_t n = text ? fread(text, 1, MAX_TEMPLATE + 1, f) : 0;
  bool good = text && !ferror(f) && n <= MAX_TEMPLATE;
  fclose(f);
  // A JSON string is always UTF-8, so this also refuses other encodings.
  good = good && !json_object_set_new(found, key, json_stringn(text, n));
  free(text);
  return good ? 0 : qc_fail(error, size, "%s isn't UTF-8 text of at most 1 MiB", path);
}

// {"default": ..., "tool_use": ...}. Files replace the ones in the config.
static json_t *find_templates(const char *directory, const json_t *config, char *error,
                              size_t size) {
  json_t *found = json_object();
  if (!found || read_template(found, "default", directory, "chat_template.jinja", error, size) ||
      read_template(found, "tool_use", directory, "additional_chat_templates/tool_use.jinja",
                    error, size)) {
    json_decref(found);
    return NULL;
  }
  json_t *listed = json_object_get(config, "chat_template"), *one;
  if (!json_object_size(found) && json_is_string(listed))
    json_object_set(found, "default", listed);
  else if (!json_object_size(found)) {
    size_t i;
    json_array_foreach(listed, i, one) {
      const char *name = json_string_value(json_object_get(one, "name"));
      json_t *text = json_object_get(one, "template");
      if (name && json_is_string(text))
        json_object_set(found, name, text);
    }
  }
  if (!json_object_get(found, "default")) {
    qc_fail(error, size, "%s has no chat template (chat_template.jinja, or chat_template in "
            "tokenizer_config.json)", directory);
    json_decref(found);
    return NULL;
  }
  return found;
}

static prompt_template parse(const json_t *source, char *error, size_t size) {
  char why[400];
  const char *text = json_string_value(source);
  prompt_template t = {qj_parse(text, json_string_length(source), why, sizeof why),
                       strstr(text, "'developer'") || strstr(text, "\"developer\"")};
  if (!t.parsed)
    qc_fail(error, size, "cannot use this model's chat template: %s", why);
  return t;
}

// The names transformers gives to templates. Other tokens in the config, such
// as image_token, aren't passed on.
static json_t *named_tokens(const json_t *config) {
  static const char *const names[] = {"bos_token", "eos_token", "unk_token", "sep_token",
                                      "pad_token", "cls_token", "mask_token"};
  json_t *tokens = json_object();
  for (size_t i = 0; tokens && i < sizeof names / sizeof *names; ++i) {
    json_t *token = json_object_get(config, names[i]);
    if (json_is_object(token))
      token = json_object_get(token, "content");
    if (json_is_string(token))
      json_object_set(tokens, names[i], token);
  }
  return tokens;
}

qc_template *qc_template_open(const char *directory, char *error, size_t error_size) {
  qc_fail(error, error_size, "out of memory"); // unless something below says otherwise
  char path[4096];
  if (join_path(path, directory, "tokenizer_config.json", error, error_size))
    return NULL;
  // Without a limit, model_max_length is 1e30: too large for an integer here.
  json_t *config = qd_load_model_json(path, JSON_DECODE_INT_AS_REAL, NULL);
  if (!json_is_object(config)) {
    json_decref(config);
    qc_fail(error, error_size, "cannot parse %s", path);
    return NULL;
  }
  json_t *found = find_templates(directory, config, error, error_size);
  qc_template *p = found ? calloc(1, sizeof *p) : NULL;
  if (p) {
    json_t *usual = json_object_get(found, "default"), *tools = json_object_get(found, "tool_use");
    p->tokens = named_tokens(config);
    p->text = json_incref(usual);
    p->usual = parse(usual, error, error_size);
    if (tools)
      p->for_tools = parse(tools, error, error_size);
    if (!p->tokens || !p->usual.parsed || (tools && !p->for_tools.parsed)) {
      qc_template_free(p);
      p = NULL;
    }
  }
  json_decref(found);
  json_decref(config);
  return p;
}

void qc_template_free(qc_template *p) {
  if (!p)
    return;
  qj_free(p->usual.parsed);
  qj_free(p->for_tools.parsed);
  json_decref(p->tokens);
  json_decref(p->text);
  free(p);
}

bool qc_template_names(const qc_template *p, const char *text) {
  return strstr(json_string_value(p->text), text) != NULL;
}

// The API sends a call's arguments as JSON text, but most templates want the
// mapping.
static int set_arguments(qc_segments *s, json_t *call, qc_form form) {
  json_t *function = json_object_get(call, "function");
  function = function ? function : call;
  if (!json_is_object(function))
    return qc_seg_bad(s, "a tool call must be an object");
  const json_t *given = json_object_get(function, "arguments");
  json_t *mapping;
  if (!given || json_is_null(given) || (json_is_string(given) && !json_string_length(given)))
    mapping = json_object();
  else if (json_is_string(given))
    mapping = json_loadb(json_string_value(given), json_string_length(given), JSON_ALLOW_NUL, NULL);
  else
    mapping = json_copy((json_t *)given);
  if (!json_is_object(mapping)) {
    json_decref(mapping);
    return qc_seg_bad(s, "tool arguments must be a JSON object");
  }
  if (form < TEXT_ARGUMENTS)
    return json_object_set_new(function, "arguments", mapping);
  qc_buf b = {0};
  int status = json_string_length(given) ? 0 : qc_dumps(mapping, &b);
  if (!status && b.len)
    status = json_object_set_new(function, "arguments", json_stringn(b.data, b.len));
  qc_buf_free(&b);
  json_decref(mapping);
  return status;
}

// Clients and templates each have their own name for the reasoning.
static int set_reasoning(json_t *message) {
  static const char *const names[] = {"reasoning_content", "reasoning", "thinking"};
  json_t *reasoning = NULL;
  int status = 0;
  for (size_t i = 0; i < 3 && !reasoning; ++i)
    reasoning = json_object_get(message, names[i]);
  for (size_t i = 0; i < 3 && reasoning && !status; ++i)
    if (!json_object_get(message, names[i]))
      status = json_object_set(message, names[i], reasoning);
  return status;
}

static int prepare_message(const prompt_template *p, qc_segments *s, json_t *m, qc_form form) {
  const char *key;
  void *next;
  json_t *v;
  // As transformers does: templates handle a missing key, but print None. A
  // list of no calls would also make some templates expect a call.
  json_object_foreach_safe(m, next, key, v)
    if (json_is_null(v) || (!strcmp(key, "tool_calls") && !json_array_size(v)))
      json_object_del(m, key);
  const char *role = json_string_value(json_object_get(m, "role"));
  if (!role)
    return qc_seg_bad(s, "a message needs a role");
  if (!strcmp(role, "developer") && !p->knows_developer &&
      json_object_set_new(m, "role", json_string("system")))
    return -1;
  json_t *content = json_object_get(m, "content");
  if (!content && form >= EMPTY_CONTENT && json_object_set_new(m, "content", json_string("")))
    return -1;
  if (content && !json_is_string(content)) {
    qc_buf b = {0};
    int status = qc_content_parts(s, content, &b, 0) ||
                 json_object_set_new(m, "content", json_stringn(b.data ? b.data : "", b.len));
    qc_buf_free(&b);
    if (status)
      return -1;
  }
  json_t *calls = json_object_get(m, "tool_calls");
  if (calls) {
    calls = json_deep_copy(calls);
    if (json_object_set_new(m, "tool_calls", calls))
      return -1;
    size_t i;
    json_array_foreach(calls, i, v)
      if (set_arguments(s, v, form))
        return -1;
  }
  return set_reasoning(m);
}

// The template's variables. NULL with the reason in s if a message is wrong.
static json_t *prepare(const prompt_template *p, qc_segments *s, const qc_template_input *in,
                       qc_form form) {
  json_t *data = in->variables ? json_copy((json_t *)in->variables) : json_object();
  json_t *messages = json_array(), *m;
  int status = json_object_set_new(data, "messages", messages);
  if (!json_array_size(in->messages))
    status = qc_seg_bad(s, "messages must be a non-empty list");
  size_t i;
  json_array_foreach((json_t *)in->messages, i, m) {
    if (status)
      break;
    json_t *copy = json_is_object(m) ? json_copy(m) : NULL;
    status = !copy ? qc_seg_bad(s, "a message must be an object")
                   : json_array_append_new(messages, copy) || prepare_message(p, s, copy, form);
  }
  bool tools = json_array_size(in->tools) > 0;
  if (!status)
    status = json_object_set_new(data, "tools", tools ? json_incref((json_t *)in->tools)
                                                      : json_null());
  if (!status)
    return data;
  json_decref(data);
  if (!s->failed)
    qc_seg_bad(s, "out of memory");
  return NULL;
}

// The last form that differs from the one before it for these messages.
static qc_form last_form(const json_t *messages) {
  qc_form last = AS_GIVEN;
  size_t i;
  json_t *m;
  json_array_foreach((json_t *)messages, i, m) {
    if (json_array_size(json_object_get(m, "tool_calls")))
      return TEXT_ARGUMENTS;
    const json_t *content = json_object_get(m, "content");
    if (!content || json_is_null(content))
      last = EMPTY_CONTENT;
  }
  return last;
}

int qc_template_render(const qc_template *p, const qt_tokenizer *t, const qc_template_input *in,
                       qt_ids *ids, qc_buf *text, char *error, size_t error_size) {
  qc_segments s = {.error = error, .error_size = error_size};
  bool tools = json_array_size(in->tools) > 0;
  const prompt_template *template = tools && p->for_tools.parsed ? &p->for_tools : &p->usual;
  if (tools && !qj_mentions(template->parsed, "tools"))
    return qc_fail(error, error_size, "this model's chat template doesn't take tools");
  json_t *settings = json_copy(p->tokens);
  if (!settings || json_object_set_new(settings, "documents", json_null()) ||
      json_object_set_new(settings, "add_generation_prompt", json_boolean(in->generation_prompt))) {
    json_decref(settings);
    return qc_fail(error, error_size, "out of memory");
  }
  qj_output out = {0};
  int status = -1;
  qc_form last = last_form(in->messages);
  for (qc_form form = AS_GIVEN; status && form <= last; ++form) {
    char why[400];
    json_t *data = prepare(template, &s, in, form);
    if (!data)
      break;
    status = qj_render(template->parsed, &(qj_input){data, settings, in->now}, &out, why, sizeof why);
    // An empty content only repairs, so that reason is the better one. Most
    // templates can't take text arguments, so that reason would mislead.
    if (status && form < TEXT_ARGUMENTS)
      qc_fail(error, error_size, "chat template: %s", why);
    json_decref(data);
  }
  json_decref(settings);
  if (!status && (qt_encode_marked(t, out.text, out.from_data, out.len, ids) ||
                  (text && qc_buf_put(text, out.text, out.len))))
    status = qc_fail(error, error_size, "cannot encode the prompt");
  qj_output_free(&out);
  return status;
}
