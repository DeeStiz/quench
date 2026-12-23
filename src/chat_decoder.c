// Chat for the families on the shared decoder (src/decoder.c). The prompt comes
// from the checkpoint's own template (src/chat_template.h), and what the replies
// need to be read is taken from the checkpoint too: the IDs that end one, and
// whether a prompt already opens <think>.
#include "chat_internal.h"
#include "chat_template.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  qc_template *template;
  uint32_t stops[3], stop_count;
  bool opens_thinking; // prompts end inside <think>
} decoder_chat;

static void add_stop(decoder_chat *c, int64_t id, uint32_t vocab) {
  if (id < 0 || id >= vocab || c->stop_count == sizeof c->stops / sizeof *c->stops)
    return;
  for (uint32_t i = 0; i < c->stop_count; ++i)
    if (c->stops[i] == (uint32_t)id)
      return;
  c->stops[c->stop_count++] = (uint32_t)id;
}

static void read_stops(decoder_chat *c, const qt_tokenizer *t) {
  static const char *const files[] = {"generation_config.json", "config.json"};
  static const char *const names[] = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>"};
  for (size_t f = 0; f < sizeof files / sizeof *files; ++f) {
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/%s", qt_directory(t), files[f]);
    json_t *config = n > 0 && (size_t)n < sizeof path ? json_load_file(path, 0, NULL) : NULL;
    const json_t *eos = json_object_get(config, "eos_token_id");
    if (json_is_integer(eos))
      add_stop(c, json_integer_value(eos), qt_vocab(t));
    for (size_t i = 0; i < json_array_size(eos); ++i)
      if (json_is_integer(json_array_get(eos, i)))
        add_stop(c, json_integer_value(json_array_get(eos, i)), qt_vocab(t));
    json_decref(config);
  }
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
    add_stop(c, qt_special(t, names[i]), qt_vocab(t));
}

static int render_with(const decoder_chat *c, const qt_tokenizer *t, const json_t *messages,
                       const json_t *tools, bool thinking, bool generation_prompt, qt_ids *ids,
                       qc_buf *text, char *error, size_t size) {
  json_t *variables = json_pack("{s:b}", "enable_thinking", thinking);
  if (!variables)
    return qc_fail(error, size, "out of memory");
  qc_template_input in = {.messages = messages, .tools = tools, .variables = variables,
                          .generation_prompt = generation_prompt, .now = time(NULL)};
  int status = qc_template_render(c->template, t, &in, ids, text, error, size);
  json_decref(variables);
  return status;
}

// Renders a short question, which also shows that the template works at all.
static int probe(decoder_chat *c, const qt_tokenizer *t, char *error, size_t size) {
  json_t *messages = json_pack("[{s:s,s:s}]", "role", "user", "content", "Hi");
  qt_ids ids = {0};
  int status = messages ? render_with(c, t, messages, NULL, true, true, &ids, NULL, error, size)
                        : qc_fail(error, size, "out of memory");
  uint32_t open = qc_special_id(t, "<think>"), close = qc_special_id(t, "</think>");
  for (size_t i = 0; !status && i < ids.count; ++i)
    if (ids.ids[i] == open || ids.ids[i] == close)
      c->opens_thinking = ids.ids[i] == open;
  qt_ids_free(&ids);
  json_decref(messages);
  return status;
}

static void close_chat(void *p) {
  decoder_chat *c = p;
  if (c)
    qc_template_free(c->template);
  free(c);
}

// What the directory says about its chats, read on first use. NULL with the
// reason in error.
static const decoder_chat *chat_of(const qt_tokenizer *t, char *error, size_t size) {
  static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&lock);
  qt_extra *kept = qt_chat_extra(t);
  if (!kept->value) {
    decoder_chat *c = calloc(1, sizeof *c);
    if (!c)
      qc_fail(error, size, "out of memory");
    else if ((c->template = qc_template_open(qt_directory(t), error, size)) &&
             !probe(c, t, error, size)) {
      read_stops(c, t);
      *kept = (qt_extra){c, close_chat};
      c = NULL;
    }
    close_chat(c);
  }
  const decoder_chat *c = kept->value;
  pthread_mutex_unlock(&lock);
  return c;
}

static int prepare(const qt_tokenizer *t, char *error, size_t size) {
  return chat_of(t, error, size) ? 0 : -1;
}

// The templates know thinking only as on or off.
static int effort_of(int enable_thinking, const char *effort, int *out, char *error, size_t size) {
  static const struct {
    const char *name;
    int value;
  } levels[] = {{"none", QC_EFFORT_OFF},     {"off", QC_EFFORT_OFF},
                {"minimal", QC_EFFORT_LOW},  {"low", QC_EFFORT_LOW},
                {"medium", QC_EFFORT_MEDIUM}, {"high", QC_EFFORT_HIGH},
                {"xhigh", QC_EFFORT_XHIGH}};
  int level = -1;
  for (size_t i = 0; effort && i < sizeof levels / sizeof *levels; ++i)
    if (!strcmp(effort, levels[i].name))
      level = levels[i].value;
  if (effort && level < 0)
    return qc_fail(error, size,
                   "unsupported reasoning_effort value: '%s', expected one of xhigh, high, "
                   "medium, low, off",
                   effort);
  if (effort && enable_thinking >= 0 && (enable_thinking != 0) != (level != QC_EFFORT_OFF))
    return qc_fail(error, size,
                   "conflicting thinking settings: enable_thinking=%s reasoning_effort=%s",
                   enable_thinking ? "True" : "False", effort);
  *out = effort ? level : enable_thinking ? QC_EFFORT_HIGH : QC_EFFORT_OFF;
  return 0;
}

static uint32_t stop_ids(const qt_tokenizer *t, uint32_t stops[3]) {
  char why[256];
  const decoder_chat *c = chat_of(t, why, sizeof why);
  if (c)
    memcpy(stops, c->stops, sizeof c->stops);
  return c ? c->stop_count : 0;
}

static uint32_t reasoning_close_id(const qt_tokenizer *t) { return qc_special_id(t, "</think>"); }

static int render(const qt_tokenizer *t, qc_segments *s, const json_t *messages,
                  const json_t *tools, const qc_options *o, qt_ids *ids, qc_buf *text) {
  const decoder_chat *c = chat_of(t, s->error, s->error_size);
  s->failed = !c || render_with(c, t, messages, tools, o->effort != QC_EFFORT_OFF,
                                o->generation_prompt, ids, text, s->error, s->error_size);
  return s->failed ? -1 : 0;
}

int qc_decoder_opens_thinking(const qt_tokenizer *t) {
  char why[256];
  const decoder_chat *c = chat_of(t, why, sizeof why);
  return c && c->opens_thinking;
}

static void parser_init(qc_parser *p, const qt_tokenizer *t, int in_reasoning) {
  char why[256];
  const decoder_chat *c = chat_of(t, why, sizeof why);
  qc_parser_init_xml(p, t, in_reasoning && c && c->opens_thinking, "<|endoftext|>");
  p->im_end = c && c->stop_count ? c->stops[0] : UINT32_MAX;
}

static bool is_stop(const qc_parser *p, uint32_t id) {
  uint32_t stops[3], n = stop_ids(p->t, stops);
  for (uint32_t i = 0; i < n; ++i)
    if (stops[i] == id)
      return true;
  return false;
}

// These models may open <think> themselves.
static int parser_push(qc_parser *p, uint32_t id) {
  if (is_stop(p, id))
    return 1;
  if (id == p->think_open && p->state == QC_CONTENT) {
    qc_parser_flush(p, 1);
    p->state = QC_REASONING;
    return 0;
  }
  return qc_parser_push_default(p, id);
}

// {"name": ..., "arguments": {...}}
static int read_call(qc_parser *p) {
  json_t *call = json_loadb(p->call.data ? p->call.data : "", p->call.len, 0, NULL);
  const char *name = json_string_value(json_object_get(call, "name"));
  json_t *given = json_object_get(call, "arguments"), *parsed = NULL;
  const json_t *arguments = given;
  if (json_is_string(given))
    arguments = parsed = json_loads(json_string_value(given), 0, NULL);
  qc_buf text = {0};
  int status = !name || !*name || (given && !json_is_object(arguments)) ||
               (arguments ? qc_dumps(arguments, &text) : qc_buf_puts(&text, "{}"));
  if (!status) {
    if (p->sink.tool_call)
      p->sink.tool_call(p->sink.context, name, text.data);
    ++p->calls;
  }
  qc_buf_free(&text);
  json_decref(parsed);
  json_decref(call);
  return status ? -1 : 0;
}

// ---- Llama ------------------------------------------------------------------
// A Llama 3 call is a reply of nothing but JSON, {"name": ..., "parameters":
// {...}}, several with ; between them, and maybe <|python_tag|> in front. So a
// reply to a request with tools is held back while it may be one.

static void llama_parser_init(qc_parser *p, const qt_tokenizer *t, int in_reasoning) {
  parser_init(p, t, in_reasoning);
  p->call_open = qc_special_id(t, "<|python_tag|>");
  p->call_close = UINT32_MAX;
}

static int llama_parser_push(qc_parser *p, uint32_t id) {
  if (is_stop(p, id))
    return 1;
  bool tools = json_array_size(p->tools) > 0;
  if (id == p->call_open) {
    if (tools && p->state == QC_CONTENT) {
      qc_parser_flush(p, 1);
      p->state = QC_CALL;
    }
    return 0;
  }
  if (tools && p->state == QC_CONTENT && !p->content_started) {
    size_t len, i = 0;
    const uint8_t *bytes = qt_bytes(p->t, id, &len);
    while (bytes && i < len && strchr(" \t\r\n", bytes[i]))
      ++i;
    p->content_started = bytes && i < len;
    if (p->content_started && bytes[i] == '{')
      p->state = QC_CALL;
  }
  return parser_push(p, id);
}

// Every object must be a call: any other JSON is the reply's text.
static int llama_calls(qc_parser *p, bool emit) {
  const char *text = p->call.data ? p->call.data : "";
  size_t at = 0, count = 0;
  int status = 0;
  while (!status) {
    while (at < p->call.len && strchr(count ? " \t\r\n;" : " \t\r\n", text[at]))
      ++at;
    if (at == p->call.len)
      break;
    json_error_t end;
    json_t *call = json_loadb(text + at, p->call.len - at, JSON_DISABLE_EOF_CHECK, &end);
    const char *name = json_string_value(json_object_get(call, "name"));
    const json_t *arguments = json_object_get(call, "parameters");
    arguments = arguments ? arguments : json_object_get(call, "arguments");
    qc_buf out = {0};
    status = !name || !*name || !json_is_object(arguments) || qc_dumps(arguments, &out);
    if (!status && emit) {
      if (p->sink.tool_call)
        p->sink.tool_call(p->sink.context, name, out.data);
      ++p->calls;
    }
    at += call ? (size_t)end.position : 0;
    ++count;
    qc_buf_free(&out);
    json_decref(call);
  }
  return status || !count ? -1 : 0;
}

static int llama_read_call(qc_parser *p) {
  return llama_calls(p, false) ? -1 : llama_calls(p, true);
}

static void llama_parser_finish(qc_parser *p) {
  if (p->state != QC_CALL)
    return;
  if (!qc_read_call(p)) {
    p->state = QC_AFTER_CALL;
    return;
  }
  qc_buf_free(&p->held);
  p->held = p->call;
  p->call = (qc_buf){0};
  p->state = QC_CONTENT;
}

const qc_chat_ops qc_llama_chat_ops = {
    .format = QD_ARCH_LLAMA,
    .prepare = prepare,
    .effort = effort_of,
    .stop_ids = stop_ids,
    .reasoning_close_id = reasoning_close_id,
    .render = render,
    .parser_init = llama_parser_init,
    .parser_push = llama_parser_push,
    .read_call = llama_read_call,
    .parser_finish = llama_parser_finish,
};

const qc_chat_ops qc_qwen3_chat_ops = {
    .format = QD_ARCH_QWEN3,
    .prepare = prepare,
    .effort = effort_of,
    .stop_ids = stop_ids,
    .reasoning_close_id = reasoning_close_id,
    .render = render,
    .parser_init = parser_init,
    .parser_push = parser_push,
    .read_call = read_call,
};
