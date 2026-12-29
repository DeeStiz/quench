// Grammars of whole replies, one per chat family. Each family writes a reply
// in its own way, and the function here must agree with the family's reader:
// everything the grammar accepts has to come out of that reader as the content
// or the calls the request asked for (tests/chat_grammar_test.py).
//
// Like every grammar they are built back to front. A stop ID is part of the
// grammar, so a reply can neither stop early nor go on once nothing else fits.
#include "chat_grammar.h"
#include "chat_internal.h"
#include "json_grammar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const char *name;
  const json_t *parameters;
  int strict;
} callable;

typedef struct {
  const qt_tokenizer *t;
  const qc_reply_format *f;
  qg_grammar *g;
  qjs_builder *json;    // writes values as JSON
  qjs_builder *special; // writes them as Gemma 4's, Muse Glimmer's or GLM's calls need them
  callable *functions;
  size_t count;
  uint32_t content; // the rule for JSON content, or QG_NONE
  uint32_t end;     // where the reply is complete: any stop ID
  // What free text must not contain: the stop IDs, and markers that the
  // family's reader acts on wherever they appear.
  uint32_t barred[QG_EXCEPT - 1], barred_count;
  char *error;
  size_t error_size;
} reply;

// ---- Pieces that the families share ------------------------------------------

static uint32_t text(reply *r, const char *s, uint32_t next) {
  return qg_text(r->g, s, strlen(s), next);
}

// One of the family's own tokens, or nothing where the tokenizer lacks it.
static uint32_t marker(reply *r, const char *name, uint32_t next) {
  uint32_t id = qc_special_id(r->t, name);
  return id == UINT32_MAX ? QG_NONE : qg_token(r->g, id, next);
}

static void bar(reply *r, const char *name) {
  if (r->barred_count < QG_EXCEPT - 1)
    r->barred[r->barred_count++] = qc_special_id(r->t, name);
}

// Free text, which ends where next goes on: at the marker name or a stop ID.
static uint32_t free_text(reply *r, const char *name, uint32_t next) {
  uint32_t except[QG_EXCEPT] = {qc_special_id(r->t, name)};
  memcpy(except + 1, r->barred, r->barred_count * sizeof *r->barred);
  return qg_free_tokens(r->g, except, 1 + r->barred_count, next);
}

// Free text, the marker name, then next.
static uint32_t through(reply *r, const char *name, uint32_t next) {
  return free_text(r, name, marker(r, name, next));
}

// Up to two new lines, as models leave them after their reasoning.
static uint32_t lines(reply *r, uint32_t next) {
  return qg_or(r->g, next, text(r, "\n", qg_or(r->g, next, text(r, "\n", next))));
}

static uint32_t refuse(reply *r, const callable *f, const char *why) {
  if (*why && !*r->error)
    snprintf(r->error, r->error_size, "function \"%.64s\": %s", f->name, why);
  return QG_NONE;
}

// The name of any function that may be called, between before and after, and
// then what body makes of that function.
static uint32_t named(reply *r, const char *before, const char *after,
                      uint32_t (*body)(reply *, const callable *)) {
  qg_word *words = calloc(r->count ? r->count : 1, sizeof *words);
  qc_buf *texts = calloc(r->count ? r->count : 1, sizeof *texts);
  uint32_t at = QG_NONE;
  size_t n = 0;
  for (; words && texts && n < r->count; ++n) {
    if (qc_buf_puts(&texts[n], before) || qc_buf_puts(&texts[n], r->functions[n].name) ||
        qc_buf_puts(&texts[n], after))
      break;
    uint32_t next = body(r, &r->functions[n]);
    if (next == QG_NONE)
      break;
    words[n] = (qg_word){texts[n].data, texts[n].len, next};
  }
  if (n && n == r->count)
    at = qg_words(r->g, words, n);
  for (size_t i = 0; texts && i < r->count; ++i)
    qc_buf_free(&texts[i]);
  free(texts);
  free(words);
  return at;
}

static uint32_t as_rule(reply *r, uint32_t start) {
  uint32_t rule = qg_rule(r->g);
  qg_define(r->g, rule, start);
  return rule;
}

// As many calls as were asked for, then the end. call is the rule for one, and
// apart says whether lines may follow it.
static uint32_t calls(reply *r, uint32_t call, int apart) {
  uint32_t end = apart ? lines(r, r->end) : r->end;
  if (r->f->one_call)
    return qg_call(r->g, call, end);
  uint32_t after = qg_loop(r->g), again = qg_call(r->g, call, after);
  qg_loop_close(r->g, after, apart ? lines(r, again) : again, end);
  return qg_call(r->g, call, after);
}

// What follows the reasoning in families whose content has no marks of its own
// and whose calls start with the ID open.
static uint32_t content_or_calls(reply *r, const char *open, uint32_t call, int apart) {
  uint32_t some = r->count ? calls(r, call, apart) : QG_NONE;
  if (r->content != QG_NONE)
    return lines(r, qg_or(r->g, qg_call(r->g, r->content, r->end), some));
  if (r->f->calls != QC_CALLS_AUTO)
    return lines(r, some);
  return free_text(r, open, qg_or(r->g, r->end, some));
}

// ---- Qwen4, Qwen3.5, LFM3, Nemotron-H and Dory2.0: calls as XML -------------------------

static uint32_t xml_arguments(reply *r, const callable *f) {
  qjs_tags tags = {"<parameter=", ">\n", "\n</parameter>", "\n", NULL, qc_decode_value_json};
  char why[300] = "";
  if (qt_format(r->t) == QT_FORMAT_NEMOTRON_H || qt_format(r->t) == QD_ARCH_DORY2)
    tags.read = qc_nemotron_decode;
  uint32_t close = text(r, "</function>\n", marker(r, "</tool_call>", QG_END));
  uint32_t at = qjs_members(r->json, f->parameters, &tags, !f->strict, close, why, sizeof why);
  return at == QG_NONE ? refuse(r, f, why) : at;
}

static uint32_t xml_reply(reply *r) {
  uint32_t call = marker(r, "<tool_call>", named(r, "\n<function=", ">\n", xml_arguments));
  uint32_t body = content_or_calls(r, "<tool_call>", as_rule(r, call), 1);
  return r->f->in_reasoning ? through(r, "</think>", body) : body;
}

// ---- Families on the shared decoder: calls as JSON -----------------------------

static uint32_t json_arguments(reply *r, const callable *f, int sorted, uint32_t next);

static uint32_t decoder_arguments(reply *r, const callable *f) {
  return json_arguments(r, f, 0, text(r, "}\n", marker(r, "</tool_call>", QG_END)));
}

// The readers of these families take <think> for the start of reasoning, also
// within content.
static void bar_thinking(reply *r) { bar(r, "<think>"); }

// Reasoning up to body, when the reply may start with it. Undoes bar_thinking.
static uint32_t after_thinking(reply *r, uint32_t body) {
  --r->barred_count;
  if (!r->f->in_reasoning)
    return body;
  uint32_t think = through(r, "</think>", body);
  return qc_decoder_opens_thinking(r->t) ? think : qg_or(r->g, body, marker(r, "<think>", think));
}

static uint32_t decoder_reply(reply *r) {
  uint32_t call = marker(r, "<tool_call>", named(r, "\n{\"name\": \"", "\", \"arguments\": ",
                                                 decoder_arguments));
  bar_thinking(r);
  return after_thinking(r, content_or_calls(r, "<tool_call>", as_rule(r, call), 1));
}

// ---- GLM ------------------------------------------------------------------------

// The reader ends a value here, even within the quotes of a JSON string.
static const char k_glm_stop[] = "</arg_value>";

static char *glm_name(const char *name) {
  return *name && !strpbrk(name, "\r\n") && !strstr(name, "</arg_key>") ? strdup(name) : NULL;
}

static uint32_t glm_arguments(reply *r, const callable *f) {
  static const qjs_tags tags = {"<arg_key>", "</arg_key><arg_value>", k_glm_stop, "",
                               glm_name, qc_decode_value_json};
  char why[300] = "";
  uint32_t at = qjs_members(r->special, f->parameters, &tags, !f->strict,
                           marker(r, "</tool_call>", QG_END), why, sizeof why);
  return at == QG_NONE ? refuse(r, f, why) : at;
}

static uint32_t glm_reply(reply *r) {
  uint32_t call = marker(r, "<tool_call>", named(r, "", "", glm_arguments));
  bar_thinking(r);
  return after_thinking(r, content_or_calls(r, "<tool_call>", as_rule(r, call), 1));
}

// ---- Llama 3 --------------------------------------------------------------------

// A call is JSON without marks, so its reader takes any reply that starts with
// "{" for one if it can. Without a schema for the content, only calls start so.

static uint32_t llama_arguments(reply *r, const callable *f) {
  return json_arguments(r, f, 0, text(r, "}", QG_END));
}

// Calls to the end of the reply, with ";" or a new line between them.
static uint32_t llama_calls(reply *r) {
  uint32_t end = lines(r, r->end);
  uint32_t call = as_rule(r, named(r, "{\"name\": \"", "\", \"parameters\": ", llama_arguments));
  if (r->f->one_call)
    return qg_call(r->g, call, end);
  uint32_t after = qg_loop(r->g), again = qg_call(r->g, call, after);
  again = qg_or(r->g, again, qg_or(r->g, text(r, " ", again), text(r, "\n", again)));
  again = qg_or(r->g, text(r, ";", again), text(r, "\n", again));
  qg_loop_close(r->g, after, again, end);
  return qg_call(r->g, call, after);
}

static uint32_t llama_reply(reply *r) {
  static const uint8_t all[][2] = {{0, 255}}, blanks[][2] = {{'\t', '\n'}, {'\r', '\r'}, {' ', ' '}};
  static const uint8_t first[][2] = {{0, 8}, {11, 12}, {14, 31}, {'!', 'z'}, {'|', 255}};
  uint32_t some = r->count ? llama_calls(r) : QG_NONE;
  uint32_t marked = marker(r, "<|python_tag|>", some), at = qg_or(r->g, some, marked);
  bar_thinking(r);
  if (r->content != QG_NONE)
    return after_thinking(r, lines(r, qg_or(r->g, qg_call(r->g, r->content, r->end), at)));
  if (r->f->calls != QC_CALLS_AUTO)
    return after_thinking(r, lines(r, at));
  // The first token may go on after its first letter, then whole tokens follow.
  uint32_t rest = qg_loop(r->g);
  qg_loop_close(r->g, rest, qg_bytes(r->g, all, 1, rest),
                free_text(r, "<|python_tag|>", qg_or(r->g, r->end, marked)));
  at = qg_or(r->g, qg_or(r->g, at, r->end), qg_bytes(r->g, first, 5, rest));
  uint32_t start = qg_loop(r->g);
  qg_loop_close(r->g, start, qg_bytes(r->g, blanks, 3, start), at);
  return after_thinking(r, start);
}

// ---- Mistral 5 -----------------------------------------------------------------

static uint32_t json_arguments(reply *r, const callable *f, int sorted, uint32_t next) {
  char why[300] = "";
  uint32_t rule = qjs_object(r->json, f->parameters, sorted, !f->strict, why, sizeof why);
  return rule == QG_NONE ? refuse(r, f, why) : qg_call(r->g, rule, next);
}

static uint32_t mistral_arguments(reply *r, const callable *f) {
  return marker(r, "[ARGS]", json_arguments(r, f, 0, QG_END));
}

static uint32_t mistral_reply(reply *r) {
  bar(r, "[TOOL_CALLS]");
  uint32_t call = marker(r, "[TOOL_CALLS]", named(r, "", "", mistral_arguments));
  uint32_t body = content_or_calls(r, "[TOOL_CALLS]", as_rule(r, call), 0);
  if (!r->f->in_reasoning && qt_format(r->t) == QD_ARCH_MISTRAL4)
    return body;
  return qg_or(r->g, body, marker(r, "[THINK]", through(r, "[/THINK]", body)));
}

// ---- Gemma 4 ---------------------------------------------------------------------

static uint32_t gemma_arguments(reply *r, const callable *f) {
  char why[300] = "";
  if (f->name[strspn(f->name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")])
    return refuse(r, f, "this model's tool calls cannot write the name");
  uint32_t rule = qjs_object(r->special, f->parameters, 1, !f->strict, why, sizeof why);
  return rule == QG_NONE ? refuse(r, f, why)
                         : qg_call(r->g, rule, marker(r, "<tool_call|>", QG_END));
}

static uint32_t gemma_reply(reply *r) {
  uint32_t call = marker(r, "<|tool_call>", named(r, "call:", "", gemma_arguments));
  uint32_t body = content_or_calls(r, "<|tool_call>", as_rule(r, call), 0);
  // With thinking off, the prompts of E2B and E4B close no empty thought. The
  // models would open one here, because the form rules out the prose they start with.
  if (!r->f->in_reasoning && qt_quirks(r->t) & QD_TOK_GEMMA_PLAIN_REPLY)
    return body;
  return qg_or(r->g, body, marker(r, "<|channel>", through(r, "<channel|>", body)));
}

// ---- Inkling-2: a reply of several messages ----------------------------------------

static uint32_t inkling_arguments(reply *r, const callable *f) {
  qc_buf name = {0};
  uint32_t at = json_arguments(r, f, 1, text(r, "}", marker(r, "<|end_message|>", QG_END)));
  if (qc_dump_string(f->name, strlen(f->name), &name))
    at = QG_NONE;
  else
    at = text(r, "{\"name\":", qg_text(r->g, name.data, name.len, text(r, ",\"args\":", at)));
  qc_buf_free(&name);
  return marker(r, "<|content_invoke_tool_json|>", at);
}

static uint32_t inkling_message(reply *r, const char *kind, uint32_t next) {
  return marker(r, "<|message_model|>", marker(r, kind, next));
}

static uint32_t inkling_reply(reply *r) {
  static const char *const starts[] = {
      "<|message_model|>",      "<|content_thinking|>",         "<|content_text|>",
      "<|content_tool_error|>", "<|content_invoke_tool_text|>", "<|content_invoke_tool_json|>"};
  for (size_t i = 0; i < sizeof starts / sizeof *starts; ++i)
    bar(r, starts[i]);
  uint32_t call = marker(r, "<|message_model|>", named(r, "", "", inkling_arguments));
  uint32_t body = r->count ? calls(r, as_rule(r, call), 0) : QG_NONE;
  if (r->content != QG_NONE) {
    uint32_t json = qg_call(r->g, r->content, marker(r, "<|end_message|>", r->end));
    body = qg_or(r->g, body, inkling_message(r, "<|content_text|>", lines(r, json)));
  }
  if (r->content != QG_NONE || r->f->calls != QC_CALLS_AUTO) {
    // At most one thought, and none with thinking off. Effort 0 is only a hint
    // to the model, which would go on in thoughts when the form rules out text.
    if (!r->f->in_reasoning)
      return body;
    uint32_t think = through(r, "<|end_message|>", body);
    return qg_or(r->g, body, inkling_message(r, "<|content_thinking|>", think));
  }
  uint32_t start = qg_loop(r->g);
  uint32_t more = through(r, "<|end_message|>", qg_or(r->g, r->end, start));
  body = qg_or(r->g, body, inkling_message(r, "<|content_text|>", more));
  uint32_t think = through(r, "<|end_message|>", start);
  qg_loop_close(r->g, start, inkling_message(r, "<|content_thinking|>", think), body);
  return start;
}

// ---- Muse Glimmer: a reply of several messages, each with an addressee -----------

// The reader ends a value here, even within the quotes of a JSON string.
static const char k_glimmer_stop[] = "</atem:parameter>";

// Names in tags are written as buf_put_esc_attr in src/chat_muse_glimmer.c does.
static char *glimmer_name(const char *name) {
  static const char *const escapes[] = {"&&amp;", "\"&quot;", "'&#39;", "<&lt;", ">&gt;"};
  qc_buf out = {0};
  int status = !*name;
  for (; *name && !status; ++name) {
    size_t k = 0;
    while (k < 5 && *escapes[k] != *name)
      ++k;
    status = (unsigned char)*name < 0x20 ||
             (k < 5 ? qc_buf_puts(&out, escapes[k] + 1) : qc_buf_put(&out, name, 1));
  }
  if (status || qc_buf_put(&out, "", 1)) {
    qc_buf_free(&out);
    return NULL;
  }
  return out.data;
}

// The next message of the same reply.
static uint32_t glimmer_next(reply *r, uint32_t next) {
  return marker(r, "<|start|>", text(r, "assistant", next));
}

static uint32_t glimmer_arguments(reply *r, const callable *f) {
  static const qjs_tags tags = {"<atem:parameter name=\"", "\">", k_glimmer_stop, "\n",
                               glimmer_name, qc_decode_value_json};
  static const char *const taken[] = {"self", "user", "commentary"};
  char why[300] = "";
  for (int i = 0; i < 3; ++i)
    if (!strcmp(f->name, taken[i]))
      return refuse(r, f, "this model's tool calls cannot write the name");
  uint32_t at = text(r, "</atem:invoke>\n</atem:function_calls>", QG_END);
  at = qjs_members(r->special, f->parameters, &tags, !f->strict, at, why, sizeof why);
  if (at == QG_NONE)
    return refuse(r, f, why);
  char *name = glimmer_name(f->name);
  if (!name)
    return QG_NONE;
  at = text(r, name, text(r, "\">\n", at));
  free(name);
  return marker(r, "<|message|>", text(r, "<atem:function_calls>\n<atem:invoke name=\"", at));
}

static uint32_t glimmer_reply(reply *r) {
  qg_grammar *g = r->g;
  uint32_t call = as_rule(r, named(r, " to=", "", glimmer_arguments));
  uint32_t body = QG_NONE, start = qg_loop(g);
  if (r->count && r->f->one_call) {
    body = qg_call(g, call, r->end);
  } else if (r->count) {
    uint32_t after = qg_loop(g);
    uint32_t again = marker(r, "<|eom|>", glimmer_next(r, qg_call(g, call, after)));
    qg_loop_close(g, after, again, r->end);
    body = qg_call(g, call, after);
  }
  uint32_t more = through(r, "<|eom|>", glimmer_next(r, start));
  if (r->content != QG_NONE) {
    uint32_t json = lines(r, qg_call(g, r->content, r->end));
    body = qg_or(g, body, text(r, " to=user", marker(r, "<|message|>", json)));
  } else if (r->f->calls == QC_CALLS_AUTO) {
    uint32_t any = free_text(r, "<|eom|>", r->end);
    body = qg_or(g, body, text(r, " to=user", marker(r, "<|message|>", any)));
    body = qg_or(g, body, text(r, " to=commentary", marker(r, "<|message|>", more)));
  }
  qg_loop_close(g, start, text(r, " to=self", marker(r, "<|message|>", more)), body);
  return start;
}

// ---- GPT-OSS (Harmony) ------------------------------------------------------------

static uint32_t harmony_message(reply *r, const char *channel, uint32_t body) {
  return marker(r, "<|channel|>", text(r, channel, marker(r, "<|message|>", body)));
}

static uint32_t harmony_reply(reply *r) {
  if (r->count) {
    qc_fail(r->error, r->error_size, "GPT-OSS does not support tools");
    return QG_NONE;
  }
  bar(r, "<|start|>");
  bar(r, "<|channel|>");
  bar(r, "<|message|>");
  bar(r, "<|constrain|>");
  uint32_t end = marker(r, "<|return|>", QG_END);
  uint32_t body = r->content == QG_NONE ? free_text(r, "<|end|>", end)
                                         : qg_call(r->g, r->content, end);
  uint32_t final = harmony_message(r, "final", body);
  if (!r->f->in_reasoning)
    return final;
  uint32_t next = marker(r, "<|start|>", text(r, "assistant", final));
  return qg_or(r->g, final, harmony_message(r, "analysis", through(r, "<|end|>", next)));
}

// ---- Any family ---------------------------------------------------------------------

static uint32_t (*const k_replies[QD_ARCH_COUNT])(reply *) = {
    [QD_ARCH_QWEN4] = xml_reply,
    [QD_ARCH_QWEN35] = xml_reply,
    [QD_ARCH_LFM3] = xml_reply,
    [QD_ARCH_NEMOTRON_H] = xml_reply,
    [QD_ARCH_DORY2] = xml_reply,
    [QD_ARCH_MISTRAL5] = mistral_reply,
    [QD_ARCH_GEMMA4] = gemma_reply,
    [QD_ARCH_INKLING2] = inkling_reply,
    [QD_ARCH_MUSE_GLIMMER] = glimmer_reply,
    [QD_ARCH_QWEN3] = decoder_reply,
    [QD_ARCH_LLAMA] = llama_reply,
    [QD_ARCH_GLM] = glm_reply,
    [QD_ARCH_GPT_OSS] = harmony_reply,
    [QD_ARCH_MISTRAL4] = mistral_reply,
    [QD_ARCH_QWEN4_EXP] = xml_reply,
};

int qc_has_reply_grammar(int format) {
  return format > QD_ARCH_UNKNOWN && format < QD_ARCH_COUNT && k_replies[format];
}

// The functions that may be called. Returns -1 with a reason.
static int read_functions(reply *r) {
  size_t i;
  json_t *tool;
  if (r->f->calls == QC_CALLS_NONE)
    return 0;
  r->functions = calloc(json_array_size(r->f->tools) + 1, sizeof *r->functions);
  if (!r->functions)
    return qc_fail(r->error, r->error_size, "out of memory");
  json_array_foreach((json_t *)r->f->tools, i, tool) {
    const json_t *function = json_object_get(tool, "function");
    const char *name = json_string_value(json_object_get(function, "name"));
    if (!name || (r->f->function && strcmp(name, r->f->function)))
      continue;
    callable f = {name, json_object_get(function, "parameters"),
                  json_is_true(json_object_get(function, "strict"))};
    for (const char *c = name; *c || c == name; ++c)
      if (*c <= ' ' || strchr("\"'&<>{}[]\\", *c)) {
        refuse(r, &f, "a call with this name cannot be enforced");
        return -1;
      }
    r->functions[r->count++] = f;
    if (r->f->function)
      break;
  }
  if (r->count || r->f->calls == QC_CALLS_AUTO)
    return 0;
  if (r->f->function)
    return qc_fail(r->error, r->error_size, "\"tools\" has no function named \"%.64s\"",
                   r->f->function);
  return qc_fail(r->error, r->error_size, "\"tools\" has no function to call");
}

qg_grammar *qc_reply_grammar(const qt_tokenizer *t, const qc_reply_format *f, char *error,
                             size_t error_size) {
  char why[300] = "";
  reply r = {.t = t, .f = f, .g = qg_new(), .content = QG_NONE,
             .error = error, .error_size = error_size};
  uint32_t start = QG_NONE, rule;
  *error = 0;
  if (!qc_has_reply_grammar(qt_format(t))) {
    qc_fail(error, error_size, "this model has no chat format");
    goto done;
  }
  r.barred_count = qc_stop_ids(t, r.barred);
  if (!r.g || !(r.json = qjs_new(r.g, QG_NONE, NULL)) ||
      (qt_format(t) == QT_FORMAT_GEMMA4 &&
       !(r.special = qjs_new(r.g, qc_special_id(t, "<|\"|>"), "<|\"|>"))) ||
      (qt_format(t) == QT_FORMAT_MUSE_GLIMMER &&
       !(r.special = qjs_new(r.g, QG_NONE, k_glimmer_stop))) ||
      (qt_format(t) == QD_ARCH_GLM && !(r.special = qjs_new(r.g, QG_NONE, k_glm_stop)))) {
    qc_fail(error, error_size, "out of memory");
    goto done;
  }
  if (read_functions(&r))
    goto done;
  r.end = QG_NONE;
  for (uint32_t i = 0; i < r.barred_count; ++i)
    r.end = qg_or(r.g, r.end, qg_token(r.g, r.barred[i], QG_END));
  if (f->schema && f->calls < QC_CALLS_SOME) {
    qjs_no_call(r.json, qt_format(t) == (int)QD_ARCH_LLAMA && r.count);
    r.content = qjs_schema(r.json, f->schema, f->relax, why, sizeof why);
    if (r.content == QG_NONE) {
      qc_fail(error, error_size, "response_format: %s", why);
      goto done;
    }
  }
  start = (qt_format(t) == QT_FORMAT_QWEN35 && (qt_quirks(t) & QD_TOK_QWEN3_NEXT))
              ? decoder_reply(&r)
              : k_replies[qt_format(t)](&r);
  if (*error) {
    start = QG_NONE;
    goto done;
  }
  rule = qg_rule(r.g);
  qg_define(r.g, rule, start);
  if (qg_finish(r.g, rule, why, sizeof why)) {
    qc_fail(error, error_size, "the requested reply cannot be enforced: %s", why);
    start = QG_NONE;
  }
done:
  qjs_free(r.json);
  qjs_free(r.special);
  free(r.functions);
  if (start != QG_NONE)
    return r.g;
  if (!*error)
    qc_fail(error, error_size, "out of memory");
  qg_free(r.g);
  return NULL;
}

// ---- The vocabulary -------------------------------------------------------------------

typedef struct {
  const qt_tokenizer *t;
  const uint8_t *special;
} token_source;

static const uint8_t *token_bytes(void *context, uint32_t id, size_t *len, int *special) {
  const token_source *from = context;
  *special = from->special[id];
  return qt_bytes(from->t, id, len);
}

qg_vocab *qc_reply_vocab(const qt_tokenizer *t) {
  // Tokens of their own that a reader takes for the text they spell (LFM3, GLM).
  static const char *const tags[] = {"<function=",  "</function>", "<parameter=", "</parameter>",
                                     "<arg_key>",    "</arg_key>",  "<arg_value>", "</arg_value>"};
  uint8_t *special = qt_special_map(t);
  if (!special)
    return NULL;
  for (size_t i = 0; i < sizeof tags / sizeof *tags; ++i)
    if (qt_special(t, tags[i]) >= 0)
      special[qt_special(t, tags[i])] = 0;
  qg_vocab *v = qg_vocab_new(qt_vocab(t), token_bytes, &(token_source){t, special});
  free(special);
  return v;
}
