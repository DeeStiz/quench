// Test driver for src/chat.c. Each stdin line is a JSON object:
//   {"messages": [...], "tools": [...], "enable_thinking": null|bool,
//    "reasoning_effort": null|str, "preserve_thinking": bool}
//     -> {"ids": [...], "text": "..."} or {"error": "..."}
//   with "place_system": true, after qc_place_system as /v1/messages does
//   {"messages": [...], "tools": [...], "template": {more variables}, "now": seconds}
//     -> the same, rendered with the checkpoint's own chat template
//   {"thinking": true}
//     -> {"family": "gemma4", "kind": "switch", "reasoning": as the model lists report it}
//   {"parse": [IDs], "tools": [...], "reasoning": bool}
//     -> {"reasoning": "...", "content": "...", "tool_calls": [...]}
#include "../src/chat.h"
#include "../src/chat_template.h"
#include "../src/chat_thinking.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  qc_buf reasoning, content;
  json_t *calls;
} parsed;

static void on_reasoning(void *c, const char *t, size_t n) {
  qc_buf_put(&((parsed *)c)->reasoning, t, n);
}
static void on_content(void *c, const char *t, size_t n) {
  qc_buf_put(&((parsed *)c)->content, t, n);
}
static void on_call(void *c, const char *name, const char *arguments) {
  json_error_t e;
  json_array_append_new(((parsed *)c)->calls,
                        json_pack("{s:s,s:o}", "name", name, "arguments",
                                  json_loads(arguments, 0, &e)));
}

static json_t *prompt(int failed, const qt_ids *ids, const qc_buf *text, const char *error) {
  if (failed)
    return json_pack("{s:s}", "error", error);
  json_t *list = json_array();
  for (size_t i = 0; i < ids->count; ++i)
    json_array_append_new(list, json_integer(ids->ids[i]));
  return json_pack("{s:o,s:s%}", "ids", list, "text", text->data ? text->data : "", text->len);
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  if (!strcmp(argv[1], "--families")) {
    for (uint32_t i = 0; i < qd_family_count(); ++i)
      puts(qd_family_at(i)->name);
    return 0;
  }
  char error[512];
  qt_tokenizer *t = qt_open(argv[1], error, sizeof error);
  if (!t) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  qc_template *template = NULL;
  size_t cap = 0;
  char *line = NULL;
  ssize_t n;
  while ((n = getline(&line, &cap, stdin)) > 0) {
    json_error_t e;
    json_t *r = json_loadb(line, (size_t)n, JSON_ALLOW_NUL, &e);
    if (!r) {
      fprintf(stderr, "bad line: %s\n", e.text);
      return 1;
    }
    json_t *out;
    json_t *tools = json_object_get(r, "tools");
    if (json_is_true(json_object_get(r, "quench_compact_tools")) &&
        qc_compact_tools(tools, qt_format(t)))
      return 1;
    if (json_is_true(json_object_get(r, "place_system")) &&
        qc_place_system(t, json_object_get(r, "messages")))
      return 1;
    if (json_object_get(r, "thinking")) {
      // From the directory alone, as for a registered model that isn't open.
      qc_thinking k, open;
      if (qc_thinking_in(argv[1], (qd_arch)qt_format(t), &k, error, sizeof error) ||
          qc_thinking_for(t, &open, error, sizeof error))
        out = json_pack("{s:s}", "error", error);
      else if (k.levels != open.levels || k.standard != open.standard)
        out = json_pack("{s:s}", "error", "the open tokenizer has other options");
      else
        out = json_pack("{s:s,s:s,s:o?}", "family", qd_arch_name((qd_arch)qt_format(t)), "kind",
                        qc_thinking_name(&k), "reasoning",
                        qc_thinking_json(&k));
    } else if (json_object_get(r, "parse")) {
      parsed p = {.calls = json_array()};
      qc_parser *q = qc_parser_new(t, tools, json_is_true(json_object_get(r, "reasoning")),
                                   (qc_sink){on_reasoning, on_content, on_call, &p});
      if (!q) {
        fprintf(stderr, "no chat format for this tokenizer\n");
        return 1;
      }
      size_t i;
      json_t *v;
      json_array_foreach(json_object_get(r, "parse"), i, v) {
        if (qc_parser_push(q, (uint32_t)json_integer_value(v)))
          break;
      }
      qc_parser_finish(q);
      qc_parser_free(q);
      out = json_pack("{s:s%,s:s%,s:o}", "reasoning",
                      p.reasoning.data ? p.reasoning.data : "", p.reasoning.len,
                      "content", p.content.data ? p.content.data : "",
                      p.content.len, "tool_calls", p.calls);
      qc_buf_free(&p.reasoning);
      qc_buf_free(&p.content);
    } else if (json_object_get(r, "template")) {
      qt_ids ids = {0};
      qc_buf text = {0};
      qc_template_input in = {
          .messages = json_object_get(r, "messages"),
          .tools = tools,
          .variables = json_object_get(r, "template"),
          .generation_prompt = !json_is_false(json_object_get(r, "add_generation_prompt")),
          .now = (time_t)json_integer_value(json_object_get(r, "now"))};
      if (!template)
        template = qc_template_open(argv[1], error, sizeof error);
      out = prompt(!template || qc_template_render(template, t, &in, &ids, &text, error,
                                                   sizeof error),
                   &ids, &text, error);
      if (json_is_true(json_object_get(r, "reply_start")))
        json_object_set_new(out, "reply_start",
                            json_integer(qc_reply_start(t, ids.ids, (uint32_t)ids.count)));
      qt_ids_free(&ids);
      qc_buf_free(&text);
    } else {
      json_t *et = json_object_get(r, "enable_thinking");
      json_t *pt = json_object_get(r, "preserve_thinking");
      qc_options o = {.generation_prompt = !json_is_false(json_object_get(r, "add_generation_prompt")),
                      .preserve_thinking =
                          (qt_format(t) == QT_FORMAT_NEMOTRON_H &&
                           !(qt_quirks(t) & QD_TOK_CASCADE3_TEMPLATE))
                              ? json_is_true(pt)
                              : !json_is_false(pt)};
      qt_ids ids = {0};
      qc_buf text = {0};
      out = prompt(qc_effort_for(t, !et || json_is_null(et) ? -1 : json_is_true(et),
                                 json_string_value(json_object_get(r, "reasoning_effort")),
                                 &o.effort, error, sizeof error) ||
                       qc_render(t, json_object_get(r, "messages"), tools, &o, &ids, &text,
                                 error, sizeof error),
                   &ids, &text, error);
      qt_ids_free(&ids);
      qc_buf_free(&text);
    }
    char *s = json_dumps(out, JSON_COMPACT);
    puts(s);
    fflush(stdout);
    free(s);
    json_decref(out);
    json_decref(r);
  }
  free(line);
  qc_template_free(template);
  qt_free(t);
  return 0;
}
