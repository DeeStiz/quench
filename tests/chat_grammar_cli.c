// Random replies from the grammars in src/chat_grammar.c, read back with the
// family's own reader. Each stdin line is a JSON object:
//   {"calls": "none|auto|some|one", "schema": ..., "tools": [...], "relax": bool,
//    "function": "name", "reasoning": bool, "samples": N}
//     -> {"error": "..."} or {"replies": [{"ids": [...], "stopped": bool,
//         "reasoning": "...", "content": "...", "tool_calls": [...]}]}
//   and with "ids": [...] or "text": "..." instead of "samples"
//     -> {"accepted": how many IDs fit, "complete": bool, "count": IDs}
#include "../src/chat_grammar.h"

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
  json_array_append_new(((parsed *)c)->calls,
                        json_pack("{s:s,s:o}", "name", name, "arguments",
                                  json_loads(arguments, JSON_ALLOW_NUL, NULL)));
}

static uint64_t g_random = 1;
static uint32_t dice(uint32_t sides) {
  g_random = g_random * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)((g_random >> 33) % sides);
}

typedef struct {
  const qt_tokenizer *t;
  const qg_vocab *v;
  qg_run *r;
  qg_state at, next, trial;
  uint32_t *mask;
  uint32_t specials[64], special_count;
} walk;

static int take(walk *w, uint32_t id, json_t *ids) {
  if (!qg_accept(w->r, w->v, &w->at, id, &w->next))
    return 0;
  qg_state swap = w->at;
  w->at = w->next;
  w->next = swap;
  json_array_append_new(ids, json_integer(id));
  return 1;
}

// All of a text that would close something, or none of it.
static int take_text(walk *w, const char *text, json_t *ids) {
  qt_ids list = {0};
  if (qg_state_copy(&w->trial, &w->at) || qt_encode(w->t, text, strlen(text), 1, &list))
    exit(1);
  size_t before = json_array_size(ids), i = 0;
  while (i < list.count && take(w, list.ids[i], ids))
    ++i;
  int all = i == list.count;
  if (!all) {
    qg_state swap = w->at;
    w->at = w->trial;
    w->trial = swap;
    while (json_array_size(ids) > before)
      json_array_remove(ids, json_array_size(ids) - 1);
  }
  qt_ids_free(&list);
  return all;
}

// One reply. Returns whether it came to its end within limit IDs.
static int sample(walk *w, uint32_t limit, json_t *ids) {
  static const char *const closers[] = {
      "\n</parameter>\n", "</atem:parameter>\n", "</function>\n", "\"", "}", "]", "null", "true",
      "\": ", "\", \"", "1", "2026-12-22", "<|\"|>", "a", "</atem:invoke>\n</atem:function_calls>"};
  enum { CLOSERS = sizeof closers / sizeof *closers };
  qg_start(w->r, &w->at);
  while (json_array_size(ids) < limit) {
    if (qg_complete(&w->at))
      return 1;
    uint32_t roll = dice(6), tries = 0;
    if (roll < 2 && w->special_count) {
      uint32_t from = dice(w->special_count);
      while (tries < w->special_count &&
             !take(w, w->specials[(from + tries) % w->special_count], ids))
        ++tries;
      if (tries < w->special_count)
        continue;
    } else if (roll < 5) {
      uint32_t from = dice(CLOSERS);
      while (tries < CLOSERS && !take_text(w, closers[(from + tries) % CLOSERS], ids))
        ++tries;
      if (tries < CLOSERS)
        continue;
    }
    for (tries = 0; tries < 60; ++tries)
      if (take(w, dice(qt_vocab(w->t)), ids))
        break;
    if (tries < 60)
      continue;
    uint32_t count = qg_mask(w->r, w->v, &w->at, w->mask);
    if (!count) {
      fprintf(stderr, "a reply has nowhere to go after %zu IDs\n", json_array_size(ids));
      exit(1);
    }
    for (uint32_t id = 0, left = dice(count); id < qt_vocab(w->t); ++id)
      if ((w->mask[id >> 5] >> (id & 31) & 1u) && !left--) {
        if (!take(w, id, ids)) {
          fprintf(stderr, "ID %u is in the mask, but not accepted\n", id);
          exit(1);
        }
        break;
      }
  }
  return 0;
}

static json_t *read_back(const qt_tokenizer *t, const json_t *tools, int in_reasoning,
                         json_t *ids) {
  parsed p = {.calls = json_array()};
  qc_parser *q = qc_parser_new(t, tools, in_reasoning,
                               (qc_sink){on_reasoning, on_content, on_call, &p});
  size_t i;
  json_t *v;
  int stopped = 0;
  json_array_foreach(ids, i, v) {
    if (qc_parser_push(q, (uint32_t)json_integer_value(v))) {
      stopped = i + 1 == json_array_size(ids);
      break;
    }
  }
  qc_parser_finish(q);
  qc_parser_free(q);
  json_t *out = json_pack("{s:O,s:b,s:s%,s:s%,s:o}", "ids", ids, "stopped", stopped,
                          "reasoning", p.reasoning.data ? p.reasoning.data : "", p.reasoning.len,
                          "content", p.content.data ? p.content.data : "", p.content.len,
                          "tool_calls", p.calls);
  if (!out)
    out = json_pack("{s:O,s:s}", "ids", ids, "bad", "the reply is not UTF-8");
  qc_buf_free(&p.reasoning);
  qc_buf_free(&p.content);
  return out;
}

static json_t *answer(walk *w, json_t *r) {
  static const char *const names[] = {"none", "auto", "some"};
  const char *calls = json_string_value(json_object_get(r, "calls"));
  qc_reply_format f = {
      .schema = json_object_get(r, "schema"),
      .relax = json_is_true(json_object_get(r, "relax")),
      .tools = json_object_get(r, "tools"),
      .function = json_string_value(json_object_get(r, "function")),
      .one_call = json_is_true(json_object_get(r, "one_call")),
      .in_reasoning = json_is_true(json_object_get(r, "reasoning")),
  };
  while (f.calls < 2 && calls && strcmp(calls, names[f.calls]))
    ++f.calls;
  char error[400];
  qg_grammar *g = qc_reply_grammar(w->t, &f, error, sizeof error);
  if (!g)
    return json_pack("{s:s}", "error", error);
  w->r = qg_run_new(g);
  json_t *out, *given = json_object_get(r, "ids"), *ids = json_array();
  const char *text = json_string_value(json_object_get(r, "text"));
  if (given || text) {
    qt_ids list = {0};
    size_t i, n = 0;
    json_t *v;
    if (text && qt_encode(w->t, text, strlen(text), 1, &list))
      exit(1);
    for (i = 0; i < list.count; ++i)
      json_array_append_new(ids, json_integer(list.ids[i]));
    qt_ids_free(&list);
    json_t *all = json_array(), *source = text ? ids : given;
    qg_start(w->r, &w->at);
    json_array_foreach(source, i, v)
      if (n == i)
        n += (size_t)take(w, (uint32_t)json_integer_value(v), all);
    out = json_pack("{s:I,s:b,s:I}", "accepted", (json_int_t)n, "complete",
                    qg_complete(&w->at), "count", (json_int_t)json_array_size(source));
    json_decref(all);
  } else {
    json_int_t samples = json_integer_value(json_object_get(r, "samples"));
    json_t *list = json_array();
    for (json_int_t k = 0; k < samples; ++k) {
      json_t *one = json_array();
      if (sample(w, 2000, one))
        json_array_append_new(list, read_back(w->t, f.tools, f.in_reasoning, one));
      json_decref(one);
    }
    out = json_pack("{s:o}", "replies", list);
  }
  json_decref(ids);
  if (qg_failed(w->r))
    exit(1);
  qg_run_free(w->r);
  qg_free(g);
  return out;
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  char error[512], *line = NULL;
  qt_tokenizer *t = qt_open(argv[1], error, sizeof error);
  if (!t) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  walk w = {.t = t, .v = qc_reply_vocab(t)};
  w.mask = calloc(qt_vocab(t) / 32 + 1, sizeof *w.mask);
  for (uint32_t id = 0; id < qt_vocab(t) && w.special_count < 64; ++id) {
    size_t len;
    const uint8_t *name = qt_bytes(t, id, &len);
    char text[64];
    if (!name || !qg_vocab_special(w.v, id) || len >= sizeof text)
      continue;
    memcpy(text, name, len);
    text[len] = 0;
    if (!strstr(text, "unused") && !strstr(text, "reserved") && !strstr(text, "SPECIAL"))
      w.specials[w.special_count++] = id;
  }
  // The markers that end things, however many others come first.
  uint32_t stops[3], n = qc_stop_ids(t, stops);
  for (uint32_t i = 0; i < n; ++i)
    w.specials[i] = stops[i];
  size_t cap = 0;
  while (getline(&line, &cap, stdin) > 0) {
    json_error_t e;
    json_t *r = json_loads(line, JSON_ALLOW_NUL, &e);
    if (!r) {
      fprintf(stderr, "bad line: %s\n", e.text);
      return 1;
    }
    json_t *out = answer(&w, r);
    char *s = json_dumps(out, JSON_COMPACT | JSON_ENSURE_ASCII);
    puts(s ? s : "{\"error\":\"unprintable\"}");
    fflush(stdout);
    free(s);
    json_decref(out);
    json_decref(r);
  }
  qg_state_free(&w.at);
  qg_state_free(&w.next);
  qg_state_free(&w.trial);
  qg_vocab_free((qg_vocab *)w.v);
  free(w.mask);
  free(line);
  qt_free(t);
  return 0;
}
