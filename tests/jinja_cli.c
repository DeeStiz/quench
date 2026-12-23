// Test driver for src/jinja.h. Each stdin line is a JSON object:
//   {"template": "...", "data": {...}, "settings": {...}, "now": seconds}
//     -> {"text": "...", "data": [[from, to], ...]}, the bytes that came from
//        data, or {"parse_error": "..."} or {"error": "..."}
#include "../src/jinja.h"

#include <stdio.h>
#include <stdlib.h>

static json_t *data_runs(const qj_output *out) {
  json_t *runs = json_array();
  for (size_t i = 0, from; i < out->len;) {
    for (from = i; i < out->len && out->from_data[i] == out->from_data[from];)
      ++i;
    if (out->from_data[from])
      json_array_append_new(runs, json_pack("[I,I]", (json_int_t)from, (json_int_t)i));
  }
  return runs;
}

int main(void) {
  size_t cap = 0;
  char *line = NULL, error[512];
  for (ssize_t n; (n = getline(&line, &cap, stdin)) > 0;) {
    json_error_t e;
    json_t *r = json_loadb(line, (size_t)n, JSON_ALLOW_NUL, &e), *source, *out;
    source = json_object_get(r, "template");
    if (!json_is_string(source)) {
      fprintf(stderr, "bad line: %s\n", r ? "no template" : e.text);
      return 1;
    }
    qj_template *t = qj_parse(json_string_value(source), json_string_length(source), error,
                              sizeof error);
    qj_output text;
    qj_input in = {json_object_get(r, "data"), json_object_get(r, "settings"),
                   (time_t)json_integer_value(json_object_get(r, "now"))};
    if (!t)
      out = json_pack("{s:s}", "parse_error", error);
    else if (qj_render(t, &in, &text, error, sizeof error))
      out = json_pack("{s:s}", "error", error);
    else {
      out = json_pack("{s:o,s:o}", "text", json_stringn_nocheck(text.text, text.len), "data",
                      data_runs(&text));
      qj_output_free(&text);
    }
    if (!out || json_dumpf(out, stdout, JSON_COMPACT)) {
      fprintf(stderr, "the output can't be written\n");
      return 1;
    }
    putchar('\n');
    fflush(stdout);
    json_decref(out);
    json_decref(r);
    qj_free(t);
  }
  free(line);
  return 0;
}
