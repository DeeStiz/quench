// Test driver for src/tokenizer.c: each stdin line is a JSON object
// {"text": "...", "special": true|false}, {"decode": [IDs]} or {"format": true};
// each output line is the IDs as a JSON array, the decoded bytes as hex, or the
// chat format's number.
#include "../src/tokenizer.h"

#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: tokenizer_cli MODEL\n");
    return 2;
  }
  char error[512];
  qt_tokenizer *t = qt_open(argv[1], error, sizeof error);
  if (!t) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  size_t cap = 0;
  char *line = NULL;
  ssize_t n;
  qt_ids ids = {0};
  while ((n = getline(&line, &cap, stdin)) > 0) {
    json_error_t e;
    json_t *request = json_loadb(line, (size_t)n, JSON_ALLOW_NUL, &e);
    if (!request) {
      fprintf(stderr, "bad line: %s\n", e.text);
      return 1;
    }
    json_t *decode = json_object_get(request, "decode");
    if (decode) {
      size_t i;
      json_t *v;
      json_array_foreach(decode, i, v) {
        size_t len;
        const uint8_t *b = qt_bytes(t, (uint32_t)json_integer_value(v), &len);
        for (size_t k = 0; b && k < len; ++k)
          printf("%02x", b[k]);
      }
      putchar('\n');
    } else if (json_object_get(request, "format")) {
      printf("%d\n", qt_format(t));
    } else {
      json_t *text = json_object_get(request, "text");
      ids.count = 0;
      if (qt_encode(t, json_string_value(text), json_string_length(text),
                    json_is_true(json_object_get(request, "special")), &ids))
        return 1;
      putchar('[');
      for (size_t i = 0; i < ids.count; ++i)
        printf(i ? ",%u" : "%u", ids.ids[i]);
      puts("]");
    }
    json_decref(request);
  }
  free(line);
  qt_ids_free(&ids);
  qt_free(t);
  return 0;
}
