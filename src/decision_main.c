#include "decision.h"
#include <stdio.h>

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: quench-decision MODEL_DIR < request.json\n");
    return 2;
  }
  json_error_t e;
  json_t *body = json_loadf(stdin, JSON_REJECT_DUPLICATES, &e);
  if (!body) {
    fprintf(stderr, "invalid JSON: %s\n", e.text);
    return 2;
  }
  char error[512];
  decision *d = decision_open(argv[1], error, sizeof error);
  int status;
  json_t *result = d ? decision_read(d, body, &status, error, sizeof error) : NULL;
  decision_close(d);
  json_decref(body);
  if (!result) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  json_dumpf(result, stdout, 0);
  putchar('\n');
  json_decref(result);
  return 0;
}
