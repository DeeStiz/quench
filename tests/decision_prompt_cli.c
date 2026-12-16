#include "../src/decision_internal.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  assert(argc == 2);
  char error[512];
  decision *d = decision_open(argv[1], error, sizeof error);
  if (!d) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  assert(d->fp8[1] == 0x1p-9f && d->fp8[56] == 1 && d->fp8[126] == 448);
  assert(d->fp8[254] == -448 && isnan(d->fp8[255]));
  assert(qt_format(d->tok) == QT_FORMAT_PLAIN);
  json_t *tests = json_loadf(stdin, 0, NULL);
  assert(json_array_size(tests));
  size_t i;
  json_t *test;
  json_array_foreach(tests, i, test) {
    decision_prompt p = {0};
    int rc = decision_encode(d, json_object_get(test, "state"), json_object_get(test, "q"), &p);
    assert(!rc);
    assert(p.tokens.ids[p.boundary - 1] == 101);
    json_t *ids = json_array();
    for (size_t j = 0; j < p.tokens.count; ++j)
      json_array_append_new(ids, json_integer(p.tokens.ids[j]));
    float logits[OPTIONS] = {0};
    logits[1] = logf(3);
    json_t *out = json_pack("{s:o,s:o}", "ids", ids, "answer", decision_answer(&p, logits));
    json_dumpf(out, stdout, 0);
    putchar('\n');
    json_decref(out);
    decision_prompt_free(&p);
  }
  json_decref(tests);
  decision_close(d);
  return 0;
}
