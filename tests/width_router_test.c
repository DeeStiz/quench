#include "../src/width_router.h"
#include "../src/verify_width.h"
#include <assert.h>

static int parse(width_model *m, const char *text) {
  FILE *file = tmpfile();
  assert(file && fputs(text, file) >= 0);
  rewind(file);
  int result = width_read(m, file);
  fclose(file);
  return result;
}

int main(int argc, char **argv) {
  width_model m;
  if (argc == 2) {
    FILE *file = fopen(argv[1], "r");
    assert(file && !width_read(&m, file));
    fclose(file);
    unsigned pre;
    while (scanf("%u", &pre) == 1) {
      float conf[7];
      for (unsigned i = 0; i < 7; ++i)
        assert(scanf("%f", &conf[i]) == 1);
      printf("%u\n", width_choose(&m, conf, pre, 8, 0));
    }
    return !feof(stdin);
  }
  assert(!parse(&m, "width-v1 0 0 0 0 0 0 0 0 1 1.082 1.164 1.246 1.328 1.410 0.020"));
  assert(!m.fitted);
  float conf[7] = {0};
  for (unsigned k = 0; k <= 100; ++k) {
    for (unsigned i = 0; i < 7; ++i)
      conf[i] = k / 100.0f;
    for (unsigned pre = 3; pre <= 8; ++pre) {
      unsigned expected = qd_verify_width(conf, 3, 8, pre, 0, 0.82, 0.082, 0.020);
      assert(width_choose(&m, conf, pre, 8, 5) == expected);
    }
  }
  assert(width_choose(&m, conf, 8, 7, 4) == 4);
  assert(width_choose(&m, conf, 8, 8, 3) == 8);
  assert(!parse(&m, "width-v1 -10 0 0 0 0 0 0 0 1 2 3 4 5 6 0"));
  assert(m.fitted && width_choose(&m, conf, 8, 8, 7) == 3);
  assert(!parse(&m, "width-v1 0 0 0 0 0 0 0 0 1 1 1 1 1 1 100"));
  for (unsigned pre = 3; pre <= 8; ++pre)
    assert(width_choose(&m, conf, pre, 8, 3) == pre);
  conf[5] = NAN;
  assert(width_choose(&m, conf, 8, 8, 5) == 5);
  assert(parse(&m, "width-v2"));
  assert(parse(&m, "width-v1 0 0 0 0 0 0 0 0 1 1 1 1 1 1"));
  assert(parse(&m, "width-v1 0 0 0 0 0 0 0 0 1 1 1 1 1 1 0 trailing"));
  assert(parse(&m, "width-v1 nan 0 0 0 0 0 0 0 1 1 1 1 1 1 0"));
  assert(parse(&m, "width-v1 0 0 0 0 0 0 0 0 1 1 1 1 0 1 0"));
  assert(parse(&m, "width-v1 0 0 0 0 0 0 0 0 1 1 1 1 1 1 -1"));
  assert(m.penalty == 100);
  puts("width router tests passed");
}
