// Only this test binary collects training data or loads a width model.
#include "../src/width_router.h"
#include <stdlib.h>

typedef struct {
  enum { WIDTH_FULL, WIDTH_COST, WIDTH_FROZEN } mode;
  width_model model;
  unsigned blocks, changed, reencoded, histogram[6];
} width_trial;

static int width_open(width_trial *trial) {
  const char *mode = getenv("QUENCH_WIDTH_MODE");
  if (mode && !strcmp(mode, "full"))
    trial->mode = WIDTH_FULL;
  else if (mode && !strcmp(mode, "cost"))
    trial->mode = WIDTH_COST;
  else if (mode && !strcmp(mode, "frozen")) {
    trial->mode = WIDTH_FROZEN;
    const char *path = getenv("QUENCH_WIDTH_WEIGHTS");
    FILE *file = path && *path ? fopen(path, "r") : NULL;
    if (!file)
      return -1;
    int result = width_read(&trial->model, file);
    fclose(file);
    return result;
  } else
    return -1;
  return 0;
}

static unsigned width_pick(width_trial *t, const float *conf, unsigned pre,
                           unsigned stock, int encoded) {
  // Visit each width twice so both re-encoded and retained passes are priced.
  static const unsigned cycle[] = {3, 6, 4, 8, 5, 7, 4, 7, 5, 3, 6, 8};
  unsigned rows = t->mode == WIDTH_FULL ? 8 :
                  t->mode == WIDTH_COST ? cycle[t->blocks / 2 % 12] :
                  width_choose(&t->model, conf, pre, 8, stock);
  t->blocks++;
  t->changed += rows != stock;
  t->reencoded += encoded && rows != pre;
  t->histogram[rows - 3]++;
  return rows;
}

static void width_print(const width_trial *t) {
  fprintf(stderr, "width blocks=%u changed=%u reencoded=%u", t->blocks, t->changed, t->reencoded);
  for (unsigned i = 0; i < 6; ++i)
    fprintf(stderr, " w%u=%u", i + 3, t->histogram[i]);
  fputc('\n', stderr);
}

#define QD_WIDTH_ROUTER
#include "../src/decode_loop_speculate.c"
