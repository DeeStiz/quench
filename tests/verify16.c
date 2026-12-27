// Fixed-token generator only. Run a 16-row target pass over 15 copied
// proposals or, for a separate diagnostic, the stock continuation.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

extern int verify16_tiles;
extern unsigned verify16_layers;

typedef struct {
  uint32_t reference[257];
  int replay;
  unsigned passes, emitted, full;
  double seconds;
} wide_trial;

static int wide_open(wide_trial *t) {
  const char *mode = getenv("QUENCH_VERIFY16");
  if (!mode || (strcmp(mode, "grouped") && strcmp(mode, "tiles")))
    return -1;
  verify16_tiles = !strcmp(mode, "tiles");
  verify16_layers = 0;
  const char *path = getenv("QUENCH_VERIFY16_REFERENCE");
  if (!path)
    return 0;
  FILE *f = fopen(path, "rb");
  if (!f)
    return -1;
  t->replay = fread(t->reference, sizeof t->reference, 1, f) == 1 &&
              fgetc(f) == EOF && !ferror(f);
  fclose(f);
  for (unsigned i = 0; i < 257; ++i)
    if (t->reference[i] >= 248320)
      return -1;
  return t->replay ? 0 : -1;
}

#define QD_VERIFY16_TRIAL
#include "../src/decode_loop_speculate.c"
