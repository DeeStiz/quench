// The Gemma 4 image projector on CPU, for tests/gemma_mmproj_test.py:
//   gemma_mmproj_test MODEL WIDTH                    what the file holds
//   gemma_mmproj_test MODEL WIDTH NAME FIRST COUNT   FP32 values to stdout
#include "../src/gemma_media_memory.h"
#include "../src/gemma_mmproj.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  if (argc != 3 && argc != 6)
    return 2;
  gemma_mmproj p;
  char error[1024] = "";
  int status = gemma_mmproj_open(&p, argv[1], (uint32_t)atoi(argv[2]), error, sizeof error);
  if (status) {
    // Without room for a message the answer is the same.
    assert(gemma_mmproj_open(&p, argv[1], (uint32_t)atoi(argv[2]), NULL, 0) == status);
    assert(p.fd == -1 && !p.gguf && error[0]);
    fprintf(stderr, "%s\n", error);
    return status > 0 ? 3 : 1;
  }
  if (argc == 6) {
    uint64_t first = strtoull(argv[4], NULL, 10), count = strtoull(argv[5], NULL, 10);
    float *x = malloc((count + 1) * sizeof *x);
    assert(x);
    x[count] = 123.0f;
    status = gemma_mmproj_read(&p, argv[3], first, count, x);
    assert(x[count] == 123.0f);
    if (!status && fwrite(x, sizeof *x, count, stdout) != count)
      status = 1;
    free(x);
    if (status)
      fprintf(stderr, "cannot read %s\n", argv[3]);
  } else if (p.unified) {
    printf("projections %d\n", p.out);
  } else {
    size_t small[G4V_BUFFERS], large[G4V_BUFFERS];
    gemma4_vit_sizes((size_t)p.width, (size_t)p.head, (size_t)p.ff, (size_t)p.out, 1, small);
    gemma4_vit_sizes((size_t)p.width, (size_t)p.head, (size_t)p.ff, (size_t)p.out, G4V_MAX_SOFT, large);
    for (int i = 0; i < G4V_BUFFERS; ++i)
      assert(small[i] && small[i] <= large[i]);
    printf("encoder %d %d %d %d %d\n", p.width, p.head, p.ff, p.depth, p.out);
  }
  gemma_mmproj_close(&p);
  return status ? 1 : 0;
}
