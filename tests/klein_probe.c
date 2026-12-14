// Independent of CLI rendering. Emit the exact 512 x 7680 context for a
// fixed prompt so MLX-LM can check all taps including the padded queries.
#include "../src/klein.h"
#include <string.h>

int main(int argc, char **argv) {
  const char *slot = getenv("QUENCH_SLOT");
  if (argc != 2 || !slot || strcmp(slot, "exclusive"))
    fail("run via the isolated tests/klein_parity.py harness");
  uint32_t ids[TEXT] = {151644, 872,    198,    64,     6303,  1013,
                        89901,  151645, 198,    151644, 77091, 198,
                        151667, 271,    151668, 271};
  for (int i = 16; i < TEXT; i++)
    ids[i] = 151643;
  model_root = argv[1];
  stream = mlx_default_gpu_stream_new();
  A x = finish(
      0, OP(contiguous, cast(encode_prompt(ids, 16), MLX_FLOAT32), false));
  size_t n = mlx_array_size(x);
  if (n != TEXT * 7680 ||
      fwrite(mlx_array_data_float32(x), sizeof(float), n, stdout) != n)
    fail("bad context");
  release_to(0);
  mlx_stream_free(stream);
  return 0;
}
