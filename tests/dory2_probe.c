// Write the residual stream of Dory2.0's last prompt row as each layer starts, F32,
// for tests/dory2_gpu.py to compare with the CPU reference. Token IDs on stdin.
//   dory2_probe MODEL METALLIB OUT < IDS
#include "../src/dory2.c"

int main(int argc, char **argv) {
  static uint32_t ids[2048];
  uint32_t rows = 0, count;
  while (rows < 2048 && scanf("%u", &ids[rows]) == 1)
    ++rows;
  if (argc != 4 || !rows)
    return fprintf(stderr, "usage: dory2_probe MODEL METALLIB OUT < IDS\n"), 2;
  char error[512] = "";
  const qd_engine_options options = {.capacity = 2048, .chunk = rows, .variant_limit = 512};
  dory2_engine *e = (dory2_engine *)dory2_open(argv[1], argv[2], &options, error, sizeof error);
  FILE *out = fopen(argv[3], "wb");
  if (!e || !out)
    return fprintf(stderr, "%s\n", e ? "cannot write" : error), 1;
  memcpy(stage_data(e->g.io_ids), ids, rows * sizeof *ids);
  if (build(&e->g, 0, rows, DORY2_LAST, e->run.ops, &count))
    return fprintf(stderr, "%s\n", e->g.error), 1;
  const uint32_t H = e->g.c.hidden;
  for (uint32_t from = 0, i = 0; i < count; ++i) {
    const int norm = !strcmp(e->run.ops[i].kernel, "dory2_norm");
    if (!norm && i + 1u < count)
      continue;
    if (qd_graph_cache_run(&e->run.cache, e->run.ops + from, i + 1u - from, NULL, error, sizeof error))
      return fprintf(stderr, "op %u: %s\n", i, error), 1;
    if (norm)
      fwrite((float *)stage_data(e->run.ops[i].buffers[0]) + (size_t)(rows - 1u) * H, 4, H, out);
    from = i + 1u;
  }
  const int status = fclose(out);
  dory2_close((qd_adapter *)e);
  return status != 0;
}
