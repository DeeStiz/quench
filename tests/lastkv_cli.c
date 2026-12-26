// Input: uint32 count, steps, chunk, capacity, then count token IDs. Output: full
// first-step BF16 logits, then steps greedy uint32 IDs. Little endian.
#include "../src/decoder_graph.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

int main(int argc, char **argv) {
  if (argc == 3 && !strcmp(argv[1], "--check")) {
    char error[512] = {0};
    qd_decoder_config c;
    if (qd_decoder_config_load(argv[2], &c, error, sizeof error) || !c.lastkv ||
        qd_decoder_validate_checkpoint(argv[2], error, sizeof error)) {
      fprintf(stderr, "LastKV: %s\n", error);
      return 1;
    }
    return 0;
  }
  const char *slot = getenv("QUENCH_SLOT");
  if (argc != 3 || !slot || strcmp(slot, "exclusive") || !getenv("BUILD_ROUTER_PID"))
    return 2;
  uint32_t h[4];
  static uint32_t ids[262144];
  if (fread(h, 4, 4, stdin) != 4 || h[0] > 262144 || fread(ids, 4, h[0], stdin) != h[0])
    return 2;
  int status = qd_lastkv_run(argv[1], argv[2], ids, h[0], h[1], h[2], h[3]);
  struct rusage usage;
  if (!getrusage(RUSAGE_SELF, &usage))
    fprintf(stderr, "peak_rss %ld\n", usage.ru_maxrss);
  return status || fflush(stdout);
}
