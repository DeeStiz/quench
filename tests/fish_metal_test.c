// Real checkpoint, exclusive GPU slot only. Compare full-vocabulary logits
// after a prefill, one continuation and a fresh prefill on reused buffers.
#include "../src/fish_text.c"
#include <assert.h>

int main(int argc, char **argv) {
  const char *slot = getenv("QUENCH_SLOT");
  if (argc != 2 || !slot || strcmp(slot, "exclusive")) {
    fprintf(stderr,
            "Run build/fish_metal_test DIR in a quench-build gpu window\n");
    return 2;
  }
  fish_model m;
  char err[512];
  if (fish_open(&m, argv[1], 0, err, sizeof err)) {
    fprintf(stderr, "%s\n", err);
    return 1;
  }
  void *g = fish_gpu_open(&m);
  assert(g);
  session *cpu = calloc(1, sizeof *cpu);
  float *logits = malloc(FISH_VOCAB * sizeof(float));
  assert(cpu && logits);
  fish_options opt = {0};
  float rows[4 * H];
  for (int step = 0; step < 3; step++) {
    int start = step == 1 ? 4 : 0, n = start ? 1 : 4;
    if (!start)
      memset(cpu, 0, sizeof *cpu);
    for (int i = 0; i < n * H; i++)
      rows[i] = fish_float(m.embedding[(137 + start) * H + i]);
    assert(!fish_gpu_forward(g, &m, start, rows, n, logits));
    assert(!forward(&opt, cpu, &m, start, rows, n));
    double ss = 0, ref = 0;
    int a = 0, b = 0;
    for (int j = 0; j < FISH_VOCAB; j++) {
      double d = cpu->logits[j] - logits[j];
      ss += d * d;
      ref += (double)cpu->logits[j] * cpu->logits[j];
      if (cpu->logits[j] > cpu->logits[a])
        a = j;
      if (logits[j] > logits[b])
        b = j;
    }
    printf("step %d CPU %d GPU %d relative L2 %.8g\n", step, a, b,
           sqrt(ss / ref));
    fflush(stdout);
    assert(a == b && sqrt(ss / ref) < .005);
  }
  free(logits);
  free(cpu);
  fish_gpu_close(g);
  fish_close(&m);
}
