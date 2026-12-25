// Time Glimmer decode steps on the GPU: one plain row, verified blocks and the
// assistant's proposal, then each step's time by kernel. The prompt is
// arbitrary. Pass build/stages-mma.metallib to time what M1 to M4 run.
//   muse_glimmer_step_bench MODEL DRAFT METALLIB PROMPT [POSITION...]
#include "../src/muse_glimmer.c"

enum { RUNS = 15, PROFILED = 4, KERNELS = 64, CHUNK = 2048 };

typedef struct {
  char name[48];
  double seconds;
  int count;
} kernel_time;
static kernel_time sum[KERNELS];

static int by_value(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// rows 0: a proposal for a full block. CHUNK: a prompt chunk that ends here.
static int step(mg15_engine *e, uint32_t rows, uint32_t at) {
  uint32_t ids[CHUNK], out[MGDF_MAX_VERIFY];
  for (uint32_t i = 0; i < CHUNK; ++i)
    ids[i] = 1000 + 37 * i;
  if (rows == CHUNK)
    return run_step(e, ids, at - CHUNK, CHUNK, 0);
  if (rows)
    return run_step(e, ids, at, rows, rows > 1 ? MG15_VERIFY : 1);
  uint32_t width = MGDF_MAX_VERIFY, guess = width;
  int ready = 0;
  int st = propose(e, at, ids[0], &width, out, &guess, &ready);
  if (ready)
    stage_discard_slot(1);
  return st;
}

static void add_sample(const char *name, double seconds) {
  int i = 0;
  if (!name)
    name = "(no timestamps)";
  while (i < KERNELS - 1 && sum[i].count && strcmp(sum[i].name, name))
    ++i;
  if (!sum[i].count)
    snprintf(sum[i].name, sizeof sum[i].name, "%s", i < KERNELS - 1 ? name : "others");
  sum[i].seconds += seconds;
  ++sum[i].count;
}

static int by_time(const void *a, const void *b) {
  double x = ((const kernel_time *)a)->seconds, y = ((const kernel_time *)b)->seconds;
  return (x < y) - (x > y);
}

static int profile(mg15_engine *e, uint32_t rows, uint32_t at) {
  memset(sum, 0, sizeof sum);
  if (stage_profile_dispatches(1))
    return -1;
  stage_profile_observer(add_sample);
  int st = 0;
  int runs = rows == CHUNK ? 1 : PROFILED;
  for (int run = 0; !st && run < runs; ++run)
    st = step(e, rows, at);
  stage_profile_dispatches(0);
  double total = 0;
  for (int i = 0; i < KERNELS; ++i)
    total += sum[i].seconds;
  qsort(sum, KERNELS, sizeof *sum, by_time);
  for (int i = 0; !st && i < KERNELS && sum[i].seconds > 0.01 * total; ++i)
    printf("    %7.2f ms %4d %s\n", sum[i].seconds / runs * 1e3, sum[i].count / runs,
           sum[i].name);
  return st;
}

int main(int argc, char **argv) {
  if (argc < 5)
    return 2;
  char error[512] = "";
  uint32_t count = (uint32_t)atoi(argv[4]), one, *ids = calloc(count ? count : 1, sizeof *ids);
  qd_engine_options o = {.capacity = count + 64, .chunk = CHUNK, .prewarm = 1, .overlap = 1,
                         .batch_verify = 1, .dflash_dir = argv[2]};
  qd_adapter *a = ids && count ? mg15_open(argv[1], argv[3], &o, error, sizeof error) : NULL;
  if (!a) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  mg15_engine *e = (mg15_engine *)a;
  for (uint32_t i = 0; i < count; ++i)
    ids[i] = 1000 + i * 7919u % 60000u;
  qd_engine_result r;
  int st = mg15_generate(a, ids, count, 1, &one, &r);
  printf("prompt of %u: %.2f s\n", count, r.first_id_s);
  printf("the scheduler expects");
  for (uint32_t i = 2; i <= MGDF_MAX_VERIFY; ++i)
    printf(" %.0f", e->costs.ms[i]);
  printf(" ms for 2 to %u rows, and %.3f per row and 1,024 positions\n", MGDF_MAX_VERIFY,
         e->costs.context);
  static const uint32_t widths[] = {1, 0, 2, 3, 4, 5, 6, 8, 12, 16, CHUNK};
  for (int p = 4; !st && p < argc; ++p) {
    uint32_t at = (uint32_t)atoi(argv[p]);
    if (at > count)
      at = count;
    for (size_t w = 0; !st && w < sizeof widths / sizeof *widths; ++w) {
      double wall[RUNS], gpu[RUNS];
      int runs = widths[w] == CHUNK ? 1 : RUNS;
      if (widths[w] == CHUNK && at < CHUNK)
        continue;
      for (int i = runs > 1 ? -2 : 0; !st && i < runs; ++i) {
        double t = now(), g = e->gpu_seconds;
        st = step(e, widths[w], at);
        if (i >= 0)
          wall[i] = now() - t, gpu[i] = e->gpu_seconds - g;
      }
      qsort(wall, (size_t)runs, sizeof *wall, by_value);
      qsort(gpu, (size_t)runs, sizeof *gpu, by_value);
      printf("at %u, %s %u: wall %.2f ms, GPU %.2f ms\n", at, widths[w] ? "rows" : "proposal",
             widths[w] ? widths[w] : MGDF_MAX_VERIFY, wall[runs / 2] * 1e3, gpu[runs / 2] * 1e3);
      if (!st && (widths[w] < 3 || widths[w] == 5 || widths[w] >= 16))
        st = profile(e, widths[w], at);
      fflush(stdout);
    }
  }
  if (st)
    fprintf(stderr, "%s\n", e->g.error);
  mg15_close(a);
  free(ids);
  return st != 0;
}
