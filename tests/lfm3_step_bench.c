// Time LFM3 decode steps on the GPU: one plain row, verified blocks of 1-16
// rows and one draft, then each step's time by kernel. Contents are arbitrary.
//   lfm3_step_bench MODEL DRAFT METALLIB POSITION [profile]
//   lfm3_step_bench MODEL DRAFT METALLIB POSITION --save-costs FILE [CAP]
// Or check whole blocks and print each slot's confidence up to the first
// rejection, for prompts of token IDs on stdin, one per line:
//   lfm3_step_bench MODEL DRAFT METALLIB 0 calibrate < IDS
// or time the same replies as the engine would decode them (decode < IDS).
#define LFM3_CALIBRATE
#include "../src/lfm3.c"

enum { RUNS = 41 };

static int by_value(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// rows 0: the draft. -1: a plain row through the decode loop's path.
static int step(lfm3_engine *e, int rows, uint32_t at) {
  uint32_t ids[LFM3_VERIFY_ROWS], out[LFM3_VERIFY_ROWS];
  for (uint32_t i = 0; i < LFM3_VERIFY_ROWS; ++i)
    ids[i] = 1000 + 37 * i;
  e->run.pos = at;
  if (!rows)
    return propose(e, ids[0], e->max_drafts, out, 0) < 0;
  if (rows < 0) {
    qd_step_pipeline p = {0};
    int st = qd_rows_step(&e->run, ids[0], 0, &p);
    qd_step_discard(&p);
    return st;
  }
  return qd_rows_run(&e->run, ids, (uint32_t)rows, QD_ROWS_VERIFY);
}

typedef struct {
  char name[48];
  double seconds;
  int count;
} kernel_time;

static int profile(lfm3_engine *e, int rows, uint32_t at) {
  kernel_time sum[128] = {0};
  int used = 0;
  if (stage_profile_dispatches(1))
    return -1;
  for (int run = 0; run < 8; ++run)
    if (step(e, rows, at))
      return -1;
  uint32_t n = stage_stamp_count();
  for (uint32_t k = 0; k + 1 < n; ++k) {
    const char *name = stage_stamp_kernel(k);
    int i = 0;
    while (i < used && strcmp(sum[i].name, name))
      ++i;
    if (i == 128)
      return -1;
    if (i == used)
      snprintf(sum[used++].name, sizeof sum[0].name, "%s", name);
    sum[i].seconds += stage_stamp_seconds(k + 1) - stage_stamp_seconds(k);
    ++sum[i].count;
  }
  double total = n ? stage_stamp_seconds(n - 1) : 0;
  printf("rows %d: %.2f ms over %u intervals\n", rows, total * 1e3, n ? n - 1 : 0);
  for (int i = 0; i < used; ++i)
    if (sum[i].seconds > 0.02 * total)
      printf("  %6.3f ms %4d %s\n", sum[i].seconds * 1e3, sum[i].count, sum[i].name);
  return stage_profile_dispatches(0);
}

// Each prompt decodes 200 IDs, greedily and then at temperature 0.7.
static int calibrate(qd_adapter *a) {
  static uint32_t ids[4096];
  char *line = NULL;
  size_t room = 0;
  int st = 0;
  for (int prompt = 0; !st && getline(&line, &room, stdin) > 0; ++prompt) {
    uint32_t n = 0;
    for (char *at = line, *end; n < 4096; at = end) {
      unsigned long id = strtoul(at, &end, 10);
      if (end == at)
        break;
      ids[n++] = (uint32_t)id;
    }
    uint32_t stop = 124900;
    for (int sampled = 0; !st && sampled < 2; ++sampled) {
      qd_engine_sampling s = {.temperature = 0.7f, .top_p = 1.0f, .top_k = 50, .seed = 7};
      qd_engine_request q = {.ids = ids, .count = n, .max_tokens = 200, .stops = &stop,
                             .stop_count = 1, .sampling = sampled ? &s : NULL};
      qd_engine_result r;
      printf("prompt %d %s\n", prompt, sampled ? "sampled" : "greedy");
      st = lfm3_stream(a, &q, &r);
      double n_out = r.generated > 1 ? r.generated - 1 : 1, steps = r.mtp[2] ? r.mtp[2] : 1;
      if (!st && !calibrating)
        printf("  %u IDs, %.0f tok/s, %.2f IDs per step, step %.2f ms (GPU %.2f), "
               "%u graphs, %u evicted\n", r.generated, n_out / r.decode_wall_s, n_out / steps,
               r.decode_wall_s / steps * 1e3, r.decode_gpu_s / steps * 1e3, r.variants,
               r.evictions);
    }
  }
  free(line);
  return st;
}

int main(int argc, char **argv) {
  if (argc < 5)
    return 2;
  char error[512] = "";
  int save = argc > 5 && !strcmp(argv[5], "--save-costs");
  uint32_t at = 0, cap = LFM3_VERIFY_ROWS;
  if (save && (!strcmp(argv[2], "-") || qd_cost_args(argc, argv, &at, &cap)))
    return 2;
  if (!save)
    at = (uint32_t)atoi(argv[4]);
  calibrating = argc > 5 && !strcmp(argv[5], "calibrate");
  int fit = calibrating || (argc > 5 && !strcmp(argv[5], "decode"));
  qd_engine_options o = {.capacity = fit ? 8192 : at + 64, .chunk = 2048, .prewarm = 1, .overlap = 1,
                         .batch_verify = 1, .dflash_dir = strcmp(argv[2], "-") ? argv[2] : NULL,
                         .dflash_max_rows = save ? cap : argc > 6 ? (uint32_t)atoi(argv[6]) : 0};
  qd_draft_costs costs = {.cap = cap};
  double opened = qd_rows_now();
  qd_adapter *engine = lfm3_open(argv[1], argv[3], &o, error, sizeof error);
  if (!engine) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  lfm3_engine *e = (lfm3_engine *)engine;
  fprintf(stderr, "opened in %.2f s\n", qd_rows_now() - opened);
  int st = fit ? calibrate(engine) : 0;
  for (int rows = fit ? LFM3_VERIFY_ROWS + 1 : -1; !st && rows <= (int)cap; ++rows) {
    if (save && rows == 1)
      continue; // the one-row alternative uses the plain path
    double wall[RUNS], gpu[RUNS];
    for (int i = -3; !st && i < RUNS; ++i) {
      double t = qd_rows_now(), g = e->run.gpu_seconds;
      st = step(e, rows, at);
      if (i >= 0)
        wall[i] = qd_rows_now() - t, gpu[i] = e->run.gpu_seconds - g;
    }
    if (st)
      break;
    qsort(wall, RUNS, sizeof *wall, by_value);
    costs.ms[rows < 0 ? 1 : rows] = wall[RUNS / 2] * 1e3;
    qsort(gpu, RUNS, sizeof *gpu, by_value);
    printf("%s %d: wall %.3f ms, GPU %.3f ms\n", rows < 0 ? "plain" : rows ? "verify" : "draft",
           rows < 0 ? 1 : rows, wall[RUNS / 2] * 1e3, gpu[RUNS / 2] * 1e3);
  }
  if (save && !st) {
    st = qd_save_draft_costs(argv[6], lfm3_cost_model(e, argv[1], argv[3]), at, &costs);
    if (st)
      fprintf(stderr, "cannot save LFM3 draft costs (use a fresh path)\n");
  }
  static const int shown[] = {-1, 0, 2, 6, 16};
  for (int i = 0; !st && argc > 5 && !fit && !save && i < 5; ++i)
    st = profile(e, shown[i], at);
  if (st)
    fprintf(stderr, "%s\n", e->g.error);
  lfm3_close(engine);
  return st != 0;
}
