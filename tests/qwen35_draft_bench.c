// Time a Qwen3.5 model with its DFlash2 draft on the GPU: a one-row step,
// verify blocks of 2-8 rows and a pass of the draft (contents are arbitrary).
// Then decode prompts of token IDs from stdin, one per line, plainly and with
// the draft, and check that both write the same IDs.
//   qwen35_draft_bench MODEL DRAFT METALLIB POSITION [TOKENS] < IDS
//   qwen35_draft_bench MODEL DRAFT METALLIB POSITION --save-costs FILE [CAP]
#define Q35_DRAFT_BENCH // the costs that choose a width can be set
#include "../src/qwen35.c"

enum { RUNS = 15, MAX_PROMPT = 8192, MAX_REPLY = 1024 };

static int by_value(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// rows 0: the draft. Median wall milliseconds, or -1.
static double step_ms(q35_engine *e, uint32_t rows, uint32_t at) {
  uint32_t ids[Q35_VERIFY_ROWS], out[Q35_VERIFY_ROWS];
  double wall[RUNS];
  for (uint32_t i = 0; i < Q35_VERIFY_ROWS; ++i)
    ids[i] = 1000 + 37 * i;
  for (int i = -2; i < RUNS; ++i) {
    qd_step_pipeline pipe = {0};
    e->pos = at;
    double t = now();
    int st = !rows       ? propose(e, ids[0], Q35_VERIFY_ROWS - 1u, out, 0) < 0
             : rows == 1 ? run_row_pipelined(e, ids[0], 0, &pipe, out)
                         : run_verify(e, ids, rows);
    if (i >= 0)
      wall[i] = now() - t;
    qd_step_discard(&pipe);
    if (st)
      return -1;
  }
  qsort(wall, RUNS, sizeof *wall, by_value);
  return wall[RUNS / 2] * 1e3;
}

typedef struct {
  uint32_t ids[MAX_REPLY], count;
} reply;

static int keep(void *context, uint32_t *ids, uint32_t count) {
  reply *r = context;
  for (uint32_t i = 0; i < count && r->count < MAX_REPLY; ++i)
    r->ids[r->count++] = ids[i];
  return 0;
}

// One prompt, plainly and then with the draft. Adds to the totals: seconds and
// IDs after the first of either, then the prompts whose replies differ.
static int decode(q35_engine *e, const uint32_t *ids, uint32_t n, uint32_t tokens, int sampled,
                  double total[5]) {
  static const uint32_t stops[] = {248044, 248046};
  static reply out[2];
  qd_engine_result r[2] = {0};
  qd_checkpoint *draft = e->draft_ck;
  for (int drafted = 0; drafted < 2; ++drafted) {
    qd_engine_sampling s = {.temperature = 0.7f, .top_p = 0.95f, .top_k = 20, .seed = 7};
    qd_engine_request q = {.ids = ids, .count = n, .max_tokens = tokens, .stops = stops,
                           .stop_count = 2, .emit = keep, .context = &out[drafted],
                           .sampling = sampled ? &s : NULL};
    out[drafted].count = 0;
    e->draft_ck = drafted ? draft : NULL;
    int st = q35_stream((qd_adapter *)e, &q, &r[drafted]);
    e->draft_ck = draft;
    if (st)
      return -1;
    total[drafted] += r[drafted].decode_wall_s;
    total[2 + drafted] += out[drafted].count - 1u;
  }
  int same = out[0].count == out[1].count &&
             !memcmp(out[0].ids, out[1].ids, out[0].count * sizeof *ids);
  total[4] += !same;
  printf("%s %4u + %3u IDs: %.1f -> %.1f tok/s, accepted %u of %u, %u steps, %u verified, %s\n",
         sampled ? "sampled" : "greedy ", n, out[1].count,
         (out[0].count - 1u) / r[0].decode_wall_s, (out[1].count - 1u) / r[1].decode_wall_s,
         r[1].mtp[1], r[1].mtp[0], r[1].mtp[2], r[1].mtp[3], same ? "same IDs" : "DIFFERENT IDS");
  fflush(stdout);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 5)
    return 2;
  char error[512] = "";
  int save = argc > 5 && !strcmp(argv[5], "--save-costs");
  uint32_t at = 0, cap = Q35_VERIFY_ROWS;
  if (save && qd_cost_args(argc, argv, &at, &cap))
    return 2;
  if (!save)
    at = (uint32_t)atoi(argv[4]);
  uint32_t tokens = !save && argc > 5 ? (uint32_t)atoi(argv[5]) : 200;
  if (at > MAX_PROMPT - Q35_VERIFY_ROWS || !tokens || tokens > MAX_REPLY)
    return 2;
  qd_engine_options o = {.capacity = MAX_PROMPT + MAX_REPLY, .chunk = 2048, .prewarm = 1,
                         .overlap = 1, .batch_verify = 1, .dflash_dir = argv[2],
                         .dflash_max_rows = cap};
  qd_draft_costs costs = {.cap = cap};
  double opened = now(), *ms = costs.ms;
  q35_engine *e = (q35_engine *)q35_open(argv[1], argv[3], &o, error, sizeof error);
  if (!e) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  printf("opened in %.1f s\n", now() - opened);
  int st = 0;
  drafts_on(e, NULL);
  for (uint32_t rows = 0; !st && rows <= cap; ++rows) {
    st = (ms[rows] = step_ms(e, rows, at)) < 0;
    printf("%s %u: %.2f ms\n", rows ? "rows" : "draft", rows, ms[rows]);
  }
  if (save && !st) {
    st = qd_save_draft_costs(argv[6], q35_cost_model(e, argv[1], argv[3]), at, &costs);
    if (st)
      fprintf(stderr, "cannot save Qwen3.5 draft costs (use a fresh path)\n");
    q35_close((qd_adapter *)e);
    return st != 0;
  }
  if (!st) {
    k_plain_cost = ms[1] / ms[3];
    k_row_slope = (ms[Q35_VERIFY_ROWS] / ms[3] - 1) / (Q35_VERIFY_ROWS - 3);
    printf("k_row_slope %.4f, k_plain_cost %.3f\n", k_row_slope, k_plain_cost);
  }
  static uint32_t ids[MAX_PROMPT];
  double total[2][5] = {0};
  char *line = NULL;
  size_t room = 0;
  while (!st && getline(&line, &room, stdin) > 0) {
    uint32_t n = 0;
    for (char *from = line, *end; n < MAX_PROMPT; from = end) {
      unsigned long id = strtoul(from, &end, 10);
      if (end == from)
        break;
      ids[n++] = (uint32_t)id;
    }
    for (int sampled = 0; !st && n && sampled < 2; ++sampled)
      st = decode(e, ids, n, tokens, sampled, total[sampled]);
  }
  free(line);
  for (int i = 0; !st && i < 2; ++i)
    if (total[i][2] > 0)
      printf("%s in all: %.1f -> %.1f tok/s, %.0f replies differ\n", i ? "sampled" : "greedy",
             total[i][2] / total[i][0], total[i][3] / total[i][1], total[i][4]);
  if (st)
    fprintf(stderr, "%s\n", e->f.error);
  q35_close((qd_adapter *)e);
  return st || total[0][4] || total[1][4];
}
