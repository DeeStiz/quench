// Gemma 4 with its draft model, on the GPU.
//   gemma4_draft_bench MODEL DRAFT METALLIB TOKENS [DUMP] < PROMPTS
// PROMPTS has the token IDs of one prompt per line, the longest first.
// GEMMA4_BENCH_IDS names a new text file for cross-build comparisons. Each line:
// zero-based prompt index, greedy/sampled, plain/copies/drafts, output count, IDs.
//
// After the first prompt it times a one-row step, blocks of checked rows and runs
// of draft steps, and sets the costs that choose how much to draft. DUMP gets what
// tests/gemma4_draft_reference.py needs to repeat the draft steps on the CPU.
// Then every prompt is decoded plainly, with copies, and with the draft model as
// well, in a changing order, greedy and sampled. All replies must have the same IDs.
#define GEMMA4_DRAFT_BENCH
#include "../src/gemma4.c"
#define fail draft_fail
#include "../src/gemma4_draft_run.c"
#undef fail

enum { RUNS = 9, MAX_PROMPT = 8192, MAX_REPLY = 512, DUMP_STEPS = 4 };
enum { PLAIN, COPIES, DRAFTS, MODES };

static int by_value(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// Median wall milliseconds of `drafts` draft steps, or of a step of `rows` rows. The
// contents are arbitrary, and the cache keeps its first `at` rows.
static double step_ms(gemma *e, uint32_t drafts, uint32_t rows, uint32_t at) {
  uint32_t ids[GEMMA4_STEP_ROWS], out[MAX_STEPS];
  float confidence[MAX_STEPS];
  double wall[RUNS];
  for (uint32_t i = 0; i < GEMMA4_STEP_ROWS; ++i)
    ids[i] = 1000 + 37 * i;
  for (int i = -2; i < RUNS; ++i) {
    qd_step_pipeline pipe = {0};
    gemma4_draft_runner runner = draft_runner(e);
    int st;
    if (rows == 1 && !drafts) {
      // The second of two steps, which the first one has encoded.
      stage_inputs(e, ids, at, 1u, NULL);
      st = qd_step_run(&e->cache, &pipe, at, 1, build_one, e, e->ops, &e->gpu_s, e->error,
                       sizeof e->error);
      double t = now();
      stage_inputs(e, ids, at + 1u, 1u, NULL);
      st = st || qd_step_run(&e->cache, &pipe, at + 1u, 1, build_one, e, e->ops, &e->gpu_s,
                             e->error, sizeof e->error);
      if (i >= 0)
        wall[i] = now() - t;
    } else {
      double t = now();
      st = drafts ? draft(e->drafter, &runner, e->x, 0, at, ids[0], drafts, out, confidence)
                  : forward(e, ids, at, rows, 1, rows, NULL);
      if (i >= 0)
        wall[i] = now() - t;
    }
    qd_step_discard(&pipe);
    if (st)
      return -1;
  }
  qsort(wall, RUNS, sizeof *wall, by_value);
  return wall[RUNS / 2] * 1e3;
}

// Least squares: y = a + b x.
static void line(const double *x, const double *y, int n, double *a, double *b) {
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (int i = 0; i < n; ++i)
    sx += x[i], sy += y[i], sxx += x[i] * x[i], sxy += x[i] * y[i];
  *b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
  *a = (sy - *b * sx) / n;
}

static int measure(gemma *e, uint32_t at) {
  static const double drafts[] = {1, 2, 4, 7}, rows[] = {2, 3, 5, 8};
  double d[4], v[4], plain = step_ms(e, 0, 1, at);
  int bad = plain < 0;
  for (int i = 0; !bad && i < 4; ++i)
    bad = (d[i] = step_ms(e, (uint32_t)drafts[i], 0, at)) < 0 ||
          (v[i] = step_ms(e, 0, (uint32_t)rows[i], at)) < 0;
  if (bad)
    return -1;
  double fixed_d, fixed_v, per_d, per_v;
  line(drafts, d, 4, &fixed_d, &per_d);
  line(rows, v, 4, &fixed_v, &per_v);
  gemma4_draft_costs c = {(float)(per_d / plain), (float)(per_v / plain),
                          (float)((fixed_d + fixed_v + per_v) / plain - 1)};
  if (c.fixed < 0)
    c.fixed = 0;
  printf("step %.2f ms; drafts 1/2/4/7: %.2f %.2f %.2f %.2f; rows 2/3/5/8: %.2f %.2f %.2f %.2f\n",
         plain, d[0], d[1], d[2], d[3], v[0], v[1], v[2], v[3]);
  printf("costs in steps: draft %.3f, row %.3f, fixed %.3f (built in: %.3f, %.3f, %.3f)\n", c.draft,
         c.row, c.fixed, e->drafter->costs.draft, e->drafter->costs.row, e->drafter->costs.fixed);
  if (!getenv("GEMMA4_BUILT_IN_COSTS"))
    e->drafter->costs = c;
  return 0;
}

static int put(FILE *f, uint32_t buffer, size_t at, size_t bytes) {
  return fwrite((const char *)stage_data(buffer) + at, 1, bytes, f) != bytes;
}

// The caches that the draft reads, oldest position first, then the target's norm,
// its residual row, and for one to four steps the input, token and logits of the
// last one.
static int dump(gemma *e, const char *path, uint32_t pos) {
  const gemma4_draft *d = &e->drafter->model;
  uint32_t T = d->target, id = *(uint32_t *)stage_data(e->token), out[MAX_STEPS];
  float confidence[MAX_STEPS];
  gemma4_draft_runner runner = draft_runner(e);
  FILE *f = fopen(path, "wb");
  if (!f)
    return fail(e, "cannot write %s", path);
  uint32_t rows = pos < e->cfg.window ? pos : e->cfg.window;
  const uint32_t head[] = {T, d->hidden, d->ff, d->heads, e->cfg.kv_heads, e->cfg.global_kv_heads,
                           rows, pos, id, DUMP_STEPS, d->vocab};
  int bad = fwrite(head, sizeof head, 1, f) != 1;
  for (int full = 0; full < 2; ++full) {
    const gemma4_layer *l = &e->roles.layers[0];
    for (uint32_t i = 0; i < e->cfg.layers; ++i)
      if (gemma4_owns_kv(&e->cfg, i) && e->cfg.layer_is_full[i] == full)
        l = &e->roles.layers[i];
    size_t row = full ? (size_t)e->cfg.global_kv_heads * 1024u : (size_t)e->cfg.kv_heads * 512u;
    for (int values = 0; values < 2; ++values)
      for (uint32_t p = full ? 0 : pos - rows; p < pos; ++p)
        bad |= put(f, values ? l->vc : l->kc, p % l->slots * row, row);
  }
  bad |= put(f, e->last, 0, T * 2u);
  for (uint32_t n = 1; !bad && n <= DUMP_STEPS; ++n) {
    bad = draft(e->drafter, &runner, e->last, 0, pos, id, n, out, confidence);
    bad = bad || put(f, d->buffer[G4D_PAIR], 0, T * 4u) || fwrite(&out[n - 1], 4, 1, f) != 1 ||
          fwrite(&confidence[n - 1], 4, 1, f) != 1 ||
          put(f, d->buffer[G4D_LOGITS], 0, d->vocab * 2u);
  }
  return fclose(f) || bad ? fail(e, "cannot write %s", path) : 0;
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

typedef struct {
  double seconds[MODES], ids[MODES];
  uint32_t drafted, accepted, blocks, copied, differ;
} totals;

static int decode(gemma *e, const uint32_t *ids, uint32_t n, uint32_t tokens, int sampled, int prompt,
                  totals *sum, FILE *record) {
  static const uint32_t stops[] = {1, 106, 50};
  static reply out[MODES];
  qd_engine_result r[MODES] = {0};
  gemma4_drafter *drafter = e->drafter;
  uint32_t gram = e->gram;
  for (int k = 0; k < MODES; ++k) {
    int mode = (prompt + sampled + k) % MODES;
    qd_engine_sampling s = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 64, .seed = 7};
    qd_engine_request q = {.ids = ids, .count = n, .max_tokens = tokens, .stops = stops,
                           .stop_count = 3, .emit = keep, .context = &out[mode],
                           .sampling = sampled ? &s : NULL};
    out[mode].count = 0;
    e->drafter = mode == DRAFTS ? drafter : NULL;
    e->gram = mode == PLAIN ? 0 : gram;
    int st = run(e, &q, NULL, &r[mode]);
    e->drafter = drafter;
    e->gram = gram;
    if (st)
      return -1;
    sum->seconds[mode] += r[mode].decode_wall_s;
    sum->ids[mode] += out[mode].count - 1u;
  }
  // Serialize after all three timed runs, always in the same order.
  if (record) {
    static const char *const names[MODES] = {"plain", "copies", "drafts"};
    for (int m = 0; m < MODES; ++m) {
      if (!out[m].count || out[m].count != r[m].generated)
        return fail(e, "incomplete reply for prompt %d, %s", prompt, names[m]);
      fprintf(record, "%d %s %s %u", prompt, sampled ? "sampled" : "greedy", names[m], out[m].count);
      for (uint32_t i = 0; i < out[m].count; ++i)
        fprintf(record, " %u", out[m].ids[i]);
      fputc('\n', record);
    }
    if (ferror(record))
      return fail(e, "cannot write GEMMA4_BENCH_IDS");
  }
  int same[MODES] = {1, 1, 1};
  for (int m = COPIES; m < MODES; ++m) {
    same[m] = out[m].count == out[0].count &&
              !memcmp(out[m].ids, out[0].ids, out[0].count * sizeof *ids);
    // Copies on their own keep the kernels they had, which for a GGUF file can
    // round differently: only the draft model's replies must match.
    sum->differ += m == DRAFTS && !same[m];
  }
  if (!same[DRAFTS]) {
    uint32_t i = 0;
    while (i < out[0].count && i < out[2].count && out[0].ids[i] == out[2].ids[i])
      ++i;
    printf("apart from ID %u, position %u\n", i, n + i);
  }
  const qd_engine_result *d = &r[DRAFTS];
  uint32_t drafted = d->mtp[0] - d->copy[1], accepted = d->mtp[1] - d->copy[2];
  sum->drafted += drafted, sum->accepted += accepted;
  sum->blocks += d->mtp[3] - d->copy[0], sum->copied += d->copy[2];
  printf("%s %4u + %3u IDs: plain %.1f, copies %.1f%s, drafts %.1f tok/s; drafts accepted %u of %u "
         "in %u blocks, %u IDs copied, %u steps, %s\n",
         sampled ? "sampled" : "greedy ", n, out[0].count,
         (out[0].count - 1u) / r[0].decode_wall_s, (out[1].count - 1u) / r[1].decode_wall_s,
         same[1] ? "" : " (other IDs)", (out[2].count - 1u) / r[2].decode_wall_s, accepted, drafted,
         d->mtp[3] - d->copy[0], d->copy[2], d->mtp[2], same[2] ? "same IDs" : "DIFFERENT IDS");
  fflush(stdout);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 5)
    return 2;
  char error[512] = "";
  uint32_t tokens = (uint32_t)atoi(argv[4]);
  if (!tokens || tokens > MAX_REPLY)
    return 2;
  qd_engine_options o = {.capacity = MAX_PROMPT + MAX_REPLY, .chunk = 2048, .prewarm = 1,
                         .overlap = 1, .batch_verify = 1, .copy_gram = 8, .dflash_dir = argv[2]};
  double opened = now();
  gemma *e = (gemma *)open_model(argv[1], argv[3], &o, error, sizeof error);
  if (!e) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  printf("%s kernels, opened in %.1f s\n", e->steps ? "step" : "row", now() - opened);
  static uint32_t ids[MAX_PROMPT];
  totals sum[2] = {0};
  const char *path = getenv("GEMMA4_BENCH_IDS");
  FILE *record = NULL;
  char *text = NULL;
  size_t room = 0;
  int st = 0;
  for (int prompt = 0; !st && getline(&text, &room, stdin) > 0; ++prompt) {
    uint32_t n = 0;
    for (char *from = text, *end; n < MAX_PROMPT; from = end) {
      unsigned long id = strtoul(from, &end, 10);
      if (end == from)
        break;
      ids[n++] = (uint32_t)id;
    }
    if (n < 2)
      continue;
    if (!prompt) {
      static reply one;
      qd_engine_result r = {0};
      qd_engine_request q = {.ids = ids, .count = n, .max_tokens = 1, .emit = keep, .context = &one};
      st = run(e, &q, NULL, &r) || (argc > 5 && dump(e, argv[5], n)) || measure(e, n);
    }
    if (!st && path && !record && !(record = fopen(path, "wx")))
      st = fail(e, "cannot create %s", path);
    for (int sampled = 0; !st && sampled < 2; ++sampled)
      st = decode(e, ids, n, tokens, sampled, prompt, &sum[sampled], record);
  }
  free(text);
  if (!st && path && (!record || ferror(stdin)))
    st = fail(e, "missing prompts or input error for GEMMA4_BENCH_IDS");
  if (record && fclose(record))
    st = fail(e, "cannot close %s", path);
  for (int i = 0; !st && i < 2; ++i)
    if (sum[i].ids[0] > 0)
      printf("%s in all: plain %.1f, copies %.1f, drafts %.1f tok/s; accepted %u of %u in %u blocks; "
             "%u replies differ\n", i ? "sampled" : "greedy", sum[i].ids[0] / sum[i].seconds[0],
             sum[i].ids[1] / sum[i].seconds[1], sum[i].ids[2] / sum[i].seconds[2], sum[i].accepted,
             sum[i].drafted, sum[i].blocks, sum[i].differ);
  if (st)
    fprintf(stderr, "%s\n", e->error);
  close_model((qd_adapter *)e);
  return st || sum[0].differ || sum[1].differ;
}
