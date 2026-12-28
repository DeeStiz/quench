// The text `quench tune` prints. No Metal here, so any machine can test it.
#include "tune_report.h"
#include "kv_cache.h"

enum { SETTINGS = 23 };

tune_plan tune_builtin(void) {
  tune_plan p = {.selector = {1, 1, 1}, .active = 1};
  for (int i = 0; i < 3; ++i)
    for (int r = 1; r <= 4; ++r)
      p.projection[i][r] = r == 1 ? 8 : 2;
  for (int r = 1; r <= 8; ++r)
    p.expert[r] = 2;
  return p;
}

static int matching(const tune_plan *a, const tune_plan *b) {
  int same = 0;
  for (int i = 0; i < 3; ++i) {
    for (int r = 1; r <= 4; ++r)
      same += a->projection[i][r] == b->projection[i][r];
    same += a->selector[i] == b->selector[i];
  }
  for (int r = 1; r <= 8; ++r)
    same += a->expert[r] == b->expert[r];
  return same;
}

static void when(char *out, size_t size, time_t t, time_t now) {
  struct tm at, today;
  char month[16];
  *out = 0;
  if (!t || !localtime_r(&t, &at) || !localtime_r(&now, &today) ||
      !strftime(month, sizeof month, "%b", &at))
    return;
  if (at.tm_year == today.tm_year)
    snprintf(out, size, " (%s %d, %02d:%02d)", month, at.tm_mday, at.tm_hour, at.tm_min);
  else
    snprintf(out, size, " (%s %d, %d)", month, at.tm_mday, at.tm_year + 1900);
}

static void row(FILE *f, const char *label, const int *mine, const int *builtin, int count,
                const char *const names[9]) {
  fprintf(f, "  %-30s", label);
  for (int i = 0; i < count; ++i)
    fprintf(f, " %s%s", names[mine[i]], mine[i] == builtin[i] ? "" : "*");
  fputc('\n', f);
}

static void details(FILE *f, const tune_plan *p, const tune_plan *b) {
  static const char *const groups[9] = {"?", "1", "2", "?", "4", "?", "?", "?", "split"};
  static const char *const widths[9] = {"?", "wide", "narrow", "?", "?", "?", "?", "?", "?"};
  static const char *const matrices[3] = {"2048x8192 matrix, 1-4 rows", "2048x4096 matrix, 1-4 rows",
                                          "4096x2048 matrix, 1-4 rows"};
  fputs("\nSIMD groups per threadgroup (* differs from the default):\n", f);
  for (int i = 0; i < 3; ++i)
    row(f, matrices[i], p->projection[i] + 1, b->projection[i] + 1, 4, groups);
  row(f, "shared expert, 1-8 rows", p->expert + 1, b->expert + 1, 8, groups);
  fputs("Sparse attention selector:\n", f);
  row(f, "up to 8K, up to 32K, longer", p->selector, b->selector, 3, widths);
}

static void model(FILE *f, const tune_report *r) {
  static const char *const goals[4] = {"auto", "latency", "throughput", "memory"};
  fprintf(f, "\n%s with the %s cache:\n", r->model, qd_kv_display(r->nvfp4));
  if (r->chunk[AUTO])
    fprintf(f, "  Prompts up to 4,096 tokens are read %d at a time (default 2048).\n", r->chunk[AUTO]);
  if (r->explain)
    for (int i = LATENCY; i <= MEMORY; ++i)
      if (r->chunk[i])
        fprintf(f, "  With --optimize %s, %d at a time.\n", goals[i], r->chunk[i]);
  if (r->mtp)
    fprintf(f, "  MTP drafts %d deep (default 2).\n", r->mtp);
  else if (r->mtp_tried)
    fputs("  MTP keeps its default. No depth gave the same output as plain decoding.\n", f);
  if (r->cap) {
    fprintf(f, "  DFlash2 checks up to %d rows at once (default 8).\n", r->cap);
    if (r->explain && r->slope > 0)
      fprintf(f, "  DFlash2 cost per row is %.3f (default 0.082).\n", r->slope);
  } else if (r->draft_tried)
    fputs("  DFlash2 keeps its default. No row limit gave the same output as plain decoding.\n", f);
}

void tune_report_print(FILE *f, const tune_plan *plan, const tune_report *r) {
  tune_plan builtin = tune_builtin();
  int same = matching(plan, &builtin);
  char date[48];
  when(date, sizeof date, r->when, r->now);
  if (r->origin == TUNE_READ)
    fprintf(f, "Already tuned for this Mac%s. ", date);
  else
    fputs("Tuned for this Mac. ", f);
  if (same == SETTINGS)
    fprintf(f, "All %d settings match the defaults.\n", SETTINGS);
  else
    fprintf(f, "%d of %d settings match the defaults.\n", same, SETTINGS);
  if (r->explain)
    details(f, plan, &builtin);
  if (r->model)
    model(f, r);
  if (r->explain || r->model)
    fputc('\n', f);
  if (r->origin == TUNE_READ && !r->model_measured)
    fputs("Run quench tune --refresh to measure again.\n", f);
  else if (r->origin != TUNE_UNSAVED)
    fputs("Quench uses them the next time it opens a Qwen4 model.\n", f);
  else
    fputs("They could not be saved, so Quench will not use them.\n", f);
}
