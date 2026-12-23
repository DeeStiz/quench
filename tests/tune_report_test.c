// The text of `quench tune`, checked without Metal or a saved profile.
#include "../src/tune_report.h"
#include <assert.h>

static char out[8192];

static const char *print(const tune_plan *p, tune_report r) {
  FILE *f = tmpfile();
  assert(f);
  tune_report_print(f, p, &r);
  rewind(f);
  out[fread(out, 1, sizeof out - 1, f)] = 0;
  fclose(f);
  return out;
}

static int has(const char *text) { return strstr(out, text) != NULL; }

int main(void) {
  setenv("TZ", "UTC", 1);
  tzset();
  const time_t saved = 1798031460; // Dec 23, 2026, 13:11 UTC
  tune_plan p = tune_builtin();
  tune_report r = {.when = saved, .now = saved + 5400};

  assert(!strcmp(print(&p, r), "Already tuned for this Mac (Dec 23, 13:11). "
                               "All 23 settings match the defaults.\n"
                               "Run quench tune --refresh to measure again.\n"));
  p.projection[0][1] = 2;
  assert(!strcmp(print(&p, r), "Already tuned for this Mac (Dec 23, 13:11). "
                               "22 of 23 settings match the defaults.\n"
                               "Run quench tune --refresh to measure again.\n"));
  r.now = saved + 30 * 86400;
  print(&p, r);
  assert(has("(Dec 23, 2026)"));
  r.when = 0;
  print(&p, r);
  assert(has("Already tuned for this Mac. 22"));

  // Every setting counts, and each kind can differ.
  tune_plan all = p;
  for (int i = 0; i < 3; ++i) {
    for (int k = 1; k <= 4; ++k)
      all.projection[i][k] = 1;
    all.selector[i] = 2;
  }
  for (int k = 1; k <= 8; ++k)
    all.expert[k] = 4;
  print(&all, r);
  assert(has(" 0 of 23 settings"));

  r.origin = TUNE_MEASURED;
  print(&p, r);
  assert(!strncmp(out, "Tuned for this Mac. 22 of 23", 28));
  assert(has("next time it opens a Qwen4 model") && !has("--refresh"));
  r.origin = TUNE_UNSAVED;
  print(&p, r);
  assert(has("could not be saved") && !has("next time it opens"));

  r.origin = TUNE_READ;
  r.explain = 1;
  print(&p, r);
  assert(has("2048x8192 matrix, 1-4 rows     2* 2 2 2\n"));
  assert(has("2048x4096 matrix, 1-4 rows     split 2 2 2\n"));
  assert(has("shared expert, 1-8 rows        2 2 2 2 2 2 2 2\n"));
  assert(has("up to 8K, up to 32K, longer    wide wide wide\n"));

  // A quick model profile has chunks only, and new trials are used next time.
  r.explain = 0;
  r.model = "Qwen4-Test";
  r.nvfp4 = 1;
  r.model_measured = 1;
  r.chunk[AUTO] = 1024;
  r.chunk[MEMORY] = 512;
  print(&p, r);
  assert(has("Qwen4-Test with the NVFP4 cache:\n"));
  assert(has("are read 1024 at a time (default 2048)"));
  assert(!has("memory") && !has("MTP") && !has("DFlash2") && !has("--refresh"));
  assert(has("next time it opens"));
  r.explain = 1;
  r.mtp_tried = r.draft_tried = 1;
  print(&p, r);
  assert(has("--optimize memory, 512 at a time") && !has("--optimize latency"));
  assert(has("MTP keeps its default") && has("DFlash2 keeps its default"));
  r.mtp = 3;
  r.cap = 4;
  r.slope = 0.14;
  r.nvfp4 = 0;
  print(&p, r);
  assert(has("BF16") && has("MTP drafts 3 deep") && has("up to 4 rows") && has("0.140"));
  assert(!has("keeps its default"));
  puts("tune report checks passed");
}
