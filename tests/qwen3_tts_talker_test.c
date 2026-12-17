// Qwen3-TTS talker and code predictor on Metal against the PyTorch reference
// (tools/qwen3_tts_reference.py). GPU: run only in a quench-build gpu window.
//
//   build/qwen3_tts_talker_test MODEL SAMPLED_REF [GREEDY_REF] [--codes-out FILE]
//
// 1. Teacher-forced: prefill with SAMPLED_REF/prefill, force every frame's
//    codes and compare the talker state, talker logits and all predictor
//    logits with the reference (relative L2 per row, argmax agreement).
// 2. Free-running greedy for 40 frames from GREEDY_REF/prefill, compared with
//    GREEDY_REF/codes; reports where it first diverges and the reference's
//    top-1/top-2 margin there.
// 3. Sampled with generation_config.json (seed 1) until EOS: every choice is
//    recomputed on the CPU from the raw logits and the frame's uniforms.
#include "../src/qwen3_tts.h"
#include "../src/qwen3_tts_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double LIMIT = 1e-3; // relative L2; float32 against float32

static void *load(const char *dir, const char *name, size_t *bytes) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "%s: cannot open\n", path);
    exit(2);
  }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *p = malloc((size_t)n + 1);
  if (!p || fread(p, 1, (size_t)n, f) != (size_t)n) {
    fprintf(stderr, "%s: cannot read\n", path);
    exit(2);
  }
  fclose(f);
  *bytes = (size_t)n;
  return p;
}

// Relative L2 error; infinite when either side has a NaN or infinity, so a
// bad native row or reference dump fails the tolerance instead of vanishing
// from a max (NaN compares false).
static double rel_l2(const float *a, const float *b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(a[i]) || !isfinite(b[i]))
      return INFINITY;
    double d = (double)a[i] - b[i];
    num += d * d, den += (double)b[i] * b[i];
  }
  return sqrt(num / (den > 0 ? den : 1));
}

static uint32_t argmax(const float *x, uint32_t n) {
  uint32_t best = 0;
  for (uint32_t i = 1; i < n; ++i)
    if (x[i] > x[best])
      best = i;
  return best;
}

static double ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int by_value(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x > y;
}
static double median(double *v, int n) {
  if (n <= 0)
    return 0;
  qsort(v, (size_t)n, sizeof *v, by_value);
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// Upstream's codebook-0 processors applied to raw logits (in place).
static void process(const qt_config *c, float *l, const unsigned char *seen, uint32_t frame,
                    float penalty) {
  uint32_t V = c->talker.vocab;
  for (uint32_t i = 0; i < V; ++i) {
    if (seen[i])
      l[i] = l[i] < 0 ? l[i] * penalty : l[i] / penalty;
    if (i >= V - 1024 && i != c->codec_eos)
      l[i] = -INFINITY;
  }
  if (frame < 2)
    l[c->codec_eos] = -INFINITY;
}

static float margin(const float *l, uint32_t n) {
  uint32_t a = argmax(l, n);
  float second = -INFINITY;
  for (uint32_t i = 0; i < n; ++i)
    if (i != a && l[i] > second)
      second = l[i];
  return l[a] - second;
}

// Is choice consistent with temperature + top-k + inverse-CDF (ID order) at u?
static int sample_ok(const float *raw, uint32_t n, float temperature, uint32_t k, float u,
                     uint32_t choice, double *slack) {
  float *x = malloc(n * sizeof *x);
  uint32_t *order = malloc(n * sizeof *order);
  for (uint32_t i = 0; i < n; ++i)
    x[i] = raw[i] / temperature, order[i] = i;
  if (k > n)
    k = n;
  // Partial selection sort for the top k (ties by lower ID).
  for (uint32_t i = 0; i < k; ++i) {
    uint32_t b = i;
    for (uint32_t j = i + 1; j < n; ++j)
      if (x[order[j]] > x[order[b]] || (x[order[j]] == x[order[b]] && order[j] < order[b]))
        b = j;
    uint32_t t = order[i];
    order[i] = order[b], order[b] = t;
  }
  unsigned char *in = calloc(n, 1);
  for (uint32_t i = 0; i < k; ++i)
    in[order[i]] = 1;
  double top = x[order[0]], total = 0, lo = -1, hi = -1;
  for (uint32_t i = 0; i < n; ++i)
    if (in[i]) {
      double w = exp(x[i] - top);
      if (i == choice)
        lo = total, hi = total + w;
      total += w;
    }
  int ok = 0;
  *slack = 0;
  if (lo >= 0) {
    double t = u * total, tol = 1e-4 * total;
    ok = t >= lo - tol && t < hi + tol;
    *slack = t < lo ? (lo - t) / total : t >= hi ? (t - hi) / total : 0;
  }
  free(x), free(order), free(in);
  return ok;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s MODEL SAMPLED_REF [GREEDY_REF] [--codes-out FILE]\n"
                    "Run only in a quench-build gpu window.\n",
            argv[0]);
    return 2;
  }
  const char *model = argv[1], *sref = argv[2], *gref = NULL, *codes_out = NULL;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--codes-out") && i + 1 < argc)
      codes_out = argv[++i];
    else
      gref = argv[i];
  }
  char error[512] = "";
  double t0 = ms();
  qt_weights *w = qt_weights_open(model, error, sizeof error);
  if (!w) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  const qt_config *c = qt_weights_config(w);
  const uint32_t H = c->talker.hidden, V = c->talker.vocab, PV = c->predictor.vocab,
                 G = c->groups;
  qt_gpu *g = qt_gpu_open(w, QT_DEFAULT_FRAMES + QT_PROMPT_POSITIONS, error, sizeof error);
  if (!g) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  qt_gpu_stats st;
  qt_gpu_get_stats(g, &st);
  printf("open: %.0f ms, Metal allocated %.2f GiB (currentAllocatedSize)\n", ms() - t0,
         st.allocated / 1073741824.0);
  int failed = 0;
  qt_sampling greedy;
  qt_sampling_defaults(&greedy);
  greedy.greedy = 1;

  // ---- 1. Teacher-forced -----------------------------------------------------
  size_t b;
  float *prefill = load(sref, "prefill", &b);
  uint32_t n = (uint32_t)(b / (4 * H));
  int32_t *codes = load(sref, "codes", &b);
  uint32_t F = (uint32_t)(b / (4 * G));
  float *trailing = load(sref, "trailing", &b);
  uint32_t T = (uint32_t)(b / (4 * H));
  float *pad = load(sref, "pad_embed", &b);
  float *rlog = load(sref, "talker_logits", &b);
  // A run that stopped has one more talker row (the EOS step) than frames.
  uint32_t last = b / (4 * (size_t)V) > F ? F : F - 1;
  float *rhid = load(sref, "talker_hidden", &b);
  float *rpred = load(sref, "predictor_logits", &b);
  float *tl = malloc(V * 4), *pl = malloc((size_t)(G - 1) * PV * 4), *hid = malloc(H * 4);
  int32_t out[QT_MAX_GROUPS], force[QT_MAX_GROUPS];
  if (qt_gpu_prefill(g, prefill, n)) {
    fprintf(stderr, "prefill failed\n");
    return 1;
  }
  qt_gpu_get_stats(g, &st);
  printf("prefill: %u rows, %.2f ms wall, %.2f ms GPU, %u dispatches\n", n, st.wall_ms, st.gpu_ms,
         st.dispatches);
  double e_hid = 0, e_tl = 0, e_pl[QT_MAX_GROUPS] = {0}, e_pl_all = 0;
  uint32_t agree0 = 0, agree[QT_MAX_GROUPS] = {0}, worst_t = 0;
  double tf_ms[4096];
  int tf_n = 0;
  for (uint32_t t = 0; t <= last; ++t) {
    qt_gpu_hidden(g, hid);
    double eh = rel_l2(hid, rhid + (size_t)t * H, H);
    if (eh > e_hid)
      e_hid = eh;
    for (uint32_t k = 0; k < G; ++k)
      force[k] = t < F ? codes[t * G + k] : (k ? 0 : (int32_t)c->codec_eos);
    const float *text = t < T ? trailing + (size_t)t * H : pad;
    double f0 = ms();
    int rc = qt_gpu_frame(g, &greedy, text, force, out, tl, pl);
    double dt = ms() - f0;
    if (rc != (t < F ? 0 : 1)) {
      fprintf(stderr, "frame %u: returned %d\n", t, rc);
      return 1;
    }
    if (t >= 3 && t < F)
      tf_ms[tf_n++] = dt;
    double et = rel_l2(tl, rlog + (size_t)t * V, V);
    if (et > e_tl)
      e_tl = et, worst_t = t;
    agree0 += argmax(tl, V) == argmax(rlog + (size_t)t * V, V);
    if (t == 0 || et > LIMIT)
      printf("  frame %u: hidden %.2e, talker logits %.2e\n", t, eh, et);
    if (t < F)
      for (uint32_t k = 0; k + 1 < G; ++k) {
        const float *a = pl + (size_t)k * PV, *r = rpred + ((size_t)t * (G - 1) + k) * PV;
        double e = rel_l2(a, r, PV);
        if (e > e_pl[k])
          e_pl[k] = e;
        if (e > e_pl_all)
          e_pl_all = e;
        agree[k] += argmax(a, PV) == argmax(r, PV);
        if (t == 0)
          printf("  frame 0 group %u: predictor logits %.2e\n", k + 1, e);
      }
  }
  printf("teacher-forced (%u frames%s): max rel L2 hidden %.2e, talker logits %.2e "
         "(frame %u), predictor logits %.2e\n",
         F, last == F ? " + EOS row" : "", e_hid, e_tl, worst_t, e_pl_all);
  printf("  argmax agreement: talker %u/%u", agree0, last + 1);
  for (uint32_t k = 0; k + 1 < G; ++k)
    printf("%s g%u %u/%u", k ? "," : ";", k + 1, agree[k], F);
  printf("\n  predictor max rel L2 per group:");
  for (uint32_t k = 0; k + 1 < G; ++k)
    printf(" %.1e", e_pl[k]);
  int tail = tf_n > 100 ? 50 : 0;
  double late = tail ? median(tf_ms + tf_n - tail, tail) : 0;
  printf("\n  ms/frame (median, frames 3..%u): %.2f", F - 1, median(tf_ms, tf_n - tail));
  if (tail)
    printf("; last %d frames (positions %u..%u): %.2f", tail, n + F - tail, n + F - 1, late);
  printf("\n");
  if (e_hid > LIMIT || e_tl > LIMIT || e_pl_all > LIMIT) {
    printf("FAIL: relative L2 above %.0e\n", LIMIT);
    failed = 1;
  }

  // ---- 2. Free-running greedy ------------------------------------------------
  if (gref) {
    float *gp = load(gref, "prefill", &b);
    uint32_t gn = (uint32_t)(b / (4 * H));
    int32_t *gc = load(gref, "codes", &b);
    uint32_t gF = (uint32_t)(b / (4 * G));
    float *gt = load(gref, "trailing", &b);
    uint32_t gT = (uint32_t)(b / (4 * H));
    float *gpad = load(gref, "pad_embed", &b);
    float *glog = load(gref, "talker_logits", &b);
    float *gpred = load(gref, "predictor_logits", &b);
    uint32_t frames = gF < 40 ? gF : 40;
    if (qt_gpu_prefill(g, gp, gn)) {
      fprintf(stderr, "greedy prefill failed\n");
      return 1;
    }
    qt_gpu_get_stats(g, &st);
    printf("prefill again (warm): %u rows, %.2f ms wall, %.2f ms GPU\n", gn, st.wall_ms, st.gpu_ms);
    unsigned char *seen = calloc(V, 1);
    int diverged = -1, dgroup = -1;
    uint32_t same = 0;
    double e_max = 0, gms[64], ggpu[64];
    int gm = 0;
    for (uint32_t t = 0; t < frames; ++t) {
      const float *text = t < gT ? gt + (size_t)t * H : gpad;
      double f0 = ms();
      int rc = qt_gpu_frame(g, &greedy, text, NULL, out, tl, pl);
      double dt = ms() - f0;
      if (rc < 0) {
        fprintf(stderr, "greedy frame %u failed\n", t);
        return 1;
      }
      qt_gpu_get_stats(g, &st);
      if (t >= 5)
        gms[gm] = dt, ggpu[gm++] = st.gpu_ms;
      if (diverged < 0) {
        double e = rel_l2(tl, glog + (size_t)t * V, V);
        if (e > e_max)
          e_max = e;
        for (uint32_t k = 0; k < G && dgroup < 0; ++k)
          if (out[k] != gc[t * G + k])
            dgroup = (int)k;
        if (dgroup >= 0) {
          diverged = (int)t;
          float *r = malloc(V * 4);
          memcpy(r, glog + (size_t)t * V, V * 4);
          process(c, r, seen, t, greedy.repetition_penalty);
          printf("greedy: diverges at frame %d group %d (ours %d, reference %d); reference "
                 "margin top1-top2 %.4g%s\n",
                 diverged, dgroup, out[dgroup], gc[t * G + (uint32_t)dgroup],
                 dgroup == 0 ? margin(r, V)
                             : margin(gpred + ((size_t)t * (G - 1) + (uint32_t)dgroup - 1) * PV, PV),
                 dgroup == 0 ? " (after processors)" : " (raw)");
          free(r);
        } else {
          ++same;
          seen[gc[t * G]] = 1;
        }
      }
      if (rc == 1)
        break;
    }
    if (diverged < 0)
      printf("greedy: all %u frames match the reference codes exactly\n", same);
    printf("greedy: talker logits max rel L2 before divergence %.2e; ms/frame median %.2f wall, "
           "%.2f GPU (frames 5..%u); %u dispatches per frame\n",
           e_max, median(gms, gm), median(ggpu, gm), frames - 1, st.dispatches);
    printf("greedy: real-time factor %.3f (80 ms of audio per frame); last frame encoded in "
           "%.2f ms\n",
           median(gms, gm) / 80.0, st.encode_ms);
    if (diverged >= 0 && diverged < 10)
      failed = 1;
    free(seen);
  }

  // ---- 3. Sampled to EOS -----------------------------------------------------
  qt_sampling sm;
  if (qt_sampling_load(model, &sm, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  sm.seed = 1;
  if (qt_gpu_prefill(g, prefill, n))
    return 1;
  unsigned char *seen = calloc(V, 1);
  int32_t *sc = malloc(400 * G * 4);
  uint32_t frames = 0, checked = 0, bad = 0;
  double worst = 0, sms[400], sgpu[400];
  int sn = 0, eos = 0;
  float *proc = malloc(V * 4);
  for (; frames < 400; ++frames) {
    const float *text = frames < T ? trailing + (size_t)frames * H : pad;
    double f0 = ms();
    int rc = qt_gpu_frame(g, &sm, text, NULL, out, tl, pl);
    double dt = ms() - f0;
    if (rc < 0) {
      fprintf(stderr, "sampled frame %u failed\n", frames);
      return 1;
    }
    qt_gpu_get_stats(g, &st);
    if (frames >= 3)
      sms[sn] = dt, sgpu[sn++] = st.gpu_ms;
    const float *u = qt_gpu_uniforms(g);
    memcpy(proc, tl, V * 4);
    process(c, proc, seen, frames, sm.repetition_penalty);
    double slack;
    uint32_t ngroups = rc == 1 ? 1 : G;
    for (uint32_t k = 0; k < ngroups; ++k) {
      int ok = k == 0 ? sample_ok(proc, V, sm.temperature, sm.top_k, u[0], (uint32_t)out[0], &slack)
                      : sample_ok(pl + (size_t)(k - 1) * PV, PV, sm.sub_temperature,
                                  sm.sub_top_k, u[k], (uint32_t)out[k], &slack);
      ++checked;
      if (!ok) {
        ++bad;
        if (slack > worst)
          worst = slack;
        printf("  sampled frame %u group %u: choice %d inconsistent (CDF miss %.2e)\n", frames, k,
               out[k], slack);
      }
    }
    if (rc == 1) {
      eos = 1;
      break;
    }
    seen[out[0]] = 1;
    memcpy(sc + (size_t)frames * G, out, G * 4);
  }
  printf("sampled (seed 1, T %.2f/%.2f, top-k %u/%u, penalty %.2f): %s after %u frames (%.2f s); "
         "%u/%u choices consistent with the CPU recomputation\n",
         sm.temperature, sm.sub_temperature, sm.top_k, sm.sub_top_k, sm.repetition_penalty,
         eos ? "EOS" : "no EOS", frames, frames * 0.08, checked - bad, checked);
  printf("sampled: ms/frame median %.2f wall, %.2f GPU; real-time factor %.3f\n", median(sms, sn),
         median(sgpu, sn), median(sms, sn) / 80.0);
  if (bad || !eos)
    failed = 1;
  if (codes_out) {
    FILE *f = fopen(codes_out, "wb");
    if (!f || fwrite(sc, 4, (size_t)frames * G, f) != (size_t)frames * G) {
      fprintf(stderr, "%s: cannot write\n", codes_out);
      return 1;
    }
    fclose(f);
    printf("sampled codes: %s (int32 [%u, %u])\n", codes_out, frames, G);
  }
  qt_gpu_get_stats(g, &st);
  printf("Metal allocated after the runs: %.2f GiB\n", st.allocated / 1073741824.0);
  qt_gpu_close(g);
  qt_weights_close(w);
  printf("%s\n", failed ? "FAILED" : "PASSED");
  return failed;
}
