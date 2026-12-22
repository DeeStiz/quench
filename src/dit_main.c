// build/quench-dit: ACE-Music DiT, music codes + caption/lyric IDs to latents.
//
//   quench-dit --model <dit dir> --check
//   quench-dit --model <dit dir> --request REQ.json -o OUT.npy [--fast-dit] [--metallib PATH]
//              [--noise FILE] [--reference FILE] [--trace DIR] [--text DIR]
//   quench-dit --model <dit dir> --request REQ.json --teacher STATES.npy
//              --times TIMES.npy -o VELOCITY.npy
//   quench-dit --model <dit dir> --request REQ.json --tower STATE.npy --time T
//              [--hidden H.npy --range FIRST:LAST] -o RESIDUALS.npy
//
// --check validates config.json and every weights.safetensors header entry
// without Metal or tensor payloads.
//
// The request is a JSON object:
//   "music_tokens": [codes]            required
//   "caption_ids", "lyric_ids": [IDs]  or "caption", "lyrics": formatted text,
//                                      tokenized with <dit dir>/tokenizer
//                                      (truncated to 512 / 2048 IDs)
//   "reference": FILE, "redo": N       previous window's overlap (.npy or raw F32
//                                      [R, 128]) and its re-rendered tail
//   "noise": FILE                      raw little-endian F32, [frames, 128] or
//                                      [768, 128] (first rows used); else
//                                      "seed" (SplitMix64 + Box-Muller, not MLX)
//   "steps": N, "sampler": "ab3" | "euler" | "euler16" | "euler50"
//                                      (default AB3 with 15 intervals = 16
//                                      forwards, as upstream)
//   "cfg_scale": S                     1 = no guidance (upstream default)
//   "full_context": bool               whole-song mode
//   "stream": bool                     render all music_tokens as streaming
//                                      windows (first 256 frames, then 512 new
//                                      with a 256-frame overlap and "redo"
//                                      re-rendered, default 16), reusing the noise
//                                      for every window, and write the song latent
// File paths in the request are relative to the request's directory.
//
// Output: .npy ('<f4', [frames, 128]) when OUT ends in .npy, else raw F32.
// --trace DIR writes states.npy / times.npy / velocity.npy / uncond.npy (the
// flag per forward) for every forward of the (last) window; --text DIR writes
// prompt.npy and lyric.npy (the encoder outputs). --teacher evaluates the
// conditional forward at each given state and time (no solver). --tower (tests)
// writes the DiT tower's residual stream for one conditional forward of
// STATE [frames, 128] at time T: [layers + 1, rows, hidden] (the input, then
// after each layer); with --hidden H [rows, hidden] it runs only layers
// FIRST..LAST-1 on H instead ([LAST - FIRST + 1, rows, hidden]).
//
// The DiT runs on a stage session (src/stage_session.h) it opens itself.
#include "ace_dit.h"
#include "ace_timeline.h"
#include "flow.h"
#include "stage_session.h"
#include "tokenizer.h"

#include <errno.h>
#include <jansson.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LATENT = 128 };

static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static void usage_to(FILE *out) {
  fprintf(out,
          "usage: quench-dit --model DIR --request REQ.json -o OUT.npy [--fast-dit] [--metallib PATH]\n"
          "                  [--noise FILE] [--reference FILE] [--trace DIR] [--text DIR]\n"
          "       quench-dit --model DIR --request REQ.json --teacher STATES.npy --times "
          "TIMES.npy -o VEL.npy\n"
          "       quench-dit --model DIR --request REQ.json --tower STATE.npy --time T\n"
          "                  [--hidden H.npy --range FIRST:LAST] -o RESIDUALS.npy\n"
          "       quench-dit --model DIR --check\n");
}

static void usage(void) { usage_to(stderr); }

// ---- .npy ('<f4', C order) ------------------------------------------------------

// Reads a little-endian F32 .npy of 1-3 dimensions, or raw F32 (one dimension).
static float *read_array(const char *path, uint64_t shape[3], uint32_t *dims) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "%s: %s\n", path, strerror(errno));
    return NULL;
  }
  long size;
  if (fseek(f, 0, SEEK_END) || (size = ftell(f)) < 0 || fseek(f, 0, SEEK_SET)) {
    fclose(f);
    return NULL;
  }
  unsigned char head[12];
  uint64_t count = 0;
  shape[0] = shape[1] = shape[2] = 1;
  if (size >= 10 && fread(head, 1, 10, f) == 10 && !memcmp(head, "\x93NUMPY", 6)) {
    if (head[6] < 1 || head[6] > 3 || head[7]) {
      fclose(f);
      return NULL;
    }
    uint32_t hlen = (uint32_t)(head[8] | (uint32_t)head[9] << 8);
    if (head[6] >= 2) {
      if (fread(head + 10, 1, 2, f) != 2) {
        fclose(f);
        return NULL;
      }
      hlen |= (uint32_t)head[10] << 16 | (uint32_t)head[11] << 24;
    }
    char *dict = hlen && hlen <= 65536 ? calloc(1, (size_t)hlen + 1) : NULL;
    if (!dict || fread(dict, 1, hlen, f) != hlen) {
      free(dict);
      fclose(f);
      return NULL;
    }
    const char *s = strstr(dict, "'shape':");
    int ok = strstr(dict, "'descr': '<f4'") && strstr(dict, "'fortran_order': False") && s;
    *dims = 0;
    count = 1;
    if (ok) {
      s = strchr(s, '(');
      while (s && *++s && *s != ')') {
        char *end;
        while (*s == ' ')
          ++s;
        if (*s == ')')
          break;
        errno = 0;
        unsigned long long v = strtoull(s, &end, 10);
        if (*s < '0' || *s > '9' || errno || *dims == 3 || (v && count > UINT64_MAX / v)) {
          ok = 0;
          break;
        }
        shape[(*dims)++] = v;
        count *= v;
        s = end;
        if (*s == ')')
          break;
        if (*s != ',') {
          ok = 0;
          break;
        }
      }
    }
    ok = ok && *dims && s && *s == ')';
    free(dict);
    if (!ok) {
      fprintf(stderr, "%s: expected a '<f4' C-order array of 1-3 dimensions\n", path);
      fclose(f);
      return NULL;
    }
  } else {
    fseek(f, 0, SEEK_SET);
    if (size % 4) {
      fprintf(stderr, "%s: not a whole number of floats\n", path);
      fclose(f);
      return NULL;
    }
    count = (uint64_t)size / 4;
    shape[0] = count;
    *dims = 1;
  }
  long offset = ftell(f);
  if (offset < 0 || size < offset || (size - offset) % 4 ||
      count != (uint64_t)(size - offset) / 4 || count > SIZE_MAX / sizeof(float)) {
    fprintf(stderr, "%s: array size does not match file size\n", path);
    fclose(f);
    return NULL;
  }
  float *data = malloc((count ? count : 1) * sizeof *data);
  if (!data || fread(data, 4, count, f) != count) {
    fprintf(stderr, "%s: short read\n", path);
    free(data);
    data = NULL;
  }
  fclose(f);
  return data;
}

static int write_npy(const char *path, const float *data, const uint64_t *shape, uint32_t dims) {
  FILE *f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "%s: %s\n", path, strerror(errno));
    return -1;
  }
  char dict[160], tuple[96] = "";
  uint64_t count = 1;
  for (uint32_t i = 0; i < dims; ++i) {
    char part[32];
    snprintf(part, sizeof part, "%llu,%s", (unsigned long long)shape[i],
             dims > 1 && i + 1 == dims ? "" : " ");
    strcat(tuple, part);
    count *= shape[i];
  }
  int n = snprintf(dict, sizeof dict, "{'descr': '<f4', 'fortran_order': False, 'shape': (%s), }",
                   tuple);
  int total = 10 + n + 1;
  int pad = (64 - total % 64) % 64;
  unsigned char head[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  uint16_t hlen = (uint16_t)(n + pad + 1);
  head[8] = (unsigned char)(hlen & 0xff);
  head[9] = (unsigned char)(hlen >> 8);
  int ok = fwrite(head, 1, 10, f) == 10 && fwrite(dict, 1, (size_t)n, f) == (size_t)n;
  for (int i = 0; ok && i < pad; ++i)
    ok = fputc(' ', f) != EOF;
  ok = ok && fputc('\n', f) != EOF && fwrite(data, 4, count, f) == count;
  ok = !fclose(f) && ok;
  if (!ok)
    fprintf(stderr, "%s: write failed\n", path);
  return ok ? 0 : -1;
}

static int write_latent(const char *path, const float *data, uint32_t frames) {
  size_t len = strlen(path);
  if (len >= 4 && !strcmp(path + len - 4, ".npy")) {
    uint64_t shape[2] = {frames, LATENT};
    return write_npy(path, data, shape, 2);
  }
  FILE *f = fopen(path, "wb");
  if (!f || fwrite(data, 4, (size_t)frames * LATENT, f) != (size_t)frames * LATENT) {
    fprintf(stderr, "%s: write failed\n", path);
    if (f)
      fclose(f);
    return -1;
  }
  return fclose(f) ? -1 : 0;
}

// ---- Request ----------------------------------------------------------------------

typedef struct {
  uint32_t *v;
  uint32_t n;
} ids;

static int json_ids(json_t *a, ids *out, const char *name) {
  if (!json_is_array(a)) {
    fprintf(stderr, "request: %s must be an array of IDs\n", name);
    return -1;
  }
  size_t size = json_array_size(a);
  if (!size || size > UINT32_MAX) {
    fprintf(stderr, "request: %s has an invalid length\n", name);
    return -1;
  }
  out->n = (uint32_t)size;
  out->v = malloc(size * sizeof *out->v);
  if (!out->v)
    return -1;
  for (uint32_t i = 0; i < out->n; ++i) {
    json_t *e = json_array_get(a, i);
    if (!json_is_integer(e) || json_integer_value(e) < 0 || json_integer_value(e) > UINT32_MAX) {
      fprintf(stderr, "request: %s[%u] is not an ID\n", name, i);
      return -1;
    }
    out->v[i] = (uint32_t)json_integer_value(e);
  }
  return 0;
}

static int text_ids(json_t *req, const char *ids_key, const char *text_key, uint32_t limit,
                    qt_tokenizer **tok, const char *model, ids *out) {
  json_t *a = json_object_get(req, ids_key);
  if (a)
    return json_ids(a, out, ids_key);
  const char *text = json_string_value(json_object_get(req, text_key));
  if (!text) {
    fprintf(stderr, "request: %s or %s required\n", ids_key, text_key);
    return -1;
  }
  if (!*tok) {
    char dir[4096], error[256];
    snprintf(dir, sizeof dir, "%s/tokenizer", model);
    *tok = qt_open(dir, error, sizeof error);
    if (!*tok) {
      fprintf(stderr, "%s: %s\n", dir, error);
      return -1;
    }
  }
  qt_ids v = {0};
  if (qt_encode(*tok, text, strlen(text), 1, &v)) {
    qt_ids_free(&v);
    return -1;
  }
  out->n = (uint32_t)(v.count < limit ? v.count : limit);
  out->v = v.ids;
  return 0;
}

static void resolve(char *out, size_t size, const char *base_dir, const char *path) {
  if (path[0] == '/')
    snprintf(out, size, "%s", path);
  else
    snprintf(out, size, "%s/%s", base_dir, path);
}

// ---- Trace ------------------------------------------------------------------------

typedef struct {
  float *states, *velocity, *times, *uncond;
  uint32_t count, cap, rows;
} trace_buf;

static int trace(void *context, const float *state, float time, const float *velocity,
                 uint32_t rows, int uncond) {
  trace_buf *t = context;
  size_t n = (size_t)rows * LATENT;
  if (t->count == t->cap || t->rows != rows) {
    if (t->rows != rows)
      t->count = 0;
    uint32_t cap = t->count == t->cap ? (t->cap ? 2 * t->cap : 32) : t->cap;
    float *s = realloc(t->states, cap * n * sizeof *s), *v = realloc(t->velocity, cap * n * sizeof *v);
    t->states = s ? s : t->states;
    t->velocity = v ? v : t->velocity;
    float *tm = realloc(t->times, cap * sizeof *tm), *u = realloc(t->uncond, cap * sizeof *u);
    t->times = tm ? tm : t->times;
    t->uncond = u ? u : t->uncond;
    if (!s || !v || !tm || !u)
      return -1;
    t->cap = cap;
    t->rows = rows;
  }
  memcpy(t->states + t->count * n, state, n * sizeof *state);
  memcpy(t->velocity + t->count * n, velocity, n * sizeof *velocity);
  t->times[t->count] = time;
  t->uncond[t->count] = (float)uncond;
  ++t->count;
  return 0;
}

static int write_trace(const char *dir, const trace_buf *t) {
  char path[4096];
  uint64_t s3[3] = {t->count, t->rows, LATENT}, s1[1] = {t->count};
  int st = 0;
  snprintf(path, sizeof path, "%s/states.npy", dir);
  st |= write_npy(path, t->states, s3, 3);
  snprintf(path, sizeof path, "%s/velocity.npy", dir);
  st |= write_npy(path, t->velocity, s3, 3);
  snprintf(path, sizeof path, "%s/times.npy", dir);
  st |= write_npy(path, t->times, s1, 1);
  snprintf(path, sizeof path, "%s/uncond.npy", dir);
  st |= write_npy(path, t->uncond, s1, 1);
  return st;
}

// ---- Main -------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    usage_to(stdout);
    return 0;
  }
  const char *model = NULL, *request = NULL, *out = NULL, *metallib = "build/stages.metallib";
  const char *noise_path = NULL, *reference_path = NULL, *trace_dir = NULL, *text_dir = NULL;
  const char *teacher = NULL, *times_path = NULL;
  const char *tower_state = NULL, *tower_time = NULL, *tower_hidden = NULL, *tower_range = NULL;
  int check = 0, fast_dit = 0;
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i];
    const char **slot = !strcmp(a, "--model")       ? &model
                        : !strcmp(a, "--request")   ? &request
                        : !strcmp(a, "-o")          ? &out
                        : !strcmp(a, "--metallib")  ? &metallib
                        : !strcmp(a, "--noise")     ? &noise_path
                        : !strcmp(a, "--reference") ? &reference_path
                        : !strcmp(a, "--trace")     ? &trace_dir
                        : !strcmp(a, "--text")      ? &text_dir
                        : !strcmp(a, "--teacher")   ? &teacher
                        : !strcmp(a, "--times")     ? &times_path
                        : !strcmp(a, "--tower")     ? &tower_state
                        : !strcmp(a, "--time")      ? &tower_time
                        : !strcmp(a, "--hidden")    ? &tower_hidden
                        : !strcmp(a, "--range")     ? &tower_range
                                                    : NULL;
    if (slot && i + 1 < argc) {
      *slot = argv[++i];
    } else if (!strcmp(a, "--fast-dit")) {
      fast_dit = 1;
    } else if (!strcmp(a, "--check")) {
      check = 1;
    } else {
      usage();
      return 2;
    }
  }
  if (!model) {
    usage();
    return 2;
  }
  char error[512];
  if (check) {
    uint32_t tensors = 0;
    ace_dit_config c;
    if (ace_dit_check(model, &c, &tensors, error, sizeof error)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    printf("%s: %u tensors; tower %u x %u, text towers %u x %u (vocab %u), music %u x %u, "
           "time rows %u, silence rows %u\n",
           model, tensors, c.tower.layers, c.tower.hidden, c.text.layers, c.text.hidden, c.vocab,
           c.music_codes, c.music_width, c.time_rows, c.silence_rows);
    return 0;
  }
  if (!request || !out || (teacher && !times_path) || (tower_state && !tower_time) ||
      (tower_hidden && !tower_range)) {
    usage();
    return 2;
  }
  json_error_t je;
  json_t *req = json_load_file(request, 0, &je);
  if (!json_is_object(req)) {
    fprintf(stderr, "%s: %s\n", request, je.text);
    json_decref(req);
    return 1;
  }
  char req_dir[4096], path[4096];
  snprintf(path, sizeof path, "%s", request);
  snprintf(req_dir, sizeof req_dir, "%s", dirname(path));

  int status = 1;
  qt_tokenizer *tok = NULL;
  ids codes = {0}, caption = {0}, lyric = {0};
  float *reference = NULL, *noise = NULL, *latent = NULL, *song = NULL;
  float *states = NULL, *times = NULL, *velocity = NULL;
  trace_buf tb = {0};
  ace_dit *d = NULL;
  qd_stage_session *session = NULL;
  if (json_ids(json_object_get(req, "music_tokens"), &codes, "music_tokens") ||
      text_ids(req, "caption_ids", "caption", ACE_DIT_PROMPT_LIMIT, &tok, model, &caption) ||
      text_ids(req, "lyric_ids", "lyrics", ACE_DIT_LYRIC_LIMIT, &tok, model, &lyric))
    goto done;
  if (!caption.n || !lyric.n || caption.n > ACE_DIT_PROMPT_LIMIT || lyric.n > ACE_DIT_LYRIC_LIMIT) {
    fprintf(stderr, "request: caption and lyric ID counts must be in 1..512 and 1..2048\n");
    goto done;
  }
  const int stream = json_is_true(json_object_get(req, "stream"));
  const int full = json_is_true(json_object_get(req, "full_context"));
  if ((stream && (full || teacher || tower_state)) || ((teacher || tower_state) && full) ||
      (!stream && codes.n > (full ? 16384u : ACE_DIT_WINDOW))) {
    fprintf(stderr, "request: unsupported window size or mode combination\n");
    goto done;
  }
  const char *sampler = json_string_value(json_object_get(req, "sampler"));
  if (!sampler)
    sampler = "ab3";
  int euler = strcmp(sampler, "ab3") != 0;
  if (euler && strcmp(sampler, "euler") && strcmp(sampler, "euler16") && strcmp(sampler, "euler50")) {
    fprintf(stderr, "request: unknown sampler %s\n", sampler);
    goto done;
  }
  json_t *jsteps = json_object_get(req, "steps");
  if (jsteps && (!json_is_integer(jsteps) || json_integer_value(jsteps) < 1 ||
                 json_integer_value(jsteps) > 100)) {
    fprintf(stderr, "request: steps must be an integer in 1..100\n");
    goto done;
  }
  uint32_t steps = json_is_integer(jsteps) ? (uint32_t)json_integer_value(jsteps)
                   : !euler                ? 15
                   : !strcmp(sampler, "euler50") ? 50
                                                 : 16;
  json_t *jscale = json_object_get(req, "cfg_scale");
  float scale = json_is_number(jscale) ? (float)json_number_value(jscale) : 1.0f;
  json_t *jredo = json_object_get(req, "redo");
  if ((jscale && (!json_is_number(jscale) || !isfinite(scale) || scale < 1 || scale > 20)) ||
      (jredo && (!json_is_integer(jredo) || json_integer_value(jredo) < 0 ||
                 json_integer_value(jredo) > UINT32_MAX))) {
    fprintf(stderr, "request: invalid cfg_scale or redo\n");
    goto done;
  }
  uint32_t redo = json_is_integer(jredo) ? (uint32_t)json_integer_value(jredo) : stream ? 16 : 0;
  if (stream && redo != 12 && redo != 16 && redo != 32) {
    fprintf(stderr, "request: streaming redo must be 12, 16 or 32\n");
    goto done;
  }
  const uint32_t window_rows = full ? codes.n + codes.n % 2 : ACE_DIT_WINDOW;

  // Reference (single-window mode).
  uint32_t ref_frames = 0;
  const char *ref_name = reference_path ? reference_path
                                        : json_string_value(json_object_get(req, "reference"));
  if (ref_name && !stream) {
    uint64_t shape[3];
    uint32_t dims;
    if (!reference_path)
      resolve(path, sizeof path, req_dir, ref_name);
    else
      snprintf(path, sizeof path, "%s", ref_name);
    reference = read_array(path, shape, &dims);
    if (!reference)
      goto done;
    uint64_t count = shape[0] * (dims > 1 ? shape[1] : 1);
    if ((dims == 2 && shape[1] != LATENT) || count % LATENT || dims > 2 ||
        count / LATENT >= codes.n) {
      fprintf(stderr, "%s: expected [frames, 128]\n", path);
      goto done;
    }
    ref_frames = (uint32_t)(count / LATENT);
    for (size_t i = 0; i < count; ++i)
      if (!isfinite(reference[i])) {
        fprintf(stderr, "%s: non-finite reference\n", path);
        goto done;
      }
  }
  // Noise: a file of [frames, 128] or [768, 128] floats, else seeded.
  const uint32_t noise_rows = window_rows;
  noise = calloc((size_t)noise_rows * LATENT, sizeof *noise);
  if (!noise)
    goto done;
  const char *noise_name = noise_path ? noise_path
                                      : json_string_value(json_object_get(req, "noise"));
  if (noise_name) {
    if (!noise_path)
      resolve(path, sizeof path, req_dir, noise_name);
    else
      snprintf(path, sizeof path, "%s", noise_name);
    FILE *f = fopen(path, "rb");
    long size = -1;
    if (f) {
      fseek(f, 0, SEEK_END);
      size = ftell(f);
      fclose(f);
    }
    uint32_t rows = size > 0 ? (uint32_t)((uint64_t)size / (4 * LATENT)) : 0;
    if (size <= 0 || (uint64_t)size != (uint64_t)rows * 4 * LATENT || rows > noise_rows ||
        rows < (stream ? (codes.n < ACE_DIT_WINDOW ? codes.n : ACE_DIT_WINDOW) : codes.n) ||
        qf_noise_read(path, noise, (size_t)rows * LATENT)) {
      fprintf(stderr, "%s: expected raw finite F32 noise of [frames or %u, 128]\n", path,
              window_rows);
      goto done;
    }
  } else {
    json_t *seed = json_object_get(req, "seed");
    qf_noise_normal(noise, (size_t)noise_rows * LATENT,
                    json_is_integer(seed) ? (uint64_t)json_integer_value(seed) : 0);
  }

  session = qd_stage_session_open(metallib, error, sizeof error);
  if (!session) {
    fprintf(stderr, "%s\n", error);
    goto done;
  }
  double t0 = now();
  ace_dit_limits lim = {.prompt = caption.n, .lyric = lyric.n,
                        .frames = full ? codes.n + codes.n % 2 : ACE_DIT_WINDOW};
  d = ace_dit_open_in_session(session, model, &lim, error, sizeof error);
  if (!d) {
    fprintf(stderr, "%s\n", error);
    goto done;
  }
  double t1 = now();
  ace_dit_fast(d, fast_dit);
  if (ace_dit_set_condition(d, caption.v, caption.n, lyric.v, lyric.n)) {
    fprintf(stderr, "%s\n", ace_dit_error(d));
    goto done;
  }
  double t2 = now();
  const ace_dit_config *c = ace_dit_get_config(d);
  if (text_dir) {
    for (int which = 0; which < 2; ++which) {
      uint32_t rows = which ? lyric.n : caption.n;
      float *buf = malloc((size_t)rows * c->text.hidden * sizeof *buf);
      uint64_t shape[2] = {rows, c->text.hidden};
      snprintf(path, sizeof path, "%s/%s.npy", text_dir, which ? "lyric" : "prompt");
      if (!buf || ace_dit_condition(d, which, buf, &rows) || write_npy(path, buf, shape, 2)) {
        free(buf);
        goto done;
      }
      free(buf);
    }
  }

  if (tower_state) {
    uint64_t ss[3], hs[3];
    uint32_t sd, hd, first = 0, last = c->tower.layers;
    char *end = NULL;
    float t = strtof(tower_time, &end);
    states = read_array(tower_state, ss, &sd);
    if (!states || sd != 2 || ss[0] != codes.n || ss[1] != LATENT || !end || *end ||
        !isfinite(t) || ace_dit_prepare(d, codes.v, codes.n, codes.n)) {
      fprintf(stderr, "tower: STATE must be [frames, 128] and T a number\n");
      goto done;
    }
    const uint32_t rows = ace_dit_sequence_rows(d), H = c->tower.hidden;
    if (tower_hidden) {
      times = read_array(tower_hidden, hs, &hd);
      if (sscanf(tower_range, "%u:%u", &first, &last) != 2 || !times || hd != 2 ||
          hs[0] != rows || hs[1] != H) {
        fprintf(stderr, "tower: --hidden must be [%u, %u] and --range FIRST:LAST\n", rows, H);
        goto done;
      }
    }
    uint64_t shape[3] = {last > first ? last - first + 1 : 1, rows, H};
    velocity = malloc(shape[0] * rows * H * sizeof *velocity);
    if (!velocity || ace_dit_debug_tower(d, states, t, 0, tower_hidden ? times : NULL, first,
                                         last, velocity)) {
      fprintf(stderr, "%s\n", ace_dit_error(d));
      goto done;
    }
    if (write_npy(out, velocity, shape, 3))
      goto done;
    status = 0;
    goto done;
  }

  if (teacher) {
    uint64_t ss[3], ts[3];
    uint32_t sd, td;
    states = read_array(teacher, ss, &sd);
    times = read_array(times_path, ts, &td);
    if (!states || !times || sd != 3 || ss[2] != LATENT || ss[1] != codes.n || td != 1 ||
        ts[0] != ss[0]) {
      fprintf(stderr, "teacher: states must be [E, frames, 128] and times [E]\n");
      goto done;
    }
    velocity = malloc(ss[0] * ss[1] * LATENT * sizeof *velocity);
    if (!velocity || ace_dit_prepare(d, codes.v, codes.n, codes.n)) {
      fprintf(stderr, "%s\n", ace_dit_error(d));
      goto done;
    }
    for (uint64_t e = 0; e < ss[0]; ++e)
      if (ace_dit_forward(d, states + e * ss[1] * LATENT, times[e], 0,
                          velocity + e * ss[1] * LATENT)) {
        fprintf(stderr, "%s\n", ace_dit_error(d));
        goto done;
      }
    if (write_npy(out, velocity, ss, 3))
      goto done;
    fprintf(stderr, "quench-dit: %llu teacher-forced forwards of %u frames, GPU %.3f s\n",
            (unsigned long long)ss[0], codes.n, ace_dit_gpu_seconds(d));
    status = 0;
    goto done;
  }

  ace_dit_window w = {.steps = steps, .euler = euler, .cfg_scale = scale,
                      .full_context = full, .trace = trace_dir ? trace : NULL,
                      .trace_context = &tb};
  uint32_t total = 0, windows = 0;
  if (!stream) {
    latent = malloc((size_t)codes.n * LATENT * sizeof *latent);
    w.codes = codes.v, w.frames = codes.n, w.noise = noise;
    w.reference = reference, w.reference_frames = ref_frames, w.redo = redo;
    if (!latent || ace_dit_generate(d, &w, latent)) {
      fprintf(stderr, "%s\n", ace_dit_error(d));
      goto done;
    }
    song = latent, latent = NULL, total = codes.n, windows = 1;
  } else {
    // Streaming windows over the whole token list (upstream timeline.py).
    song = malloc((size_t)codes.n * LATENT * sizeof *song);
    latent = malloc((size_t)ACE_DIT_WINDOW * LATENT * sizeof *latent);
    float *ref = malloc((size_t)ACE_CONTEXT * LATENT * sizeof *ref);
    if (!song || !latent || !ref) {
      free(ref);
      goto done;
    }
    uint64_t have = 0;
    ace_window win;
    while (ace_next_window(have, codes.n, true, false, false, redo, &win) == 1) {
      uint32_t frames = (uint32_t)(win.end - win.start);
      if (win.overlap)
        memcpy(ref, song + win.start * LATENT, (size_t)win.overlap * LATENT * sizeof *ref);
      tb.count = 0;
      w.codes = codes.v + win.start, w.frames = frames, w.noise = noise;
      w.reference = ref, w.reference_frames = (uint32_t)win.overlap, w.redo = (uint32_t)win.redo;
      if (ace_dit_generate(d, &w, latent)) {
        fprintf(stderr, "window %llu-%llu: %s\n", (unsigned long long)win.start,
                (unsigned long long)win.end, ace_dit_error(d));
        free(ref);
        goto done;
      }
      memcpy(song + win.start * LATENT, latent, (size_t)frames * LATENT * sizeof *song);
      have = win.end;
      ++windows;
      fprintf(stderr, "quench-dit: window %llu-%llu (%u frames, overlap %llu, redo %llu)\n",
              (unsigned long long)win.start, (unsigned long long)win.end, frames,
              (unsigned long long)win.overlap, (unsigned long long)win.redo);
      if (win.final)
        break;
    }
    free(ref);
    total = (uint32_t)have;
  }
  if (!total || write_latent(out, song, total) || (trace_dir && write_trace(trace_dir, &tb)))
    goto done;
  double t3 = now();
  fprintf(stderr,
          "quench-dit: %u frames in %u window(s), %s %u steps, cfg %.2f; open %.2f s, text "
          "%.3f s, sampling %.3f s (GPU %.3f s), %.1f MiB device\n",
          total, windows, euler ? "euler" : "ab3", steps, scale, t1 - t0, t2 - t1, t3 - t2,
          ace_dit_gpu_seconds(d), (double)ace_dit_device_bytes(d) / (1 << 20));
  status = 0;
done:
  ace_dit_close(d);
  if (qd_stage_session_close(session))
    fprintf(stderr, "quench-dit: stage session still borrowed at exit\n");
  qt_free(tok);
  free(codes.v);
  free(caption.v);
  free(lyric.v);
  free(reference);
  free(noise);
  free(latent);
  free(song);
  free(states);
  free(times);
  free(velocity);
  free(tb.states);
  free(tb.velocity);
  free(tb.times);
  free(tb.uncond);
  json_decref(req);
  return status;
}
