// Shared stage session test (GPU, tiny synthetic checkpoints): two Qwen3.5
// engines (plain and looped) and the ACE audio decoder borrow one stage
// session in one process and must reproduce, bit for bit, what each gives
// on a stage device of its own.
//
// Usage: qwen35_session_cli CONFIG.json
//   {"metallib": PATH, "plain": DIR, "loop": DIR, "decoder": DIR,
//    "latent": RAW_F32_PATH, "frames": N, "prompts": [[ids], ...],
//    "tokens": N, "taps": [logical layers]}
// Prints one JSON line per check and a summary; exits 1 on any failure.
//
// Checks: owned reference runs (qd_engine_open / stage_open per component);
// a second session and an owned engine are refused while a session is open;
// engines and decoder interleaved on the session (three rounds) match the
// references (IDs, every step's logits, taps, PCM); an op another component
// recorded but has not run survives the engines' and the decoder's
// submissions and still runs afterwards; the session refuses to close while
// borrowed; after it closes an owned engine opens again.
#include "../src/ace_decoder.h"
#include "../src/adapter.h"
#include "../src/engine.h"
#include "../src/stage_session.h"

#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int stage_open(const char *path);
void stage_close(void);
int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
int stage_op(const char *kernel, const uint32_t *ids, uint32_t count,
             const uint32_t *params, uint32_t gx, uint32_t gy, uint32_t gz,
             uint32_t width);
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier);
uint32_t stage_op_count(void);
void stage_truncate_ops(uint32_t count);

enum { MAX_PROMPTS = 8, MAX_TOKENS = 64, MAX_IDS = 64, MAX_TAPS = 8 };

typedef struct {
  uint32_t ids[MAX_TOKENS], count;
  uint16_t *logits; // count x vocab
  uint32_t vocab;
  uint16_t *taps[MAX_TAPS];
  uint32_t tap_rows[MAX_TAPS], tap_width[MAX_TAPS];
} run;

typedef struct {
  qd_engine *e;
  run *r;
} sink;

static int failures, checks;

static void check(const char *name, int ok, const char *detail) {
  ++checks;
  failures += !ok;
  json_t *j = json_pack("{s:s,s:b}", "check", name, "pass", ok);
  if (detail && *detail)
    json_object_set_new(j, "detail", json_string(detail));
  char *text = json_dumps(j, JSON_COMPACT);
  puts(text);
  fflush(stdout);
  free(text);
  json_decref(j);
}

static int emit(void *context, uint32_t *ids, uint32_t count) {
  sink *s = context;
  for (uint32_t i = 0; i < count && s->r->count < MAX_TOKENS; ++i) {
    uint32_t n = 0;
    const uint16_t *l = qd_engine_logits(s->e, &n);
    if (!l)
      return 1;
    if (!s->r->logits) {
      s->r->vocab = n;
      s->r->logits = malloc((size_t)MAX_TOKENS * n * sizeof *l);
      if (!s->r->logits)
        return 1;
    }
    memcpy(s->r->logits + (size_t)s->r->count * n, l, n * sizeof *l);
    s->r->ids[s->r->count++] = ids[i];
  }
  return 0;
}

static void free_run(run *r) {
  free(r->logits);
  for (uint32_t i = 0; i < MAX_TAPS; ++i)
    free(r->taps[i]);
  memset(r, 0, sizeof *r);
}

// One greedy request with every step's logits and, after it, the taps of the
// last forward.
static int stream(qd_engine *e, const uint32_t *ids, uint32_t count,
                  uint32_t tokens, const uint32_t *taps, uint32_t tap_count,
                  run *out) {
  memset(out, 0, sizeof *out);
  sink s = {e, out};
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens,
                         .emit = emit, .context = &s};
  qd_engine_result r;
  if (qd_engine_set_taps(e, taps, tap_count) || qd_engine_stream(e, &q, &r))
    return -1;
  for (uint32_t i = 0; i < tap_count; ++i) {
    uint32_t rows = 0, width = 0;
    const uint16_t *v = qd_engine_tap(e, i, &rows, &width);
    if (!v)
      return -1;
    out->taps[i] = malloc((size_t)rows * width * sizeof *v);
    if (!out->taps[i])
      return -1;
    memcpy(out->taps[i], v, (size_t)rows * width * sizeof *v);
    out->tap_rows[i] = rows;
    out->tap_width[i] = width;
  }
  return 0;
}

static int same_run(const run *a, const run *b, uint32_t tap_count) {
  if (a->count != b->count || a->vocab != b->vocab ||
      memcmp(a->ids, b->ids, a->count * sizeof *a->ids) ||
      memcmp(a->logits, b->logits, (size_t)a->count * a->vocab * 2))
    return 0;
  for (uint32_t i = 0; i < tap_count; ++i)
    if (a->tap_rows[i] != b->tap_rows[i] || a->tap_width[i] != b->tap_width[i] ||
        memcmp(a->taps[i], b->taps[i],
               (size_t)a->tap_rows[i] * a->tap_width[i] * 2))
      return 0;
  return 1;
}

static uint32_t *u32_array(json_t *a, uint32_t *count, uint32_t max) {
  *count = (uint32_t)json_array_size(a);
  if (*count > max)
    *count = max;
  uint32_t *v = calloc(*count + 1, sizeof *v);
  for (uint32_t i = 0; i < *count; ++i)
    v[i] = (uint32_t)json_integer_value(json_array_get(a, i));
  return v;
}

static void set_depth(const char *depth) {
  if (depth)
    setenv("QUENCH_LOOP_DEPTH", depth, 1);
  else
    unsetenv("QUENCH_LOOP_DEPTH");
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s CONFIG.json\n", argv[0]);
    return 2;
  }
  json_error_t je;
  json_t *cfg = json_load_file(argv[1], 0, &je);
  if (!cfg) {
    fprintf(stderr, "%s: %s\n", argv[1], je.text);
    return 2;
  }
  const char *metallib = json_string_value(json_object_get(cfg, "metallib"));
  const char *dirs[2] = {json_string_value(json_object_get(cfg, "plain")),
                         json_string_value(json_object_get(cfg, "loop"))};
  const char *depths[2] = {NULL, "2"};
  const char *decoder_dir = json_string_value(json_object_get(cfg, "decoder"));
  const char *latent_path = json_string_value(json_object_get(cfg, "latent"));
  uint32_t frames = (uint32_t)json_integer_value(json_object_get(cfg, "frames"));
  uint32_t tokens = (uint32_t)json_integer_value(json_object_get(cfg, "tokens"));
  uint32_t tap_count;
  uint32_t *taps = u32_array(json_object_get(cfg, "taps"), &tap_count, MAX_TAPS);
  json_t *jp = json_object_get(cfg, "prompts");
  uint32_t prompts = (uint32_t)json_array_size(jp);
  if (prompts > MAX_PROMPTS)
    prompts = MAX_PROMPTS;
  uint32_t *prompt[MAX_PROMPTS], plen[MAX_PROMPTS];
  for (uint32_t p = 0; p < prompts; ++p)
    prompt[p] = u32_array(json_array_get(jp, p), &plen[p], MAX_IDS);
  if (!metallib || !dirs[0] || !dirs[1] || !decoder_dir || !latent_path ||
      !frames || !tokens || tokens > MAX_TOKENS) {
    fprintf(stderr, "incomplete config\n");
    return 2;
  }
  // Latent [frames, 128] F32.
  size_t latent_count = (size_t)frames * 128;
  float *latent = malloc(latent_count * sizeof *latent);
  FILE *lf = fopen(latent_path, "rb");
  if (!latent || !lf || fread(latent, sizeof *latent, latent_count, lf) != latent_count) {
    fprintf(stderr, "cannot read %s\n", latent_path);
    return 2;
  }
  fclose(lf);

  char error[512], detail[1024];
  qd_engine_options o = {.capacity = 64, .chunk = 64, .prewarm = 1};
  static run ref[2][MAX_PROMPTS], got;

  // ---- Owned references: each component on a stage device of its own.
  for (int m = 0; m < 2; ++m) {
    set_depth(depths[m]);
    qd_engine *e = qd_engine_open(dirs[m], metallib, &o, error, sizeof error);
    check(m ? "owned.open.loop" : "owned.open.plain", e != NULL, e ? "" : error);
    if (!e)
      return 1;
    for (uint32_t p = 0; p < prompts; ++p)
      if (stream(e, prompt[p], plen[p], tokens, taps, m ? tap_count : 0,
                 &ref[m][p])) {
        check("owned.stream", 0, qd_engine_error(e));
        return 1;
      }
    qd_engine_close(e);
  }
  set_depth(NULL);
  size_t samples = 0;
  float *pcm_ref[2] = {NULL, NULL};
  {
    if (stage_open(metallib)) {
      check("owned.decoder.stage_open", 0, metallib);
      return 1;
    }
    ace_decoder *d = ace_decoder_open(decoder_dir, error, sizeof error);
    check("owned.decoder.open", d != NULL, d ? "" : error);
    if (!d)
      return 1;
    samples = (size_t)frames * ace_decoder_get_config(d)->samples_per_latent;
    pcm_ref[0] = malloc(samples * sizeof(float));
    pcm_ref[1] = malloc(samples * sizeof(float));
    int st = ace_decoder_decode_chunk(d, latent, frames, pcm_ref[0], pcm_ref[1]);
    check("owned.decoder.decode", !st, st ? ace_decoder_error(d) : "");
    ace_decoder_close(d);
    stage_close();
    if (st)
      return 1;
  }

  // ---- One session, three borrowers.
  qd_stage_session *s = qd_stage_session_open(metallib, error, sizeof error);
  check("session.open", s != NULL, s ? "" : error);
  if (!s)
    return 1;
  qd_stage_session *twice = qd_stage_session_open(metallib, error, sizeof error);
  check("session.second_open_refused", twice == NULL, twice ? "" : error);
  set_depth(NULL);
  qd_engine *owned = qd_engine_open(dirs[0], metallib, &o, error, sizeof error);
  check("session.owned_engine_refused", owned == NULL, owned ? "" : error);
  qd_engine *e[2];
  for (int m = 0; m < 2; ++m) {
    set_depth(depths[m]);
    e[m] = qd_engine_open_in_session(s, dirs[m], &o, error, sizeof error);
    check(m ? "session.open.loop" : "session.open.plain", e[m] != NULL,
          e[m] ? "" : error);
    if (!e[m])
      return 1;
  }
  set_depth(NULL);
  ace_decoder *d = NULL;
  if (!qd_stage_session_borrow(s))
    d = ace_decoder_open(decoder_dir, error, sizeof error);
  check("session.open.decoder", d != NULL, d ? "" : error);
  if (!d)
    return 1;
  snprintf(detail, sizeof detail, "%u borrowers", qd_stage_session_borrowers(s));
  check("session.borrowers", qd_stage_session_borrowers(s) == 3, detail);

  float *pcm[2] = {malloc(samples * sizeof(float)), malloc(samples * sizeof(float))};
  for (int round = 0; round < 3; ++round) {
    // Rounds 0 and 2 leave another component's op recorded and not yet run:
    // round 0 while the engines encode their graphs, round 2 while they
    // replay the saved ones.
    int foreign = round != 1;
    int fb = -1;
    uint32_t before = stage_op_count();
    if (foreign) {
      fb = stage_buffer(4096);
      if (fb >= 0)
        memset(stage_data((unsigned)fb), 0xff, 4096);
      uint32_t id = (uint32_t)fb;
      check("session.foreign.record",
            fb >= 0 && !stage_op("clear_counts", &id, 1, NULL, 2, 1, 1, 128) &&
                stage_op_count() == before + 1,
            "");
      before = stage_op_count();
    }
    for (uint32_t p = 0; p < prompts; ++p) {
      for (int m = 0; m < 2; ++m) {
        int st = stream(e[m], prompt[p], plen[p], tokens, taps,
                        m ? tap_count : 0, &got);
        int ok = !st && same_run(&got, &ref[m][p], m ? tap_count : 0);
        snprintf(detail, sizeof detail, "%s", st ? qd_engine_error(e[m]) : "");
        char name[96];
        snprintf(name, sizeof name, "session.round%d.%s.prompt%u", round,
                 m ? "loop" : "plain", p);
        check(name, ok, detail);
        free_run(&got);
      }
      int st = ace_decoder_decode_chunk(d, latent, frames, pcm[0], pcm[1]);
      char name[96];
      snprintf(name, sizeof name, "session.round%d.decoder.after_prompt%u", round, p);
      check(name,
            !st && !memcmp(pcm[0], pcm_ref[0], samples * sizeof(float)) &&
                !memcmp(pcm[1], pcm_ref[1], samples * sizeof(float)),
            st ? ace_decoder_error(d) : "");
    }
    if (foreign) {
      snprintf(detail, sizeof detail, "op count %u, expected %u", stage_op_count(),
               before);
      check("session.foreign.kept", stage_op_count() == before, detail);
      double w = stage_run_mask(before - 1, before, NULL);
      stage_truncate_ops(before - 1);
      const uint32_t *v = stage_data((unsigned)fb);
      int cleared = w >= 0 && v;
      for (uint32_t i = 0; cleared && i < 1024; ++i)
        cleared = v[i] == (i < 256 ? 0u : 0xffffffffu);
      check("session.foreign.ran", cleared, "");
    }
  }
  check("session.close_refused_while_borrowed", qd_stage_session_close(s) == -1, "");
  qd_engine_close(e[0]);
  qd_engine_close(e[1]);
  ace_decoder_close(d);
  qd_stage_session_return(s);
  snprintf(detail, sizeof detail, "%u borrowers", qd_stage_session_borrowers(s));
  check("session.returned", qd_stage_session_borrowers(s) == 0, detail);
  check("session.close", qd_stage_session_close(s) == 0, "");
  check("session.closed", qd_stage_session_current() == NULL, "");

  // ---- The device is free again: an owned engine opens and still agrees.
  owned = qd_engine_open(dirs[0], metallib, &o, error, sizeof error);
  check("after.owned_open", owned != NULL, owned ? "" : error);
  if (owned) {
    int st = stream(owned, prompt[0], plen[0], tokens, NULL, 0, &got);
    check("after.owned_stream", !st && same_run(&got, &ref[0][0], 0),
          st ? qd_engine_error(owned) : "");
    free_run(&got);
    qd_engine_close(owned);
  }

  for (int m = 0; m < 2; ++m)
    for (uint32_t p = 0; p < prompts; ++p)
      free_run(&ref[m][p]);
  for (uint32_t p = 0; p < prompts; ++p)
    free(prompt[p]);
  free(pcm[0]);
  free(pcm[1]);
  free(pcm_ref[0]);
  free(pcm_ref[1]);
  free(latent);
  free(taps);
  json_decref(cfg);
  printf("{\"checks\":%d,\"failures\":%d}\n", checks, failures);
  return failures ? 1 : 0;
}
