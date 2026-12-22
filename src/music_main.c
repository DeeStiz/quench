// build/quench-music: ACE-Music-V1-Flash in one process, caption and lyrics
// to a WAV file: the language model writes the plan (<think> YAML) and the
// music codes (plain greedy or sampled decoding, no ABC stage, no DSpark
// drafter), the DiT renders the codes in streaming windows and the audio
// decoder turns each window into PCM, cross-faded and published as upstream's
// timeline does. All three components borrow one stage session.
//
//   quench-music --model DIR --caption TEXT [--lyrics TEXT] -o OUT.wav
//   quench-music --model DIR --caption-file F [--lyrics-file F] -o OUT.wav
//
// DIR holds lm/ (with loop/), dit/ (with tokenizer/) and decoder/; --lm,
// --dit and --decoder override each. Options:
//   --seed N            song seed (default 0): plan sampling seed + 1,000,003 per
//                       retry, music seed + 1, DiT noise of every window
//   --greedy            greedy LM stages (default: upstream's sampling defaults,
//                       drawn on the CPU with SplitMix64, see src/logit_sampler.h)
//   --plan-sampling T,K,P,PEN,WIN / --music-sampling T,K,P,PEN,WIN
//                       temperature, top-k, top-p, penalty, penalty window
//   --plan FILE         use this plan text (<think>...</think>) instead of the
//                       plan stage
//   --codes FILE        use these music codes (a JSON array of 0..32767; needs
//                       --plan) instead of the music stage
//   --plan-limit N      plan IDs (default 1024)
//   --max-duration S    song ceiling in seconds (default 600): the music-code
//                       budget (25 per second) and the cap of the DiT duration
//   --music-limit N     a lower music-code budget (tests)
//   --language CODE     the DiT language line when upstream would identify the
//                       lyrics' language with py3langid (default en)
//   --steps N --sampler ab3|euler|euler16|euler50 --cfg S --redo 12|16|32
//                       DiT sampler (defaults: AB3, 15 intervals, scale 1, redo 16)
//   --noise FILE        raw F32 [768, 128] window noise instead of the seeded one
//   --pcm16 | --pcm24   WAV sample format (default float32)
//   --dump DIR          lm.json, condition.json, windows.json, window_<k>.npy,
//                       song.npy, noise.f32
//   --dry-run           no Metal: the prompt IDs and, with --plan, the condition
//                       and music-prefix IDs (to --dump DIR)
//   --metallib PATH     default build/stages.metallib
//
// Exit status: 0, 1 on errors, 2 on usage, 6 when the plan stage wrote no
// usable plan (its IDs still go to --dump DIR/lm.json).
//
// Differences from upstream (docs/ace-music.md): no ABC stage (use_abc
// false), no given bpm/key/metre/duration fields in the plan, sampling draws
// from a different generator, the plan YAML is the subset src/ace_condition.h
// reads, and a missing plan language with sung lyrics takes --language
// instead of py3langid.
#include "ace_condition.h"
#include "ace_contract.h"
#include "ace_decoder.h"
#include "ace_dit.h"
#include "ace_head.h"
#include "ace_timeline.h"
#include "adapter.h"
#include "audio_io.h"
#include "engine.h"
#include "flow.h"
#include "logit_sampler.h"
#include "stage_session.h"
#include "tokenizer.h"

#include <errno.h>
#include <jansson.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

enum { LATENT = 128, PLAN_RETRIES = 5 };

static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static void usage_to(FILE *out) {
  fprintf(out,
          "usage: quench-music --model DIR (--caption TEXT | --caption-file F)\n"
          "                    [--lyrics TEXT | --lyrics-file F] -o OUT.wav [--seed N] [--greedy]\n"
          "                    [--plan FILE] [--codes FILE] [--plan-limit N] [--max-duration S]\n"
          "                    [--music-limit N] [--language CODE] [--steps N] [--sampler NAME]\n"
          "                    [--cfg S] [--redo N] [--noise FILE] [--pcm16 | --pcm24] [--fast-dit] [--fast-decoder]\n"
          "                    [--plan-sampling T,K,P,PEN,WIN] [--music-sampling T,K,P,PEN,WIN]\n"
          "                    [--lm DIR] [--dit DIR] [--decoder DIR] [--dump DIR] [--dry-run]\n"
          "                    [--metallib PATH]\n");
}

static void usage(void) { usage_to(stderr); }

// ---- Small helpers ---------------------------------------------------------------

static char *read_text(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "%s: %s\n", path, strerror(errno));
    return NULL;
  }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
  if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) {
    free(s);
    fclose(f);
    return NULL;
  }
  s[n] = 0;
  fclose(f);
  return s;
}

static int write_npy(const char *path, const float *data, uint64_t rows, uint64_t cols) {
  FILE *f = fopen(path, "wb");
  if (!f)
    return -1;
  char dict[128];
  int n = snprintf(dict, sizeof dict, "{'descr': '<f4', 'fortran_order': False, 'shape': (%llu, %llu), }",
                   (unsigned long long)rows, (unsigned long long)cols);
  int pad = (64 - (10 + n + 1) % 64) % 64;
  unsigned char head[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  uint16_t hlen = (uint16_t)(n + pad + 1);
  head[8] = (unsigned char)(hlen & 0xff), head[9] = (unsigned char)(hlen >> 8);
  int ok = fwrite(head, 1, 10, f) == 10 && fwrite(dict, 1, (size_t)n, f) == (size_t)n;
  for (int i = 0; ok && i < pad; ++i)
    ok = fputc(' ', f) != EOF;
  ok = ok && fputc('\n', f) != EOF && fwrite(data, 4, rows * cols, f) == rows * cols;
  return !fclose(f) && ok ? 0 : -1;
}

static json_t *id_array(const uint32_t *v, size_t n) {
  json_t *a = json_array();
  for (size_t i = 0; i < n; ++i)
    json_array_append_new(a, json_integer(v[i]));
  return a;
}

static int dump_json(const char *dir, const char *name, json_t *j) {
  if (!dir) {
    json_decref(j);
    return 0;
  }
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  int st = json_dump_file(j, path, JSON_INDENT(1) | JSON_ENSURE_ASCII);
  json_decref(j);
  if (st)
    fprintf(stderr, "%s: cannot write\n", path);
  return st;
}

static char *decode_ids(const qt_tokenizer *t, const uint32_t *ids, size_t n) {
  size_t cap = 64, len = 0;
  char *s = malloc(cap);
  for (size_t i = 0; s && i < n; ++i) {
    size_t b = 0;
    const uint8_t *p = qt_bytes(t, ids[i], &b);
    if (!p)
      continue;
    if (len + b + 1 > cap) {
      while (len + b + 1 > cap)
        cap *= 2;
      char *g = realloc(s, cap);
      if (!g) {
        free(s);
        return NULL;
      }
      s = g;
    }
    memcpy(s + len, p, b);
    len += b;
  }
  if (s)
    s[len] = 0;
  return s;
}

static int encode(const qt_tokenizer *t, const char *text, qt_ids *out) {
  memset(out, 0, sizeof *out);
  return qt_encode(t, text, strlen(text), 1, out);
}

// "T,K,P,PEN,WIN"
static int parse_sampling(const char *s, qs_params *p) {
  float t, tp, pen;
  unsigned k, w;
  if (sscanf(s, "%f,%u,%f,%f,%u", &t, &k, &tp, &pen, &w) != 5 || !(t >= 0.05f && t <= 2) ||
      k < 1 || k > 1000 || !(tp >= 0.01f && tp <= 1) || !(pen >= 1 && pen <= 2) || w > 100)
    return -1;
  *p = (qs_params){t, k, tp, pen, w};
  return 0;
}

static uint32_t config_vocab(const char *dir) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_t *c = json_load_file(path, 0, NULL);
  json_t *text = json_object_get(c, "text_config");
  json_int_t v = json_integer_value(json_object_get(text, "vocab_size"));
  if (!v)
    v = json_integer_value(json_object_get(c, "vocab_size"));
  json_decref(c);
  return v > 0 && v < UINT32_MAX ? (uint32_t)v : 0;
}

static int32_t tokenizer_eos(const qt_tokenizer *t, const char *dir) {
  char path[4096];
  snprintf(path, sizeof path, "%s/tokenizer_config.json", dir);
  json_t *c = json_load_file(path, 0, NULL);
  const char *name = json_string_value(json_object_get(c, "eos_token"));
  int32_t eos = name ? qt_special(t, name) : -1;
  json_decref(c);
  return eos;
}

// ---- Language-model stages -------------------------------------------------------

typedef struct {
  qd_engine *e;
  const ace_vocab *v;
  ace_stage stage;
  qs_sampler *sampler;
  const qs_params *params; // NULL: greedy
  const uint32_t *allowed;
  uint64_t rng;
  qt_ids out;
  int stopped, failed;
} lm_run;

static int emit(void *context, uint32_t *ids, uint32_t count) {
  lm_run *r = context;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t id = ids[i];
    if (r->params) {
      uint32_t n = 0;
      const uint16_t *logits = qd_engine_logits(r->e, &n);
      int64_t drawn = logits ? qs_sample(r->sampler, logits, r->allowed, r->params, r->out.ids,
                                         r->out.count, &r->rng)
                             : -1;
      if (drawn < 0) {
        r->failed = 1;
        return 1;
      }
      id = ids[i] = (uint32_t)drawn;
    }
    if (qt_ids_push(&r->out, id)) {
      r->failed = 1;
      return 1;
    }
    if (ace_is_stop(r->v, r->stage, id)) {
      r->stopped = 1;
      return 1;
    }
  }
  return 0;
}

static uint32_t *stage_bitmap(const ace_vocab *v, ace_stage stage, uint32_t vocab) {
  uint32_t *bits = calloc((vocab + 31) / 32, sizeof *bits);
  if (bits)
    for (uint32_t id = 0; id < vocab; ++id)
      if (id < v->vocab && ace_head_allows(v, stage, id))
        bits[id >> 5] |= 1u << (id & 31);
  return bits;
}

// One stage from prompt: IDs into r->out (the stop included when one ends it).
static int run_stage(qd_engine *e, const ace_vocab *v, ace_stage stage, uint32_t model_vocab,
                     const uint32_t *prompt, size_t count, uint32_t limit, qs_sampler *sampler,
                     const qs_params *params, uint64_t seed, lm_run *r, double *seconds) {
  ace_head head;
  memset(r, 0, sizeof *r);
  if (ace_stage_head(v, stage, model_vocab, &head) || qd_engine_set_head(e, &head.head)) {
    fprintf(stderr, "stage head: %s\n", qd_engine_error(e));
    return -1;
  }
  uint32_t *bits = params ? stage_bitmap(v, stage, model_vocab) : NULL;
  if (params && !bits)
    return -1;
  *r = (lm_run){.e = e, .v = v, .stage = stage, .sampler = sampler, .params = params,
                .allowed = bits, .rng = seed};
  // Stops are handled in emit: a sampled replacement may be (or replace) one.
  qd_engine_request q = {.ids = prompt, .count = (uint32_t)count, .max_tokens = limit,
                         .emit = emit, .context = r};
  qd_engine_result res;
  double t0 = now();
  int st = qd_engine_stream(e, &q, &res);
  *seconds = now() - t0;
  free(bits);
  r->allowed = NULL;
  if (st || r->failed) {
    fprintf(stderr, "language model: %s\n", st ? qd_engine_error(e) : "sampling failed");
    return -1;
  }
  return 0;
}

// ---- Audio --------------------------------------------------------------------------

typedef struct {
  float *v;
  size_t n, cap; // stereo samples
} pcm_buf;

static int collect(void *context, const float *stereo, size_t samples) {
  pcm_buf *b = context;
  if (b->n + samples > b->cap) {
    size_t cap = b->cap ? b->cap : 65536;
    while (cap < b->n + samples)
      cap *= 2;
    float *g = realloc(b->v, cap * 2 * sizeof *g);
    if (!g)
      return 1;
    b->v = g, b->cap = cap;
  }
  memcpy(b->v + 2 * b->n, stereo, samples * 2 * sizeof *stereo);
  b->n += samples;
  return 0;
}

// The first two windows share an origin. Retain raw PCM in the collection
// buffer for complete decoder chunks whose input is byte-identical. Stop
// before the half-overlap margin, just as ace_decoder_decode does. The
// timeline still receives both full inputs and performs its usual fade.
static size_t reusable_pcm(const ace_decoder_config *c, const ace_window *w,
                           const float *reference, const float *latent) {
  uint32_t chunk = c->chunk_frames, hop = chunk - c->chunk_overlap;
  if (!reference || w->locked < chunk || w->locked >= w->overlap ||
      memcmp(reference, latent, w->locked * LATENT * sizeof *latent))
    return 0;
  uint64_t last_start = (w->locked - chunk) / hop * hop;
  return (size_t)(last_start + chunk - c->chunk_overlap / 2) * c->samples_per_latent;
}

// ---- Main ---------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    usage_to(stdout);
    return 0;
  }
  const char *model = NULL, *lm_dir = NULL, *dit_dir = NULL, *dec_dir = NULL, *out = NULL;
  const char *caption_arg = NULL, *caption_file = NULL, *lyrics_arg = NULL, *lyrics_file = NULL;
  const char *plan_file = NULL, *codes_file = NULL, *dump = NULL, *noise_file = NULL;
  const char *metallib = "build/stages.metallib", *language_arg = "en", *sampler_name = "ab3";
  const char *plan_sampling = NULL, *music_sampling = NULL;
  const char *n_seed = NULL, *n_plan_limit = NULL, *n_max = NULL, *n_music_limit = NULL;
  const char *n_steps = NULL, *n_cfg = NULL, *n_redo = NULL;
  int greedy = 0, dry = 0;
  int fast_decoder = 0, fast_dit = 0;
  qa_wav_format format = QA_WAV_FLOAT32;
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i];
    const char **slot = !strcmp(a, "--model")            ? &model
                        : !strcmp(a, "--lm")             ? &lm_dir
                        : !strcmp(a, "--dit")            ? &dit_dir
                        : !strcmp(a, "--decoder")        ? &dec_dir
                        : !strcmp(a, "-o")               ? &out
                        : !strcmp(a, "--caption")        ? &caption_arg
                        : !strcmp(a, "--caption-file")   ? &caption_file
                        : !strcmp(a, "--lyrics")         ? &lyrics_arg
                        : !strcmp(a, "--lyrics-file")    ? &lyrics_file
                        : !strcmp(a, "--plan")           ? &plan_file
                        : !strcmp(a, "--codes")          ? &codes_file
                        : !strcmp(a, "--dump")           ? &dump
                        : !strcmp(a, "--noise")          ? &noise_file
                        : !strcmp(a, "--metallib")       ? &metallib
                        : !strcmp(a, "--language")       ? &language_arg
                        : !strcmp(a, "--sampler")        ? &sampler_name
                        : !strcmp(a, "--plan-sampling")  ? &plan_sampling
                        : !strcmp(a, "--music-sampling") ? &music_sampling
                        : !strcmp(a, "--seed")           ? &n_seed
                        : !strcmp(a, "--plan-limit")     ? &n_plan_limit
                        : !strcmp(a, "--max-duration")   ? &n_max
                        : !strcmp(a, "--music-limit")    ? &n_music_limit
                        : !strcmp(a, "--steps")          ? &n_steps
                        : !strcmp(a, "--cfg")            ? &n_cfg
                        : !strcmp(a, "--redo")           ? &n_redo
                                                         : NULL;
    if (slot && i + 1 < argc)
      *slot = argv[++i];
    else if (!strcmp(a, "--greedy"))
      greedy = 1;
    else if (!strcmp(a, "--dry-run"))
      dry = 1;
    else if (!strcmp(a, "--fast-dit"))
      fast_dit = 1;
    else if (!strcmp(a, "--fast-decoder"))
      fast_decoder = 1;
    else if (!strcmp(a, "--pcm16"))
      format = QA_WAV_PCM16;
    else if (!strcmp(a, "--pcm24"))
      format = QA_WAV_PCM24;
    else {
      usage();
      return 2;
    }
  }
  char lm_path[4096], dit_path[4096], dec_path[4096];
  if (model) {
    snprintf(lm_path, sizeof lm_path, "%s/lm", model);
    snprintf(dit_path, sizeof dit_path, "%s/dit", model);
    snprintf(dec_path, sizeof dec_path, "%s/decoder", model);
  }
  lm_dir = lm_dir ? lm_dir : model ? lm_path : NULL;
  dit_dir = dit_dir ? dit_dir : model ? dit_path : NULL;
  dec_dir = dec_dir ? dec_dir : model ? dec_path : NULL;
  if (!lm_dir || !dit_dir || !dec_dir || (!caption_arg == !caption_file) ||
      (lyrics_arg && lyrics_file) || (!out && !dry) || (codes_file && !plan_file)) {
    usage();
    return 2;
  }
  // Numbers.
  char *end;
  unsigned long long seed = n_seed ? strtoull(n_seed, &end, 10) : 0;
  long plan_limit = n_plan_limit ? strtol(n_plan_limit, NULL, 10) : 1024;
  double maximum = n_max ? strtod(n_max, NULL) : ACE_MAX_SECONDS;
  long steps_l = n_steps ? strtol(n_steps, NULL, 10) : 0;
  double cfg = n_cfg ? strtod(n_cfg, NULL) : 1.0;
  long redo = n_redo ? strtol(n_redo, NULL, 10) : 16;
  int euler = strcmp(sampler_name, "ab3") != 0;
  if (euler && strcmp(sampler_name, "euler") && strcmp(sampler_name, "euler16") &&
      strcmp(sampler_name, "euler50")) {
    fprintf(stderr, "unknown sampler %s\n", sampler_name);
    return 2;
  }
  uint32_t steps = steps_l ? (uint32_t)steps_l : !euler ? 15 : !strcmp(sampler_name, "euler50") ? 50 : 16;
  if (plan_limit < 1 || plan_limit > 8192 || !(maximum >= 0.08 && maximum <= ACE_MAX_SECONDS) ||
      steps_l < 0 || steps_l > 100 || !(cfg >= 1 && cfg <= 20) ||
      (redo != 12 && redo != 16 && redo != 32)) {
    fprintf(stderr, "an option is out of range\n");
    return 2;
  }
  maximum = fmin(maximum, ACE_MAX_SECONDS);
  qs_params plan_p = {1.0f, 30, 0.9f, 1.0f, 0}, music_p = {1.0f, 100, 0.95f, 1.2f, 50};
  if ((plan_sampling && parse_sampling(plan_sampling, &plan_p)) ||
      (music_sampling && parse_sampling(music_sampling, &music_p))) {
    fprintf(stderr, "sampling must be T,K,P,PEN,WIN within upstream's ranges\n");
    return 2;
  }
  uint32_t budget = 0;
  if (ace_code_budget(maximum, ACE_MAX_MUSIC_TOKENS, &budget)) {
    fprintf(stderr, "max duration gives no music-code budget\n");
    return 2;
  }
  if (n_music_limit) {
    long m = strtol(n_music_limit, NULL, 10);
    if (m < 2 || (uint32_t)m > budget) {
      fprintf(stderr, "--music-limit must be 2..%u\n", budget);
      return 2;
    }
    budget = (uint32_t)m;
  }
  if (dump)
    mkdir(dump, 0755);

  int status = 1;
  char error[512];
  char *caption = NULL, *lyrics = NULL, *user = NULL, *user_full = NULL, *chat = NULL;
  char *plan = NULL, *caption_text = NULL, *lyric_text = NULL, *music_text = NULL;
  qt_tokenizer *lm_tok = NULL, *dit_tok = NULL;
  qt_ids prompt = {0}, music_prompt = {0}, cap_ids = {0}, lyr_ids = {0}, plan_ids = {0};
  qt_ids music_ids = {0};
  uint32_t *codes = NULL;
  size_t ncodes = 0;
  ace_plan_meta meta = {0};
  qd_stage_session *session = NULL;
  qd_engine *engine = NULL;
  ace_dit *dit = NULL;
  ace_decoder *dec = NULL;
  int dec_borrowed = 0;
  qs_sampler *sampler = NULL;
  float *noise = NULL, *latent = NULL;
  pcm_buf pcm = {0};
  ace_song song = {0};
  qa_wav *wav = NULL;
  json_t *windows = json_array();
  double t_start = now(), t_plan = 0, t_music = 0, t_dit = 0, t_dec = 0;
  uint32_t plan_attempts = 0, stop_id = 0;
  int stopped = 0;

  // ---- Text and prompt (upstream run_stages, use_abc false).
  caption = caption_arg ? strdup(caption_arg) : read_text(caption_file);
  lyrics = lyrics_arg ? strdup(lyrics_arg) : lyrics_file ? read_text(lyrics_file) : strdup("");
  if (!caption || !lyrics)
    goto done;
  {
    // validate_options strips both; the DiT condition reads the stripped user text.
    const char *a = caption;
    while (*a == ' ' || (*a >= '\t' && *a <= '\r'))
      ++a;
    if (!*a) {
      fprintf(stderr, "a caption is required\n");
      goto done;
    }
  }
  user = ace_prepare_user_prompt(caption, lyrics);
  if (!user) {
    fprintf(stderr, "cannot build the user prompt\n");
    goto done;
  }
  user_full = malloc(strlen(user) + 64);
  if (!user_full)
    goto done;
  snprintf(user_full, strlen(user) + 64, "%s\n\n# Reference\nnone\nuse_abc: false", user);
  chat = ace_build_chat_prompt(user_full, NULL);
  lm_tok = qt_open(lm_dir, error, sizeof error);
  if (!chat || !lm_tok) {
    fprintf(stderr, "%s: %s\n", lm_dir, lm_tok ? "cannot build the prompt" : error);
    goto done;
  }
  ace_vocab vocab;
  if (ace_vocab_init(&vocab, lm_tok, tokenizer_eos(lm_tok, lm_dir))) {
    fprintf(stderr, "%s: not an ACE-Music tokenizer\n", lm_dir);
    goto done;
  }
  if (encode(lm_tok, chat, &prompt))
    goto done;
  const uint32_t model_vocab = config_vocab(lm_dir);
  if (!dry && model_vocab < vocab.vocab) {
    fprintf(stderr, "%s: model vocabulary %u below the tokenizer's %u\n", lm_dir, model_vocab,
            vocab.vocab);
    goto done;
  }
  if (plan_file && !(plan = read_text(plan_file)))
    goto done;
  if (dry && !plan) {
    json_t *j = json_pack("{s:o,s:s}", "prompt_ids", id_array(prompt.ids, prompt.count), "chat", chat);
    status = dump_json(dump, "lm.json", j) ? 1 : 0;
    goto done;
  }

  // ---- Stage session and the language model.
  if (!dry) {
    session = qd_stage_session_open(metallib, error, sizeof error);
    if (!session) {
      fprintf(stderr, "%s\n", error);
      goto done;
    }
  }
  if (!dry && (!plan || !codes_file)) {
    uint64_t capacity = (uint64_t)prompt.count + (uint64_t)plan_limit + 256 + budget;
    if (capacity > QD_ENGINE_MAX_CAPACITY) {
      fprintf(stderr, "prompt, plan and music budget need %llu positions (limit %u)\n",
              (unsigned long long)capacity, QD_ENGINE_MAX_CAPACITY);
      goto done;
    }
    qd_engine_options o = {.capacity = (uint32_t)capacity, .chunk = 512, .prewarm = 1};
    engine = qd_engine_open_in_session(session, lm_dir, &o, error, sizeof error);
    if (!engine) {
      fprintf(stderr, "%s: %s\n", lm_dir, error);
      goto done;
    }
    if (!greedy && !(sampler = qs_open(model_vocab)))
      goto done;
  }

  // ---- Plan.
  if (!plan) {
    for (uint32_t attempt = 0; attempt < PLAN_RETRIES; ++attempt) {
      lm_run r;
      double s = 0;
      ++plan_attempts;
      if (run_stage(engine, &vocab, ACE_PLAN, model_vocab, prompt.ids, prompt.count,
                    (uint32_t)plan_limit, sampler, greedy ? NULL : &plan_p,
                    seed + (uint64_t)attempt * 1000003ull, &r, &s)) {
        qt_ids_free(&r.out);
        goto done;
      }
      t_plan += s;
      char *text = decode_ids(lm_tok, r.out.ids, r.out.count);
      qt_ids_free(&plan_ids);
      plan_ids = r.out;
      bool complete = false;
      char *candidate = NULL;
      ace_plan_meta m = {0};
      double d;
      int ok = text && !ace_extract_plan(text, &candidate, &complete) && complete &&
               !ace_parse_plan(candidate, &m, error, sizeof error) &&
               !ace_plan_duration(&m, &d);
      ace_plan_meta_free(&m);
      fprintf(stderr, "quench-music: plan attempt %u: %zu IDs in %.2f s, %s\n", attempt + 1,
              plan_ids.count, s, ok ? "usable" : complete ? "unusable YAML" : "not closed");
      free(text);
      if (ok) {
        plan = candidate;
        break;
      }
      free(candidate);
      if (greedy)
        break; // greedy retries repeat the same plan
    }
    if (!plan) {
      json_t *j = json_pack("{s:o,s:o,s:i}", "prompt_ids", id_array(prompt.ids, prompt.count),
                            "plan_ids", id_array(plan_ids.ids, plan_ids.count), "plan_attempts",
                            (json_int_t)plan_attempts);
      dump_json(dump, "lm.json", j);
      fprintf(stderr, "the language model wrote no usable plan\n");
      status = 6; // distinct from the GPU guard's 3-5
      goto done;
    }
  } else {
    char *full = plan;
    bool complete = false;
    if (ace_extract_plan(full, &plan, &complete) || !complete) {
      free(full);
      fprintf(stderr, "%s: no </think> in the plan\n", plan_file);
      goto done;
    }
    free(full);
  }
  // Metadata, the DiT duration (rewriting the plan when it changes) and the condition.
  double duration = 0;
  if (ace_parse_plan(plan, &meta, error, sizeof error) ||
      ace_condition_duration(&meta, maximum, ACE_MAX_MUSIC_TOKENS, &duration)) {
    fprintf(stderr, "plan: %s\n", error[0] ? error : "no usable duration");
    goto done;
  }
  {
    double planned = 0;
    ace_plan_duration(&meta, &planned);
    if (duration != planned) {
      char *rewritten = ace_replace_plan_duration(plan, duration);
      if (!rewritten) {
        fprintf(stderr, "plan: cannot rewrite its duration\n");
        goto done;
      }
      free(plan);
      plan = rewritten;
      ace_plan_meta_free(&meta);
      if (ace_parse_plan(plan, &meta, error, sizeof error)) {
        fprintf(stderr, "plan: %s\n", error);
        goto done;
      }
    }
  }
  // The condition reads the stripped user caption and lyrics (validate_options).
  char language[64];
  const char *lang = NULL;
  {
    const char *dit_caption = meta.field[ACE_FIELD_CAPTION];
    char *user_caption = ace_strip(caption), *user_lyrics = ace_strip(lyrics);
    if (!user_caption || !user_lyrics) {
      free(user_caption);
      free(user_lyrics);
      goto done;
    }
    lang = ace_dit_language(&meta, user_lyrics, language, sizeof language);
    if (!lang) {
      snprintf(language, sizeof language, "%s", language_arg);
      lang = language;
      fprintf(stderr, "quench-music: the plan names no vocal language; using %s "
                      "(upstream identifies it with py3langid)\n", lang);
    }
    caption_text = ace_format_caption(dit_caption ? dit_caption : user_caption, &meta, duration);
    lyric_text = ace_format_lyrics(lang, user_lyrics);
    free(user_caption);
    free(user_lyrics);
  }
  size_t music_len = strlen(chat) + strlen(plan) + 3;
  music_text = malloc(music_len);
  if (!caption_text || !lyric_text || !music_text)
    goto done;
  snprintf(music_text, music_len, "%s%s\n\n", chat, plan);
  if (encode(lm_tok, music_text, &music_prompt))
    goto done;
  {
    char tdir[4096];
    snprintf(tdir, sizeof tdir, "%s/tokenizer", dit_dir);
    dit_tok = qt_open(tdir, error, sizeof error);
    if (!dit_tok || encode(dit_tok, caption_text, &cap_ids) || encode(dit_tok, lyric_text, &lyr_ids)) {
      fprintf(stderr, "%s: %s\n", tdir, dit_tok ? "cannot encode" : error);
      goto done;
    }
    // tokenizer(text, truncation=True, max_length=512 / 2048)
    if (cap_ids.count > ACE_DIT_PROMPT_LIMIT)
      cap_ids.count = ACE_DIT_PROMPT_LIMIT;
    if (lyr_ids.count > ACE_DIT_LYRIC_LIMIT)
      lyr_ids.count = ACE_DIT_LYRIC_LIMIT;
  }
  {
    json_t *c = json_pack("{s:s,s:s,s:o,s:o,s:f,s:s,s:s}", "caption_text", caption_text,
                          "lyric_text", lyric_text, "caption_ids", id_array(cap_ids.ids, cap_ids.count),
                          "lyric_ids", id_array(lyr_ids.ids, lyr_ids.count), "duration_seconds",
                          duration, "language", lang, "plan", plan);
    if (dump_json(dump, "condition.json", c))
      goto done;
  }
  if (dry) {
    json_t *j = json_pack("{s:o,s:o,s:s,s:i}", "prompt_ids", id_array(prompt.ids, prompt.count),
                          "music_prefix_ids", id_array(music_prompt.ids, music_prompt.count),
                          "chat", chat, "music_limit", (json_int_t)budget);
    status = dump_json(dump, "lm.json", j) ? 1 : 0;
    goto done;
  }

  // ---- Music codes.
  if (codes_file) {
    json_error_t je;
    json_t *a = json_load_file(codes_file, 0, &je);
    size_t n = json_array_size(a);
    codes = n ? malloc(n * sizeof *codes) : NULL;
    for (size_t i = 0; codes && i < n; ++i) {
      json_int_t c = json_integer_value(json_array_get(a, i));
      if (!json_is_integer(json_array_get(a, i)) || c < 0 || c >= ACE_MUSIC_CODES) {
        free(codes);
        codes = NULL;
      } else {
        codes[i] = (uint32_t)c;
      }
    }
    json_decref(a);
    if (!codes) {
      fprintf(stderr, "%s: expected a JSON array of music codes\n", codes_file);
      goto done;
    }
    ncodes = n;
  } else {
    if (music_prompt.count + budget > qd_engine_capacity(engine)) {
      fprintf(stderr, "music prefix (%zu IDs) and budget exceed the engine capacity\n",
              music_prompt.count);
      goto done;
    }
    lm_run r;
    if (run_stage(engine, &vocab, ACE_MUSIC, model_vocab, music_prompt.ids, music_prompt.count,
                  budget, sampler, greedy ? NULL : &music_p, seed + 1, &r, &t_music)) {
      qt_ids_free(&r.out);
      goto done;
    }
    music_ids = r.out;
    stopped = r.stopped;
    codes = malloc((music_ids.count ? music_ids.count : 1) * sizeof *codes);
    if (!codes)
      goto done;
    for (size_t i = 0; i < music_ids.count; ++i) {
      int32_t c = ace_music_code(&vocab, music_ids.ids[i]);
      if (c >= 0)
        codes[ncodes++] = (uint32_t)c;
      else
        stop_id = music_ids.ids[i];
    }
    fprintf(stderr, "quench-music: %zu music codes in %.2f s (%s)\n", ncodes, t_music,
            stopped ? "stop ID" : "budget");
  }
  {
    json_t *j = json_pack("{s:o,s:o,s:s,s:s,s:o,s:o,s:o,s:i,s:i}", "prompt_ids",
                          id_array(prompt.ids, prompt.count), "plan_ids",
                          id_array(plan_ids.ids, plan_ids.count), "plan", plan, "chat", chat,
                          "music_prefix_ids", id_array(music_prompt.ids, music_prompt.count),
                          "music_ids", id_array(music_ids.ids, music_ids.count), "codes",
                          id_array(codes, ncodes), "plan_attempts", (json_int_t)plan_attempts,
                          "music_limit", (json_int_t)budget);
    json_object_set_new(j, "stop", stopped ? json_integer(stop_id) : json_null());
    if (dump_json(dump, "lm.json", j))
      goto done;
  }
  if (ncodes < 2) {
    fprintf(stderr, "the language model emitted %zu music codes\n", ncodes);
    goto done;
  }

  // ---- DiT and decoder on the same session.
  ace_dit_limits lim = {.prompt = (uint32_t)cap_ids.count, .lyric = (uint32_t)lyr_ids.count,
                        .frames = ACE_DIT_WINDOW};
  dit = ace_dit_open_in_session(session, dit_dir, &lim, error, sizeof error);
  if (!dit) {
    fprintf(stderr, "%s: %s\n", dit_dir, error);
    goto done;
  }
  ace_dit_fast(dit, fast_dit);
  if (qd_stage_session_borrow(session))
    goto done;
  dec_borrowed = 1;
  dec = ace_decoder_open(dec_dir, error, sizeof error);
  if (!dec) {
    fprintf(stderr, "%s: %s\n", dec_dir, error);
    goto done;
  }
  ace_decoder_fast(dec, fast_decoder);
  if (ace_decoder_get_config(dec)->samples_per_latent != ACE_SAMPLES_PER_FRAME ||
      ace_decoder_get_config(dec)->latent_channels != LATENT) {
    fprintf(stderr, "%s: decoder geometry is not ACE's (1920 samples per 128-channel frame)\n",
            dec_dir);
    goto done;
  }
  double t0 = now();
  if (ace_dit_set_condition(dit, cap_ids.ids, (uint32_t)cap_ids.count, lyr_ids.ids,
                            (uint32_t)lyr_ids.count)) {
    fprintf(stderr, "DiT condition: %s\n", ace_dit_error(dit));
    goto done;
  }
  t_dit += now() - t0;
  noise = calloc((size_t)ACE_DIT_WINDOW * LATENT, sizeof *noise);
  latent = malloc((size_t)ACE_DIT_WINDOW * LATENT * sizeof *latent);
  if (!noise || !latent)
    goto done;
  if (noise_file) {
    if (qf_noise_read(noise_file, noise, (size_t)ACE_DIT_WINDOW * LATENT)) {
      fprintf(stderr, "%s: expected raw finite F32 [768, 128]\n", noise_file);
      goto done;
    }
  } else {
    qf_noise_normal(noise, (size_t)ACE_DIT_WINDOW * LATENT, seed);
  }
  if (dump) {
    char path[4096];
    snprintf(path, sizeof path, "%s/noise.f32", dump);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(noise, 4, (size_t)ACE_DIT_WINDOW * LATENT, f) != (size_t)ACE_DIT_WINDOW * LATENT) {
      if (f)
        fclose(f);
      goto done;
    }
    fclose(f);
  }
  wav = qa_wav_create(out, ACE_SAMPLE_RATE, 2, format);
  if (!wav || ace_song_init(&song, (unsigned)redo, false)) {
    fprintf(stderr, "%s: cannot create\n", out);
    goto done;
  }
  // Staged rendering: every code is known, so windows are decided with the
  // source closed; the published PCM equals the streamed schedule's (the
  // window boundaries are the same and a final window publishes what a
  // non-final one leaves pending).
  for (uint32_t k = 0;; ++k) {
    ace_window w;
    int ready = ace_song_next(&song, ncodes, true, &w);
    if (ready < 0)
      goto done;
    if (!ready)
      break;
    const uint32_t frames = (uint32_t)(w.end - w.start);
    ace_dit_window dw = {.codes = codes + w.start, .frames = frames,
                         .reference = ace_song_reference(&song, &w),
                         .reference_frames = (uint32_t)w.overlap, .redo = (uint32_t)w.redo,
                         .noise = noise, .steps = steps, .euler = euler, .cfg_scale = (float)cfg};
    t0 = now();
    if (ace_dit_generate(dit, &dw, latent)) {
      fprintf(stderr, "DiT window %llu-%llu: %s\n", (unsigned long long)w.start,
              (unsigned long long)w.end, ace_dit_error(dit));
      goto done;
    }
    t_dit += now() - t0;
    const uint64_t origin = w.start * ACE_SAMPLES_PER_FRAME;
    if (song.committed < origin) {
      fprintf(stderr, "window %llu-%llu starts after the published audio\n",
              (unsigned long long)w.start, (unsigned long long)w.end);
      goto done;
    }
    const uint64_t pcm_start = song.committed - origin;
    size_t reused = k == 1 && !origin && !pcm_start
                        ? reusable_pcm(ace_decoder_get_config(dec), &w, dw.reference, latent)
                        : 0;
    pcm.n = reused <= pcm.n ? reused : 0;
    if (pcm.n)
      fprintf(stderr, "quench-music: reused %zu locked PCM frames\n", pcm.n);
    t0 = now();
    if (ace_decoder_decode(dec, latent, frames, pcm_start + pcm.n, collect, &pcm)) {
      fprintf(stderr, "decoder: %s\n", ace_decoder_error(dec));
      goto done;
    }
    t_dec += now() - t0;
    uint64_t begin = 0, count = 0;
    const float *piece = NULL;
    if (ace_song_accept(&song, &w, latent, pcm.v, pcm.n, pcm_start, 0, &begin, &piece, &count) ||
        (count && qa_wav_write(wav, piece, count))) {
      fprintf(stderr, "window %llu-%llu: not accepted\n", (unsigned long long)w.start,
              (unsigned long long)w.end);
      goto done;
    }
    json_array_append_new(windows, json_pack("{s:I,s:I,s:I,s:I,s:I,s:b,s:I,s:I,s:I}",
                                             "start", (json_int_t)w.start, "end", (json_int_t)w.end,
                                             "overlap", (json_int_t)w.overlap, "redo",
                                             (json_int_t)w.redo, "locked", (json_int_t)w.locked,
                                             "final", w.final, "pcm_start", (json_int_t)pcm_start,
                                             "published_begin", (json_int_t)begin,
                                             "published_count", (json_int_t)count));
    if (dump) {
      char path[4096];
      snprintf(path, sizeof path, "%s/window_%u.npy", dump, k);
      if (write_npy(path, latent, frames, LATENT))
        goto done;
    }
    fprintf(stderr, "quench-music: window %llu-%llu (overlap %llu, redo %llu): %llu samples published\n",
            (unsigned long long)w.start, (unsigned long long)w.end,
            (unsigned long long)w.overlap, (unsigned long long)w.redo, (unsigned long long)count);
  }
  {
    uint64_t begin = 0, count = 0;
    const float *piece = NULL;
    if (ace_song_finish(&song, &begin, &piece, &count) || (count && qa_wav_write(wav, piece, count)))
      goto done;
    if (song.frames != ncodes)
      goto done;
  }
  if (dump) {
    char path[4096];
    snprintf(path, sizeof path, "%s/song.npy", dump);
    if (write_npy(path, song.latent, song.frames, LATENT) ||
        dump_json(dump, "windows.json", json_incref(windows)))
      goto done;
  }
  {
    uint64_t samples = qa_wav_frames(wav);
    int closed = qa_wav_close(wav);
    wav = NULL;
    if (closed) {
      fprintf(stderr, "%s: write failed\n", out);
      goto done;
    }
    fprintf(stderr,
            "quench-music: %zu codes -> %llu samples (%.2f s of audio) in %zu window(s); plan %.2f s "
            "(%u attempt(s)), music %.2f s, DiT %.2f s, decoder %.2f s, total %.2f s\n",
            ncodes, (unsigned long long)samples, (double)samples / ACE_SAMPLE_RATE,
            json_array_size(windows), t_plan, plan_attempts, t_music, t_dit, t_dec, now() - t_start);
  }
  status = 0;
done:
  if (wav)
    qa_wav_close(wav);
  ace_song_free(&song);
  ace_decoder_close(dec);
  if (dec_borrowed)
    qd_stage_session_return(session);
  ace_dit_close(dit);
  if (engine)
    qd_engine_close(engine);
  if (session && qd_stage_session_close(session))
    fprintf(stderr, "quench-music: stage session still borrowed at exit\n");
  qs_close(sampler);
  qt_free(lm_tok);
  qt_free(dit_tok);
  qt_ids_free(&prompt);
  qt_ids_free(&music_prompt);
  qt_ids_free(&cap_ids);
  qt_ids_free(&lyr_ids);
  qt_ids_free(&plan_ids);
  qt_ids_free(&music_ids);
  ace_plan_meta_free(&meta);
  json_decref(windows);
  free(codes);
  free(noise);
  free(latent);
  free(pcm.v);
  free(caption);
  free(lyrics);
  free(user);
  free(user_full);
  free(chat);
  free(plan);
  free(caption_text);
  free(lyric_text);
  free(music_text);
  (void)end;
  return status;
}
