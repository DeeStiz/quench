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

#include <jansson.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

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

// ---- Synthetic 0.6B-shaped (has_proj == 0) GPU check -----------------------

static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

typedef struct {
  json_t *header[2];
  uint64_t offset[2];
  uint8_t *data[2];
  uint64_t cap[2];
  uint64_t seed;
} synth_writer;

static float synth_val(uint64_t *state, int is_norm) {
  *state = *state * 6364136223846793005ull + 1442695040888963407ull;
  int32_t r = (int32_t)((*state >> 40) % 2001) - 1000;
  return is_norm ? 1.0f + (float)r * 0.0002f : (float)r * 0.00008f;
}

static int synth_add(const qt_tensor_spec *t, void *ctx) {
  synth_writer *w = ctx;
  uint64_t elems = t->dims[0] * t->dims[1] * t->dims[2];
  uint64_t width = t->dtype == QT_BF16 ? 2 : 4;
  uint64_t bytes = elems * width;
  int f = t->file;
  if (w->offset[f] + bytes > w->cap[f]) {
    uint64_t ncap = (w->offset[f] + bytes) * 2 + 4096;
    uint8_t *np = realloc(w->data[f], (size_t)ncap);
    if (!np)
      return -1;
    w->data[f] = np, w->cap[f] = ncap;
  }
  if (t->dtype == QT_BF16) {
    int is_norm = strstr(t->name, "norm.weight") != NULL;
    uint16_t *dst = (uint16_t *)(w->data[f] + w->offset[f]);
    for (uint64_t i = 0; i < elems; ++i)
      dst[i] = f32_to_bf16(synth_val(&w->seed, is_norm));
  } else {
    memset(w->data[f] + w->offset[f], 0, (size_t)bytes);
  }
  json_t *shape = json_array();
  for (int i = 0; i < t->rank; ++i)
    json_array_append_new(shape, json_integer((json_int_t)t->dims[i]));
  json_object_set_new(w->header[f], t->name,
                      json_pack("{s:s,s:o,s:[I,I]}", "dtype", t->dtype == QT_BF16 ? "BF16" : "F32",
                                "shape", shape, "data_offsets", (json_int_t)w->offset[f],
                                (json_int_t)(w->offset[f] + bytes)));
  w->offset[f] += bytes;
  return 0;
}

static int synth_write_st(const char *path, json_t *header, const uint8_t *data, uint64_t bytes) {
  char *h = json_dumps(header, JSON_COMPACT | JSON_SORT_KEYS);
  if (!h)
    return -1;
  size_t n = strlen(h), padded = (n + 7) / 8 * 8;
  FILE *f = fopen(path, "wb");
  if (!f) {
    free(h);
    return -1;
  }
  unsigned char prefix[8];
  for (int i = 0; i < 8; ++i)
    prefix[i] = (unsigned char)(padded >> (8 * i));
  int bad = fwrite(prefix, 1, 8, f) != 8 || fwrite(h, 1, n, f) != n;
  for (size_t i = n; !bad && i < padded; ++i)
    bad |= fputc(' ', f) == EOF;
  if (!bad && bytes)
    bad |= fwrite(data, 1, (size_t)bytes, f) != (size_t)bytes;
  bad |= fclose(f) != 0;
  free(h);
  return bad ? -1 : 0;
}

static int synth_write_text(const char *path, const char *text) {
  FILE *f = fopen(path, "w");
  if (!f)
    return -1;
  int bad = fputs(text, f) == EOF || fclose(f) != 0;
  return bad ? -1 : 0;
}

static void synth_cleanup(const char *dir) {
  char path[4096];
  snprintf(path, sizeof path, "%s/speech_tokenizer/model.safetensors", dir);
  unlink(path);
  snprintf(path, sizeof path, "%s/speech_tokenizer/config.json", dir);
  unlink(path);
  snprintf(path, sizeof path, "%s/speech_tokenizer", dir);
  rmdir(path);
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  unlink(path);
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path);
  rmdir(dir);
}

static void cpu_rmsnorm(const float *x, const uint16_t *w, float *y, uint32_t width, float eps) {
  double ss = 0;
  for (uint32_t i = 0; i < width; ++i)
    ss += (double)x[i] * x[i];
  float scale = 1.0f / sqrtf((float)(ss / width) + eps);
  for (uint32_t i = 0; i < width; ++i)
    y[i] = x[i] * scale * bf16_to_f32(w[i]);
}

static void cpu_matvec(const float *x, const uint16_t *W, uint32_t K, uint32_t rows, float *y) {
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0;
    const uint16_t *wr = W + (size_t)r * K;
    for (uint32_t k = 0; k < K; ++k)
      acc += (double)x[k] * bf16_to_f32(wr[k]);
    y[r] = (float)acc;
  }
}

static void cpu_qk_rope(float *x, const uint16_t *nw, uint32_t pos, float theta, float eps) {
  float tmp[128];
  cpu_rmsnorm(x, nw, tmp, 128, eps);
  for (uint32_t i = 0; i < 64; ++i) {
    double ang = (double)pos * pow((double)theta, -2.0 * i / 128.0);
    float cs = (float)cos(ang), sn = (float)sin(ang);
    float a = tmp[i], b = tmp[i + 64];
    x[i] = a * cs - b * sn;
    x[i + 64] = b * cs + a * sn;
  }
}

// One-layer, one-head, head_dim=128 CPU reference matching qwen3_tts.metal.
static void cpu_stack_step(const qt_weights *w, const char *prefix, const qt_stack *s,
                           float *kcache, float *vcache, uint32_t pos, float *x) {
  char name[160];
  const uint32_t H = s->hidden, I = s->intermediate;
  float h[128], q[128], k[128], v[128], att[128], mid[128], u[128], tmp[128];
#define WT(suffix) (snprintf(name, sizeof name, "%s.layers.0.%s", prefix, suffix), (const uint16_t *)qt_tensor(w, name, NULL))
  cpu_rmsnorm(x, WT("input_layernorm.weight"), h, H, s->eps);
  cpu_matvec(h, WT("self_attn.q_proj.weight"), H, 128, q);
  cpu_matvec(h, WT("self_attn.k_proj.weight"), H, 128, k);
  cpu_matvec(h, WT("self_attn.v_proj.weight"), H, 128, v);
  cpu_qk_rope(q, WT("self_attn.q_norm.weight"), pos, s->theta, s->eps);
  cpu_qk_rope(k, WT("self_attn.k_norm.weight"), pos, s->theta, s->eps);
  memcpy(kcache + (size_t)pos * 128, k, 128 * sizeof(float));
  memcpy(vcache + (size_t)pos * 128, v, 128 * sizeof(float));
  float scores[64], peak = -INFINITY, scale = 1.0f / sqrtf(128.0f);
  for (uint32_t t = 0; t <= pos; ++t) {
    double dot = 0;
    for (uint32_t d = 0; d < 128; ++d)
      dot += (double)q[d] * kcache[(size_t)t * 128 + d];
    scores[t] = (float)dot * scale;
    peak = fmaxf(peak, scores[t]);
  }
  double total = 0;
  for (uint32_t t = 0; t <= pos; ++t)
    total += exp((double)scores[t] - peak);
  memset(att, 0, sizeof att);
  for (uint32_t t = 0; t <= pos; ++t) {
    double wt = exp((double)scores[t] - peak) / total;
    for (uint32_t d = 0; d < 128; ++d)
      att[d] += (float)(wt * vcache[(size_t)t * 128 + d]);
  }
  cpu_matvec(att, WT("self_attn.o_proj.weight"), 128, H, tmp);
  for (uint32_t i = 0; i < H; ++i)
    x[i] += tmp[i];
  cpu_rmsnorm(x, WT("post_attention_layernorm.weight"), h, H, s->eps);
  cpu_matvec(h, WT("mlp.gate_proj.weight"), H, I, mid);
  cpu_matvec(h, WT("mlp.up_proj.weight"), H, I, u);
  for (uint32_t i = 0; i < I; ++i)
    mid[i] = mid[i] / (1.0f + expf(-mid[i])) * u[i];
  cpu_matvec(mid, WT("mlp.down_proj.weight"), I, H, tmp);
  for (uint32_t i = 0; i < H; ++i)
    x[i] += tmp[i];
#undef WT
}

typedef struct {
  float tk[64 * 128], tv[64 * 128];
  float pk[8 * 128], pv[8 * 128];
  float hcat[128];
  uint32_t pos;
  unsigned char seen[1152];
} cpu_state;

static void cpu_prefill(const qt_weights *w, cpu_state *st, const float *rows, uint32_t n) {
  const qt_config *c = qt_weights_config(w);
  memset(st->seen, 0, sizeof st->seen);
  float x[128];
  for (uint32_t t = 0; t < n; ++t) {
    memcpy(x, rows + (size_t)t * 128, sizeof x);
    cpu_stack_step(w, "talker.model", &c->talker, st->tk, st->tv, t, x);
  }
  const uint16_t *tnorm = qt_tensor(w, "talker.model.norm.weight", NULL);
  cpu_rmsnorm(x, tnorm, st->hcat, 128, c->talker.eps);
  st->pos = n;
}

static void cpu_frame(const qt_weights *w, cpu_state *st, const float *next_text,
                      const int32_t *force, int32_t *codes_out, float *tl_out, float *pl_out,
                      uint32_t frame_idx, float penalty) {
  const qt_config *c = qt_weights_config(w);
  const uint32_t V = c->talker.vocab, PV = c->predictor.vocab, G = c->groups;
  const uint16_t *head = qt_tensor(w, "talker.codec_head.weight", NULL);
  const uint16_t *cemb = qt_tensor(w, "talker.model.codec_embedding.weight", NULL);
  const uint16_t *pnorm = qt_tensor(w, "talker.code_predictor.model.norm.weight", NULL);
  const uint16_t *tnorm = qt_tensor(w, "talker.model.norm.weight", NULL);
  cpu_matvec(st->hcat, head, 128, V, tl_out);
  int32_t codes[QT_MAX_GROUPS];
  if (force) {
    for (uint32_t k = 0; k < G; ++k)
      codes[k] = force[k];
  } else {
    float proc[1152];
    memcpy(proc, tl_out, V * sizeof(float));
    process(c, proc, st->seen, frame_idx, penalty);
    codes[0] = (int32_t)argmax(proc, V);
  }
  // has_proj == 0: copy talker state and codec_embedding(code 0) directly.
  float row0[128], row1[128], px[128], ph[128];
  memcpy(row0, st->hcat, sizeof row0);
  for (uint32_t i = 0; i < 128; ++i)
    row1[i] = bf16_to_f32(cemb[(size_t)codes[0] * 128 + i]);
  cpu_stack_step(w, "talker.code_predictor.model", &c->predictor, st->pk, st->pv, 0, row0);
  cpu_stack_step(w, "talker.code_predictor.model", &c->predictor, st->pk, st->pv, 1, row1);
  memcpy(px, row1, sizeof px);
  for (uint32_t k = 1; k < G; ++k) {
    if (k > 1) {
      const uint16_t *pe = qt_tensorf(w, NULL, "talker.code_predictor.model.codec_embedding.%u.weight", k - 2);
      for (uint32_t i = 0; i < 128; ++i)
        px[i] = bf16_to_f32(pe[(size_t)codes[k - 1] * 128 + i]);
      cpu_stack_step(w, "talker.code_predictor.model", &c->predictor, st->pk, st->pv, k, px);
    }
    cpu_rmsnorm(px, pnorm, ph, 128, c->predictor.eps);
    const uint16_t *hd = qt_tensorf(w, NULL, "talker.code_predictor.lm_head.%u.weight", k - 1);
    float *pl = pl_out + (size_t)(k - 1) * PV;
    cpu_matvec(ph, hd, 128, PV, pl);
    if (!force)
      codes[k] = (int32_t)argmax(pl, PV);
  }
  memcpy(codes_out, codes, G * sizeof(int32_t));
  if (codes[0] == (int32_t)c->codec_eos)
    return;
  float tx[128];
  memcpy(tx, next_text, sizeof tx);
  for (uint32_t i = 0; i < 128; ++i)
    tx[i] += bf16_to_f32(cemb[(size_t)codes[0] * 128 + i]);
  for (uint32_t k = 1; k < G; ++k) {
    const uint16_t *pe = qt_tensorf(w, NULL, "talker.code_predictor.model.codec_embedding.%u.weight", k - 1);
    for (uint32_t i = 0; i < 128; ++i)
      tx[i] += bf16_to_f32(pe[(size_t)codes[k] * 128 + i]);
  }
  cpu_stack_step(w, "talker.model", &c->talker, st->tk, st->tv, st->pos, tx);
  cpu_rmsnorm(tx, tnorm, st->hcat, 128, c->talker.eps);
  st->seen[codes[0]] = 1;
  ++st->pos;
}

static int run_synthetic(void) {
  static const char *k_cfg =
      "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
      "\"tts_model_type\":\"custom_voice\",\"tts_model_size\":\"0b6\",\"im_start_token_id\":1,"
      "\"im_end_token_id\":2,\"assistant_token_id\":3,\"tts_bos_token_id\":4,"
      "\"tts_eos_token_id\":5,\"tts_pad_token_id\":6,"
      "\"talker_config\":{\"hidden_size\":128,\"intermediate_size\":128,\"num_hidden_layers\":1,"
      "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":128,\"rms_norm_eps\":1e-06,"
      "\"rope_theta\":1000000,\"vocab_size\":1152,\"text_vocab_size\":256,\"text_hidden_size\":256,"
      "\"num_code_groups\":4,\"rope_scaling\":{\"mrope_section\":[24,20,20],\"rope_type\":\"default\"},"
      "\"codec_bos_id\":1050,\"codec_eos_token_id\":1051,\"codec_think_id\":1054,"
      "\"codec_nothink_id\":1055,\"codec_pad_id\":1049,\"codec_think_bos_id\":1056,"
      "\"codec_think_eos_id\":1057,\"codec_language_id\":{\"english\":100},"
      "\"spk_id\":{\"ryan\":1100},\"spk_is_dialect\":{\"ryan\":false},"
      "\"code_predictor_config\":{\"hidden_size\":128,\"intermediate_size\":128,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":128,"
      "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":128}}}";
  static const char *k_codec =
      "{\"model_type\":\"qwen3_tts_tokenizer_12hz\",\"output_sample_rate\":24000,"
      "\"decode_upsample_rate\":16,\"decoder_config\":{\"latent_dim\":32,\"codebook_dim\":16,"
      "\"codebook_size\":128,\"decoder_dim\":64,\"hidden_size\":32,\"intermediate_size\":48,"
      "\"head_dim\":16,\"num_attention_heads\":2,\"num_hidden_layers\":1,\"num_key_value_heads\":2,"
      "\"num_quantizers\":4,\"rms_norm_eps\":1e-05,\"rope_theta\":10000,\"sliding_window\":8,"
      "\"upsample_rates\":[2,2],\"upsampling_ratios\":[2,2]}}";

  char tmpl[] = "/tmp/qt_talker_synth_XXXXXX";
  char *dir = mkdtemp(tmpl);
  if (!dir) {
    fprintf(stderr, "mkdtemp failed\n");
    return 1;
  }
  char path[4096], error[512] = "";
  mkdir(dir, 0755);
  snprintf(path, sizeof path, "%s/speech_tokenizer", dir);
  mkdir(path, 0755);
  snprintf(path, sizeof path, "%s/config.json", dir);
  int failed = synth_write_text(path, k_cfg);
  snprintf(path, sizeof path, "%s/speech_tokenizer/config.json", dir);
  failed |= synth_write_text(path, k_codec);
  qt_config cfg;
  failed |= qt_config_load(dir, &cfg, error, sizeof error);
  synth_writer sw = {.header = {json_object(), json_object()}, .seed = 123456789ull};
  if (!failed)
    failed |= qt_each_tensor(&cfg, synth_add, &sw);
  if (!failed) {
    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    failed |= synth_write_st(path, sw.header[0], sw.data[0], sw.offset[0]);
    snprintf(path, sizeof path, "%s/speech_tokenizer/model.safetensors", dir);
    failed |= synth_write_st(path, sw.header[1], sw.data[1], sw.offset[1]);
  }
  json_decref(sw.header[0]);
  json_decref(sw.header[1]);
  free(sw.data[0]), free(sw.data[1]);
  if (failed) {
    fprintf(stderr, "failed to create synthetic checkpoint: %s\n", error);
    synth_cleanup(dir);
    return 1;
  }

  qt_weights *w = qt_weights_open(dir, error, sizeof error);
  qt_gpu *g = w ? qt_gpu_open(w, 64, error, sizeof error) : NULL;
  if (!w || !g) {
    fprintf(stderr, "open failed: %s\n", error);
    qt_gpu_close(g);
    qt_weights_close(w);
    synth_cleanup(dir);
    return 1;
  }
  const qt_config *c = qt_weights_config(w);
  const uint32_t H = c->talker.hidden, V = c->talker.vocab, PV = c->predictor.vocab, G = c->groups;
  float prefill[10 * 128], texts[4 * 128];
  for (int i = 0; i < 10 * 128; ++i)
    prefill[i] = (float)((i * 17 % 101) - 50) * 0.01f;
  for (int i = 0; i < 4 * 128; ++i)
    texts[i] = (float)((i * 31 % 97) - 48) * 0.01f;

  // 1. Teacher-forced (10 prefill rows exercises mv8 tail tile, has_proj == 0, forced EOS).
  cpu_state cs;
  cpu_prefill(w, &cs, prefill, 10);
  if (qt_gpu_prefill(g, prefill, 10)) {
    fprintf(stderr, "synthetic prefill failed\n");
    failed = 1;
  }
  qt_sampling greedy;
  qt_sampling_defaults(&greedy);
  greedy.greedy = 1;
  float tl[1152], ctl[1152], pl[3 * 128], cpl[3 * 128], hid[128];
  int32_t out[4], cout[4];
  const int32_t forced[4][4] = {{3, 7, 15, 31}, {12, 4, 9, 20}, {3, 19, 2, 11}, {1051, 0, 0, 0}};
  double max_hid = 0, max_tl = 0, max_pl = 0;
  for (uint32_t t = 0; !failed && t < 4; ++t) {
    qt_gpu_hidden(g, hid);
    double eh = rel_l2(hid, cs.hcat, H);
    max_hid = fmax(max_hid, eh);
    int rc = qt_gpu_frame(g, &greedy, texts + t * H, forced[t], out, tl, pl);
    int want = t == 3 ? 1 : 0;
    if (rc != want) {
      fprintf(stderr, "synthetic tf frame %u: rc %d != %d\n", t, rc, want);
      failed = 1;
      break;
    }
    cpu_frame(w, &cs, texts + t * H, forced[t], cout, ctl, cpl, t, greedy.repetition_penalty);
    max_tl = fmax(max_tl, rel_l2(tl, ctl, V));
    if (t < 3)
      max_pl = fmax(max_pl, rel_l2(pl, cpl, (size_t)(G - 1) * PV));
    for (uint32_t k = 0; k < (t == 3 ? 1u : G); ++k)
      if (out[k] != forced[t][k]) {
        fprintf(stderr, "synthetic tf frame %u group %u: %d != forced %d\n", t, k, out[k],
                forced[t][k]);
        failed = 1;
      }
  }
  if (!failed && qt_gpu_frame(g, &greedy, texts, NULL, out, tl, pl) != -1) {
    fprintf(stderr, "synthetic: frame after EOS was not rejected\n");
    failed = 1;
  }
  printf("synthetic teacher-forced (has_proj=0, 10 prefill rows): max rel L2 hidden %.2e, "
         "talker %.2e, predictor %.2e\n",
         max_hid, max_tl, max_pl);
  if (max_hid > LIMIT || max_tl > LIMIT || max_pl > LIMIT)
    failed = 1;

  // 2. Free-running greedy (verifies reset, EOS block on frames 0..1, repetition penalty).
  cpu_prefill(w, &cs, prefill, 10);
  if (!failed && qt_gpu_prefill(g, prefill, 10))
    failed = 1;
  uint32_t greedy_frames = 0;
  for (uint32_t t = 0; !failed && t < 4; ++t) {
    int rc = qt_gpu_frame(g, &greedy, texts + t * H, NULL, out, tl, pl);
    cpu_frame(w, &cs, texts + t * H, NULL, cout, ctl, cpl, t, greedy.repetition_penalty);
    int want = cout[0] == (int32_t)c->codec_eos ? 1 : 0;
    if (rc != want) {
      fprintf(stderr, "synthetic greedy frame %u: rc %d != %d\n", t, rc, want);
      failed = 1;
      break;
    }
    for (uint32_t k = 0; k < (want ? 1u : G); ++k)
      if (out[k] != cout[k]) {
        fprintf(stderr, "synthetic greedy frame %u group %u: %d != %d\n", t, k, out[k], cout[k]);
        failed = 1;
      }
    ++greedy_frames;
    if (rc == 1)
      break;
  }
  printf("synthetic greedy: %u frames match CPU reference\n", greedy_frames);

  // 3. Sampled (seed determinism + CPU inverse-CDF check).
  qt_sampling sm;
  qt_sampling_defaults(&sm);
  sm.top_k = 16;
  sm.sub_top_k = 16;
  sm.seed = 42;
  unsigned char seen[1152] = {0};
  float proc[1152];
  int32_t first_draw[4] = {0};
  if (!failed && qt_gpu_prefill(g, prefill, 10))
    failed = 1;
  uint32_t checked = 0, bad = 0;
  for (uint32_t t = 0; !failed && t < 4; ++t) {
    int rc = qt_gpu_frame(g, &sm, texts + t * H, NULL, out, tl, pl);
    if (rc < 0) {
      failed = 1;
      break;
    }
    if (t == 0)
      memcpy(first_draw, out, sizeof first_draw);
    const float *u = qt_gpu_uniforms(g);
    memcpy(proc, tl, V * sizeof(float));
    process(c, proc, seen, t, sm.repetition_penalty);
    double slack = 0;
    uint32_t ng = rc == 1 ? 1u : G;
    for (uint32_t k = 0; k < ng; ++k) {
      int ok = k == 0 ? sample_ok(proc, V, sm.temperature, sm.top_k, u[0], (uint32_t)out[0], &slack)
                      : sample_ok(pl + (size_t)(k - 1) * PV, PV, sm.sub_temperature, sm.sub_top_k,
                                  u[k], (uint32_t)out[k], &slack);
      ++checked;
      if (!ok) {
        ++bad;
        fprintf(stderr, "synthetic sampled frame %u group %u: choice %d inconsistent (miss %.2e)\n",
                t, k, out[k], slack);
      }
    }
    if (rc == 1)
      break;
    seen[out[0]] = 1;
  }
  int32_t replay[4] = {0};
  if (!failed && (qt_gpu_prefill(g, prefill, 10) ||
                  qt_gpu_frame(g, &sm, texts, NULL, replay, tl, pl) < 0))
    failed = 1;
  if (!failed && memcmp(first_draw, replay, sizeof replay) != 0) {
    fprintf(stderr, "synthetic sampled seed 42 not deterministic\n");
    failed = 1;
  }
  if (bad)
    failed = 1;
  printf("synthetic sampled (seed 42): %u/%u choices match CPU recomputation\n", checked - bad,
         checked);

  qt_gpu_close(g);
  qt_weights_close(w);
  synth_cleanup(dir);
  printf("%s\n", failed ? "FAILED" : "PASSED");
  return failed;
}

int main(int argc, char **argv) {
  if (argc >= 2 && !strcmp(argv[1], "--synthetic"))
    return run_synthetic();
  if (argc < 3) {
    fprintf(stderr, "usage: %s --synthetic\n"
                    "       %s MODEL SAMPLED_REF [GREEDY_REF] [--codes-out FILE]\n"
                    "Run only in a quench-build gpu window.\n",
            argv[0], argv[0]);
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
