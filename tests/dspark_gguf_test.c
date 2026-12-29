// The header of a dspark-*.gguf draft, its values on the CPU, and the files that
// Quench refuses (src/dspark_gguf.c).
#include "../src/dspark_gguf.h"
#include "gguf_writer.h"

#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

enum { H = 128, INTER = 192, HEADS = 2, KV = 1, LAYERS = 2, VOCAB = 96, RANK = 256, SLOTS = 7 };

typedef enum {
  GOOD, OLD, OTHER_NAME, WINDOW, CONFIDENCE, TAP, NO_BIAS, SHAPE, MIXED, MIX, EXTRA, NORM, FORMATS
} variant;

static char g_dir[] = "/tmp/quench-dspark-XXXXXX";
static const qd_dspark_lm lm = {.k = H, .vocab = VOCAB, .last_tap = 48};

static void vector(writer *w, const char *name, uint32_t n, float value) {
  float *v = malloc(n * sizeof *v);
  assert(v);
  for (uint32_t i = 0; i < n; ++i)
    v[i] = value + (float)i;
  tensor(w, name, QG_TYPE_F32, 0, n, v, n * sizeof *v);
  free(v);
}

static void matrix(writer *w, const char *name, uint32_t type, uint64_t columns, uint64_t rows) {
  uint64_t shape[] = {columns, rows}, bytes = 0;
  assert(!qg_tensor_bytes(type, 2, shape, NULL, &bytes));
  tensor(w, name, type, columns, rows, NULL, bytes);
}

static void draft(const char *file, variant v, uint32_t type) {
  char path[256];
  snprintf(path, sizeof path, "%s/companions/%s", g_dir, file);
  writer w = new_writer(v == OTHER_NAME ? "qwen3" : "dflash");
  set_int(&w, "dflash.block_count", LAYERS);
  set_int(&w, "dflash.embedding_length", H);
  set_int(&w, "dflash.feed_forward_length", INTER);
  set_int(&w, "dflash.attention.head_count", HEADS);
  set_int(&w, "dflash.attention.head_count_kv", KV);
  set_int(&w, "dflash.attention.key_length", 128);
  set_int(&w, "dflash.attention.value_length", 128);
  set_float(&w, "dflash.rope.freq_base", 1e6f);
  set_float(&w, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
  set_int(&w, "dflash.attention.sliding_window", v == WINDOW ? 0 : 1025);
  set_list(&w, "dflash.attention.sliding_window_pattern", QG_META_BOOL, LAYERS);
  put(&w.settings, (uint8_t[LAYERS]){1, 0}, LAYERS);
  set_int(&w, "dflash.block_size", SLOTS + 1);
  set_list(&w, "dflash.target_layers", QG_META_INT32, 4);
  const uint32_t taps[] = {5, 23, 41, v == TAP ? 49 : 48};
  put(&w.settings, taps, sizeof taps);
  set(&w, "dflash.sample_from_anchor", QG_META_BOOL), put(&w.settings, "\0", 1);
  set(&w, "dflash.has_confidence_head", QG_META_BOOL);
  put(&w.settings, v == CONFIDENCE ? "\1" : "\0", 1);
  set(&w, "dflash.has_markov_context", QG_META_BOOL), put(&w.settings, "\1", 1);

  matrix(&w, "joint_proj.weight", QG_TYPE_BF16, 2 * (RANK + H), 3 * RANK);
  if (v != NO_BIAS)
    vector(&w, "joint_proj.bias", 3 * RANK, 0);
  if (v == OLD)
    vector(&w, "dspark_fuse.weight", 4, 0);
  matrix(&w, "markov_w1.weight", QG_TYPE_BF16, RANK, VOCAB);
  matrix(&w, "markov_w2.weight", QG_TYPE_BF16, RANK, VOCAB);
  vector(&w, "markov_w2.bias", VOCAB, -4);
  vector(&w, "markov_ctx_norm.weight", H, 1);
  const float mix[] = {0.1f, 0.2f, 0.3f, v == MIX ? 0.5f : 0.4f};
  tensor(&w, "markov_ctx_mix.weight", QG_TYPE_F32, 0, 4, mix, sizeof mix);
  matrix(&w, "mask_embd.weight", QG_TYPE_F32, H, SLOTS);
  vector(&w, "output_norm.weight", H, 1);
  vector(&w, "token_embd_norm.weight", H, v == NORM ? 3 : 2);
  for (int l = 0; l < LAYERS; ++l) {
    char name[64];
#define NAME(s) (snprintf(name, sizeof name, "blk.%d." s ".weight", l), name)
    tensor(&w, NAME("ctx_mix"), QG_TYPE_F32, 0, 4, (float[]){0.25f, 0.25f, 0.25f, 0.25f}, 16);
    vector(&w, NAME("ctx_norm"), H, 1);
    vector(&w, NAME("attn_norm"), H, 1);
    vector(&w, NAME("ffn_norm"), H, 1);
    vector(&w, NAME("attn_q_norm"), 128, 1);
    vector(&w, NAME("attn_k_norm"), 128, 1);
    vector(&w, NAME("attn_k_ctx_norm"), 128, 1);
    matrix(&w, NAME("attn_q"), type, H, HEADS * 128);
    matrix(&w, NAME("attn_k"), type, H, KV * 128);
    matrix(&w, NAME("attn_v"), v == MIXED ? QG_TYPE_BF16 : type, H, KV * 128);
    matrix(&w, NAME("attn_k_ctx"), type, H, KV * 128);
    matrix(&w, NAME("attn_v_ctx"), type, H, KV * 128);
    matrix(&w, NAME("attn_output"), type, v == SHAPE ? 128 : HEADS * 128, H);
    matrix(&w, NAME("ffn_gate"), type, H, INTER);
    matrix(&w, NAME("ffn_up"), type, H, INTER);
    matrix(&w, NAME("ffn_down"), type, INTER, H);
#undef NAME
  }
  if (v == EXTRA)
    vector(&w, "confidence.weight", H, 0);
  finish(&w, path);
}

static void drop(const char *file) {
  char path[256];
  snprintf(path, sizeof path, "%s/companions/%s", g_dir, file);
  assert(!unlink(path));
}

static void check_file(uint32_t type) {
  char error[512];
  qd_dspark_gguf f;
  int status = qd_dspark_gguf_open(&f, g_dir, &lm, error, sizeof error);
  if (status)
    fprintf(stderr, "%s\n", error);
  assert(!status && f.type == type && f.config.window == 1024 && f.config.num_layers == LAYERS);
  assert(f.config.is_local[0] && !f.config.is_local[1] && f.config.tap_ids[3] == 48);
  assert(f.alpha[0][2] == 0.25f && fabsf(f.alpha[LAYERS][3] - 0.4f) < 2e-3f);
  uint64_t largest = 0, bytes = qd_dspark_gguf_bytes(&f, &largest);
  assert(largest >= 3 * RANK * 2 * (RANK + H) * 2 && bytes > largest && bytes % 16384 == 0);

  int fd = open(qg_path(f.gguf), O_RDONLY), found = 0;
  assert(fd >= 0);
  for (uint64_t i = 0; i < qg_tensor_count(f.gguf); ++i) {
    const qg_tensor *t = qg_tensor_at(f.gguf, i);
    char to[64];
    qd_dspark_use use;
    assert(!qd_dspark_gguf_name(t->name, to, &use));
    if (!strcmp(t->name, "markov_w2.bias")) {
      uint16_t v[4];
      assert(use == QD_DSPARK_HEAD_BIAS && !*to);
      assert(!qd_dspark_gguf_read(fd, f.gguf, t, 3, 4, v)); // -1, 0, 1, 2
      assert(v[0] == 0xbf80 && v[1] == 0 && v[2] == 0x3f80 && v[3] == 0x4000);
      assert(qd_dspark_gguf_read(fd, f.gguf, t, VOCAB - 3, 4, v));
      ++found;
    } else if (!strcmp(t->name, "blk.1.attn_k_ctx.weight")) {
      assert(use == QD_DSPARK_PROJECTION && !strcmp(to, "layers.1.self_attn.k_proj_ctx.weight"));
      ++found;
    }
  }
  assert(found == 2);
  close(fd);
  qd_dspark_gguf_close(&f);
}

static void check_fold(void) {
  uint16_t row[256] = {0};
  uint8_t out[QD_DSPARK_FOLD_BYTES];
  row[0] = 0x3f80, row[1] = 0xbf00, row[2] = 0x3c00; // 1, -0.5, 1/128
  row[255] = 0xc2fe;                                 // -127
  qd_dspark_fold_row(row, out);
  _Float16 scale[8];
  memcpy(scale, out + 256, sizeof scale);
  assert((int8_t)out[0] == 127 && (int8_t)out[1] == -64 && (int8_t)out[2] == 1 && !out[3]);
  assert((int8_t)out[255] == -127 && scale[0] == (_Float16)(1.0f / 127.0f) && scale[7] == 1);
  for (int i = 1; i < 7; ++i)
    assert(scale[i] == 0);
}

int main(void) {
  char path[256], error[512];
  assert(mkdtemp(g_dir));
  assert(!qd_dspark_wants_gguf(g_dir));
  writer w = new_writer("inkling2_loop");
  vector(&w, "token_embd_norm.weight", H, 2);
  snprintf(path, sizeof path, "%s/model.gguf", g_dir);
  finish(&w, path);
  assert(qd_dspark_wants_gguf(g_dir));

  qd_dspark_gguf f;
  assert(qd_dspark_gguf_open(&f, g_dir, &lm, error, sizeof error) == 1 && !*error);
  snprintf(path, sizeof path, "%s/companions", g_dir);
  assert(!mkdir(path, 0700));
  assert(qd_dspark_gguf_open(&f, g_dir, &lm, error, sizeof error) == 1 && !*error);

  draft("dspark-m-BF16.gguf", GOOD, QG_TYPE_BF16);
  check_file(QG_TYPE_BF16);
  draft("dspark-m-Q8_0_Old.gguf", OLD, QG_TYPE_Q8_0); // passed over beside a usable one
  check_file(QG_TYPE_BF16);
  draft("dspark-m-Q8_0.gguf", GOOD, QG_TYPE_Q8_0);
  check_file(QG_TYPE_Q8_0);
  assert(!qd_dspark_check(g_dir, &lm, error, sizeof error));

  static const char *const why[FORMATS] = {
      [OLD] = "older DSpark layout", [OTHER_NAME] = "isn't a DSpark draft",
      [WINDOW] = "unsupported DSpark settings", [CONFIDENCE] = "unsupported DSpark settings",
      [TAP] = "unsupported DSpark settings", [NO_BIAS] = "not the tensors",
      [SHAPE] = "unexpected DSpark tensor blk.0.attn_output.weight",
      [MIXED] = "unexpected DSpark tensor", [MIX] = "invalid weights", [EXTRA] = "not the tensors",
      [NORM] = "a draft of another model"};
  for (int v = OLD; v < FORMATS; ++v) {
    draft("dspark-m-Q8_0.gguf", (variant)v, QG_TYPE_Q8_0);
    assert(qd_dspark_gguf_open(&f, g_dir, &lm, error, sizeof error) == -1);
    if (!strstr(error, why[v]))
      fprintf(stderr, "%d: %s\n", v, error);
    assert(strstr(error, why[v]) && !f.gguf);
    assert(qd_dspark_check(g_dir, &lm, error, sizeof error) == -1);
  }
  // Another width or vocabulary is another model.
  draft("dspark-m-Q8_0.gguf", GOOD, QG_TYPE_Q8_0);
  qd_dspark_lm other = lm;
  other.vocab = VOCAB + 1;
  assert(qd_dspark_gguf_open(&f, g_dir, &other, error, sizeof error) == -1);
  other = lm;
  other.k = 2 * H;
  assert(qd_dspark_gguf_open(&f, g_dir, &other, error, sizeof error) == -1);
  // Only the older file: a message, not silence.
  drop("dspark-m-Q8_0.gguf"), drop("dspark-m-BF16.gguf");
  assert(qd_dspark_gguf_open(&f, g_dir, &lm, error, sizeof error) == -1 &&
         strstr(error, "older DSpark layout"));
  drop("dspark-m-Q8_0_Old.gguf");

  check_fold();
  assert(!rmdir(path));
  snprintf(path, sizeof path, "%s/model.gguf", g_dir);
  assert(!unlink(path) && !rmdir(g_dir));
  puts("DSpark GGUF layouts, values and refusals passed");
  return 0;
}
