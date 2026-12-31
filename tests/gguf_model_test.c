// GGUF models as folders (src/gguf_model.c, src/gguf_read.c and the tokenizer),
// on small files made here. No model, no GPU.
#include "gguf_writer.h"

#include "../src/checkpoint.h"
#include "../src/engine.h"
#include "../src/ggml_unpack.h"
#include "../src/gguf_model.h"
#include "../src/gguf_read.h"
#include "../src/model_dirs.h"
#include "../src/ple_layout.h"
#include "../src/tokenizer.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- Folders ----------------------------------------------------------------

static char g_root[] = "/tmp/quench_gguf_model_XXXXXX";
static char g_error[1024];

static const char *in(const char *folder, const char *file) {
  static char paths[32][PATH_MAX];
  static int next;
  char *path = paths[next++ % 32];
  snprintf(path, PATH_MAX, "%s/%s%s%s", g_root, folder, *file ? "/" : "", file);
  return path;
}
static const char *folder(const char *name) {
  const char *path = in(name, "");
  assert(!mkdir(path, 0755) || errno == EEXIST);
  return path;
}

static const qd_tensor *find(const qd_checkpoint *c, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(c); ++i)
    if (!strcmp(qd_checkpoint_tensor(c, i)->name, name))
      return qd_checkpoint_tensor(c, i);
  fprintf(stderr, "no tensor %s\n", name);
  abort();
}

static void *read_tensor(const qd_checkpoint *c, const char *directory, const char *name) {
  const qd_tensor *t = find(c, name);
  char path[PATH_MAX];
  snprintf(path, sizeof path, "%s/%s", directory, qd_checkpoint_shard(c, t->shard));
  int fd = open(path, O_RDONLY);
  void *data = malloc(t->bytes);
  assert(fd >= 0 && data);
  if (t->stored)
    assert(!qd_gguf_read(fd, t->stored, t->rows, t->bytes, data));
  else
    assert(pread(fd, data, t->bytes, (off_t)t->offset) == (ssize_t)t->bytes);
  close(fd);
  return data;
}

static float widen(uint16_t v) {
  uint32_t bits = (uint32_t)v << 16;
  float x;
  memcpy(&x, &bits, sizeof x);
  return x;
}

// A token's text for one byte, as GPT-2 writes it.
static void byte_text(int b, char out[3]) {
  int shifted = 0;
  for (int i = 0; i < b; ++i)
    shifted += i < 33 || (i > 126 && i < 161) || i == 173;
  int plain = !(b < 33 || (b > 126 && b < 161) || b == 173), c = plain ? b : 256 + shifted;
  if (c < 128)
    out[0] = (char)c, out[1] = 0;
  else
    out[0] = (char)(0xc0 | c >> 6), out[1] = (char)(0x80 | (c & 63)), out[2] = 0;
}

// Tokens 0-255 are bytes, then "ab", a control token, a whole word and an unused ID.
enum { VOCAB = 260 };
static void add_tokenizer(writer *w, const char *pre) {
  static const char *const last[] = {"ab", "<|im_end|>", "<think>", "[PAD259]"};
  static const int32_t types[] = {1, 3, 4, 5};
  set_text(w, "tokenizer.ggml.model", "gpt2");
  set_text(w, "tokenizer.ggml.pre", pre);
  set_list(w, "tokenizer.ggml.tokens", QG_META_STRING, VOCAB);
  for (int i = 0; i < VOCAB; ++i) {
    char text[3];
    if (i < 256)
      byte_text(i, text);
    put_text(&w->settings, i < 256 ? text : last[i - 256]);
  }
  set_list(w, "tokenizer.ggml.token_type", QG_META_INT32, VOCAB);
  for (int i = 0; i < VOCAB; ++i)
    put32(&w->settings, i < 256 ? 1 : (uint32_t)types[i - 256]);
  set_list(w, "tokenizer.ggml.merges", QG_META_STRING, 1);
  put_text(&w->settings, "a b");
  set_int(w, "tokenizer.ggml.eos_token_id", 257);
  set_text(w, "tokenizer.chat_template",
           strcmp(pre, "qwen35") ? "{{ messages }}" : "Reasoning effort is set to xhigh.");
}

// ggml's packed types: where a block has FP16 numbers, and a hash of the BF16 values
// that ggml's own decoder gives for the 4,096 values of fill().
static const struct {
  uint32_t type;
  uint64_t half[2], hash;
} k_packed[] = {
    {QG_TYPE_Q8_0, {0, 0}, 0x5a2cc799691d66b7},   {QG_TYPE_Q4_0, {0, 0}, 0x5ae7848530661326},
    {QG_TYPE_Q2_0, {0, 0}, 0x3b766fdcd067a472},   {QG_TYPE_Q2_K, {80, 82}, 0xef7ab718cc8d75de},
    {QG_TYPE_Q3_K, {108, 108}, 0xa0811357a097afb2}, {QG_TYPE_Q4_K, {0, 2}, 0x91d085144196dcc},
    {QG_TYPE_Q5_K, {0, 2}, 0x1184720341c3a2d9},   {QG_TYPE_Q6_K, {208, 208}, 0x1203cbe372a7ff35},
    {QG_TYPE_IQ1_S, {0, 0}, 0x134f58c21467c7ab},  {QG_TYPE_IQ1_M, {54, 54}, 0xb417b97f68894ada},
    {QG_TYPE_IQ2_XXS, {0, 0}, 0xbe3fe78eb21e7fe6}, {QG_TYPE_IQ2_XS, {0, 0}, 0xcedb747d7e104415},
    {QG_TYPE_IQ2_S, {0, 0}, 0xdf9fa905e2dcda90},  {QG_TYPE_IQ3_XXS, {0, 0}, 0x3cefd196eec54b9c},
    {QG_TYPE_IQ3_S, {0, 0}, 0xab68ddb0772ff7d6},  {QG_TYPE_IQ4_XS, {0, 0}, 0x47e49f26f802e893},
    {QG_TYPE_Q4_1, {0, 2}, 0xecf26c1b372aa8e9},   {QG_TYPE_Q5_0, {0, 0}, 0xc0ce20fc8261e1aa},
    {QG_TYPE_Q5_1, {0, 2}, 0x12ceb495860efb3a},   {QG_TYPE_IQ4_NL, {0, 0}, 0x2340d523f24a5d5},
    // Its first byte is the exponent.
    {QG_TYPE_MXFP4, {UINT64_MAX, UINT64_MAX}, 0xc81d0595d18db5c5}};

// Blocks of any codes, with FP16 numbers from 0 to 2.
static uint8_t *fill(uint32_t type, uint64_t values, uint64_t *bytes) {
  uint64_t unit = 0, size = 0;
  assert(!qg_type_geometry(type, &unit, &size) && values % unit == 0);
  uint8_t *data = malloc(*bytes = values / unit * size);
  assert(data);
  uint32_t seed = 1;
  for (uint64_t i = 0; i < *bytes; ++i)
    data[i] = (uint8_t)((seed = seed * 1103515245u + 12345u) >> 16);
  for (size_t k = 0; k < sizeof k_packed / sizeof *k_packed; ++k)
    for (uint64_t at = 0; k_packed[k].type == type && at < *bytes; at += size)
      data[at + k_packed[k].half[0] + 1] &= 63, data[at + k_packed[k].half[1] + 1] &= 63;
  return data;
}

enum { WIDTH = 256 };
static writer qwen3(uint32_t type) {
  writer w = new_writer("qwen3");
  set_text(&w, "general.type", "model");
  set_int(&w, "qwen3.block_count", 1);
  set_int(&w, "qwen3.embedding_length", WIDTH);
  set_int(&w, "qwen3.attention.head_count", 2);
  set_float(&w, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
  set_float(&w, "qwen3.rope.freq_base", 1000000.0f);
  add_tokenizer(&w, "qwen2");
  float norm[WIDTH];
  for (int i = 0; i < WIDTH; ++i)
    norm[i] = 1.0f + (float)(i % 32) / 8;
  uint64_t bytes = 0;
  uint8_t *table = fill(type, WIDTH * VOCAB, &bytes);
  tensor(&w, "output_norm.weight", QG_TYPE_F32, 0, WIDTH, norm, sizeof norm);
  tensor(&w, "token_embd.weight", type, WIDTH, VOCAB, table, bytes);
  tensor(&w, "blk.0.attn_norm.weight", QG_TYPE_BF16, 0, WIDTH, NULL, 2 * WIDTH);
  free(table);
  return w;
}

// ---- Tests ------------------------------------------------------------------

static void write_text(const char *path, const char *text) {
  FILE *f = fopen(path, "w");
  assert(f && fputs(text, f) >= 0 && !fclose(f));
}

// Read a tokenizer's escaped NUL with the caller's flags. Exercise the
// callback across more than one block, including a split UTF-8 character.
static void test_json_blocks(void) {
  const char *path = in("plain", "vocab.json");
  json_error_t error;
  assert(!qd_read_json_file(path, 0, &error) && error.text[0]);
  char text[32768];
  memset(text, ' ', sizeof text);
  text[0] = '[';
  text[1] = '"';
  strcpy(text + 16383, "\xe2\x82\xac\\u0000end\"]");
  write_text(path, text);
  assert(!qd_read_json_file(path, 0, &error) && error.text[0]);
  json_t *a = qd_read_json_file(path, JSON_ALLOW_NUL, &error);
  json_t *b = json_load_file(path, JSON_ALLOW_NUL, &error);
  assert(a && b && json_equal(a, b) && json_string_length(json_array_get(a, 0)) == 16388);
  json_decref(a);
  json_decref(b);
  text[16385] = '\0';
  write_text(path, text);
  assert(!qd_read_json_file(path, JSON_ALLOW_NUL, &error) && error.text[0]);
  assert(!unlink(path));
}

static void test_settings(void) {
  const char *dir = folder("plain");
  writer w = qwen3(QG_TYPE_BF16);
  finish(&w, in("plain", "Some-Model.gguf"));

  json_error_t e;
  json_t *c = qd_load_model_json(in("plain", "config.json"), 0, &e);
  assert(c && !strcmp(json_string_value(json_object_get(c, "model_type")), "qwen3"));
  assert(json_integer_value(json_object_get(c, "hidden_size")) == WIDTH);
  assert(json_integer_value(json_object_get(c, "vocab_size")) == VOCAB);
  assert(json_integer_value(json_object_get(c, "eos_token_id")) == 257);
  assert(json_real_value(json_object_get(c, "rms_norm_eps")) == 1e-6); // not FP32's 9.99e-07
  assert(json_is_true(json_object_get(c, "tie_word_embeddings")));
  assert(!json_object_get(c, "head_dim") && !json_object_get(c, "rope_scaling"));
  json_decref(c);

  c = qd_load_model_json(in("plain", "tokenizer_config.json"), 0, &e);
  assert(c && !strcmp(json_string_value(json_object_get(c, "eos_token")), "<|im_end|>"));
  assert(!strcmp(json_string_value(json_object_get(c, "chat_template")), "{{ messages }}"));
  assert(!json_object_get(c, "bos_token"));
  json_decref(c);

  // No other file is made up.
  assert(!qd_load_model_json(in("plain", "params.json"), 0, &e));
  // The original's config.json knows nothing of the converter's changes. It counts
  // only for weights that are not the GGUF file's.
  write_text(in("plain", "config.json"), "{\"own\": 1}");
  c = qd_load_model_json(in("plain", "config.json"), 0, &e);
  assert(!json_object_get(c, "own") && json_integer_value(json_object_get(c, "hidden_size")) == WIDTH);
  json_decref(c);
  write_text(in("plain", "model.safetensors"), "");
  c = qd_load_model_json(in("plain", "config.json"), 0, &e);
  assert(json_object_get(c, "own") && json_object_size(c) == 1);
  json_decref(c);
  assert(!unlink(in("plain", "model.safetensors")));
  // Other files that are there win.
  write_text(in("plain", "tokenizer_config.json"), "{\"own\": 1}");
  c = qd_load_model_json(in("plain", "tokenizer_config.json"), 0, &e);
  assert(json_object_get(c, "own") && json_object_size(c) == 1);
  json_decref(c);
  assert(!unlink(in("plain", "tokenizer_config.json")));
  assert(!unlink(in("plain", "config.json")));

  assert(qd_gguf_known(dir));
}

static void test_tensors(void) {
  const char *dir = in("plain", "");
  qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
  assert(c && qd_checkpoint_count(c) == 3 && !qd_checkpoint_runnable(c, g_error, sizeof g_error));
  const qd_tensor *t = find(c, "model.embed_tokens.weight");
  assert(t->rows == VOCAB && t->columns == WIDTH && t->rank == 2 && t->dtype == QD_TYPE_BF16);
  assert(!t->stored && t->offset % 32 == 0); // can be used in place
  assert(!find(c, "model.layers.0.input_layernorm.weight")->stored);
  t = find(c, "model.norm.weight");
  assert(t->stored && t->bytes == 2 * WIDTH && t->dtype == QD_TYPE_BF16);
  uint16_t *norm = read_tensor(c, dir, "model.norm.weight");
  for (int i = 0; i < WIDTH; ++i)
    assert(widen(norm[i]) == 1.0f + (float)(i % 32) / 8);
  free(norm);
  qd_checkpoint_close(c);

  folder("packed");
  writer w = qwen3(QG_TYPE_TQ1_0);
  finish(&w, in("packed", "a.gguf"));
  c = qd_checkpoint_open(in("packed", ""), g_error, sizeof g_error);
  assert(c && find(c, "model.embed_tokens.weight")->dtype == QD_TYPE_GGML + QG_TYPE_TQ1_0);
  assert(qd_checkpoint_runnable(c, g_error, sizeof g_error) && strstr(g_error, "packed as TQ1_0,"));
  qd_checkpoint_close(c);
}

static void test_expert_banks(void) {
  const char *dir = folder("banks");
  // A non-square bank catches accidental reversal of input and output dimensions.
  for (int hybrid = 0; hybrid <= 1; ++hybrid) {
    writer w = new_writer(hybrid ? "qwen35moe" : "qwen3moe");
    add_tokenizer(&w, hybrid ? "qwen35" : "qwen2");
    set_int(&w, hybrid ? "qwen35moe.block_count" : "qwen3moe.block_count", 1);
    set_int(&w, hybrid ? "qwen35moe.expert_count" : "qwen3moe.expert_count", 16);
    uint64_t bytes;
    uint32_t type = hybrid ? QG_TYPE_IQ2_S : QG_TYPE_Q2_K;
    uint8_t *packed = fill(type, 16 * 512 * WIDTH, &bytes);
    bank_tensor(&w, "blk.0.ffn_gate_exps.weight", type, WIDTH, 512, 16, packed, bytes);
    finish(&w, in("banks", "a.gguf"));

    json_error_t e;
    json_t *root = qd_load_model_json(in("banks", "config.json"), 0, &e);
    assert(root && !strcmp(json_string_value(json_object_get(root, "model_type")),
                           hybrid ? "qwen3_5_moe" : "qwen3_moe"));
    json_t *text = hybrid ? json_object_get(root, "text_config") : root;
    assert(json_integer_value(json_object_get(text, "num_experts")) == 16);
    json_decref(root);

    qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
    assert(c && !qd_checkpoint_runnable(c, g_error, sizeof g_error));
    const char *name = hybrid ? "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
                              : "model.layers.0.mlp.switch_mlp.gate_proj.weight";
    const qd_tensor *t = find(c, name);
    assert(t->rank == 3 && t->rows == 16 && t->columns == 512 && t->bytes == bytes);
    assert(t->in_place && !t->stored && t->dtype == QD_TYPE_GGML + type);
    void *read = read_tensor(c, dir, name);
    assert(!memcmp(read, packed, bytes));
    free(read);
    free(packed);
    qd_checkpoint_close(c);
  }
}

static void test_unpack(void) {
  enum { VALUES = 4096 };
  uint16_t out[VALUES];
  for (size_t k = 0; k < sizeof k_packed / sizeof *k_packed; ++k) {
    uint64_t bytes = 0, hash = 0xcbf29ce484222325;
    uint8_t *data = fill(k_packed[k].type, VALUES, &bytes);
    assert(qd_ggml_unpacks(k_packed[k].type) && !qd_ggml_unpack(k_packed[k].type, data, VALUES, out));
    for (int i = 0; i < VALUES; ++i)
      hash = (hash ^ (out[i] == 0x8000 ? 0 : out[i])) * 0x100000001b3; // no sign on 0
    if (hash != k_packed[k].hash)
      fprintf(stderr, "%s: 0x%llx\n", qg_type_name(k_packed[k].type), (unsigned long long)hash);
    assert(hash == k_packed[k].hash);
    free(data);
  }
  const float wide[] = {1.5f, -2};
  const uint16_t halves[] = {0x3e00, 0xc000, 0x0001}; // the last one is 2^-24
  assert(!qd_ggml_unpack(QG_TYPE_F32, wide, 2, out) && widen(out[0]) == 1.5f && widen(out[1]) == -2);
  assert(!qd_ggml_unpack(QG_TYPE_F16, halves, 3, out) && widen(out[0]) == 1.5f);
  assert(widen(out[1]) == -2 && widen(out[2]) == 0x1p-24f);
  assert(!qd_ggml_unpacks(QG_TYPE_TQ1_0) && qd_ggml_unpack(QG_TYPE_TQ1_0, wide, 256, out));
  assert(qd_ggml_unpack(QG_TYPE_Q8_0, wide, 31, out)); // not a whole block
}

// A packed matrix is listed and read as MLX's three tensors of 8-bit codes.
static void test_affine(void) {
  const char *dir = folder("affine");
  g_four_dims = 1;
  writer w = qwen3(QG_TYPE_Q4_K);
  g_four_dims = 0;
  finish(&w, in("affine", "a.gguf"));
  qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
  assert(c && qd_checkpoint_count(c) == 5 && !qd_checkpoint_runnable(c, g_error, sizeof g_error));
  assert(find(c, "model.norm.weight")->rank == 1);
  const qd_tensor *t = find(c, "model.embed_tokens.weight");
  const qd_tensor *scale = find(c, "model.embed_tokens.scales");
  const qd_tensor *bias = find(c, "model.embed_tokens.biases");
  assert(t->rows == VOCAB && t->columns == WIDTH / 4 && t->rank == 2 && t->dtype == QD_TYPE_U32);
  assert(scale->rows == VOCAB && scale->columns == WIDTH / 64 && scale->dtype == QD_TYPE_BF16);
  assert(bias->bytes == 2 * VOCAB * WIDTH / 64 && bias->offset == t->offset);

  static uint8_t codes[VOCAB * WIDTH];
  static uint16_t scales[VOCAB * WIDTH / 64], biases[VOCAB * WIDTH / 64], want[VOCAB * WIDTH];
  int fd = open(in("affine", "a.gguf"), O_RDONLY);
  assert(fd >= 0 && !qd_gguf_read_affine(fd, t->stored, VOCAB, WIDTH, codes, scales, biases));
  uint64_t bytes = 0;
  uint8_t *data = fill(QG_TYPE_Q4_K, WIDTH * VOCAB, &bytes);
  assert(!qd_ggml_unpack(QG_TYPE_Q4_K, data, WIDTH * VOCAB, want));
  for (int i = 0; i < VOCAB * WIDTH; ++i) {
    const float step = widen(scales[i / 64]);
    assert(fabsf(step * codes[i] + widen(biases[i / 64]) - widen(want[i])) <= fabsf(step));
  }
  free(data);
  qd_stored other = *t->stored;
  other.type = QG_TYPE_TQ1_0;
  assert(qd_gguf_read_affine(fd, &other, VOCAB, WIDTH, codes, scales, biases) && errno == ENOTSUP);
  close(fd);
  qd_checkpoint_close(c);
}

static void expect_failure(const char *name, const char *message) {
  qd_checkpoint *c = qd_checkpoint_open(in(name, ""), g_error, sizeof g_error);
  if (c || !strstr(g_error, message))
    fprintf(stderr, "%s: %s\n", name, c ? "opened" : g_error);
  assert(!c && strstr(g_error, message));
}

static void test_folders(void) {
  // A projector and a draft are no second model.
  folder("beside");
  writer w = qwen3(QG_TYPE_BF16);
  finish(&w, in("beside", "model.gguf"));
  w = new_writer("clip");
  set_text(&w, "general.type", "mmproj");
  finish(&w, in("beside", "mmproj-model.gguf"));
  w = new_writer("dflash");
  finish(&w, in("beside", "draft.gguf"));
  char file[NAME_MAX + 1];
  qd_checkpoint *c;
  assert(qd_gguf_find(in("beside", ""), file, g_error, sizeof g_error) && !g_error[0]);
  assert(!strcmp(file, "model.gguf"));

  w = qwen3(QG_TYPE_BF16);
  finish(&w, in("beside", "other.gguf"));
  expect_failure("beside", "more than one GGUF model (model.gguf and other.gguf)");
  assert(!qd_gguf_known(in("beside", "")));
  assert(!qd_checkpoint_open(in("beside", ""), NULL, 0)); // nor without room for the reason
  c = qd_checkpoint_open(in("plain", ""), NULL, 0);
  assert(c);
  qd_checkpoint_close(c);

  folder("split");
  w = qwen3(QG_TYPE_BF16);
  finish(&w, in("split", "m-00001-of-00002.gguf"));
  expect_failure("split", "m-00002-of-00002.gguf: No such file");
  assert(!qd_gguf_known(in("split", "")));
  w = new_writer(NULL);
  tensor(&w, "blk.0.ffn_norm.weight", QG_TYPE_BF16, 0, WIDTH, NULL, 2 * WIDTH);
  tensor(&w, "output.weight", QG_TYPE_BF16, WIDTH, VOCAB, NULL, 2 * WIDTH * VOCAB);
  finish(&w, in("split", "m-00002-of-00002.gguf"));
  json_t *config = qd_load_model_json(in("split", "config.json"), 0, NULL);
  assert(json_is_false(json_object_get(config, "tie_word_embeddings"))); // the head is in part 2
  json_decref(config);
  c = qd_checkpoint_open(in("split", ""), g_error, sizeof g_error);
  assert(c && qd_checkpoint_count(c) == 5 && qd_checkpoint_shards(c) == 2);
  const qd_tensor *t = find(c, "model.layers.0.post_attention_layernorm.weight");
  assert(!strcmp(qd_checkpoint_shard(c, t->shard), "m-00002-of-00002.gguf"));
  qd_checkpoint_close(c);

  // llama.cpp can also leave the first part without tensors.
  folder("settings-first");
  w = new_writer("qwen3");
  set_int(&w, "qwen3.block_count", 1);
  finish(&w, in("settings-first", "m-00001-of-00002.gguf"));
  w = new_writer(NULL);
  tensor(&w, "token_embd.weight", QG_TYPE_BF16, WIDTH, VOCAB, NULL, 2 * WIDTH * VOCAB);
  finish(&w, in("settings-first", "m-00002-of-00002.gguf"));
  config = qd_load_model_json(in("settings-first", "config.json"), 0, NULL);
  assert(json_integer_value(json_object_get(config, "vocab_size")) == VOCAB);
  assert(json_is_true(json_object_get(config, "tie_word_embeddings")));
  json_decref(config);

  // Whatever has no name here would be left out of the model.
  folder("unknown");
  w = qwen3(QG_TYPE_BF16);
  tensor(&w, "blk.0.extra.weight", QG_TYPE_BF16, 0, WIDTH, NULL, 2 * WIDTH);
  finish(&w, in("unknown", "a.gguf"));
  expect_failure("unknown", "blk.0.extra.weight: unknown tensor");

  folder("other");
  w = new_writer("flint");
  finish(&w, in("other", "a.gguf"));
  expect_failure("other", "can't run the GGUF architecture 'flint'");
  assert(!qd_gguf_known(in("other", "")));
  json_error_t e;
  assert(!qd_load_model_json(in("other", "config.json"), 0, &e) && strstr(e.text, "'flint'"));
  write_text(in("other", "config.json"), "{\"own\": 1}");
  config = qd_load_model_json(in("other", "config.json"), 0, &e);
  assert(json_object_get(config, "own"));
  json_decref(config);
  assert(!unlink(in("other", "config.json")));
  folder("empty");
  assert(!qd_gguf_known(in("empty", "")));
}

// quench list shows the folders that a family here can read, with all parts.
static void test_found(void) {
  static const char *const want[] = {"affine", "banks", "packed", "plain", "settings-first",
                                     "split", "unknown"};
  qd_found_model *found = NULL;
  uint32_t count = qd_find_models_in(g_root, &found);
  assert(count == sizeof want / sizeof *want);
  for (uint32_t i = 0; i < count; ++i)
    assert(!strcmp(found[i].name, want[i]));
  free(found);
}

static void test_tokenizer(void) {
  qt_tokenizer *t = qt_open(in("plain", ""), g_error, sizeof g_error);
  if (!t)
    fprintf(stderr, "%s\n", g_error);
  assert(t);
  static const char text[] = "ab<think>[PAD259]<|im_end|>";
  static const uint32_t want[] = {256, 258, '[', 'P', 'A', 'D', '2', '5', '9', ']', 257};
  qt_ids ids = {0};
  assert(!qt_encode(t, text, strlen(text), 1, &ids) && ids.count == sizeof want / sizeof *want);
  assert(!memcmp(ids.ids, want, sizeof want));
  assert(qt_special(t, "<|im_end|>") == 257 && qt_format(t) == QD_ARCH_QWEN3);
  qt_ids_free(&ids);
  qt_free(t);

  // A tokenizer.json comes first. The family is still the GGUF file's.
  json_t *vocab = json_object(), *added = json_pack("[{s:i,s:s}]", "id", 256, "content", "<|im_end|>");
  for (int i = 0; i < 256; ++i) {
    char key[3];
    byte_text(i, key);
    json_object_set_new(vocab, key, json_integer(i));
  }
  json_t *root = json_pack(
      "{s:{s:s},s:{s:s,s:[{s:s,s:{s:s},s:s,s:b},{s:s,s:b,s:b,s:b}]},s:{s:s,s:o,s:[]},s:o}",
      "normalizer", "type", "NFC", "pre_tokenizer", "type", "Sequence", "pretokenizers",
      "type", "Split", "pattern", "Regex",
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
      "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
      "behavior", "Isolated", "invert", 0, "type", "ByteLevel", "add_prefix_space", 0,
      "trim_offsets", 1, "use_regex", 0, "model", "type", "BPE", "vocab", vocab, "merges",
      "added_tokens", added);
  assert(root && !json_dump_file(root, in("plain", "tokenizer.json"), 0));
  json_decref(root);
  t = qt_open(in("plain", ""), g_error, sizeof g_error);
  if (!t)
    fprintf(stderr, "%s\n", g_error);
  assert(t && qt_format(t) == QD_ARCH_QWEN3 && qt_special(t, "<|im_end|>") == 256);
  qt_free(t);
  assert(!unlink(in("plain", "tokenizer.json")));

  folder("rules");
  // Only the template tells Qwen3.8 from Qwen3.5.
  writer v = new_writer("qwen35");
  add_tokenizer(&v, "qwen35");
  finish(&v, in("rules", "a.gguf"));
  t = qt_open(in("rules", ""), g_error, sizeof g_error);
  assert(t && qt_format(t) == QD_ARCH_QWEN35 && (qt_quirks(t) & QD_TOK_QWEN38_TEMPLATE));
  qt_free(t);
  // Some Glimmer files name the rules of Inkling-2, which are the same.
  writer glimmer = new_writer("muse-glimmer");
  add_tokenizer(&glimmer, "inkling2");
  finish(&glimmer, in("rules", "a.gguf"));
  t = qt_open(in("rules", ""), g_error, sizeof g_error);
  assert(t);
  qt_ids glimmer_ids = {0};
  assert(!qt_encode(t, text, strlen(text), 1, &glimmer_ids));
  assert(glimmer_ids.count == sizeof want / sizeof *want && !memcmp(glimmer_ids.ids, want, sizeof want));
  qt_ids_free(&glimmer_ids);
  qt_free(t);

  static const char *const rules[] = {"llama4", "somebody-elses"};
  for (int i = 0; i < 2; ++i) {
    writer w = new_writer("qwen3");
    set_int(&w, "qwen3.block_count", 1);
    add_tokenizer(&w, rules[i]);
    finish(&w, in("rules", "a.gguf"));
    if (!i)
      assert((t = qt_open(in("rules", ""), g_error, sizeof g_error))), qt_free(t);
  }
  assert(!qt_open(in("rules", ""), g_error, sizeof g_error) && strstr(g_error, "'somebody-elses'"));
}

// Two key heads with three value heads each. The file has head 0 of both, then
// head 1 of both, then head 2 of both.
enum { GROUPS = 2, HEADS = 6 };
static const int k_stored_at[HEADS] = {0, 2, 4, 1, 3, 5};

static void read_back(const void *file, size_t bytes, qd_stored s, uint64_t rows, void *out,
                      size_t out_bytes) {
  char path[PATH_MAX];
  snprintf(path, sizeof path, "%s/values", g_root);
  FILE *f = fopen(path, "wb");
  assert(f && fwrite(file, 1, bytes, f) == bytes && !fclose(f));
  int fd = open(path, O_RDONLY);
  assert(fd >= 0 && !qd_gguf_read(fd, &s, rows, out_bytes, out));
  // One byte more than the tensor has is refused.
  assert(qd_gguf_read(fd, &s, rows, out_bytes + 1, out) && errno == ENOTSUP);
  close(fd);
}

static void test_changes(void) {
  float wide[2 * HEADS];
  uint16_t raw[4 * HEADS], out[4 * HEADS];

  for (int h = 0; h < HEADS; ++h)
    wide[k_stored_at[h]] = -expf((float)h / 4);
  read_back(wide, HEADS * 4, (qd_stored){{0}, {HEADS * 4}, QG_TYPE_F32, GROUPS, HEADS,
                                         QD_GGUF_HEAD_ROWS | QD_GGUF_MINUS_EXP, 0, 0}, HEADS, out, HEADS * 2);
  for (int h = 0; h < HEADS; ++h)
    assert(widen(out[h]) == (float)h / 4);

  for (int i = 0; i < 4; ++i)
    wide[i] = 1.0f + (float)(i - 2) / 16;
  read_back(wide, 16, (qd_stored){{0}, {16}, QG_TYPE_F32, 0, 0, QD_GGUF_PLUS_ONE, 0, 0}, 4, out, 8);
  for (int i = 0; i < 4; ++i)
    assert(widen(out[i]) == (float)(i - 2) / 16);

  // Nearest, and to the even one halfway.
  const uint32_t bits[] = {0x3f808000, 0x3f818000, 0x3f808001, 0x3f807fff};
  static const uint16_t nearest[] = {0x3f80, 0x3f82, 0x3f81, 0x3f80};
  read_back(bits, 16, (qd_stored){{0}, {16}, QG_TYPE_F32, 0, 0, 0, 0, 0}, 4, out, 8);
  assert(!memcmp(out, nearest, sizeof nearest));

  // Two rows for each head, after as many rows that keep their order.
  for (int r = 0; r < 2 * HEADS; ++r)
    raw[r] = (uint16_t)r;
  for (int h = 0; h < HEADS; ++h)
    for (int r = 0; r < 2; ++r)
      raw[2 * HEADS + 2 * k_stored_at[h] + r] = (uint16_t)(2 * HEADS + 2 * h + r);
  read_back(raw, sizeof raw, (qd_stored){{0}, {sizeof raw}, QG_TYPE_BF16, GROUPS, HEADS,
                                         QD_GGUF_HEAD_LAST_ROWS, 0, 0}, 4 * HEADS, out, sizeof raw);
  for (int r = 0; r < 4 * HEADS; ++r)
    assert(out[r] == r);

  // Two rows with two columns for each head.
  for (int i = 0; i < 4 * HEADS; ++i)
    raw[i / (2 * HEADS) * 2 * HEADS + 2 * k_stored_at[i / 2 % HEADS] + i % 2] = (uint16_t)i;
  read_back(raw, sizeof raw, (qd_stored){{0}, {sizeof raw}, QG_TYPE_BF16, GROUPS, HEADS,
                                         QD_GGUF_HEAD_COLUMNS, 0, 0}, 2, out, sizeof raw);
  for (int i = 0; i < 4 * HEADS; ++i)
    assert(out[i] == i);

  // The right half of two rows, and a tensor in two places.
  for (int i = 0; i < 8; ++i)
    raw[i] = (uint16_t)i;
  read_back(raw, 16, (qd_stored){{0}, {16}, QG_TYPE_BF16, 0, 0, QD_GGUF_RIGHT, 0, 0}, 2, out, 8);
  assert(out[0] == 2 && out[1] == 3 && out[2] == 6 && out[3] == 7);
  read_back(raw, 16, (qd_stored){{8, 2}, {4, 4}, QG_TYPE_BF16, 0, 0, 0, 0, 0}, 2, out, 8);
  assert(out[0] == 4 && out[1] == 5 && out[2] == 1 && out[3] == 2);

  // A Q3_K block holds two heads of 128, so its columns can't change places.
  qd_stored packed = {{0}, {110}, QG_TYPE_Q3_K, 1, 2, QD_GGUF_HEAD_COLUMNS, 0, 0};
  int fd = open("/dev/null", O_RDONLY);
  assert(qd_gguf_read(fd, &packed, 1, 110, raw) && errno == ENOTSUP);
  close(fd);
}

// Recover the logits, then apply the operations from the residual and GDP kernels.
static void test_nemochonk(void) {
  const char *dir = folder("nemochonk");
  writer w = new_writer("nemochonk");
  set_int(&w, "nemochonk.block_count", 2);
  float read[] = {0.125f, 0.5f, 0.875f}, write[] = {0, 0.625f, 2};
  float mix[] = {0.9f, 0, 0, 0, 0.975f, 0, 0, 0, 1};
  tensor(&w, "blk.0.hc_attn_read.weight", QG_TYPE_F32, 0, 3, read, sizeof read);
  tensor(&w, "blk.0.hc_attn_write.weight", QG_TYPE_F32, 0, 3, write, sizeof write);
  tensor(&w, "blk.0.hc_attn_mix.weight", QG_TYPE_F32, 3, 3, mix, sizeof mix);
  float decay[24], bias[512];
  for (int h = 0; h < 24; ++h)
    decay[h] = -expf((float)(h - 12) / 8);
  for (int i = 0; i < 512; ++i)
    bias[i] = (float)(i - 300) * 0.01f;
  tensor(&w, "blk.0.ssm_a.weight", QG_TYPE_F32, 0, 24, decay, sizeof decay);
  tensor(&w, "blk.0.exp_probs_b.bias", QG_TYPE_F32, 0, 512, bias, sizeof bias);

  // Each convolution row records its projection, head, update and channel in
  // its four taps. The file has one Q and three K and V updates per head.
  enum { ROWS = 16896 };
  float (*conv)[4] = malloc(ROWS * sizeof *conv);
  assert(conv);
  int row = 0;
  for (int p = 0; p < 3; ++p)
    for (int u = 0; u < (p ? 3 : 1); ++u)
      for (int h = 0; h < 24; ++h)
        for (int j = 0; j < (p == 2 ? 64 : 128); ++j, ++row) {
          conv[row][0] = (float)p;
          conv[row][1] = (float)h;
          conv[row][2] = (float)u;
          conv[row][3] = (float)j;
        }
  assert(row == ROWS);
  tensor(&w, "blk.0.ssm_conv1d.weight", QG_TYPE_F32, 4, ROWS, conv, ROWS * sizeof *conv);
  free(conv);
  uint16_t beta[72];
  for (int i = 0; i < 72; ++i)
    beta[i] = (uint16_t)i;
  tensor(&w, "blk.0.ssm_beta.weight", QG_TYPE_BF16, 1, 72, beta, sizeof beta);
  // Two packed IQ2_S rows per update, one block per row.
  uint8_t keys[144][82];
  for (int i = 0; i < 144; ++i)
    memset(keys[i], i, sizeof keys[i]);
  tensor(&w, "blk.0.attn_k.weight", QG_TYPE_IQ2_S, 256, 144, keys, sizeof keys);
  tensor(&w, "blk.1.attn_k.weight", QG_TYPE_BF16, 1, 256, NULL, 512);

  // Off-diagonal mixing, write coefficients over two and nonnegative
  // decays cannot be represented by the original kernels.
  mix[1] = 0.01f;
  float bad_write[] = {0, 1, 2.25f};
  decay[23] = 0;
  tensor(&w, "blk.0.hc_ffn_mix.weight", QG_TYPE_F32, 3, 3, mix, sizeof mix);
  tensor(&w, "blk.0.hc_ffn_write.weight", QG_TYPE_F32, 0, 3, bad_write, sizeof bad_write);
  tensor(&w, "blk.1.ssm_a.weight", QG_TYPE_F32, 0, 24, decay, sizeof decay);
  finish(&w, in("nemochonk", "a.gguf"));

  qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
  assert(c);
  const char *keep = "layers.0.attention_connection.writer.discount.retention_logit";
  const qd_tensor *t = find(c, keep);
  assert(t->dtype == QD_TYPE_F32 && t->rank == 1 && t->rows == 3 && t->bytes == 12);
  float *r = read_tensor(c, dir, "layers.0.attention_connection.reader.read_logit");
  float *wrt = read_tensor(c, dir, "layers.0.attention_connection.writer.write_logit");
  float *k = read_tensor(c, dir, keep);
  for (int i = 0; i < 3; ++i) {
    assert(isfinite(r[i]) && isfinite(wrt[i]) && isfinite(k[i]));
    assert(fabsf(1 / (1 + expf(-r[i])) - read[i]) < 1e-6f);
    assert(fabsf(2 / (1 + expf(-wrt[i])) - write[i]) < 1e-6f);
    assert(fabsf(1 - 0.1f / (1 + expf(k[i])) - mix[4 * i]) < 1e-6f);
  }
  free(r), free(wrt), free(k);
  float *a = read_tensor(c, dir, "layers.0.attention.decay.A_log");
  for (int i = 0; i < 24; ++i)
    assert(fabsf(a[i] - (float)(i - 12) / 8) < 1e-6f);
  free(a);
  t = find(c, "layers.0.router_biases");
  assert(t->dtype == QD_TYPE_F32 && !t->stored && t->bytes == sizeof bias);
  float *b = read_tensor(c, dir, t->name);
  assert(!memcmp(b, bias, sizeof bias));
  free(b);

  // The engine has all of one head's updates together.
  uint16_t (*taps)[4] = read_tensor(c, dir, "layers.0.attention.conv_w");
  row = 0;
  for (int p = 0; p < 3; ++p)
    for (int h = 0; h < 24; ++h)
      for (int u = 0; u < (p ? 3 : 1); ++u)
        for (int j = 0; j < (p == 2 ? 64 : 128); ++j, ++row) {
          assert(widen(taps[row][0]) == p && widen(taps[row][1]) == h);
          assert(widen(taps[row][2]) == u && widen(taps[row][3]) == j);
        }
  free(taps);
  uint16_t *updates = read_tensor(c, dir, "layers.0.attention.w_beta.weight");
  uint8_t (*packed)[82] = read_tensor(c, dir, "layers.0.attention.wk.weight");
  for (int h = 0; h < 24; ++h)
    for (int u = 0; u < 3; ++u) {
      assert(updates[3 * h + u] == 24 * u + h);
      assert(!memcmp(packed[2 * (3 * h + u)], keys[2 * (24 * u + h)], 2 * sizeof *keys));
    }
  free(updates), free(packed);
  assert(!find(c, "layers.1.attention.wk.weight")->stored); // full attention

  const char *bad[] = {"layers.0.ffn_connection.writer.discount.retention_logit",
                       "layers.0.ffn_connection.writer.write_logit", "layers.1.attention.decay.A_log"};
  int fd = open(in("nemochonk", "a.gguf"), O_RDONLY);
  assert(fd >= 0);
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    t = find(c, bad[i]);
    assert(t->stored && qd_gguf_read(fd, t->stored, t->rows, t->bytes, decay) && errno == EINVAL);
  }
  close(fd);
  qd_checkpoint_close(c);
}

// Two layers, linear and full attention, and a draft layer.
static writer qwen4(void) {
  writer w = new_writer("qwen4exp");
  set_int(&w, "qwen4exp.block_count", 3);
  set_int(&w, "qwen4exp.nextn_predict_layers", 1);
  set_int(&w, "qwen4exp.ssm.group_count", 16);
  set_int(&w, "qwen4exp.ssm.time_step_rank", 32);
  set_int(&w, "qwen4exp.attention.key_length", 256);
  set_int(&w, "qwen4exp.rope.dimension_count", 64);
  set_float(&w, "qwen4exp.rope.freq_base", 1e7f);
  set_int(&w, "qwen4exp.ple.eos_token_id", 7);
  set_int(&w, "tokenizer.ggml.eos_token_id", 9);
  set_list(&w, "qwen4exp.ple.layers", QG_META_INT32, 1), put32(&w.settings, 1);
  set_list(&w, "qwen4exp.attention.recurrent_layers", QG_META_INT32, 3);
  put32(&w.settings, 1), put32(&w.settings, 0), put32(&w.settings, 0);
  return w;
}

// Qwen4 joins four projections and counts its draft layer after the others.
static void test_qwen4(void) {
  enum { ROWS = 12288, COLUMNS = 2 };
  const char *dir = folder("qwen4");
  writer w = qwen4();
  uint16_t *rows = malloc(ROWS * COLUMNS * 2);
  assert(rows);
  for (int r = 0; r < ROWS; ++r)
    rows[2 * r] = (uint16_t)r, rows[2 * r + 1] = 1;
  tensor(&w, "blk.0.attn_qkv_gate.weight", QG_TYPE_BF16, COLUMNS, ROWS, rows, ROWS * COLUMNS * 2);
  tensor(&w, "blk.1.indexer.q_proj.weight", QG_TYPE_BF16, COLUMNS, 4, rows, 4 * COLUMNS * 2);
  tensor(&w, "blk.1.indexer.k_proj.weight", QG_TYPE_BF16, COLUMNS, 2, rows + 100, 2 * COLUMNS * 2);
  tensor(&w, "blk.0.ssm_conv1d.weight", QG_TYPE_BF16, 4, 64, NULL, 64 * 4 * 2);
  tensor(&w, "blk.0.ffn_gate_inp_shexp.weight", QG_TYPE_BF16, 0, 8, NULL, 16);
  tensor(&w, "blk.2.attn_q.weight", QG_TYPE_BF16, COLUMNS, 4, NULL, 16);
  tensor(&w, "blk.2.nextn.eh_proj.weight", QG_TYPE_BF16, 4, 2, rows, 16);
  finish(&w, in("qwen4", "a.gguf"));
  free(rows);

  json_t *c = qd_load_model_json(in("qwen4", "config.json"), 0, NULL);
  json_t *text = json_object_get(c, "text_config"), *types = json_object_get(text, "layer_types");
  assert(json_integer_value(json_object_get(text, "num_hidden_layers")) == 2);
  assert(json_array_size(types) == 2);
  assert(!strcmp(json_string_value(json_array_get(types, 0)), "linear_attention"));
  assert(!strcmp(json_string_value(json_array_get(types, 1)), "full_attention"));
  assert(json_integer_value(json_array_get(json_object_get(text, "ple_layer_ids"), 0)) == 2);
  // An n-gram and a reply end at different tokens.
  assert(json_integer_value(json_object_get(text, "eos_token_id")) == 7);
  assert(json_integer_value(json_object_get(c, "eos_token_id")) == 9);
  json_t *rope = json_object_get(text, "rope_parameters");
  assert(json_real_value(json_object_get(rope, "partial_rotary_factor")) == 0.25);
  json_decref(c);

  qd_checkpoint *k = qd_checkpoint_open(dir, g_error, sizeof g_error);
  if (!k)
    fprintf(stderr, "%s\n", g_error);
  assert(k && qd_checkpoint_count(k) == 8);
#define LAYER "language_model.model.layers."
  uint16_t *qkv = read_tensor(k, dir, LAYER "0.linear_attn.in_proj_qkv.weight");
  uint16_t *z = read_tensor(k, dir, LAYER "0.linear_attn.in_proj_z.weight");
  assert(find(k, LAYER "0.linear_attn.in_proj_qkv.weight")->rows == 8192);
  assert(qkv[2 * 4095] == 4095 && qkv[2 * 4096] == 4096);
  // Value head 1 shares key head 0 and is the 17th in the file.
  assert(qkv[2 * (4096 + 128)] == 4096 + 16 * 128 && qkv[2 * (4096 + 2 * 128)] == 4096 + 128);
  assert(z[0] == 8192 && z[2 * 128] == 8192 + 16 * 128 && z[2 * 4095] == 8192 + 4095);
  free(qkv), free(z);
  uint16_t *index = read_tensor(k, dir, LAYER "1.self_attn.indexer.index_qk_proj.weight");
  assert(find(k, LAYER "1.self_attn.indexer.index_qk_proj.weight")->rows == 6);
  assert(index[2 * 3] == 3 && index[2 * 4] == 50 && index[2 * 5] == 51);
  free(index);
  const qd_tensor *t = find(k, LAYER "0.linear_attn.conv1d.weight");
  assert(t->rank == 3 && t->rows == 64 && t->columns == 4);
  t = find(k, LAYER "0.mlp.shared_expert_gate.weight");
  assert(t->rank == 2 && t->rows == 1 && t->columns == 8);
  assert(find(k, "mtp.layers.0.self_attn.q_proj.weight")->rows == 4);
  uint16_t *hidden = read_tensor(k, dir, "mtp.fc_hidden.weight");
  assert(find(k, "mtp.fc_hidden.weight")->columns == 2 && hidden[0] == 1 && hidden[2] == 3);
  free(hidden);
  qd_checkpoint_close(k);
}

// The largest error of the MLX matrix that a stored one becomes, in steps of its codes,
// against ggml's values of the same bytes.
static float affine_error(const qd_checkpoint *c, const char *stem, int fd, uint32_t bits,
                          uint32_t group, const uint8_t *data, uint64_t values) {
  char names[3][160];
  static const char *const fields[] = {"weight", "scales", "biases"};
  for (int i = 0; i < 3; ++i)
    snprintf(names[i], sizeof names[i], "%s.%s", stem, fields[i]);
  const qd_tensor *t = find(c, names[0]), *scale = find(c, names[1]), *bias = find(c, names[2]);
  assert(t->rank == 2 && t->dtype == QD_TYPE_U32 && t->stored->bits == bits);
  assert(t->stored->group == group && t->rows * scale->columns * group == values);
  assert(t->bytes == values * bits / 8 && scale->bytes == values / group * 2);
  uint8_t *codes = malloc(t->bytes);
  uint16_t *scales = malloc(scale->bytes), *biases = malloc(bias->bytes);
  uint16_t *want = malloc(values * 2);
  assert(codes && scales && biases && want);
  assert(!qd_gguf_read_affine(fd, t->stored, t->rows, values / t->rows, codes, scales, biases));
  assert(!qd_ggml_unpack(t->stored->type, data, values, want));
  float worst = 0;
  for (uint64_t i = 0; i < values; ++i) {
    const uint64_t bit = i * bits;
    const uint32_t code = (codes[bit / 8] | (bit % 8 + bits > 8 ? codes[bit / 8 + 1] << 8 : 0)) >>
                          bit % 8 & ((1u << bits) - 1);
    const float step = widen(scales[i / group]);
    const float off = fabsf(step * (float)code + widen(biases[i / group]) - widen(want[i]));
    worst = fmaxf(worst, step ? off / step : off);
  }
  free(codes), free(scales), free(biases), free(want);
  return worst;
}

// All of Qwen4's matrices become the MLX ones that its graph reads, whatever their
// type, except the experts, which stay in the file.
static void test_qwen4_affine(void) {
  enum { ROWS = 12288, COLUMNS = 64, INPUTS = 256 };
  const char *dir = folder("qwen4-affine");
  writer w = qwen4();
  uint64_t bytes = 0, head_bytes = 0;
  uint8_t *index = fill(QG_TYPE_Q4_K, 4 * INPUTS, &bytes);
  uint8_t *head = fill(QG_TYPE_Q6_K, 5 * INPUTS, &head_bytes);
  uint16_t *rows = malloc(ROWS * COLUMNS * 2);
  float gate[INPUTS];
  assert(rows);
  for (int i = 0; i < ROWS * COLUMNS; ++i)
    rows[i] = (uint16_t)(i / COLUMNS);
  for (int i = 0; i < INPUTS; ++i)
    gate[i] = (float)(i % 128); // BF16 holds these
  tensor(&w, "output.weight", QG_TYPE_Q6_K, INPUTS, 5, head, head_bytes);
  tensor(&w, "blk.0.attn_qkv_gate.weight", QG_TYPE_BF16, COLUMNS, ROWS, rows, ROWS * COLUMNS * 2);
  tensor(&w, "blk.0.ffn_gate_inp_shexp.weight", QG_TYPE_F32, 0, INPUTS, gate, sizeof gate);
  tensor(&w, "blk.0.ffn_gate_exps.weight", QG_TYPE_Q3_K, INPUTS, 4, NULL, 4 * 110);
  tensor(&w, "blk.0.ffn_down_shexp.weight", QG_TYPE_Q4_K, INPUTS, 4, index, bytes);
  tensor(&w, "blk.1.indexer.q_proj.weight", QG_TYPE_Q4_K, INPUTS, 2, index, bytes / 2);
  tensor(&w, "blk.1.indexer.k_proj.weight", QG_TYPE_Q4_K, INPUTS, 2, index + bytes / 2,
         bytes / 2);
  finish(&w, in("qwen4-affine", "a.gguf"));

  qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
  if (!c || qd_checkpoint_runnable(c, g_error, sizeof g_error))
    fprintf(stderr, "%s\n", g_error);
  assert(c && qd_checkpoint_count(c) == 6 * 3 + 1);
  assert(!qd_checkpoint_runnable(c, g_error, sizeof g_error));
  const qd_tensor *t = find(c, LAYER "0.mlp.switch_mlp.gate_proj.weight");
  assert(t->in_place && !t->stored && t->dtype == QD_TYPE_GGML + QG_TYPE_Q3_K && t->bytes == 440);
  int fd = open(in("qwen4-affine", "a.gguf"), O_RDONLY);
  assert(fd >= 0);
  assert(affine_error(c, "language_model.lm_head", fd, 6, 64, head, 5 * INPUTS) <= 1.0f);
  assert(affine_error(c, LAYER "0.mlp.shared_expert.down_proj", fd, 8, 128, index, 4 * INPUTS) <= 1.0f);
  // The two parts of the index follow each other.
  assert(affine_error(c, LAYER "1.self_attn.indexer.index_qk_proj", fd, 8, 64, index, 4 * INPUTS) <=
         1.0f);

  // Rows of one value have it as their bias, and still go to their heads' places.
  uint8_t *codes = malloc(8192 * COLUMNS);
  uint16_t scales[8192], biases[8192];
  assert(codes);
  t = find(c, LAYER "0.linear_attn.in_proj_qkv.weight");
  assert(t->rows == 8192 && !qd_gguf_read_affine(fd, t->stored, 8192, COLUMNS, codes, scales, biases));
  assert(!scales[5000] && biases[4095] == 4095 && biases[4096] == 4096);
  assert(biases[4096 + 128] == 4096 + 16 * 128 && biases[4096 + 2 * 128] == 4096 + 128);
  t = find(c, LAYER "0.mlp.shared_expert_gate.weight");
  assert(t->rows == 1 && t->columns == INPUTS / 4);
  assert(!qd_gguf_read_affine(fd, t->stored, 1, INPUTS, codes, scales, biases));
  for (int i = 0; i < INPUTS; ++i)
    assert(fabsf(widen(scales[i / 64]) * codes[i] + widen(biases[i / 64]) - gate[i]) < 0.5f);
  close(fd);
  free(codes), free(rows), free(index), free(head);
  qd_checkpoint_close(c);
}

static void set_sizes(writer *w, const char *key, uint32_t count, uint32_t first, uint32_t step) {
  set_list(w, key, QG_META_UINT32, count);
  for (uint32_t i = 0; i < count; ++i)
    put32(&w->settings, first + i * step);
}

// Qwen4's n-gram table is one tensor in GGUF, and its hash constants are settings.
static int read_ngrams(uint32_t type, uint32_t columns, uint32_t rows, int constants,
                       qd_ple_tables *t) {
  enum { VOCAB = 248320 };
  const char *dir = folder("ngrams");
  writer w = new_writer("qwen4exp");
  set_int(&w, "qwen4exp.block_count", 2);
  set_int(&w, "qwen4exp.ple.eos_token_id", 7);
  set_int(&w, "qwen4exp.ple.ngram_size", 3);
  set_int(&w, "qwen4exp.ple.heads_per_ngram", 8);
  set_int(&w, "qwen4exp.embedding_length_per_layer_input", 128);
  set_sizes(&w, "qwen4exp.ple.layers", 1, 1, 0);
  set_sizes(&w, "qwen4exp.attention.recurrent_layers", 2, 1, 0);
  set_sizes(&w, "qwen4exp.ple.head_vocab_sizes", 16, 2, 0);
  set_sizes(&w, "qwen4exp.ple.head_offsets", 16, 0, 2);
  if (constants)
    set_sizes(&w, "qwen4exp.ple.layer_multipliers", 3, 11, 2);
  uint64_t block, bytes;
  assert(!qg_type_geometry(type, &block, &bytes));
  tensor(&w, "token_embd.weight", QG_TYPE_BF16, 1, VOCAB, NULL, VOCAB * 2);
  tensor(&w, "per_layer_token_embd.weight", type, columns, rows, NULL,
         columns / block * bytes * rows);
  finish(&w, in("ngrams", "a.gguf"));
  return qd_ple_tables_read(dir, t, g_error, sizeof g_error);
}

static void test_ngrams(void) {
  static const struct {
    uint32_t type, row;
  } kinds[] = {{QG_TYPE_Q8_0, QD_PLE_ROW_Q8_0}, {QG_TYPE_BF16, QD_PLE_ROW_BF16}};
  qd_ple_tables t;
  for (size_t i = 0; i < sizeof kinds / sizeof *kinds; ++i) {
    if (read_ngrams(kinds[i].type, 128, 32, 1, &t)) {
      fprintf(stderr, "%s\n", g_error);
      assert(0);
    }
    assert(t.eos == 7 && t.shards == 1 && t.rows[0] == 32 && t.row == kinds[i].row);
    assert(t.strides[0] == t.row && !t.strides[1] && !t.strides[2]);
    assert(t.multipliers[0] == 11 && t.multipliers[2] == 15);
    assert(t.sizes[15] == 2 && t.offsets[15] == 30);
    struct stat s;
    assert(!fstat(t.fds[0], &s) && t.starts[0] + 32 * (uint64_t)t.row <= (uint64_t)s.st_size);
    qd_ple_tables_free(&t);
  }
  assert(read_ngrams(QG_TYPE_Q8_0, 128, 31, 1, &t) && strstr(g_error, "do not cover"));
  assert(read_ngrams(QG_TYPE_Q8_0, 128, 32, 0, &t) && strstr(g_error, "missing PLE hash table"));
  assert(read_ngrams(QG_TYPE_Q8_0, 64, 32, 1, &t) && strstr(g_error, "128 values"));
  assert(read_ngrams(QG_TYPE_F16, 128, 32, 1, &t) && strstr(g_error, "128 values"));
  // The engine reads this table packed, but no other tensor.
  assert(read_ngrams(QG_TYPE_Q8_0, 128, 32, 1, &t) == 0);
  qd_ple_tables_free(&t);
  qd_checkpoint *c = qd_checkpoint_open(in("ngrams", ""), g_error, sizeof g_error);
  assert(c && !qd_checkpoint_runnable(c, g_error, sizeof g_error));
  qd_checkpoint_close(c);
}

static void test_nvfp4_and_nemotron_h(void) {
  // 1. Bit-exact NVFP4 block unpack: 4 sub-blocks of 16 weights (36 bytes).
  // d[0]=0x38 (UE4M3 exp=7, man=0 -> 2^-1 = 0.5x of doubled E2M1 -> exact E2M1 values).
  // d[1]=0x00 -> all zeros. d[2]=0x7F (NaN) -> all zeros.
  // d[3]=0x04 (subnormal exp=0, man=4 -> 4 * 2^-10 = 2^-8).
  uint8_t blk[36] = {0};
  blk[0] = 0x38;
  blk[1] = 0x00;
  blk[2] = 0x7F;
  blk[3] = 0x04;
  for (int i = 0; i < 8; ++i) {
    blk[4 + i] = (uint8_t)(i | ((i + 8) << 4));      // sub-block 0: codes 0..7 low, 8..15 high
    blk[12 + i] = 0x77;                              // sub-block 1: scale 0 -> 0
    blk[20 + i] = 0x77;                              // sub-block 2: NaN -> 0
    blk[28 + i] = 0xF7;                              // sub-block 3: +12 low, -12 high
  }
  uint16_t out[64] = {0};
  assert(!qd_ggml_unpack(QG_TYPE_NVFP4, blk, 64, out));
  static const float e2m1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, 0, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  for (int i = 0; i < 16; ++i)
    assert(fabsf(widen(out[i]) - e2m1[i]) < 1e-6f);
  for (int i = 16; i < 48; ++i)
    assert(widen(out[i]) == 0.0f);
  for (int i = 0; i < 8; ++i) {
    assert(fabsf(widen(out[48 + i]) - 12.0f * (1.0f / 256.0f)) < 1e-4f);
    assert(fabsf(widen(out[56 + i]) + 12.0f * (1.0f / 256.0f)) < 1e-4f);
  }

  // 2. End-to-end nemotron_h_moe GGUF with Mamba + Attention + LatentMoE + NVFP4 + tekken.
  const char *dir = folder("nemotron-h");
  writer w = new_writer("nemotron_h_moe");
  set_text(&w, "general.type", "model");
  set_int(&w, "nemotron_h_moe.block_count", 3);
  set_int(&w, "nemotron_h_moe.embedding_length", 128);
  set_int(&w, "nemotron_h_moe.ssm.conv_kernel", 4);
  set_int(&w, "nemotron_h_moe.ssm.state_size", 128);
  set_int(&w, "nemotron_h_moe.ssm.group_count", 1);
  set_int(&w, "nemotron_h_moe.ssm.time_step_rank", 4);
  set_int(&w, "nemotron_h_moe.ssm.inner_size", 256);
  set_float(&w, "nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
  set_int(&w, "nemotron_h_moe.expert_count", 4);
  set_int(&w, "nemotron_h_moe.expert_used_count", 2);
  set_int(&w, "nemotron_h_moe.expert_feed_forward_length", 64);
  set_int(&w, "nemotron_h_moe.expert_shared_feed_forward_length", 128);
  set_int(&w, "nemotron_h_moe.moe_latent_size", 64);
  set_float(&w, "nemotron_h_moe.expert_weights_scale", 2.5f);
  set_int(&w, "nemotron_h_moe.attention.key_length", 128);
  set_int(&w, "nemotron_h_moe.attention.value_length", 128);
  set_list(&w, "nemotron_h_moe.attention.head_count", QG_META_UINT32, 3);
  put32(&w.settings, 0), put32(&w.settings, 2), put32(&w.settings, 0);
  set_list(&w, "nemotron_h_moe.attention.head_count_kv", QG_META_UINT32, 3);
  put32(&w.settings, 0), put32(&w.settings, 1), put32(&w.settings, 0);
  set_list(&w, "nemotron_h_moe.feed_forward_length", QG_META_UINT32, 3);
  put32(&w.settings, 0), put32(&w.settings, 0), put32(&w.settings, 64);
  add_tokenizer(&w, "tekken");

  uint64_t emb_b = 0, fc_b = 0;
  uint8_t *emb = fill(QG_TYPE_NVFP4, 128 * VOCAB, &emb_b);
  uint8_t *fc = fill(QG_TYPE_NVFP4, 64 * 64 * 4, &fc_b);
  float ssm_a[4] = {-1.0f, -2.0f, -4.0f, -8.0f};
  tensor(&w, "token_embd.weight", QG_TYPE_NVFP4, 128, VOCAB, emb, emb_b);
  tensor(&w, "output.weight", QG_TYPE_NVFP4, 128, VOCAB, emb, emb_b);
  tensor(&w, "output_norm.weight", QG_TYPE_F32, 0, 128, NULL, 128 * 4);
  tensor(&w, "blk.0.attn_norm.weight", QG_TYPE_F32, 0, 128, NULL, 128 * 4);
  tensor(&w, "blk.0.ssm_a", QG_TYPE_F32, 0, 4, ssm_a, sizeof ssm_a);
  tensor(&w, "blk.1.attn_norm.weight", QG_TYPE_F32, 0, 128, NULL, 128 * 4);
  tensor(&w, "blk.2.attn_norm.weight", QG_TYPE_F32, 0, 128, NULL, 128 * 4);
  tensor(&w, "blk.2.ffn_latent_down.weight", QG_TYPE_NVFP4, 128, 64, emb, 128 / 64 * 36 * 64);
  tensor(&w, "blk.2.ffn_latent_up.weight", QG_TYPE_NVFP4, 64, 128, emb, 64 / 64 * 36 * 128);
  bank_tensor(&w, "blk.2.ffn_up_exps.weight", QG_TYPE_NVFP4, 64, 64, 4, fc, fc_b);
  bank_tensor(&w, "blk.2.ffn_down_exps.weight", QG_TYPE_NVFP4, 64, 64, 4, fc, fc_b);
  finish(&w, in("nemotron-h", "a.gguf"));
  free(emb);
  free(fc);

  qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
  if (!c) {
    fprintf(stderr, "nemotron-h open: %s\n", g_error);
    assert(0);
  }
  const qd_tensor *t = find(c, "backbone.layers.2.mixer.switch_mlp.fc1.weight");
  assert(t->dtype == QD_TYPE_GGML + QG_TYPE_NVFP4 && t->in_place && t->rows == 4 && t->columns == 64);
  assert(find(c, "backbone.layers.2.mixer.fc1_latent_proj.weight")->dtype == QD_TYPE_GGML + QG_TYPE_NVFP4);
  uint16_t *alog = read_tensor(c, dir, "backbone.layers.0.mixer.A_log");
  assert(fabsf(widen(alog[0]) - 0.0f) < 1e-3f);
  assert(fabsf(widen(alog[1]) - logf(2.0f)) < 2e-2f);
  free(alog);
  json_error_t je;
  json_t *cfg = qd_load_model_json(in("nemotron-h", "config.json"), 0, &je);
  assert(cfg && !strcmp(json_string_value(json_object_get(cfg, "model_type")), "nemotron_h"));
  assert(!strcmp(json_string_value(json_object_get(cfg, "hybrid_override_pattern")), "M*E"));
  assert(json_integer_value(json_object_get(cfg, "moe_latent_size")) == 64);
  json_decref(cfg);
  qt_tokenizer *tok = qt_open(dir, g_error, sizeof g_error);
  assert(tok != NULL);
  qt_free(tok);
  qd_checkpoint_close(c);
}

static void set_values(writer *w, const char *key, uint32_t count, const uint32_t *values) {
  set_list(w, key, QG_META_UINT32, count);
  for (uint32_t i = 0; i < count; ++i)
    put32(&w->settings, values[i]);
}

static void set_flags(writer *w, const char *key, uint32_t count, uint32_t bits) {
  set_list(w, key, QG_META_BOOL, count);
  for (uint32_t i = 0; i < count; ++i)
    put(&w->settings, &(uint8_t){bits >> i & 1}, 1);
}

// The halves of a joined bank are the gate and up matrices of each expert.
static void check_halves(const qd_checkpoint *c, const char *dir, const char *stem, uint32_t type,
                         uint32_t experts, uint32_t rows, const uint8_t *file, uint64_t bytes) {
  for (int up = 0; up <= 1; ++up) {
    char name[160];
    snprintf(name, sizeof name, "%s.%s_proj.weight", stem, up ? "up" : "gate");
    const qd_tensor *t = find(c, name);
    assert(t->rank == 3 && t->rows == experts && t->columns == rows && t->bytes == bytes / 2);
    assert(t->dtype == QD_TYPE_GGML + type);
    uint8_t *half = read_tensor(c, dir, name);
    const uint64_t part = bytes / experts / 2;
    for (uint32_t e = 0; e < experts; ++e)
      assert(!memcmp(half + e * part, file + (2 * e + (uint32_t)up) * part, part));
    free(half);
  }
}

// Two layers of E2B's kind, sliding then full. The second reads the keys of the first.
static writer gemma4(void) {
  writer w = new_writer("gemma4");
  add_tokenizer(&w, "gemma4");
  set_int(&w, "gemma4.block_count", 2);
  set_int(&w, "gemma4.embedding_length", WIDTH);
  set_int(&w, "gemma4.attention.head_count", 2);
  set_int(&w, "gemma4.attention.key_length", 16);
  set_int(&w, "gemma4.attention.key_length_swa", 8);
  set_int(&w, "gemma4.attention.shared_kv_layers", 1);
  set_int(&w, "gemma4.embedding_length_per_layer_input", WIDTH / 2);
  set_float(&w, "gemma4.rope.freq_base", 1000000.0f);
  set_float(&w, "gemma4.rope.freq_base_swa", 10000.0f);
  set_flags(&w, "gemma4.attention.sliding_window_pattern", 2, 1);
  return w;
}

static void test_gemma4(void) {
  const char *dir = folder("gemma4");
  uint64_t bytes, table_bytes;
  uint8_t *packed = fill(QG_TYPE_Q4_K, 512 * WIDTH, &bytes);
  uint8_t *table = fill(QG_TYPE_Q4_K, (uint64_t)VOCAB * WIDTH, &table_bytes);
  static const float factors[8] = {1, 1, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
  writer w = gemma4();
  set_values(&w, "gemma4.feed_forward_length", 2, (const uint32_t[]){512, 1024});
  set_values(&w, "gemma4.attention.head_count_kv", 2, (const uint32_t[]){1, 2});
  tensor(&w, "token_embd.weight", QG_TYPE_Q4_K, WIDTH, VOCAB, table, table_bytes);
  tensor(&w, "per_layer_token_embd.weight", QG_TYPE_Q4_K, WIDTH, VOCAB, table, table_bytes);
  tensor(&w, "rope_freqs.weight", QG_TYPE_F32, 0, 8, factors, sizeof factors);
  tensor(&w, "blk.0.ffn_gate.weight", QG_TYPE_Q4_K, WIDTH, 512, packed, bytes);
  tensor(&w, "blk.0.inp_gate.weight", QG_TYPE_BF16, WIDTH, 128, NULL, 2 * 128 * WIDTH);
  tensor(&w, "blk.0.layer_output_scale.weight", QG_TYPE_F32, 0, 1, factors, 4);
  finish(&w, in("gemma4", "a.gguf"));

  json_t *root = qd_load_model_json(in("gemma4", "config.json"), 0, NULL);
  const json_t *text = json_object_get(root, "text_config");
  assert(text && !strcmp(json_string_value(json_object_get(root, "model_type")), "gemma4"));
  assert(json_integer_value(json_object_get(text, "intermediate_size")) == 512);
  assert(json_is_true(json_object_get(text, "use_double_wide_mlp")));
  assert(json_integer_value(json_object_get(text, "num_key_value_heads")) == 1);
  assert(json_integer_value(json_object_get(text, "num_global_key_value_heads")) == 2);
  assert(json_integer_value(json_object_get(text, "vocab_size_per_layer_input")) == VOCAB);
  assert(json_is_false(json_object_get(text, "enable_moe_block")));
  const json_t *types = json_object_get(text, "layer_types");
  assert(!strcmp(json_string_value(json_array_get(types, 0)), "sliding_attention") &&
         !strcmp(json_string_value(json_array_get(types, 1)), "full_attention"));
  const json_t *full = json_object_get(json_object_get(text, "rope_parameters"), "full_attention");
  assert(json_real_value(json_object_get(full, "partial_rotary_factor")) == 0.25);
  json_decref(root);

  // What is packed stays so. The BF16 matrix becomes 8-bit affine.
  qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
  assert(c && !qd_checkpoint_runnable(c, g_error, sizeof g_error));
  const qd_tensor *t = find(c, "language_model.model.layers.0.mlp.gate_proj.weight");
  assert(t->in_place && t->dtype == QD_TYPE_GGML + QG_TYPE_Q4_K && t->bytes == bytes);
  t = find(c, "language_model.model.layers.0.per_layer_input_gate.weight");
  assert(t->dtype == QD_TYPE_U32 && t->rows == 128 && t->columns == WIDTH / 4);
  find(c, "language_model.model.layers.0.per_layer_input_gate.scales");
  find(c, "language_model.model.layers.0.layer_scalar");
  assert(find(c, "language_model.model.embed_tokens_per_layer.weight")->in_place);
  qd_checkpoint_close(c);

  // Factors in the middle of the head aren't a share that Quench knows.
  w = gemma4();
  static const float odd[8] = {1, 2, 1, 1, 1, 1, 1, 1};
  tensor(&w, "rope_freqs.weight", QG_TYPE_F32, 0, 8, odd, sizeof odd);
  finish(&w, in("gemma4", "a.gguf"));
  root = qd_load_model_json(in("gemma4", "config.json"), 0, NULL);
  full = json_object_get(json_object_get(json_object_get(root, "text_config"), "rope_parameters"),
                         "full_attention");
  assert(json_is_object(full) && !json_object_get(full, "partial_rotary_factor"));
  json_decref(root);

  // Experts, as in 26B-A4B.
  for (int plain = 0; plain <= 1; ++plain) {
    const uint32_t type = plain ? QG_TYPE_BF16 : QG_TYPE_Q4_0;
    uint8_t *bank = plain ? calloc(1, bytes = 4 * 128 * WIDTH * 2) : fill(type, 4 * 128 * WIDTH, &bytes);
    w = gemma4();
    set_int(&w, "gemma4.expert_count", 4);
    bank_tensor(&w, "blk.0.ffn_gate_up_exps.weight", type, WIDTH, 128, 4, bank, bytes);
    finish(&w, in("gemma4", "a.gguf"));
    if (plain) {
      expect_failure("gemma4", "blk.0.ffn_gate_up_exps.weight");
    } else {
      c = qd_checkpoint_open(dir, g_error, sizeof g_error);
      assert(c);
      check_halves(c, dir, "language_model.model.layers.0.experts.switch_glu", type, 4, 64, bank, bytes);
      qd_checkpoint_close(c);
    }
    free(bank);
  }
  free(packed);
  free(table);
}

// Gemma 4's draft model beside an image projector, as in a companions folder. A
// model in the folder comes first.
static void test_gemma4_draft(void) {
  const char *dir = folder("gemma4-draft");
  uint64_t bytes;
  uint8_t *packed = fill(QG_TYPE_Q8_0, (uint64_t)VOCAB * WIDTH, &bytes);
  writer w = new_writer("clip");
  set_text(&w, "general.type", "mmproj");
  finish(&w, in("gemma4-draft", "mmproj.gguf"));
  for (int i = 0; i < 2; ++i) {
    w = new_writer("gemma4-assistant");
    add_tokenizer(&w, "gemma4");
#define KEY(name) "gemma4-assistant." name
    set_int(&w, KEY("block_count"), 2);
    set_int(&w, KEY("nextn_predict_layers"), 2);
    set_int(&w, KEY("embedding_length"), WIDTH);
    set_int(&w, KEY("embedding_length_out"), 3 * WIDTH);
    set_int(&w, KEY("feed_forward_length"), 512);
    set_int(&w, KEY("attention.head_count"), 2);
    set_int(&w, KEY("attention.key_length"), 16);
    set_int(&w, KEY("attention.key_length_swa"), 8);
    set_values(&w, KEY("attention.head_count_kv"), 2, (const uint32_t[]){2, 1});
    set_flags(&w, KEY("attention.sliding_window_pattern"), 2, 1);
#undef KEY
    tensor(&w, "token_embd.weight", QG_TYPE_Q8_0, WIDTH, VOCAB, packed, bytes);
    tensor(&w, "blk.1.layer_output_scale.weight", QG_TYPE_F32, 0, 1, (const float[]){0.5f}, 4);
    finish(&w, in("gemma4-draft", i ? "second.gguf" : "mtp.gguf"));
    char file[NAME_MAX + 1];
    if (i) {
      expect_failure("gemma4-draft", "more than one GGUF model (mtp.gguf and second.gguf)");
      assert(!unlink(in("gemma4-draft", "second.gguf")));
      break;
    }
    assert(qd_gguf_find(dir, file, g_error, sizeof g_error) && !strcmp(file, "mtp.gguf"));
    json_t *root = qd_load_model_json(in("gemma4-draft", "config.json"), 0, NULL);
    const json_t *text = json_object_get(root, "text_config");
    assert(!strcmp(json_string_value(json_object_get(root, "model_type")), "gemma4_assistant"));
    assert(json_integer_value(json_object_get(root, "backbone_hidden_size")) == 3 * WIDTH);
    assert(json_integer_value(json_object_get(text, "num_key_value_heads")) == 2);
    assert(json_integer_value(json_object_get(text, "num_global_key_value_heads")) == 1);
    json_decref(root);
    qd_checkpoint *c = qd_checkpoint_open_draft(dir, g_error, sizeof g_error);
    assert(c);
    const qd_tensor *t = find(c, "model.embed_tokens.weight");
    assert(t->dtype == QD_TYPE_U32 && t->rows == VOCAB && t->columns == WIDTH / 4);
    find(c, "model.embed_tokens.scales");
    assert(find(c, "model.layers.1.layer_scalar")->dtype == QD_TYPE_BF16);
    qd_checkpoint_close(c);
  }
  w = qwen3(QG_TYPE_BF16);
  finish(&w, in("gemma4-draft", "model.gguf"));
  char file[NAME_MAX + 1];
  assert(qd_gguf_find(dir, file, g_error, sizeof g_error) && !strcmp(file, "model.gguf"));
  free(packed);
}

// Two layers, sliding and full: only the second computes a part of its convolutions.
static void test_inkling2(void) {
  const char *dir = folder("inkling2");
  writer w = new_writer("inkling2_loop");
  add_tokenizer(&w, "inkling2");
  set_int(&w, "inkling2_loop.block_count", 2);
  set_int(&w, "inkling2_loop.loop.start", 0);
  set_int(&w, "inkling2_loop.loop.end", 2);
  set_int(&w, "inkling2_loop.loop.count", 3);
  set_float(&w, "inkling2_loop.activation.situ_beta", 4.0f);
  set_values(&w, "inkling2_loop.attention.head_count", 2, (const uint32_t[]){24, 24});
  set_values(&w, "inkling2_loop.attention.head_count_kv", 2, (const uint32_t[]){8, 4});
  set_flags(&w, "inkling2_loop.attention.sliding_window_pattern", 2, 1);
  enum { TAPS = 4, CHANNELS = 6 };
  uint16_t taps[CHANNELS * TAPS];
  for (int i = 0; i < CHANNELS * TAPS; ++i)
    taps[i] = (uint16_t)(0x3f80 + i);
  tensor(&w, "blk.0.attn_k_conv.weight", QG_TYPE_BF16, TAPS, CHANNELS, taps, sizeof taps);
  tensor(&w, "blk.1.attn_k_conv.weight", QG_TYPE_BF16, TAPS, CHANNELS, taps, sizeof taps);
  tensor(&w, "blk.1.attn_k_conv_proj.weight", QG_TYPE_BF16, 8, 2, NULL, 32);
  tensor(&w, "blk.1.attn_rel_bias.weight", QG_TYPE_BF16, TAPS, CHANNELS, taps, sizeof taps);
  uint64_t bytes;
  uint8_t *bank = fill(QG_TYPE_IQ2_XXS, 4 * 128 * WIDTH, &bytes);
  bank_tensor(&w, "blk.1.ffn_gate_up_exps.weight", QG_TYPE_IQ2_XXS, WIDTH, 128, 4, bank, bytes);
  static const float scales[4] = {1, 2, 3, 0.3f};
  tensor(&w, "blk.1.ffn_gate_up_exps.scale", QG_TYPE_F32, 0, 4, scales, sizeof scales);
  finish(&w, in("inkling2", "a.gguf"));

  json_t *root = qd_load_model_json(in("inkling2", "config.json"), 0, NULL);
  const json_t *text = json_object_get(root, "text_config");
  assert(text && !strcmp(json_string_value(json_object_get(root, "model_type")), "inkling2_loop"));
  const json_t *loop = json_object_get(text, "loop_config"), *local = json_object_get(text, "local_layer_ids");
  assert(json_integer_value(json_object_get(loop, "num_passes")) == 3);
  assert(json_array_size(local) == 1 && !json_integer_value(json_array_get(local, 0)));
  assert(json_integer_value(json_object_get(text, "num_attention_heads")) == 24);
  assert(!json_object_get(text, "num_key_value_heads")); // the layers differ
  assert(json_number_value(json_object_get(text, "mlp_gate_softcap")) == 4);
  json_decref(root);

  qd_checkpoint *c = qd_checkpoint_open(dir, g_error, sizeof g_error);
  assert(c && !qd_checkpoint_runnable(c, g_error, sizeof g_error));
#define INK(i) "language_model.model.layers." #i "."
  uint16_t *got = read_tensor(c, dir, INK(0) "self_attn.k_sconv.conv.weight");
  assert(!memcmp(got, taps, sizeof taps));
  free(got);
  const qd_tensor *t = find(c, INK(1) "self_attn.k_sconv.static_weight");
  assert(t->rows == TAPS && t->columns == CHANNELS);
  got = read_tensor(c, dir, t->name); // the last tap first
  uint16_t *across = read_tensor(c, dir, INK(1) "self_attn.rel_proj");
  for (int tap = 0; tap < TAPS; ++tap)
    for (int i = 0; i < CHANNELS; ++i) {
      assert(got[tap * CHANNELS + i] == taps[i * TAPS + TAPS - 1 - tap]);
      assert(across[tap * CHANNELS + i] == taps[i * TAPS + tap]);
    }
  free(got);
  free(across);
  check_halves(c, dir, INK(1) "mlp.switch_mlp", QG_TYPE_IQ2_XXS, 4, 64, bank, bytes);
  float *factors = read_tensor(c, dir, INK(1) "mlp.switch_mlp.gate_proj.weight_scale_2");
  assert(!memcmp(factors, scales, sizeof scales));
#undef INK
  free(factors);
  free(bank);
  qd_checkpoint_close(c);

  // Files of the older layout name another architecture.
  w = new_writer("inkling2");
  finish(&w, in("inkling2", "a.gguf"));
  expect_failure("inkling2", "newer files of this model have 'inkling2_loop'");
}

int main(void) {
  assert(mkdtemp(g_root));
  test_settings();
  test_json_blocks();
  test_tensors();
  test_expert_banks();
  test_unpack();
  test_affine();
  test_folders();
  test_found();
  test_tokenizer();
  test_changes();
  test_nemochonk();
  test_qwen4();
  test_qwen4_affine();
  test_ngrams();
  test_nvfp4_and_nemotron_h();
  test_gemma4();
  test_gemma4_draft();
  test_inkling2();
  static const char *const files[] = {
      "plain/Some-Model.gguf", "packed/a.gguf", "affine/a.gguf", "beside/model.gguf", "beside/mmproj-model.gguf",
      "beside/draft.gguf", "beside/other.gguf", "split/m-00001-of-00002.gguf",
      "split/m-00002-of-00002.gguf", "settings-first/m-00001-of-00002.gguf",
      "settings-first/m-00002-of-00002.gguf", "unknown/a.gguf", "other/a.gguf", "rules/a.gguf",
      "qwen4/a.gguf", "qwen4-affine/a.gguf", "ngrams/a.gguf", "nemochonk/a.gguf", "banks/a.gguf",
      "nemotron-h/a.gguf", "gemma4/a.gguf", "gemma4-draft/mmproj.gguf", "gemma4-draft/mtp.gguf",
      "gemma4-draft/model.gguf", "inkling2/a.gguf", "values"};
  static const char *const folders[] = {"plain", "packed", "affine", "beside", "split", "unknown", "settings-first",
                                        "other", "empty", "rules", "qwen4", "qwen4-affine", "ngrams",
                                        "nemochonk", "banks", "nemotron-h", "gemma4", "gemma4-draft", "inkling2"};
  for (size_t i = 0; i < sizeof files / sizeof *files; ++i)
    assert(!unlink(in(files[i], "")));
  for (size_t i = 0; i < sizeof folders / sizeof *folders; ++i)
    assert(!rmdir(in(folders[i], "")));
  assert(!rmdir(g_root));
  puts("gguf_model_test: ok");
}
