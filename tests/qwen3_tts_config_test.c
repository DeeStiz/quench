// Qwen3-TTS config parsing, tensor layout and the weight loader, over the
// published configurations and a tiny synthetic checkpoint written here.
//   build/qwen3_tts_config_test FIXTURE_DIR [REAL_CHECKPOINT_DIR]
#include "../src/qwen3_tts.h"

#include <assert.h>
#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *k_codec =
    "{\"model_type\":\"qwen3_tts_tokenizer_12hz\",\"output_sample_rate\":24000,"
    "\"decode_upsample_rate\":1920,\"decoder_config\":{\"latent_dim\":1024,\"codebook_dim\":512,"
    "\"codebook_size\":2048,\"decoder_dim\":1536,\"hidden_size\":512,\"intermediate_size\":1024,"
    "\"head_dim\":64,\"num_attention_heads\":16,\"num_hidden_layers\":8,\"num_key_value_heads\":16,"
    "\"num_quantizers\":16,\"num_semantic_quantizers\":1,\"rms_norm_eps\":1e-05,"
    "\"rope_theta\":10000,\"sliding_window\":72,\"upsample_rates\":[8,5,4,3],"
    "\"upsampling_ratios\":[2,2]}}";

// The published 1.7B and 0.6B configurations, reduced to what the parser
// reads. %s: variant extras, talker sizes, predictor sizes.
static char *config(const char *variant, int hidden, int inter, int spk) {
  static char buf[8192];
  snprintf(buf, sizeof buf,
           "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
           "\"tts_model_type\":\"%s\",\"tts_model_size\":\"x\",\"im_start_token_id\":151644,"
           "\"im_end_token_id\":151645,\"assistant_token_id\":77091,\"tts_bos_token_id\":151672,"
           "\"tts_eos_token_id\":151673,\"tts_pad_token_id\":151671,%s"
           "\"talker_config\":{\"hidden_size\":%d,\"intermediate_size\":%d,\"num_hidden_layers\":28,"
           "\"num_attention_heads\":16,\"num_key_value_heads\":8,\"head_dim\":128,"
           "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":3072,"
           "\"text_vocab_size\":151936,\"text_hidden_size\":2048,\"num_code_groups\":16,"
           "\"rope_scaling\":{\"interleaved\":true,\"mrope_section\":[24,20,20],\"rope_type\":\"default\"},"
           "\"codec_bos_id\":2149,\"codec_eos_token_id\":2150,\"codec_think_id\":2154,"
           "\"codec_nothink_id\":2155,\"codec_pad_id\":2148,\"codec_think_bos_id\":2156,"
           "\"codec_think_eos_id\":2157,\"codec_language_id\":{\"english\":2050,\"chinese\":2055,"
           "\"beijing_dialect\":2074},%s"
           "\"code_predictor_config\":{\"hidden_size\":1024,\"intermediate_size\":3072,"
           "\"num_hidden_layers\":5,\"num_attention_heads\":16,\"num_key_value_heads\":8,"
           "\"head_dim\":128,\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":2048,"
           "\"num_code_groups\":16}}}",
           variant,
           spk ? "\"speaker_encoder_config\":{\"enc_dim\":ENC,\"sample_rate\":24000}," : "",
           hidden, inter,
           strcmp(variant, "custom_voice") ? ""
                                           : "\"spk_id\":{\"ryan\":3061,\"dylan\":2878},"
                                             "\"spk_is_dialect\":{\"ryan\":false,\"dylan\":\"beijing_dialect\"},");
  char *enc = strstr(buf, "ENC");
  if (enc) {
    char tail[8192];
    snprintf(tail, sizeof tail, "%d%s", hidden, enc + 3);
    strcpy(enc, tail);
  }
  return buf;
}

static int parse(const char *cfg, const char *codec, qt_config *c, char *error, size_t size) {
  json_error_t je;
  json_t *a = json_loads(cfg, 0, &je), *b = json_loads(codec, 0, &je);
  assert(a && b);
  int rc = qt_config_parse(a, b, c, error, size);
  json_decref(a);
  json_decref(b);
  return rc;
}

typedef struct {
  uint64_t model, codec, model_bytes;
} counts;

static int count(const qt_tensor_spec *t, void *ctx) {
  counts *n = ctx;
  if (t->file == QT_FILE_MODEL)
    ++n->model, n->model_bytes += t->dims[0] * t->dims[1] * t->dims[2] * 2;
  else
    ++n->codec;
  return 0;
}

static void expect_error(const char *cfg, const char *codec, const char *needle) {
  qt_config c;
  char error[512] = "";
  assert(parse(cfg, codec, &c, error, sizeof error) == -1);
  if (!strstr(error, needle)) {
    fprintf(stderr, "expected '%s' in: %s\n", needle, error);
    exit(1);
  }
}

static char *replace(const char *s, const char *from, const char *to) {
  static char buf[8192];
  const char *at = strstr(s, from);
  assert(at);
  snprintf(buf, sizeof buf, "%.*s%s%s", (int)(at - s), s, to, at + strlen(from));
  return buf;
}

// ---- Synthetic checkpoint ---------------------------------------------------

typedef struct {
  json_t *header[2];
  uint64_t offset[2];
  const char *broken; // tensor written with a wrong shape
} writer;

static int add(const qt_tensor_spec *t, void *ctx) {
  writer *w = ctx;
  uint64_t width = t->dtype == QT_BF16 ? 2 : 4;
  uint64_t bytes = t->dims[0] * t->dims[1] * t->dims[2] * width;
  json_t *shape = json_array();
  for (int i = 0; i < t->rank; ++i)
    json_array_append_new(shape, json_integer((json_int_t)(t->dims[i] +
                                                            (w->broken && !strcmp(w->broken, t->name) && i == 0))));
  if (w->broken && !strcmp(w->broken, t->name))
    bytes += t->dims[1] * t->dims[2] * width;
  json_object_set_new(w->header[t->file], t->name,
                      json_pack("{s:s,s:o,s:[I,I]}", "dtype", t->dtype == QT_BF16 ? "BF16" : "F32",
                                "shape", shape, "data_offsets", (json_int_t)w->offset[t->file],
                                (json_int_t)(w->offset[t->file] + bytes)));
  w->offset[t->file] += bytes;
  return 0;
}

static void write_file(const char *path, const char *text) {
  FILE *f = fopen(path, "w");
  assert(f);
  fputs(text, f);
  fclose(f);
}

static void write_safetensors(const char *path, json_t *header, uint64_t payload) {
  char *h = json_dumps(header, JSON_COMPACT | JSON_SORT_KEYS);
  size_t n = strlen(h), padded = (n + 7) / 8 * 8;
  FILE *f = fopen(path, "wb");
  assert(f);
  unsigned char prefix[8];
  for (int i = 0; i < 8; ++i)
    prefix[i] = (unsigned char)(padded >> (8 * i));
  fwrite(prefix, 1, 8, f);
  fwrite(h, 1, n, f);
  for (size_t i = n; i < padded; ++i)
    fputc(' ', f);
  // A recognisable payload: byte i holds i mod 251.
  for (uint64_t i = 0; i < payload; ++i)
    fputc((int)(i % 251), f);
  fclose(f);
  free(h);
}

static const char *k_tiny =
    "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
    "\"tts_model_type\":\"base\",\"tts_model_size\":\"tiny\",\"im_start_token_id\":151644,"
    "\"im_end_token_id\":151645,\"assistant_token_id\":77091,\"tts_bos_token_id\":151672,"
    "\"tts_eos_token_id\":151673,\"tts_pad_token_id\":151671,"
    "\"speaker_encoder_config\":{\"enc_dim\":64,\"enc_channels\":[16,16,16,16,48],"
    "\"enc_attention_channels\":8,\"enc_se_channels\":8},"
    "\"talker_config\":{\"hidden_size\":64,\"intermediate_size\":96,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,\"rms_norm_eps\":1e-06,"
    "\"rope_theta\":1000000,\"vocab_size\":3072,\"text_vocab_size\":151936,\"text_hidden_size\":16,"
    "\"num_code_groups\":4,\"rope_scaling\":{\"mrope_section\":[4,2,2],\"rope_type\":\"default\"},"
    "\"codec_bos_id\":2149,\"codec_eos_token_id\":2150,\"codec_think_id\":2154,"
    "\"codec_nothink_id\":2155,\"codec_pad_id\":2148,\"codec_think_bos_id\":2156,"
    "\"codec_think_eos_id\":2157,\"codec_language_id\":{\"english\":2050},"
    "\"code_predictor_config\":{\"hidden_size\":32,\"intermediate_size\":48,"
    "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":16,"
    "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":2048}}}";
static const char *k_tiny_codec =
    "{\"model_type\":\"qwen3_tts_tokenizer_12hz\",\"output_sample_rate\":24000,"
    "\"decode_upsample_rate\":16,\"decoder_config\":{\"latent_dim\":32,\"codebook_dim\":16,"
    "\"codebook_size\":2048,\"decoder_dim\":64,\"hidden_size\":32,\"intermediate_size\":48,"
    "\"head_dim\":16,\"num_attention_heads\":2,\"num_hidden_layers\":1,\"num_key_value_heads\":2,"
    "\"num_quantizers\":4,\"rms_norm_eps\":1e-05,\"rope_theta\":10000,\"sliding_window\":8,"
    "\"upsample_rates\":[2,2],\"upsampling_ratios\":[2,2]}}";

static const char *k_tiny_0b6 =
    "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
    "\"tts_model_type\":\"base\",\"tts_model_size\":\"0b6\",\"im_start_token_id\":151644,"
    "\"im_end_token_id\":151645,\"assistant_token_id\":77091,\"tts_bos_token_id\":151672,"
    "\"tts_eos_token_id\":151673,\"tts_pad_token_id\":151671,"
    "\"speaker_encoder_config\":{\"enc_dim\":64,\"enc_channels\":[16,16,16,16,48],"
    "\"enc_attention_channels\":8,\"enc_se_channels\":8},"
    "\"talker_config\":{\"hidden_size\":64,\"intermediate_size\":96,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,\"rms_norm_eps\":1e-06,"
    "\"rope_theta\":1000000,\"vocab_size\":3072,\"text_vocab_size\":151936,\"text_hidden_size\":16,"
    "\"num_code_groups\":4,\"rope_scaling\":{\"mrope_section\":[4,2,2],\"rope_type\":\"default\"},"
    "\"codec_bos_id\":2149,\"codec_eos_token_id\":2150,\"codec_think_id\":2154,"
    "\"codec_nothink_id\":2155,\"codec_pad_id\":2148,\"codec_think_bos_id\":2156,"
    "\"codec_think_eos_id\":2157,\"codec_language_id\":{\"english\":2050},"
    "\"code_predictor_config\":{\"hidden_size\":64,\"intermediate_size\":96,"
    "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":16,"
    "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":2048}}}";
static const char *k_tiny_custom =
    "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
    "\"tts_model_type\":\"custom_voice\",\"tts_model_size\":\"0b6\",\"im_start_token_id\":151644,"
    "\"im_end_token_id\":151645,\"assistant_token_id\":77091,\"tts_bos_token_id\":151672,"
    "\"tts_eos_token_id\":151673,\"tts_pad_token_id\":151671,"
    "\"talker_config\":{\"hidden_size\":64,\"intermediate_size\":96,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,\"rms_norm_eps\":1e-06,"
    "\"rope_theta\":1000000,\"vocab_size\":3072,\"text_vocab_size\":151936,\"text_hidden_size\":16,"
    "\"num_code_groups\":4,\"rope_scaling\":{\"mrope_section\":[4,2,2],\"rope_type\":\"default\"},"
    "\"codec_bos_id\":2149,\"codec_eos_token_id\":2150,\"codec_think_id\":2154,"
    "\"codec_nothink_id\":2155,\"codec_pad_id\":2148,\"codec_think_bos_id\":2156,"
    "\"codec_think_eos_id\":2157,\"codec_language_id\":{\"english\":2050,\"chinese\":2055,"
    "\"beijing_dialect\":2074},\"spk_id\":{\"ryan\":3061,\"dylan\":2878},"
    "\"spk_is_dialect\":{\"ryan\":false,\"dylan\":\"beijing_dialect\"},"
    "\"code_predictor_config\":{\"hidden_size\":64,\"intermediate_size\":96,"
    "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":16,"
    "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":2048}}}";

static void fixture_ex(const char *dir, const char *cfg_json, const char *codec_json,
                       const char *broken) {
  char path[4096];
  mkdir(dir, 0755);
  snprintf(path, sizeof path, "%s/speech_tokenizer", dir);
  mkdir(path, 0755);
  snprintf(path, sizeof path, "%s/config.json", dir);
  write_file(path, cfg_json);
  snprintf(path, sizeof path, "%s/speech_tokenizer/config.json", dir);
  write_file(path, codec_json);
  qt_config c;
  char error[512];
  assert(!parse(cfg_json, codec_json, &c, error, sizeof error));
  writer w = {{json_object(), json_object()}, {0, 0}, broken};
  assert(!qt_each_tensor(&c, add, &w));
  // An unused tensor (the codec encoder's) is allowed.
  json_object_set_new(w.header[1], "encoder.unused",
                      json_pack("{s:s,s:[i],s:[I,I]}", "dtype", "F32", "shape", 2, "data_offsets",
                                (json_int_t)w.offset[1], (json_int_t)(w.offset[1] + 8)));
  w.offset[1] += 8;
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  write_safetensors(path, w.header[0], w.offset[0]);
  snprintf(path, sizeof path, "%s/speech_tokenizer/model.safetensors", dir);
  write_safetensors(path, w.header[1], w.offset[1]);
  json_decref(w.header[0]);
  json_decref(w.header[1]);
}

static void fixture(const char *dir, const char *broken) {
  fixture_ex(dir, k_tiny, k_tiny_codec, broken);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fputs("usage: qwen3_tts_config_test FIXTURE_DIR [CHECKPOINT_DIR]\n", stderr);
    return 2;
  }
  char error[512];
  qt_config c;
  // 1. The published variants share one layout keyed by the config.
  assert(!parse(config("base", 2048, 6144, 1), k_codec, &c, error, sizeof error));
  assert(c.variant == QT_BASE && c.talker.hidden == 2048 && c.talker.layers == 28 &&
         c.talker.kv_heads == 8 && c.predictor.hidden == 1024 && c.groups == 16 &&
         c.spk_dim == 2048 && c.spk_blocks == 5 && c.spk_channels[4] == 1536 &&
         c.spk_dilations[3] == 4 && c.samples_per_frame == 1920 && c.rate_count == 4 &&
         c.codec_window == 72 && c.codec.head_dim == 64 && c.newline == 198);
  assert(qt_language_id(&c, "English") == 2050 && qt_language_id(&c, "auto") == -2 &&
         qt_language_id(&c, "beijing_dialect") == -1 && qt_language_id(&c, "klingon") == -1);
  counts n = {0};
  assert(!qt_each_tensor(&c, count, &n));
  assert(n.model == 480); // every tensor in the published model.safetensors
  assert(!parse(config("base", 1024, 3072, 1), k_codec, &c, error, sizeof error));
  assert(c.spk_dim == 1024 && c.talker.hidden == 1024 && c.predictor.hidden == 1024);
  counts small = {0};
  assert(!qt_each_tensor(&c, count, &small));
  assert(small.model == 478); // predictor width equals the talker: no projection
  assert(!parse(config("custom_voice", 2048, 6144, 0), k_codec, &c, error, sizeof error));
  counts custom = {0};
  assert(!qt_each_tensor(&c, count, &custom));
  assert(c.variant == QT_CUSTOM_VOICE && custom.model == 480 - 76 && custom.codec == n.codec);
  assert(qt_speaker_id(&c, "Ryan") == 3061 && qt_speaker_id(&c, "nobody") == -1);
  assert(!strcmp(c.speakers[1].dialect, "beijing_dialect") || !strcmp(c.speakers[0].dialect, "beijing_dialect"));
  assert(!parse(config("custom_voice", 1024, 3072, 0), k_codec, &c, error, sizeof error));
  counts custom0b6 = {0};
  assert(!qt_each_tensor(&c, count, &custom0b6));
  assert(c.variant == QT_CUSTOM_VOICE && custom0b6.model == 478 - 76 && custom0b6.codec == n.codec);

  // 2. Unsupported or inconsistent configurations name the field.
  const char *base = config("base", 2048, 6144, 1);
  char saved[8192];
  snprintf(saved, sizeof saved, "%s", base);
  expect_error(replace(saved, "\"qwen3_tts\"", "\"qwen3_tts_v2\""), k_codec, "model_type");
  expect_error(replace(saved, "tokenizer_12hz", "tokenizer_25hz"), k_codec, "tokenizer_type");
  expect_error(replace(saved, "[24,20,20]", "[24,20,16]"), k_codec, "mrope_section");
  expect_error(replace(saved, "\"tts_model_type\":\"base\"", "\"tts_model_type\":\"other\""),
               k_codec, "tts_model_type");
  expect_error(replace(saved, "\"num_code_groups\":16}}}", "\"num_code_groups\":8}}}"), k_codec,
               "num_code_groups");
  expect_error(saved, replace(k_codec, "\"num_quantizers\":16", "\"num_quantizers\":8"),
               "codebooks");
  expect_error(saved, replace(k_codec, "\"decode_upsample_rate\":1920", "\"decode_upsample_rate\":960"),
               "decode_upsample_rate");
  {
    char cv[8192];
    snprintf(cv, sizeof cv, "%s", config("custom_voice", 2048, 6144, 0));
    expect_error(replace(cv, "\"spk_id\":{\"ryan\":3061,\"dylan\":2878},", ""), k_codec, "spk_id");
  }

  // 3. The loader maps a checkpoint and checks every tensor.
  fixture(argv[1], NULL);
  qt_weights *w = qt_weights_open(argv[1], error, sizeof error);
  if (!w) {
    fprintf(stderr, "fixture: %s\n", error);
    return 1;
  }
  uint64_t bytes;
  const unsigned char *head = qt_tensor(w, "talker.codec_head.weight", &bytes);
  assert(head && bytes == 3072ull * 64 * 2);
  const unsigned char *first = qt_tensorf(w, NULL, "talker.model.layers.%d.input_layernorm.weight", 0);
  assert(first && qt_tensorf(w, NULL, "talker.model.layers.%d.input_layernorm.weight", 2) == NULL);
  size_t len;
  const unsigned char *base_ptr = qt_file_base(w, QT_FILE_MODEL, &len);
  assert(head > base_ptr && head + bytes <= base_ptr + len);
  // Payload byte i (from the start of the data area) is i mod 251.
  assert(qt_tensor(w, "encoder.unused", NULL) == NULL);
  assert(qt_weights_config(w)->groups == 4);
  qt_weights_close(w);
  qt_memory_plan p;
  assert(!qt_plan(argv[1], 0, &p, error, sizeof error));
  assert(p.frames == QT_DEFAULT_FRAMES && p.weights == p.model_file && p.kv > 0 && p.total > p.weights);
  assert(qt_plan(argv[1], QT_MAX_FRAMES + 1, &p, error, sizeof error) == -1);

  char broken[4096];
  snprintf(broken, sizeof broken, "%s-broken", argv[1]);
  fixture(broken, "talker.model.layers.1.mlp.up_proj.weight");
  assert(!qt_weights_open(broken, error, sizeof error));
  assert(strstr(error, "talker.model.layers.1.mlp.up_proj.weight") && strstr(error, "shape"));

  char dir_0b6[4096], dir_custom[4096];
  snprintf(dir_0b6, sizeof dir_0b6, "%s-0b6", argv[1]);
  fixture_ex(dir_0b6, k_tiny_0b6, k_tiny_codec, NULL);
  w = qt_weights_open(dir_0b6, error, sizeof error);
  if (!w) {
    fprintf(stderr, "0b6 fixture: %s\n", error);
    return 1;
  }
  const qt_config *c0 = qt_weights_config(w);
  assert(c0->variant == QT_BASE && !strcmp(c0->size, "0b6") &&
         c0->talker.hidden == 64 && c0->predictor.hidden == 64 && c0->text_hidden == 16 &&
         c0->spk_dim == 64);
  assert(qt_tensor(w, "talker.code_predictor.small_to_mtp_projection.weight", NULL) == NULL);
  assert(qt_tensor(w, "talker.code_predictor.small_to_mtp_projection.bias", NULL) == NULL);
  assert(qt_tensor(w, "speaker_encoder.fc.weight", &bytes) && bytes == 64ull * 96 * 2);
  qt_weights_close(w);
  assert(!qt_plan(dir_0b6, 0, &p, error, sizeof error));
  assert(p.frames == QT_DEFAULT_FRAMES && p.weights == p.model_file && p.kv > 0 && p.total > p.weights);

  snprintf(dir_custom, sizeof dir_custom, "%s-custom", argv[1]);
  fixture_ex(dir_custom, k_tiny_custom, k_tiny_codec, NULL);
  w = qt_weights_open(dir_custom, error, sizeof error);
  if (!w) {
    fprintf(stderr, "custom_voice fixture: %s\n", error);
    return 1;
  }
  const qt_config *cc = qt_weights_config(w);
  assert(cc->variant == QT_CUSTOM_VOICE && !strcmp(cc->size, "0b6") &&
         qt_speaker_id(cc, "Ryan") == 3061 && qt_speaker_id(cc, "Dylan") == 2878);
  assert(qt_tensor(w, "speaker_encoder.fc.weight", NULL) == NULL);
  assert(qt_tensor(w, "talker.code_predictor.small_to_mtp_projection.weight", NULL) == NULL);
  qt_weights_close(w);
  assert(!qt_plan(dir_custom, 0, &p, error, sizeof error));
  assert(p.frames == QT_DEFAULT_FRAMES && p.weights == p.model_file && p.kv > 0 && p.total > p.weights);

  // 4. Optionally a real checkpoint (headers only; nothing is read).
  if (argc > 2 && argv[2][0]) {
    w = qt_weights_open(argv[2], error, sizeof error);
    if (!w) {
      fprintf(stderr, "%s: %s\n", argv[2], error);
      return 1;
    }
    const qt_config *rc = qt_weights_config(w);
    printf("%s: %s %s, talker %u x %u, predictor %u x %u, %u codebooks\n", argv[2],
           qt_variant_name(rc->variant), rc->size, rc->talker.layers, rc->talker.hidden,
           rc->predictor.layers, rc->predictor.hidden, rc->groups);
    qt_weights_close(w);
  }
  puts("qwen3_tts_config_test: ok");
  return 0;
}
