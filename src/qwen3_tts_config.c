// Qwen3-TTS configuration, tensor layout, weight mapping and memory plan.
#include "qwen3_tts.h"

#include "checkpoint.h"

#include <ctype.h>
#include <fcntl.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
  }
  return -1;
}

// A positive integer field that fits in 32 bits; 0 when absent or invalid.
static uint32_t u32(const json_t *o, const char *key) {
  json_t *v = json_object_get(o, key);
  if (!json_is_integer(v) || json_integer_value(v) <= 0 ||
      json_integer_value(v) > UINT32_MAX)
    return 0;
  return (uint32_t)json_integer_value(v);
}

static int need(const json_t *o, const char *where, const char *key,
                uint32_t *out, char *error, size_t size) {
  *out = u32(o, key);
  return *out ? 0 : fail(error, size, "%s: %s missing or not a positive integer", where, key);
}

static int need_float(const json_t *o, const char *where, const char *key,
                      float *out, char *error, size_t size) {
  json_t *v = json_object_get(o, key);
  if (!json_is_number(v) || json_number_value(v) <= 0)
    return fail(error, size, "%s: %s missing or not positive", where, key);
  *out = (float)json_number_value(v);
  return 0;
}

static int list(const json_t *o, const char *where, const char *key,
                uint32_t *out, uint32_t max, uint32_t *count, char *error,
                size_t size) {
  json_t *a = json_object_get(o, key);
  if (!json_is_array(a) || !json_array_size(a) || json_array_size(a) > max)
    return fail(error, size, "%s: %s must be a list of 1 to %u integers", where, key, max);
  for (size_t i = 0; i < json_array_size(a); ++i) {
    json_t *v = json_array_get(a, i);
    if (!json_is_integer(v) || json_integer_value(v) <= 0 || json_integer_value(v) > 65536)
      return fail(error, size, "%s: %s[%zu] is not a positive integer", where, key, i);
    out[i] = (uint32_t)json_integer_value(v);
  }
  *count = (uint32_t)json_array_size(a);
  return 0;
}

static int stack(const json_t *o, const char *where, qt_stack *s, char *error,
                 size_t size) {
  if (!json_is_object(o))
    return fail(error, size, "%s missing", where);
  if (need(o, where, "num_hidden_layers", &s->layers, error, size) ||
      need(o, where, "hidden_size", &s->hidden, error, size) ||
      need(o, where, "num_attention_heads", &s->heads, error, size) ||
      need(o, where, "intermediate_size", &s->intermediate, error, size) ||
      need_float(o, where, "rms_norm_eps", &s->eps, error, size) ||
      need_float(o, where, "rope_theta", &s->theta, error, size))
    return -1;
  s->kv_heads = u32(o, "num_key_value_heads");
  if (!s->kv_heads)
    s->kv_heads = s->heads;
  s->head_dim = u32(o, "head_dim");
  if (!s->head_dim)
    s->head_dim = s->hidden / s->heads;
  s->vocab = u32(o, "vocab_size");
  if (s->layers > QT_MAX_LAYERS)
    return fail(error, size, "%s: %u layers (at most %d)", where, s->layers, QT_MAX_LAYERS);
  if (s->heads % s->kv_heads || s->head_dim % 2 || s->head_dim > 256)
    return fail(error, size, "%s: %u heads, %u KV heads, head_dim %u unsupported", where,
                s->heads, s->kv_heads, s->head_dim);
  return 0;
}

static int names(const json_t *o, qt_name *out, uint32_t *count, const char *where,
                 char *error, size_t size) {
  *count = 0;
  if (!o)
    return 0;
  if (!json_is_object(o))
    return fail(error, size, "%s is not an object", where);
  const char *key;
  json_t *v;
  json_object_foreach((json_t *)o, key, v) {
    if (*count == QT_MAX_NAMES)
      return fail(error, size, "%s: more than %d entries", where, QT_MAX_NAMES);
    if (!json_is_integer(v) || json_integer_value(v) < 0 || json_integer_value(v) > UINT32_MAX ||
        strlen(key) >= sizeof out->name)
      return fail(error, size, "%s.%s is not a valid ID", where, key);
    qt_name *n = &out[(*count)++];
    memset(n, 0, sizeof *n);
    snprintf(n->name, sizeof n->name, "%s", key);
    n->id = (uint32_t)json_integer_value(v);
  }
  return 0;
}

const char *qt_variant_name(qt_variant v) {
  return v == QT_CUSTOM_VOICE ? "custom_voice" : v == QT_VOICE_DESIGN ? "voice_design" : "base";
}

int qt_config_parse(const json_t *config, const json_t *codec, qt_config *c, char *error,
                    size_t size) {
  memset(c, 0, sizeof *c);
  const char *mt = json_string_value(json_object_get(config, "model_type"));
  if (!mt || strcmp(mt, "qwen3_tts"))
    return fail(error, size, "config.json: model_type is %s, not qwen3_tts", mt ? mt : "missing");
  const char *tok = json_string_value(json_object_get(config, "tokenizer_type"));
  if (!tok || strcmp(tok, "qwen3_tts_tokenizer_12hz"))
    return fail(error, size, "config.json: tokenizer_type %s is not supported (12 Hz codec only)",
                tok ? tok : "missing");
  const char *variant = json_string_value(json_object_get(config, "tts_model_type"));
  if (!variant)
    return fail(error, size, "config.json: tts_model_type missing");
  if (!strcmp(variant, "base"))
    c->variant = QT_BASE;
  else if (!strcmp(variant, "custom_voice"))
    c->variant = QT_CUSTOM_VOICE;
  else if (!strcmp(variant, "voice_design"))
    c->variant = QT_VOICE_DESIGN;
  else
    return fail(error, size, "config.json: tts_model_type %s is not supported", variant);
  const char *sz = json_string_value(json_object_get(config, "tts_model_size"));
  snprintf(c->size, sizeof c->size, "%s", sz ? sz : "");

  const json_t *t = json_object_get(config, "talker_config");
  if (stack(t, "talker_config", &c->talker, error, size) ||
      need(t, "talker_config", "text_vocab_size", &c->text_vocab, error, size) ||
      need(t, "talker_config", "text_hidden_size", &c->text_hidden, error, size) ||
      need(t, "talker_config", "num_code_groups", &c->groups, error, size))
    return -1;
  if (!c->talker.vocab)
    return fail(error, size, "talker_config: vocab_size missing");
  if (c->groups < 2 || c->groups > QT_MAX_GROUPS)
    return fail(error, size, "talker_config: num_code_groups %u unsupported", c->groups);
  // The multimodal rotary sections only matter for distinct per-axis
  // positions; text-to-speech feeds one position to all three axes, which is
  // ordinary rotary embedding over the whole head.
  const json_t *rs = json_object_get(t, "rope_scaling");
  const json_t *sec = json_object_get(rs, "mrope_section");
  if (json_is_array(sec)) {
    uint64_t sum = 0;
    for (size_t i = 0; i < json_array_size(sec); ++i)
      sum += (uint64_t)json_integer_value(json_array_get(sec, i));
    if (sum * 2 != c->talker.head_dim)
      return fail(error, size, "talker_config: mrope_section sums to %llu, not head_dim/2",
                  (unsigned long long)sum);
  }
  const char *rt = json_string_value(json_object_get(rs, "rope_type"));
  if (rt && strcmp(rt, "default"))
    return fail(error, size, "talker_config: rope_type %s is not supported", rt);
  const json_t *p = json_object_get(t, "code_predictor_config");
  if (stack(p, "code_predictor_config", &c->predictor, error, size))
    return -1;
  uint32_t pg = u32(p, "num_code_groups");
  if (!c->predictor.vocab || (pg && pg != c->groups))
    return fail(error, size, "code_predictor_config: vocab_size or num_code_groups mismatch");

  if (need(config, "config.json", "im_start_token_id", &c->im_start, error, size) ||
      need(config, "config.json", "im_end_token_id", &c->im_end, error, size) ||
      need(config, "config.json", "assistant_token_id", &c->assistant, error, size) ||
      need(config, "config.json", "tts_bos_token_id", &c->tts_bos, error, size) ||
      need(config, "config.json", "tts_eos_token_id", &c->tts_eos, error, size) ||
      need(config, "config.json", "tts_pad_token_id", &c->tts_pad, error, size) ||
      need(t, "talker_config", "codec_bos_id", &c->codec_bos, error, size) ||
      need(t, "talker_config", "codec_eos_token_id", &c->codec_eos, error, size) ||
      need(t, "talker_config", "codec_pad_id", &c->codec_pad, error, size) ||
      need(t, "talker_config", "codec_think_id", &c->codec_think, error, size) ||
      need(t, "talker_config", "codec_nothink_id", &c->codec_nothink, error, size) ||
      need(t, "talker_config", "codec_think_bos_id", &c->codec_think_bos, error, size) ||
      need(t, "talker_config", "codec_think_eos_id", &c->codec_think_eos, error, size))
    return -1;
  c->newline = 198; // "\n" in the Qwen2 byte-level vocabulary
  uint32_t ids[] = {c->im_start, c->im_end, c->assistant, c->tts_bos, c->tts_eos, c->tts_pad};
  for (size_t i = 0; i < sizeof ids / sizeof *ids; ++i)
    if (ids[i] >= c->text_vocab)
      return fail(error, size, "config.json: text token %u outside the %u-row vocabulary", ids[i],
                  c->text_vocab);
  uint32_t codec_ids[] = {c->codec_bos, c->codec_eos, c->codec_pad, c->codec_think,
                          c->codec_nothink, c->codec_think_bos, c->codec_think_eos};
  for (size_t i = 0; i < sizeof codec_ids / sizeof *codec_ids; ++i)
    if (codec_ids[i] >= c->talker.vocab)
      return fail(error, size, "talker_config: codec ID %u outside the %u-row vocabulary",
                  codec_ids[i], c->talker.vocab);
  if (names(json_object_get(t, "codec_language_id"), c->languages, &c->language_count,
            "codec_language_id", error, size) ||
      names(json_object_get(t, "spk_id"), c->speakers, &c->speaker_count, "spk_id", error, size))
    return -1;
  for (uint32_t i = 0; i < c->language_count; ++i)
    if (c->languages[i].id >= c->talker.vocab)
      return fail(error, size, "codec_language_id.%s outside the vocabulary", c->languages[i].name);
  const json_t *dialects = json_object_get(t, "spk_is_dialect");
  for (uint32_t i = 0; i < c->speaker_count; ++i) {
    if (c->speakers[i].id >= c->talker.vocab)
      return fail(error, size, "spk_id.%s outside the vocabulary", c->speakers[i].name);
    const char *d = json_string_value(json_object_get(dialects, c->speakers[i].name));
    if (d)
      snprintf(c->speakers[i].dialect, sizeof c->speakers[i].dialect, "%s", d);
  }
  if (c->variant == QT_CUSTOM_VOICE && !c->speaker_count)
    return fail(error, size, "custom_voice checkpoint lists no speakers (spk_id)");

  if (c->variant == QT_BASE) {
    // Speaker encoder sizes: config.json overrides the upstream defaults.
    const json_t *s = json_object_get(config, "speaker_encoder_config");
    if (!json_is_object(s))
      return fail(error, size, "base checkpoint has no speaker_encoder_config");
    if (need(s, "speaker_encoder_config", "enc_dim", &c->spk_dim, error, size))
      return -1;
    c->mel_dim = u32(s, "mel_dim") ? u32(s, "mel_dim") : 128;
    c->spk_attention = u32(s, "enc_attention_channels") ? u32(s, "enc_attention_channels") : 128;
    c->spk_scale = u32(s, "enc_res2net_scale") ? u32(s, "enc_res2net_scale") : 8;
    c->spk_se = u32(s, "enc_se_channels") ? u32(s, "enc_se_channels") : 128;
    c->spk_rate = u32(s, "sample_rate") ? u32(s, "sample_rate") : 24000;
    static const uint32_t ch[] = {512, 512, 512, 512, 1536}, k[] = {5, 3, 3, 3, 1},
                          d[] = {1, 2, 3, 4, 1};
    uint32_t n = 5, nk = 5, nd = 5;
    memcpy(c->spk_channels, ch, sizeof ch), memcpy(c->spk_kernels, k, sizeof k),
        memcpy(c->spk_dilations, d, sizeof d);
    if ((json_object_get(s, "enc_channels") &&
         list(s, "speaker_encoder_config", "enc_channels", c->spk_channels, QT_MAX_SPK_BLOCKS, &n,
              error, size)) ||
        (json_object_get(s, "enc_kernel_sizes") &&
         list(s, "speaker_encoder_config", "enc_kernel_sizes", c->spk_kernels, QT_MAX_SPK_BLOCKS,
              &nk, error, size)) ||
        (json_object_get(s, "enc_dilations") &&
         list(s, "speaker_encoder_config", "enc_dilations", c->spk_dilations, QT_MAX_SPK_BLOCKS,
              &nd, error, size)))
      return -1;
    if (n != nk || n != nd || n < 3)
      return fail(error, size, "speaker_encoder_config: channel, kernel and dilation lists differ");
    c->spk_blocks = n;
    for (uint32_t i = 1; i + 1 < n; ++i)
      if (c->spk_channels[i] % c->spk_scale)
        return fail(error, size, "speaker_encoder_config: %u channels not divisible by scale %u",
                    c->spk_channels[i], c->spk_scale);
    if (c->spk_dim != c->talker.hidden)
      return fail(error, size, "speaker embedding width %u differs from talker hidden %u",
                  c->spk_dim, c->talker.hidden);
  }

  // Codec (speech_tokenizer/config.json).
  const char *cmt = json_string_value(json_object_get(codec, "model_type"));
  if (!cmt || strcmp(cmt, "qwen3_tts_tokenizer_12hz"))
    return fail(error, size, "speech_tokenizer/config.json: model_type %s is not supported",
                cmt ? cmt : "missing");
  const json_t *dc = json_object_get(codec, "decoder_config");
  if (stack(dc, "decoder_config", &c->codec, error, size) ||
      need(dc, "decoder_config", "sliding_window", &c->codec_window, error, size) ||
      need(dc, "decoder_config", "codebook_dim", &c->codebook_dim, error, size) ||
      need(dc, "decoder_config", "codebook_size", &c->codebook_size, error, size) ||
      need(dc, "decoder_config", "num_quantizers", &c->quantizers, error, size) ||
      need(dc, "decoder_config", "latent_dim", &c->latent, error, size) ||
      need(dc, "decoder_config", "decoder_dim", &c->decoder_dim, error, size) ||
      list(dc, "decoder_config", "upsample_rates", c->rates, QT_MAX_RATES, &c->rate_count, error,
           size) ||
      list(dc, "decoder_config", "upsampling_ratios", c->ratios, QT_MAX_RATES, &c->ratio_count,
           error, size) ||
      need(codec, "speech_tokenizer/config.json", "output_sample_rate", &c->sample_rate, error,
           size) ||
      need(codec, "speech_tokenizer/config.json", "decode_upsample_rate", &c->samples_per_frame,
           error, size))
    return -1;
  uint32_t semantic = u32(dc, "num_semantic_quantizers");
  if (semantic && semantic != 1)
    return fail(error, size, "decoder_config: %u semantic quantizers (1 supported)", semantic);
  if (c->quantizers != c->groups || c->codebook_size != c->predictor.vocab ||
      c->codebook_size > c->talker.vocab)
    return fail(error, size, "codec has %u codebooks of %u entries; the talker emits %u of %u",
                c->quantizers, c->codebook_size, c->groups, c->predictor.vocab);
  if (c->codebook_dim % 2 || c->decoder_dim >> c->rate_count == 0 ||
      (c->decoder_dim >> c->rate_count) << c->rate_count != c->decoder_dim)
    return fail(error, size, "decoder_config: codebook_dim %u or decoder_dim %u unsupported",
                c->codebook_dim, c->decoder_dim);
  uint64_t up = 1;
  for (uint32_t i = 0; i < c->rate_count; ++i)
    up *= c->rates[i];
  for (uint32_t i = 0; i < c->ratio_count; ++i)
    up *= c->ratios[i];
  if (up != c->samples_per_frame)
    return fail(error, size, "codec upsampling %llu differs from decode_upsample_rate %u",
                (unsigned long long)up, c->samples_per_frame);
  return 0;
}

static json_t *load_json(const char *dir, const char *name, char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  json_error_t je;
  json_t *j = json_load_file(path, 0, &je);
  if (!j)
    fail(error, size, "%s: %s", path, je.text);
  return j;
}

int qt_config_load(const char *dir, qt_config *out, char *error, size_t size) {
  json_t *a = load_json(dir, "config.json", error, size);
  json_t *b = a ? load_json(dir, "speech_tokenizer/config.json", error, size) : NULL;
  int rc = a && b ? qt_config_parse(a, b, out, error, size) : -1;
  json_decref(a);
  json_decref(b);
  return rc;
}

int qt_is_checkpoint(const char *dir) {
  json_t *a = load_json(dir, "config.json", NULL, 0);
  const char *mt = json_string_value(json_object_get(a, "model_type"));
  int yes = mt && !strcmp(mt, "qwen3_tts");
  json_decref(a);
  return yes;
}

int qt_language_id(const qt_config *c, const char *name) {
  if (!strcasecmp(name, "auto"))
    return -2;
  for (uint32_t i = 0; i < c->language_count; ++i)
    if (!strcasecmp(c->languages[i].name, name) && !strstr(c->languages[i].name, "dialect"))
      return (int)c->languages[i].id;
  return -1;
}

int qt_speaker_id(const qt_config *c, const char *name) {
  for (uint32_t i = 0; i < c->speaker_count; ++i)
    if (!strcasecmp(c->speakers[i].name, name))
      return (int)c->speakers[i].id;
  return -1;
}

// ---- Tensor layout -------------------------------------------------------

typedef struct {
  qt_tensor_visit visit;
  void *ctx;
  int rc;
} walker;

__attribute__((format(printf, 7, 8))) static void emit(walker *w, int file, int dtype,
                                                        uint64_t d0, uint64_t d1, uint64_t d2,
                                                        const char *fmt, ...) {
  if (w->rc)
    return;
  qt_tensor_spec t = {.file = (uint8_t)file, .dtype = (uint8_t)dtype,
                      .rank = (uint8_t)(d2 ? 3 : d1 ? 2 : 1), .dims = {d0, d1 ? d1 : 1, d2 ? d2 : 1}};
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(t.name, sizeof t.name, fmt, ap);
  va_end(ap);
  w->rc = w->visit(&t, w->ctx);
}

static void decoder_layers(walker *w, int file, int dtype, const char *prefix, const qt_stack *s,
                           int qk_norm) {
  uint64_t h = s->hidden, q = (uint64_t)s->heads * s->head_dim,
           kv = (uint64_t)s->kv_heads * s->head_dim, f = s->intermediate;
  for (uint32_t i = 0; i < s->layers; ++i) {
    emit(w, file, dtype, h, 0, 0, "%s.layers.%u.input_layernorm.weight", prefix, i);
    emit(w, file, dtype, q, h, 0, "%s.layers.%u.self_attn.q_proj.weight", prefix, i);
    emit(w, file, dtype, kv, h, 0, "%s.layers.%u.self_attn.k_proj.weight", prefix, i);
    emit(w, file, dtype, kv, h, 0, "%s.layers.%u.self_attn.v_proj.weight", prefix, i);
    emit(w, file, dtype, h, q, 0, "%s.layers.%u.self_attn.o_proj.weight", prefix, i);
    if (qk_norm) {
      emit(w, file, dtype, s->head_dim, 0, 0, "%s.layers.%u.self_attn.q_norm.weight", prefix, i);
      emit(w, file, dtype, s->head_dim, 0, 0, "%s.layers.%u.self_attn.k_norm.weight", prefix, i);
    } else {
      emit(w, file, dtype, h, 0, 0, "%s.layers.%u.self_attn_layer_scale.scale", prefix, i);
      emit(w, file, dtype, h, 0, 0, "%s.layers.%u.mlp_layer_scale.scale", prefix, i);
    }
    emit(w, file, dtype, h, 0, 0, "%s.layers.%u.post_attention_layernorm.weight", prefix, i);
    emit(w, file, dtype, f, h, 0, "%s.layers.%u.mlp.gate_proj.weight", prefix, i);
    emit(w, file, dtype, f, h, 0, "%s.layers.%u.mlp.up_proj.weight", prefix, i);
    emit(w, file, dtype, h, f, 0, "%s.layers.%u.mlp.down_proj.weight", prefix, i);
  }
}

int qt_each_tensor(const qt_config *c, qt_tensor_visit visit, void *ctx) {
  walker w = {visit, ctx, 0};
  walker *W = &w;
  const int M = QT_FILE_MODEL, B = QT_BF16;
  uint64_t h = c->talker.hidden, th = c->text_hidden;
  // Talker.
  emit(W, M, B, c->text_vocab, th, 0, "talker.model.text_embedding.weight");
  emit(W, M, B, th, th, 0, "talker.text_projection.linear_fc1.weight");
  emit(W, M, B, th, 0, 0, "talker.text_projection.linear_fc1.bias");
  emit(W, M, B, h, th, 0, "talker.text_projection.linear_fc2.weight");
  emit(W, M, B, h, 0, 0, "talker.text_projection.linear_fc2.bias");
  emit(W, M, B, c->talker.vocab, h, 0, "talker.model.codec_embedding.weight");
  decoder_layers(W, M, B, "talker.model", &c->talker, 1);
  emit(W, M, B, h, 0, 0, "talker.model.norm.weight");
  emit(W, M, B, c->talker.vocab, h, 0, "talker.codec_head.weight");
  // Code predictor.
  const qt_stack *p = &c->predictor;
  for (uint32_t g = 0; g + 1 < c->groups; ++g)
    emit(W, M, B, p->vocab, h, 0, "talker.code_predictor.model.codec_embedding.%u.weight", g);
  if (p->hidden != h) {
    emit(W, M, B, p->hidden, h, 0, "talker.code_predictor.small_to_mtp_projection.weight");
    emit(W, M, B, p->hidden, 0, 0, "talker.code_predictor.small_to_mtp_projection.bias");
  }
  decoder_layers(W, M, B, "talker.code_predictor.model", p, 1);
  emit(W, M, B, p->hidden, 0, 0, "talker.code_predictor.model.norm.weight");
  for (uint32_t g = 0; g + 1 < c->groups; ++g)
    emit(W, M, B, p->vocab, p->hidden, 0, "talker.code_predictor.lm_head.%u.weight", g);
  // Speaker encoder (Conv1d weights are out x in x kernel).
  if (c->variant == QT_BASE) {
    const uint32_t *ch = c->spk_channels, *k = c->spk_kernels;
    uint32_t n = c->spk_blocks, last = ch[n - 1];
    emit(W, M, B, ch[0], c->mel_dim, k[0], "speaker_encoder.blocks.0.conv.weight");
    emit(W, M, B, ch[0], 0, 0, "speaker_encoder.blocks.0.conv.bias");
    uint64_t cat = 0;
    for (uint32_t i = 1; i + 1 < n; ++i) {
      uint32_t part = ch[i] / c->spk_scale;
      cat += ch[i];
      emit(W, M, B, ch[i], ch[i - 1], 1, "speaker_encoder.blocks.%u.tdnn1.conv.weight", i);
      emit(W, M, B, ch[i], 0, 0, "speaker_encoder.blocks.%u.tdnn1.conv.bias", i);
      for (uint32_t j = 0; j + 1 < c->spk_scale; ++j) {
        emit(W, M, B, part, part, k[i], "speaker_encoder.blocks.%u.res2net_block.blocks.%u.conv.weight",
             i, j);
        emit(W, M, B, part, 0, 0, "speaker_encoder.blocks.%u.res2net_block.blocks.%u.conv.bias", i, j);
      }
      emit(W, M, B, ch[i], ch[i], 1, "speaker_encoder.blocks.%u.tdnn2.conv.weight", i);
      emit(W, M, B, ch[i], 0, 0, "speaker_encoder.blocks.%u.tdnn2.conv.bias", i);
      emit(W, M, B, c->spk_se, ch[i], 1, "speaker_encoder.blocks.%u.se_block.conv1.weight", i);
      emit(W, M, B, c->spk_se, 0, 0, "speaker_encoder.blocks.%u.se_block.conv1.bias", i);
      emit(W, M, B, ch[i], c->spk_se, 1, "speaker_encoder.blocks.%u.se_block.conv2.weight", i);
      emit(W, M, B, ch[i], 0, 0, "speaker_encoder.blocks.%u.se_block.conv2.bias", i);
    }
    emit(W, M, B, last, cat, k[n - 1], "speaker_encoder.mfa.conv.weight");
    emit(W, M, B, last, 0, 0, "speaker_encoder.mfa.conv.bias");
    emit(W, M, B, c->spk_attention, (uint64_t)last * 3, 1, "speaker_encoder.asp.tdnn.conv.weight");
    emit(W, M, B, c->spk_attention, 0, 0, "speaker_encoder.asp.tdnn.conv.bias");
    emit(W, M, B, last, c->spk_attention, 1, "speaker_encoder.asp.conv.weight");
    emit(W, M, B, last, 0, 0, "speaker_encoder.asp.conv.bias");
    emit(W, M, B, c->spk_dim, (uint64_t)last * 2, 1, "speaker_encoder.fc.weight");
    emit(W, M, B, c->spk_dim, 0, 0, "speaker_encoder.fc.bias");
  }
  // Codec decoder (float32).
  const int C = QT_FILE_CODEC, F = QT_F32;
  uint64_t half = c->codebook_dim / 2, lat = c->latent;
  for (int rest = 0; rest < 2; ++rest) {
    const char *q = rest ? "rvq_rest" : "rvq_first";
    emit(W, C, F, c->codebook_dim, half, 1, "decoder.quantizer.%s.output_proj.weight", q);
    for (uint32_t j = 0; j < (rest ? c->quantizers - 1 : 1); ++j) {
      emit(W, C, F, c->codebook_size, half, 0, "decoder.quantizer.%s.vq.layers.%u._codebook.embedding_sum",
           q, j);
      emit(W, C, F, c->codebook_size, 0, 0, "decoder.quantizer.%s.vq.layers.%u._codebook.cluster_usage",
           q, j);
    }
  }
  emit(W, C, F, lat, c->codebook_dim, 3, "decoder.pre_conv.conv.weight");
  emit(W, C, F, lat, 0, 0, "decoder.pre_conv.conv.bias");
  emit(W, C, F, c->codec.hidden, lat, 0, "decoder.pre_transformer.input_proj.weight");
  emit(W, C, F, c->codec.hidden, 0, 0, "decoder.pre_transformer.input_proj.bias");
  decoder_layers(W, C, F, "decoder.pre_transformer", &c->codec, 0);
  emit(W, C, F, c->codec.hidden, 0, 0, "decoder.pre_transformer.norm.weight");
  emit(W, C, F, lat, c->codec.hidden, 0, "decoder.pre_transformer.output_proj.weight");
  emit(W, C, F, lat, 0, 0, "decoder.pre_transformer.output_proj.bias");
  for (uint32_t u = 0; u < c->ratio_count; ++u) {
    emit(W, C, F, lat, lat, c->ratios[u], "decoder.upsample.%u.0.conv.weight", u);
    emit(W, C, F, lat, 0, 0, "decoder.upsample.%u.0.conv.bias", u);
    emit(W, C, F, lat, 1, 7, "decoder.upsample.%u.1.dwconv.conv.weight", u);
    emit(W, C, F, lat, 0, 0, "decoder.upsample.%u.1.dwconv.conv.bias", u);
    emit(W, C, F, lat, 0, 0, "decoder.upsample.%u.1.norm.weight", u);
    emit(W, C, F, lat, 0, 0, "decoder.upsample.%u.1.norm.bias", u);
    emit(W, C, F, 4 * lat, lat, 0, "decoder.upsample.%u.1.pwconv1.weight", u);
    emit(W, C, F, 4 * lat, 0, 0, "decoder.upsample.%u.1.pwconv1.bias", u);
    emit(W, C, F, lat, 4 * lat, 0, "decoder.upsample.%u.1.pwconv2.weight", u);
    emit(W, C, F, lat, 0, 0, "decoder.upsample.%u.1.pwconv2.bias", u);
    emit(W, C, F, lat, 0, 0, "decoder.upsample.%u.1.gamma", u);
  }
  emit(W, C, F, c->decoder_dim, lat, 7, "decoder.decoder.0.conv.weight");
  emit(W, C, F, c->decoder_dim, 0, 0, "decoder.decoder.0.conv.bias");
  for (uint32_t b = 0; b < c->rate_count; ++b) {
    uint64_t in = c->decoder_dim >> b, out = c->decoder_dim >> (b + 1);
    emit(W, C, F, in, 0, 0, "decoder.decoder.%u.block.0.alpha", b + 1);
    emit(W, C, F, in, 0, 0, "decoder.decoder.%u.block.0.beta", b + 1);
    // ConvTranspose1d weights are in x out x kernel.
    emit(W, C, F, in, out, 2 * (uint64_t)c->rates[b], "decoder.decoder.%u.block.1.conv.weight", b + 1);
    emit(W, C, F, out, 0, 0, "decoder.decoder.%u.block.1.conv.bias", b + 1);
    for (uint32_t r = 2; r < 5; ++r) {
      emit(W, C, F, out, 0, 0, "decoder.decoder.%u.block.%u.act1.alpha", b + 1, r);
      emit(W, C, F, out, 0, 0, "decoder.decoder.%u.block.%u.act1.beta", b + 1, r);
      emit(W, C, F, out, out, 7, "decoder.decoder.%u.block.%u.conv1.conv.weight", b + 1, r);
      emit(W, C, F, out, 0, 0, "decoder.decoder.%u.block.%u.conv1.conv.bias", b + 1, r);
      emit(W, C, F, out, 0, 0, "decoder.decoder.%u.block.%u.act2.alpha", b + 1, r);
      emit(W, C, F, out, 0, 0, "decoder.decoder.%u.block.%u.act2.beta", b + 1, r);
      emit(W, C, F, out, out, 1, "decoder.decoder.%u.block.%u.conv2.conv.weight", b + 1, r);
      emit(W, C, F, out, 0, 0, "decoder.decoder.%u.block.%u.conv2.conv.bias", b + 1, r);
    }
  }
  uint64_t tail = c->decoder_dim >> c->rate_count;
  emit(W, C, F, tail, 0, 0, "decoder.decoder.%u.alpha", c->rate_count + 1);
  emit(W, C, F, tail, 0, 0, "decoder.decoder.%u.beta", c->rate_count + 1);
  emit(W, C, F, 1, tail, 7, "decoder.decoder.%u.conv.weight", c->rate_count + 2);
  emit(W, C, F, 1, 0, 0, "decoder.decoder.%u.conv.bias", c->rate_count + 2);
  return w.rc;
}

// ---- Weights --------------------------------------------------------------

typedef struct {
  char *name;
  const void *data;
  uint64_t bytes;
  uint8_t file;
} qt_entry;

struct qt_weights {
  qt_config config;
  qd_checkpoint *ck[2];
  void *map[2];
  size_t length[2];
  qt_entry *entries;
  uint32_t count, capacity;
  char *error;
  size_t error_size;
};

static int map_file(qt_weights *w, int i, const char *dir) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, qd_checkpoint_shard(w->ck[i], 0));
  int fd = openat(qd_checkpoint_directory(w->ck[i]), qd_checkpoint_shard(w->ck[i], 0), O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st)) {
    if (fd >= 0)
      close(fd);
    return fail(w->error, w->error_size, "%s: cannot open", path);
  }
  w->length[i] = (size_t)st.st_size;
  w->map[i] = mmap(NULL, w->length[i], PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (w->map[i] == MAP_FAILED) {
    w->map[i] = NULL;
    return fail(w->error, w->error_size, "%s: cannot map", path);
  }
  return 0;
}

static const qd_tensor *find(const qd_checkpoint *c, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(c); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(c, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

static int bind(const qt_tensor_spec *s, void *ctx) {
  qt_weights *w = ctx;
  const qd_tensor *t = find(w->ck[s->file], s->name);
  const char *where = s->file ? "speech_tokenizer/model.safetensors" : "model.safetensors";
  if (!t)
    return fail(w->error, w->error_size, "%s: tensor %s missing", where, s->name);
  uint64_t elements = s->dims[0] * s->dims[1] * s->dims[2];
  uint8_t want = s->dtype == QT_BF16 ? QD_TYPE_BF16 : QD_TYPE_F32;
  uint64_t width = s->dtype == QT_BF16 ? 2 : 4;
  if (t->dtype != want || t->bytes != elements * width || t->rows != s->dims[0] ||
      (s->rank > 1 && t->columns != s->dims[1]) || t->rank != s->rank)
    return fail(w->error, w->error_size,
                "%s: %s has the wrong dtype or shape (want %s %llu x %llu x %llu)", where, s->name,
                s->dtype == QT_BF16 ? "BF16" : "F32", (unsigned long long)s->dims[0],
                (unsigned long long)s->dims[1], (unsigned long long)s->dims[2]);
  if (t->offset + t->bytes > w->length[s->file] || (t->offset & 1))
    return fail(w->error, w->error_size, "%s: %s lies outside the file", where, s->name);
  if (w->count == w->capacity) {
    uint32_t cap = w->capacity ? w->capacity * 2 : 1024;
    qt_entry *e = realloc(w->entries, cap * sizeof *e);
    if (!e)
      return fail(w->error, w->error_size, "out of memory");
    w->entries = e, w->capacity = cap;
  }
  qt_entry *e = &w->entries[w->count];
  e->name = strdup(s->name);
  if (!e->name)
    return fail(w->error, w->error_size, "out of memory");
  e->data = (const uint8_t *)w->map[s->file] + t->offset;
  e->bytes = t->bytes;
  e->file = s->file;
  ++w->count;
  return 0;
}

static int by_name(const void *a, const void *b) {
  return strcmp(((const qt_entry *)a)->name, ((const qt_entry *)b)->name);
}

qt_weights *qt_weights_open(const char *dir, char *error, size_t size) {
  qt_weights *w = calloc(1, sizeof *w);
  if (!w) {
    fail(error, size, "out of memory");
    return NULL;
  }
  w->error = error, w->error_size = size;
  char codec[4096];
  snprintf(codec, sizeof codec, "%s/speech_tokenizer", dir);
  if (qt_config_load(dir, &w->config, error, size) ||
      !(w->ck[0] = qd_checkpoint_open_single(dir, error, size)) ||
      !(w->ck[1] = qd_checkpoint_open_single(codec, error, size)) || map_file(w, 0, dir) ||
      map_file(w, 1, codec) || qt_each_tensor(&w->config, bind, w)) {
    qt_weights_close(w);
    return NULL;
  }
  qsort(w->entries, w->count, sizeof *w->entries, by_name);
  w->error = NULL, w->error_size = 0;
  return w;
}

void qt_weights_close(qt_weights *w) {
  if (!w)
    return;
  for (uint32_t i = 0; i < w->count; ++i)
    free(w->entries[i].name);
  free(w->entries);
  for (int i = 0; i < 2; ++i) {
    if (w->map[i])
      munmap(w->map[i], w->length[i]);
    qd_checkpoint_close(w->ck[i]);
  }
  free(w);
}

const qt_config *qt_weights_config(const qt_weights *w) { return &w->config; }

const void *qt_tensor(const qt_weights *w, const char *name, uint64_t *bytes) {
  qt_entry key = {.name = (char *)name};
  const qt_entry *e = bsearch(&key, w->entries, w->count, sizeof key, by_name);
  if (bytes)
    *bytes = e ? e->bytes : 0;
  return e ? e->data : NULL;
}

const void *qt_tensorf(const qt_weights *w, uint64_t *bytes, const char *fmt, ...) {
  char name[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  return qt_tensor(w, name, bytes);
}

const void *qt_file_base(const qt_weights *w, int file, size_t *length) {
  if (file < 0 || file > 1)
    return NULL;
  if (length)
    *length = w->length[file];
  return w->map[file];
}

// ---- Memory plan -----------------------------------------------------------

static int codec_bytes(const qt_tensor_spec *s, void *ctx) {
  if (s->file == QT_FILE_CODEC)
    *(uint64_t *)ctx += s->dims[0] * s->dims[1] * s->dims[2] * 4;
  return 0;
}

static uint64_t file_size(const char *dir, const char *name) {
  char path[4096];
  struct stat st;
  snprintf(path, sizeof path, "%s/%s", dir, name);
  return stat(path, &st) ? 0 : (uint64_t)st.st_size;
}

uint64_t qt_codec_block_floats(const qt_config *c) {
  // Codebook sums and the pre-convolution input, the ConvNeXt hidden rows
  // (4x latent), the first vocoder convolution, then each vocoder block's
  // transposed-convolution input and widest residual-unit input (kernel 7,
  // dilation 9: 54 history rows).
  uint64_t rows = QT_CODEC_BLOCK, lat = c->latent;
  uint64_t widest = rows * (c->codebook_dim > lat ? c->codebook_dim : lat) * 4;
  for (uint32_t u = 0; u < c->ratio_count; ++u) {
    rows *= c->ratios[u];
    if ((rows + 6) * lat * 4 > widest)
      widest = (rows + 6) * lat * 4;
  }
  if ((rows + 6) * c->decoder_dim > widest)
    widest = (rows + 6) * c->decoder_dim;
  for (uint32_t b = 0; b < c->rate_count; ++b) {
    uint64_t in = c->decoder_dim >> b, out = c->decoder_dim >> (b + 1);
    if ((rows + 1) * in > widest)
      widest = (rows + 1) * in;
    rows *= c->rates[b];
    if ((rows + 54) * out > widest)
      widest = (rows + 54) * out;
  }
  return widest;
}

uint64_t qt_codec_scratch_plan(const qt_config *c) {
  const qt_stack *s = &c->codec;
  uint64_t B = QT_CODEC_BLOCK, attn = (uint64_t)s->heads * s->head_dim;
  uint64_t cap = c->codec_window - 1 + B;
  return (4 * qt_codec_block_floats(c) + B * (2ull * s->hidden + 4 * attn + 2ull * s->intermediate) +
          cap + 2 * s->layers * cap * attn) * 4;
}

int qt_plan(const char *dir, uint32_t frames, qt_memory_plan *p, char *error, size_t size) {
  qt_config c;
  memset(p, 0, sizeof *p);
  if (qt_config_load(dir, &c, error, size))
    return -1;
  if (!frames)
    frames = QT_DEFAULT_FRAMES;
  if (frames > QT_MAX_FRAMES)
    return fail(error, size, "at most %d frames per request", QT_MAX_FRAMES);
  p->frames = frames;
  p->positions = frames + QT_PROMPT_POSITIONS;
  p->chunk_frames = QT_CODEC_BLOCK;
  p->model_file = file_size(dir, "model.safetensors");
  p->codec_file = file_size(dir, "speech_tokenizer/model.safetensors");
  if (!p->model_file || !p->codec_file)
    return fail(error, size, "%s: model.safetensors or speech_tokenizer/model.safetensors missing",
                dir);
  // The talker file is bound as one Metal buffer; the codec decoder's
  // tensors (not the encoder's) are copied.
  p->weights = p->model_file;
  qt_each_tensor(&c, codec_bytes, &p->codec_weights);
  const qt_stack *t = &c.talker, *q = &c.predictor;
  uint64_t kv_row = 2ull * t->kv_heads * t->head_dim * 4;
  p->kv = (uint64_t)t->layers * kv_row * p->positions +
          (uint64_t)q->layers * 2ull * q->kv_heads * q->head_dim * 4 * (c.groups + 1);
  // Codec scratch: the streaming decoder's fixed block buffers (measured by
  // qt_codec_scratch_bytes). Talker and predictor rows are small beside it.
  uint64_t stage = qt_codec_block_floats(&c) * 4;
  uint64_t rows = (uint64_t)QT_PROMPT_POSITIONS *
                  (t->hidden * 4ull + (uint64_t)t->intermediate * 2 + t->vocab) * 4;
  p->scratch = qt_codec_scratch_plan(&c) + rows;
  p->largest_buffer = p->weights > stage ? p->weights : stage;
  p->total = p->weights + p->codec_weights + p->kv + p->scratch;
  return 0;
}
