#include "checkpoint.h"
#include "fish.h"
#include "tokenizer.h"
#include <fcntl.h>
#include <jansson.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

float fish_float(uint16_t b) {
  uint32_t bits = (uint32_t)b << 16;
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}

void fish_close(fish_model *m) {
  for (int i = 0; i < 15; i++)
    if (m->maps[i])
      munmap(m->maps[i], m->lengths[i]);
  if (m->tokenizer)
    qt_free(m->tokenizer);
  if (m->checkpoint)
    qd_checkpoint_close(m->checkpoint);
  memset(m, 0, sizeof *m);
}

static int same(json_t *obj, const char *key, const char *value) {
  const char *s = json_string_value(json_object_get(obj, key));
  return s && !strcmp(s, value);
}

static int config(const char *dir) {
  char path[4096];
  if (snprintf(path, sizeof path, "%s/config.json", dir) >= (int)sizeof path)
    return 0;
  json_t *root = json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  json_t *t = json_object_get(root, "text_config"),
         *a = json_object_get(root, "audio_encoder_config");
  json_t *f = json_object_get(root, "fish_audio_frontend");
#define EQ(o, k, n) (json_integer_value(json_object_get(o, #k)) == (n))
  json_t *rope = json_object_get(t, "rope_parameters");
  json_t *window = json_object_get(a, "attention_window_size");
  int ok =
      same(root, "model_type", "fish_omni") &&
      EQ(root, fish_schema_version, 1) &&
      json_is_null(json_object_get(root, "audio_decoder_config")) &&
      same(rope, "rope_type", "default") &&
      json_number_value(json_object_get(rope, "rope_theta")) == 1.e7 &&
      json_number_value(json_object_get(rope, "partial_rotary_factor")) ==
          0.25 &&
      json_number_value(json_object_get(t, "rms_norm_eps")) == 1.e-6 &&
      json_is_false(json_object_get(t, "rotary_interleaved")) &&
      json_is_true(json_object_get(t, "attn_output_gate")) &&
      json_is_true(json_object_get(t, "shared_expert_gate")) &&
      EQ(t, shared_expert_intermediate_size, 512) &&
      same(t, "hidden_act", "silu") && same(a, "pe_mode", "rope") &&
      same(a, "activation_function", "gelu") && EQ(a, encoder_ffn_dim, 5120) &&
      EQ(a, downsample_hidden_size, 480) && EQ(a, num_mel_bins, 128) &&
      EQ(a, rope_base, 10000) && json_array_size(window) == 2 &&
      json_integer_value(json_array_get(window, 0)) == 255 &&
      json_is_integer(json_array_get(window, 1)) &&
      !json_integer_value(json_array_get(window, 1)) &&
      EQ(f, win_length, 400) && EQ(f, pad_multiple, 640) && EQ(f, schema, 1) &&
      same(t, "model_type", "fish_omni_text") && EQ(t, num_hidden_layers, 40) &&
      EQ(t, vocab_size, FISH_VOCAB) && EQ(t, hidden_size, FISH_D) &&
      EQ(t, num_experts, 256) && EQ(t, num_experts_per_tok, 8) &&
      EQ(t, num_attention_heads, 16) && EQ(t, num_key_value_heads, 2) &&
      EQ(t, head_dim, 256) && EQ(t, linear_num_value_heads, 32) &&
      EQ(t, linear_num_key_heads, 16) && EQ(t, linear_key_head_dim, 128) &&
      EQ(t, linear_value_head_dim, 128) && EQ(t, linear_conv_kernel_dim, 4) &&
      EQ(t, moe_intermediate_size, 512) &&
      json_is_true(json_object_get(t, "layernorm_zero_centered_gamma")) &&
      EQ(root, audio_pad_token_id, 248076) && EQ(root, eos_token_id, 248046) &&
      same(a, "model_type", "fish_qwen3_audio_encoder") &&
      EQ(a, encoder_layers, 32) && EQ(a, encoder_attention_heads, 20) &&
      EQ(a, d_model, FISH_AUDIO) && EQ(a, output_dim, FISH_D) &&
      EQ(f, sample_rate, 16000) && EQ(f, n_fft, 400) &&
      EQ(f, hop_length, 160) && EQ(f, n_mels, 128) &&
      json_is_false(json_object_get(f, "mel_center"));
#undef EQ
  for (int i = 0; ok && i < 40; i++) {
    const char *s =
        json_string_value(json_array_get(json_object_get(t, "layer_types"), i));
    ok = s && !strcmp(s, i % 4 == 3 ? "full_attention" : "linear_attention");
  }
  json_decref(root);
  return ok;
}

// The common loader checks offsets, file lengths and payload tiling. Check
// the execution layout too, including the expert and convolution dimensions.
static const void *tensor(fish_model *m, const char *prefix, const char *key,
                          int rank, int rows, int cols, int tail, int q4,
                          char *err, size_t size) {
  char name[256];
  snprintf(name, sizeof name, "%s%s", prefix, key);
  for (uint32_t i = 0; i < qd_checkpoint_count(m->checkpoint); i++) {
    const qd_tensor *t = qd_checkpoint_tensor(m->checkpoint, i);
    if (strcmp(t->name, name))
      continue;
    if (t->rank != (unsigned)rank || t->rows != (unsigned)rows ||
        t->columns != (unsigned)cols ||
        t->dtype != (q4 ? QD_TYPE_U32 : QD_TYPE_BF16) ||
        t->bytes != (uint64_t)rows * (cols ? cols : 1) * tail * (q4 ? 4 : 2) ||
        t->offset % (q4 ? 4 : 2) || t->offset > m->lengths[t->shard] ||
        t->bytes > m->lengths[t->shard] - t->offset)
      break;
    return (const unsigned char *)m->maps[t->shard] + t->offset;
  }
  snprintf(err, size, "missing or incompatible Fish tensor %s", name);
  return NULL;
}

static int bind_model(fish_model *m, int audio_only, char *err, size_t size) {
  char prefix[96] = "audio_encoder.";
#define GET(dst, key, rank, r, c, t, q)                                        \
  do {                                                                         \
    if (!((dst) = tensor(m, prefix, key, rank, r, c, t, q, err, size)))        \
      return -1;                                                               \
  } while (0)
#define W(dst, key, r, c) GET(dst, key, 2, r, c, 1, 0)
#define V(dst, key, r) GET(dst, key, 1, r, 0, 1, 0)
#define AFF(dst, key, r, c)                                                    \
  do {                                                                         \
    W((dst).w, key ".weight", r, c);                                           \
    V((dst).b, key ".bias", r);                                                \
  } while (0)
#define LN(dst, key, r)                                                        \
  do {                                                                         \
    V((dst).w, key ".weight", r);                                              \
    V((dst).b, key ".bias", r);                                                \
  } while (0)
  for (int i = 0; i < 3; i++) {
    char key[48];
    snprintf(key, sizeof key, "conv2d%d.weight", i + 1);
    GET(m->conv[i].w, key, 4, 480, i ? 480 : 1, 9, 0);
    snprintf(key, sizeof key, "conv2d%d.bias", i + 1);
    V(m->conv[i].b, key, 480);
  }
  W(m->conv_out, "conv_out.weight", 1280, 7680);
  LN(m->final, "ln_post", 1280);
  AFF(m->proj1, "proj1", 1280, 1280);
  AFF(m->proj2, "proj2", 2048, 1280);
  for (int i = 0; i < 32; i++) {
    snprintf(prefix, sizeof prefix, "audio_encoder.layers.%d.", i);
    fish_audio_layer *l = m->audio + i;
    LN(l->pre, "self_attn_layer_norm", 1280);
    AFF(l->q, "self_attn.q_proj", 1280, 1280);
    AFF(l->k, "self_attn.k_proj", 1280, 1280);
    AFF(l->v, "self_attn.v_proj", 1280, 1280);
    AFF(l->out, "self_attn.out_proj", 1280, 1280);
    LN(l->post, "final_layer_norm", 1280);
    AFF(l->up, "fc1", 5120, 1280);
    AFF(l->down, "fc2", 1280, 5120);
  }
  if (audio_only)
    return 0;
  prefix[0] = 0;
  W(m->embedding, "model.language_model.embed_tokens.weight", FISH_VOCAB, 2048);
  V(m->norm, "model.language_model.norm.weight", 2048);
  W(m->head, "lm_head.weight", FISH_VOCAB, 2048);
  for (int i = 0; i < 40; i++) {
    snprintf(prefix, sizeof prefix, "model.language_model.layers.%d.", i);
    fish_layer *l = m->layers + i;
    V(l->pre, "input_layernorm.weight", 2048);
    V(l->post, "post_attention_layernorm.weight", 2048);
    W(l->router, "mlp.gate.weight", 256, 2048);
    W(l->shared_gate, "mlp.shared_expert_gate.weight", 1, 2048);
    W(l->gate, "mlp.shared_expert.gate_proj.weight", 512, 2048);
    W(l->up, "mlp.shared_expert.up_proj.weight", 512, 2048);
    W(l->down, "mlp.shared_expert.down_proj.weight", 2048, 512);
    GET(l->gate_up_experts, "mlp.experts.gate_up_proj", 3, 256, 1024, 288, 1);
    GET(l->down_experts, "mlp.experts.down_proj", 3, 256, 2048, 72, 1);
    if (i % 4 == 3) {
      W(l->q, "self_attn.q_proj.weight", 8192, 2048);
      W(l->k, "self_attn.k_proj.weight", 512, 2048);
      W(l->v, "self_attn.v_proj.weight", 512, 2048);
      V(l->qnorm, "self_attn.q_norm.weight", 256);
      V(l->knorm, "self_attn.k_norm.weight", 256);
      W(l->out, "self_attn.o_proj.weight", 2048, 4096);
    } else {
      W(l->qkv, "linear_attn.in_proj_qkv.weight", 8192, 2048);
      W(l->a, "linear_attn.in_proj_a.weight", 32, 2048);
      W(l->b, "linear_attn.in_proj_b.weight", 32, 2048);
      W(l->z, "linear_attn.in_proj_z.weight", 4096, 2048);
      GET(l->conv, "linear_attn.conv1d.weight", 3, 8192, 1, 4, 0);
      V(l->rate, "linear_attn.A_log", 32);
      V(l->dt, "linear_attn.dt_bias", 32);
      V(l->norm, "linear_attn.norm.weight", 128);
      W(l->out, "linear_attn.out_proj.weight", 2048, 4096);
    }
  }
  return 0;
}

int fish_open(fish_model *m, const char *dir, int audio_only, char *err,
              size_t size) {
  memset(m, 0, sizeof *m);
  if (!config(dir)) {
    snprintf(err, size, "expected Realtime1-Mini-Thinker fish_omni schema 1");
    return -1;
  }
  m->checkpoint = qd_checkpoint_open(dir, err, size);
  if (!m->checkpoint)
    return -1;
  uint32_t n = qd_checkpoint_shards(m->checkpoint);
  if (n > 15) {
    snprintf(err, size, "unexpected shard count");
    goto fail;
  }
  for (uint32_t i = 0; i < n; i++) {
    const char *name = qd_checkpoint_shard(m->checkpoint, i);
    int fd = openat(qd_checkpoint_directory(m->checkpoint), name, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size <= 0) {
      if (fd >= 0)
        close(fd);
      snprintf(err, size, "cannot open %s", name);
      goto fail;
    }
    void *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
      snprintf(err, size, "cannot map %s", name);
      goto fail;
    }
    m->maps[i] = p;
    m->lengths[i] = st.st_size;
  }
  if (bind_model(m, audio_only, err, size))
    goto fail;
  m->tokenizer = qt_open(dir, err, size);
  if (!m->tokenizer)
    goto fail;
  if (qt_format(m->tokenizer) != QT_FORMAT_QWEN35 ||
      qt_special(m->tokenizer, "<|im_start|>") != 248045 ||
      qt_special(m->tokenizer, "<think>") != 248068 ||
      qt_special(m->tokenizer, "</think>") != 248069 ||
      qt_special(m->tokenizer, "<|audio_pad|>") != 248076 ||
      qt_special(m->tokenizer, "<|im_end|>") != 248046 ||
      qt_special(m->tokenizer, "<|audio_start|>") != 248070 ||
      qt_special(m->tokenizer, "<|audio_end|>") != 248071) {
    snprintf(err, size, "incompatible Fish tokenizer");
    goto fail;
  }
  return 0;
fail:
  fish_close(m);
  return -1;
}
