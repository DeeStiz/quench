// Resolve a connector once per catalog entry, without loading its weights.
// A text-only export may retain a full vision_config.
#include "vision_input.h"
#include "exl3.h"
#include "gemma_mmproj.h"
#include "gguf_model.h"
#include "inkling2_vision.h"
#include "nemochonk_vision.h"
#include "nemochonk_embedding.h"
#include <stdio.h>
#include <string.h>

static int field(json_t *obj, const char *name) {
  json_int_t x = json_integer_value(json_object_get(obj, name));
  return x > 0 && x < 1000000 ? (int)x : 0;
}

static int qwen_config(json_t *config, qv_connector *c) {
  json_t *v = json_object_get(config, "vision_config");
  json_t *text = json_object_get(config, "text_config");
  json_t *rope = json_object_get(text, "rope_parameters");
  json_t *sec = json_object_get(rope, "mrope_section");
  const char *act = json_string_value(json_object_get(v, "hidden_act"));
  int d = field(v, "hidden_size"), heads = field(v, "num_heads");
  if (!d || !heads || d % heads || !act || strcmp(act, "gelu_pytorch_tanh") ||
      field(v, "patch_size") != 16 || field(v, "in_channels") != 3 ||
      field(v, "temporal_patch_size") != 2 ||
      field(v, "spatial_merge_size") != 2 ||
      field(v, "num_position_embeddings") != 2304 ||
      json_array_size(json_object_get(v, "deepstack_visual_indexes")) ||
      field(config, "image_token_id") != QV_PAD ||
      field(config, "vision_start_token_id") != 248053 ||
      field(config, "vision_end_token_id") != 248054 ||
      json_is_true(json_object_get(config, "language_model_only")) ||
      !json_is_true(json_object_get(rope, "mrope_interleaved")) ||
      json_array_size(sec) != 3 ||
      json_integer_value(json_array_get(sec, 0)) != 11 ||
      json_integer_value(json_array_get(sec, 1)) != 11 ||
      json_integer_value(json_array_get(sec, 2)) != 10 ||
      field(text, "head_dim") != 256 ||
      json_number_value(json_object_get(rope, "partial_rotary_factor")) != 0.25)
    return 0;
  c->width = d;
  c->head = d / heads;
  c->ff = field(v, "intermediate_size");
  c->depth = field(v, "depth");
  c->out = field(v, "out_hidden_size");
  c->pad = QV_PAD;
  c->start = 248053;
  c->end = 248054;
  return c->out == field(text, "hidden_size");
}

static int qwen4(json_t *j, qv_connector *c) {
  return !qd_exl3_config(j) && qwen_config(j, c) && c->width == 1152 && c->depth == 27 &&
         c->head == 72 && c->out == 2048 && c->ff == 4304;
}

static int qwen35(json_t *j, qv_connector *c) {
  // EXL3 exports can retain vision_config and a separately packed tower.
  if (qd_exl3_config(j) || !qwen_config(j, c))
    return 0;
  if (c->width == 1152 && c->depth == 27 && c->head == 72 &&
      (c->out == 4096 || c->out == 5120) && c->ff == 4304)
    return 1;
  return c->head == 64 && c->ff == 4 * c->width &&
         ((c->width == 768 && c->depth == 12 && c->out == 1024) ||
          (c->width == 1024 && c->depth == 24 && c->out == 2560));
}

// Some exports leave out the sizes that follow from another one.
static int size_or(json_t *obj, const char *name, int derived) {
  return json_object_get(obj, name) ? field(obj, name) : derived;
}

static int gemma(json_t *j, qv_connector *c) {
  json_t *v = json_object_get(j, "vision_config"),
         *a = json_object_get(j, "audio_config");
  int patch = field(v, "patch_size") == 16 && field(v, "pooling_kernel_size") == 3 ? 48 : 0,
      frame = field(a, "audio_embed_dim");
  c->out = 3840;
  return field(j, "image_token_id") == GEM_IMAGE &&
         field(j, "audio_token_id") == GEM_AUDIO &&
         field(j, "video_token_id") == GEM_VIDEO &&
         size_or(v, "model_patch_size", patch) == 48 &&
         field(j, "boi_token_id") == 255999 &&
         field(j, "eoi_token_id") == 258882 &&
         field(j, "boa_token_id") == 256000 &&
         field(j, "eoa_token_index") == 258883 &&
         field(v, "mm_embed_dim") == 3840 &&
         field(v, "mm_posemb_size") == 1120 &&
         size_or(a, "audio_samples_per_token", frame) == 640 &&
         size_or(a, "output_proj_dims", frame) == 640;
}

// The larger encoder is that of 26B-A4B and 31B, the smaller that of E2B and E4B.
static int gemma4_vit(json_t *j, qv_connector *c) {
  const char *mt = json_string_value(json_object_get(j, "model_type"));
  json_t *v = json_object_get(j, "vision_config");
  json_t *text = json_object_get(j, "text_config");
  json_t *rope = json_object_get(v, "rope_parameters");
  const char *vmt = json_string_value(json_object_get(v, "model_type"));
  const char *act = json_string_value(json_object_get(v, "hidden_activation"));
  const char *rtype = json_string_value(json_object_get(rope, "rope_type"));
  int d = field(v, "hidden_size"), heads = field(v, "num_attention_heads"),
      out = field(text, "hidden_size"), small = d == 768;
  if (!mt || strcmp(mt, "gemma4") || !vmt || strcmp(vmt, "gemma4_vision") ||
      !act || strcmp(act, "gelu_pytorch_tanh") || !rtype ||
      strcmp(rtype, "default") || (!small && d != 1152) || heads != (small ? 12 : 16) ||
      field(v, "num_key_value_heads") != heads || field(v, "head_dim") != d / heads ||
      field(v, "intermediate_size") != (small ? 3072 : 4304) ||
      field(v, "num_hidden_layers") != (small ? 16 : 27) || field(v, "patch_size") != 16 ||
      field(v, "pooling_kernel_size") != 3 ||
      field(v, "position_embedding_size") != 10240 ||
      field(v, "default_output_length") != 280 ||
      json_is_true(json_object_get(v, "standardize")) == small ||
      json_is_true(json_object_get(v, "use_clipped_linears")) != small ||
      json_number_value(json_object_get(rope, "rope_theta")) != 100.0 ||
      field(j, "image_token_id") != GEM_IMAGE ||
      field(j, "boi_token_id") != 255999 ||
      field(j, "eoi_token_id") != 258882 || out <= 0)
    return 0;
  c->width = d;
  c->head = d / heads;
  c->ff = small ? 3072 : 4304;
  c->depth = small ? 16 : 27;
  c->out = out;
  c->clipped = small;
  return 1;
}

static int lfm3(json_t *j, qv_connector *c) {
  json_t *v = json_object_get(j, "vision_config");
  json_t *types = json_object_get(v, "layer_types");
  json_t *rope = json_object_get(v, "rope_parameters");
  const char *type = json_string_value(json_object_get(v, "model_type"));
  const char *axial = json_string_value(json_object_get(rope, "rope_type"));
  const char *act = json_string_value(json_object_get(j, "projector_hidden_act"));
  int d = field(v, "hidden_size"), heads = field(v, "num_attention_heads"),
      kv = field(v, "num_key_value_heads"), depth = field(v, "num_hidden_layers");
  if (!type || strcmp(type, "lfm3_vl_vision") || !axial || strcmp(axial, "axial") || !act ||
      strcmp(act, "gelu") || !d || !heads || d % heads || d / heads % 4 || !kv || heads % kv ||
      !depth || depth > 32 || json_array_size(types) != (size_t)depth ||
      field(v, "patch_size") != 16 || field(v, "in_channels") != 3 ||
      field(v, "temporal_patch_size") != 2 || field(v, "spatial_merge_size") != 2 ||
      field(v, "conv_kernel_size") != 3 || field(j, "downsample_factor") != 2 ||
      field(j, "projector_hidden_size") != 4 * d ||
      !json_is_true(json_object_get(j, "projector_bias")) ||
      json_number_value(json_object_get(j, "projector_layer_norm_eps")) != 1e-6 ||
      json_number_value(json_object_get(v, "norm_eps")) != 1e-5 ||
      json_number_value(json_object_get(rope, "rope_theta")) != 1e6)
    return 0;
  for (int i = 0; i < depth; ++i) {
    const char *kind = json_string_value(json_array_get(types, (size_t)i));
    if (!kind || (strcmp(kind, "conv") && strcmp(kind, "full_attention")))
      return 0;
    if (!strcmp(kind, "conv"))
      c->conv_layers |= 1u << i;
  }
  c->width = d;
  c->head = d / heads;
  c->kv_heads = kv;
  c->ff = field(v, "intermediate_size");
  c->depth = depth;
  c->out = field(json_object_get(j, "text_config"), "hidden_size");
  c->pad = (uint32_t)field(j, "image_token_id");
  c->start = (uint32_t)field(j, "vision_start_token_id");
  c->end = (uint32_t)field(j, "vision_end_token_id");
  return c->ff && c->out && c->pad && c->start && c->end;
}

static int nemo_encode(const qv_connector *c, const qd_checkpoint *ck, qv_image *im,
                       const uint8_t *pixels, int metal, char *error, size_t size) {
  (void)ck;
  return nk_vision_encode(c->directory, im, pixels, metal, error, size);
}

static int inkling(json_t *j, qv_connector *c) {
  c->out = field(json_object_get(j, "text_config"), "hidden_size");
  c->pad = I2V_PAD;
  c->start = I2V_START;
  c->end = I2V_END;
  return i2v_config(j) && c->out == field(json_object_get(j, "vision_config"), "text_hidden_size");
}

static int inkling_weights(const qv_connector *c, const qd_checkpoint *ck) {
  i2v_file f;
  return !i2v_from_checkpoint(&f, ck, (uint32_t)c->out);
}

static int inkling_encode(const qv_connector *c, const qd_checkpoint *ck, qv_image *im,
                          const uint8_t *pixels, int metal, char *error, size_t size) {
  return i2v_encode(c->directory, ck, (uint32_t)c->out, im, pixels, metal, error, size);
}

// Each connector owns compatibility, weight verification and encoding.
static const qd_vision_adapter_ops adapters[] = {
    {QD_ARCH_GEMMA4, QD_CAP_IMAGE | QD_CAP_AUDIO | QD_CAP_VIDEO, gemma,
     qv_gemma_weights, NULL},
    {QD_ARCH_GEMMA4, QD_CAP_IMAGE, gemma4_vit, qv_gemma4_vit_weights,
     qv_gemma4_vit_encode},
    {QD_ARCH_QWEN4, QD_CAP_IMAGE, qwen4, qv_qwen_weights, qv_qwen_encode},
    {QD_ARCH_QWEN35, QD_CAP_IMAGE, qwen35, qv_qwen_weights, qv_qwen_encode},
    {QD_ARCH_LFM3, QD_CAP_IMAGE, lfm3, qv_lfm3_weights, qv_lfm3_encode},
    {QD_ARCH_INKLING2, QD_CAP_IMAGE, inkling, inkling_weights, inkling_encode},
};

// The settings of a GGUF model have no vision_config. Its projector is a file of
// its own, which gemma_mmproj_open checks. The first two adapters take it.
static qv_connector gemma_gguf(const char *directory) {
  char path[4096];
  gemma_mmproj p;
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *config = qd_load_model_json(path, 0, NULL);
  int hidden = json_object_get(config, "vision_config")
                   ? 0 : field(json_object_get(config, "text_config"), "hidden_size");
  json_decref(config);
  if (!hidden || gemma_mmproj_open(&p, directory, (uint32_t)hidden, NULL, 0))
    return (qv_connector){0};
  qv_connector c = {.ops = adapters + !p.unified, .width = p.width,
                    .head = p.head, .ff = p.ff, .depth = p.depth, .out = p.out,
                    .clipped = p.width == 768, .mmproj = 1};
  gemma_mmproj_close(&p);
  return c;
}

qv_connector qv_probe(qd_arch arch, const char *directory) {
  if (arch == QD_ARCH_MISTRAL5) {
    static const qd_vision_adapter_ops nano = {
        .arch = QD_ARCH_MISTRAL5, .capabilities = QD_CAP_IMAGE, .encode = nemo_encode};
    if (qd_nemochonk_gguf(directory) && nk_vision_available(directory))
      return (qv_connector){.ops = &nano, .out = NKV_OUT, .pad = NK_IMG, .end = NK_END};
    return (qv_connector){0};
  }
  if (arch == QD_ARCH_INKLING2 && qd_gguf_known(directory)) {
    static const qd_vision_adapter_ops companion = {
        .arch = QD_ARCH_INKLING2, .capabilities = QD_CAP_IMAGE, .encode = inkling_encode};
    i2v_file f;
    char ignored[1];
    qv_connector c = {0};
    if (!i2v_open(&f, directory, ignored, 0))
      c = (qv_connector){.ops = &companion, .out = (int)f.out, .pad = I2V_PAD, .start = I2V_START,
                         .end = I2V_END};
    i2v_close(&f);
    return c;
  }
  if (arch == QD_ARCH_GEMMA4) {
    qv_connector c = gemma_gguf(directory);
    if (c.ops)
      return c;
  }
  for (size_t i = 0; i < sizeof adapters / sizeof *adapters; ++i) {
    const qd_vision_adapter_ops *ops = adapters + i;
    if (ops->arch != arch)
      continue;
    qv_connector c = {.ops = ops};
    char path[4096], error[256];
    if (snprintf(path, sizeof path, "%s/config.json", directory) >=
        (int)sizeof path)
      break;
    json_t *j = qd_load_model_json(path, 0, NULL);
    int match = j && ops->config(j, &c);
    c.dust = arch == QD_ARCH_QWEN35 && qd_is_dust(j, directory);
    json_decref(j);
    if (!match)
      continue;
    qd_checkpoint *ck = qd_checkpoint_open(directory, error, sizeof error);
    if (ck && arch == QD_ARCH_QWEN35)
      for (uint32_t k = 0; k < qd_checkpoint_count(ck); ++k)
        if (!strcmp(qd_checkpoint_tensor(ck, k)->name,
                    "model.visual.patch_embed.proj.weight")) {
          c.hf_visual = 1;
          break;
        }
    int valid = ck && ops->weights(&c, ck);
    qd_checkpoint_close(ck);
    if (valid)
      return c;
  }
  return (qv_connector){0};
}
