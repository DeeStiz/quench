// DFlash2 checks that need no GPU: config.json, tensor layouts and selector
// codebook sizes. Shared by the loader (dflash.c) and quench check.
#include "dflash.h"
#include "checkpoint.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int check_fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

int qd_dflash_decode_config(const json_t *root, const char *path, qd_dflash_info *df,
                         char *error, size_t size) {
  int status = 0;
  json_int_t hidden = json_integer_value(json_object_get(root, "hidden_size"));
  json_int_t inter = json_integer_value(json_object_get(root, "intermediate_size"));
  json_int_t layers = json_integer_value(json_object_get(root, "num_hidden_layers"));
  json_int_t q_heads = json_integer_value(json_object_get(root, "num_attention_heads"));
  json_int_t kv_heads = json_integer_value(json_object_get(root, "num_key_value_heads"));
  json_int_t head_dim = json_integer_value(json_object_get(root, "head_dim"));
  json_int_t vocab = json_integer_value(json_object_get(root, "vocab_size"));
  json_int_t win = json_integer_value(json_object_get(root, "sliding_window"));
  json_t *gemma = json_object_get(root, "use_gemma_norm");
  json_t *causal = json_object_get(root, "is_causal");
  json_t *dcfg = json_object_get(root, "dflash_config");
  if (!json_is_object(dcfg))
    return check_fail(error, size, "%s: missing dflash_config", path);
  json_int_t block = json_integer_value(json_object_get(dcfg, "block_size"));
  json_t *mask = json_object_get(dcfg, "mask_token_id");
  json_int_t mask_id = json_integer_value(mask);
  json_int_t conv_k = json_integer_value(json_object_get(dcfg, "conv_kernel_size"));
  json_int_t conv_g = json_integer_value(json_object_get(dcfg, "conv_group_size"));
  json_int_t rank = json_integer_value(json_object_get(dcfg, "selector_rank"));
  json_int_t topk = json_integer_value(json_object_get(dcfg, "selector_top_k"));
  json_t *taps = json_object_get(dcfg, "target_layer_ids");

  if (hidden != 2048 || inter != 6144 || layers != QD_DFLASH_LAYERS ||
      q_heads != 16 || kv_heads != 2 || head_dim != 128 || vocab != 248320 ||
      win != QD_DFLASH_WINDOW || block != QD_DFLASH_BLOCK || conv_k != 2 ||
      conv_g != 16 || rank != QD_DFLASH_RANK || topk != QD_DFLASH_TOPK ||
      (gemma && !json_is_false(gemma)) || (causal && !json_is_true(causal)) ||
      !json_is_integer(mask) || mask_id < 0 || mask_id >= vocab ||
      json_array_size(taps) != QD_DFLASH_TAPS) {
    status = check_fail(error, size, "%s: unsupported DFlash2 configuration", path);
  } else {
    df->vocab_size = (uint32_t)vocab;
    df->mask_token_id = (uint32_t)mask_id;
    uint64_t seen = 0;
    for (uint32_t i = 0; i < QD_DFLASH_TAPS; ++i) {
      json_t *id = json_array_get(taps, i);
      json_int_t lid = json_integer_value(id);
      // SGLang Qwen3VLForConditionalGeneration.set_dflash_layers_to_capture
      // maps each 0-based layer output ID `lid` to entry of layer `lid + 1`.
      // The graph writes one tap per layer. A duplicate leaves a slot unwritten.
      if (!json_is_integer(id) || lid < 0 || lid >= 39 || (seen & (1ull << lid))) {
        status = check_fail(error, size, "%s: invalid target_layer_ids[%u]", path, i);
        break;
      }
      seen |= 1ull << lid;
      df->tap_layers[i] = (uint32_t)(lid + 1);
    }
  }
  return status;
}

int qd_dflash_read_config(const char *dir, qd_dflash_info *df, char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  if (!root)
    return check_fail(error, size, "%s: %s", path, je.text);
  int status = qd_dflash_decode_config(root, path, df, error, size);
  json_decref(root);
  return status;
}

int qd_dflash_layout(const char *name, const json_t *tensor) {
  static const qd_draft_layout layouts[] = {
      {"candidate_selector.predecessor_codebook", 248320, QD_DFLASH_RANK, 0},
      {"candidate_selector.successor_codebook", 248320, QD_DFLASH_RANK, 0},
      {"candidate_selector.hidden_projection.weight", QD_DFLASH_RANK, 2048, 0},
      {"fc.weight", 2048, QD_DFLASH_TAPS * 2048, 0},
      {"norm.weight", 2048, 0, 0},
      {"hidden_norm.weight", 2048, 0, 0},
      {"input_layernorm.weight", 2048, 0, 0},
      {"post_attention_layernorm.weight", 2048, 0, 0},
      {"attention_conv.base_kernel", 2, 2, 2048},
      {"mlp_conv.base_kernel", 2, 2, 2048},
      {"attention_conv.kernel_projection.weight", 512, 2048, 0},
      {"mlp_conv.kernel_projection.weight", 512, 2048, 0},
      {"self_attn.q_proj.weight", 2048, 2048, 0},
      {"self_attn.k_proj.weight", 256, 2048, 0},
      {"self_attn.v_proj.weight", 256, 2048, 0},
      {"self_attn.o_proj.weight", 2048, 2048, 0},
      {"self_attn.q_norm.weight", 128, 0, 0},
      {"self_attn.k_norm.weight", 128, 0, 0},
      {"mlp.gate_proj.weight", 6144, 2048, 0},
      {"mlp.up_proj.weight", 6144, 2048, 0},
      {"mlp.down_proj.weight", 2048, 6144, 0},
      {0},
  };
  return qd_matches_draft_layout(layouts, name, tensor);
}

int qd_dflash_check(const char *dir, char *error, size_t size) {
  qd_dflash_info info = {0};
  if (qd_dflash_read_config(dir, &info, error, size))
    return -1;
  char path[4096];
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  int fd = open(path, O_RDONLY);
  if (fd < 0)
    return check_fail(error, size, "%s: %s", path, strerror(errno));
  struct stat st;
  uint64_t header_len = 0;
  char *text = NULL;
  int status = 0;
  if (fstat(fd, &st) || st.st_size < 16 || pread(fd, &header_len, 8, 0) != 8 || !header_len ||
      header_len > (64ull << 20) || 8 + header_len > (uint64_t)st.st_size ||
      !(text = malloc(header_len + 1)) ||
      pread(fd, text, header_len, 8) != (ssize_t)header_len)
    status = check_fail(error, size, "%s: invalid safetensors header", path);
  close(fd);
  if (status) {
    free(text);
    return status;
  }
  text[header_len] = 0;
  json_error_t je;
  json_t *hdr = json_loadb(text, header_len, 0, &je);
  free(text);
  if (!json_is_object(hdr)) {
    json_decref(hdr);
    return check_fail(error, size, "%s: invalid header JSON: %s", path, je.text);
  }
  uint64_t payload = (uint64_t)st.st_size - 8 - header_len, pred = 0, succ = 0;
  const char *key;
  json_t *val;
  json_object_foreach(hdr, key, val) {
    if (!strcmp(key, "__metadata__"))
      continue;
    const char *raw = !strncmp(key, "model.", 6) ? key + 6 : key;
    uint64_t o0, o1;
    if (qd_draft_range(key, val, payload, &o0, &o1, error, size)) {
      status = -1;
      break;
    }
    if (!qd_dflash_layout(raw, val)) {
      status = check_fail(error, size, "%s: unexpected DFlash2 shape for %s", path, key);
      break;
    }
    if (!strcmp(raw, "candidate_selector.predecessor_codebook"))
      pred = o1 - o0;
    else if (!strcmp(raw, "candidate_selector.successor_codebook"))
      succ = o1 - o0;
  }
  // Every tensor the decode graph needs (src/decode_build.c).
  static const char *const top[] = {"fc.weight", "hidden_norm.weight", "norm.weight",
                                    "candidate_selector.hidden_projection.weight"};
  static const char *const per_layer[] = {
      "input_layernorm.weight", "post_attention_layernorm.weight",
      "attention_conv.base_kernel", "attention_conv.kernel_projection.weight",
      "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
      "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
      "mlp_conv.base_kernel", "mlp_conv.kernel_projection.weight", "mlp.gate_proj.weight",
      "mlp.up_proj.weight", "mlp.down_proj.weight"};
  char name[160], prefixed[168];
  for (size_t i = 0; !status && i < sizeof top / sizeof *top + QD_DFLASH_LAYERS * (sizeof per_layer / sizeof *per_layer); ++i) {
    size_t n = sizeof top / sizeof *top;
    if (i < n)
      snprintf(name, sizeof name, "%s", top[i]);
    else
      snprintf(name, sizeof name, "layers.%zu.%s", (i - n) / (sizeof per_layer / sizeof *per_layer),
               per_layer[(i - n) % (sizeof per_layer / sizeof *per_layer)]);
    snprintf(prefixed, sizeof prefixed, "model.%s", name);
    if (!json_object_get(hdr, name) && !json_object_get(hdr, prefixed))
      status = check_fail(error, size, "%s: missing DFlash2 tensor %s", path, name);
  }
  json_decref(hdr);
  uint64_t expected = (uint64_t)info.vocab_size * QD_DFLASH_RANK * 2;
  if (!status && (pred != expected || succ != expected))
    status = check_fail(error, size, "%s: missing or wrong-sized selector codebooks", path);
  return status;
}
