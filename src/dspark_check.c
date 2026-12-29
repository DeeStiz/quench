// DSpark checks that need no GPU: mtp_config and every tensor's range and
// shape. Shared by the loader (dspark.c) and quench check.
#include "dspark.h"
#include "checkpoint.h"
#include "dspark_gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <math.h>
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

static uint32_t positive_dimension(const json_t *config, const char *key) {
  json_int_t n = json_integer_value(json_object_get(config, key));
  return n > 0 && n <= UINT32_MAX ? (uint32_t)n : 0;
}

int qd_dspark_config_supported(const qd_dspark_config *ds) {
  return ds->hidden == 0 || (ds->hidden % 64u) != 0 ||
                 ds->hidden > 4096u || !ds->inter || (ds->inter % 64u) != 0 ||
                 ds->num_layers == 0 || ds->num_layers > QD_DSPARK_MAX_LAYERS ||
                 ds->head_dim != 128u || ds->n_kv == 0 ||
                 // Dispatch parameters pack the head count in the low 16 bits.
                 !ds->n_heads || ds->n_heads > UINT16_MAX || ds->n_heads % ds->n_kv ||
                 !isfinite(ds->eps) || ds->eps <= 0 ||
                 !isfinite(ds->rope_theta) || ds->rope_theta <= 0 ||
                 ds->block_size < 2 || ds->block_size > QD_DSPARK_MAX_BLOCK ||
                 ds->rank != 256u || ds->window == 0 ||
                 ds->num_taps != QD_DSPARK_MAX_TAPS
             ? -1
             : 0;
}

int qd_dspark_decode_config(const json_t *root, qd_dspark_config *ds,
                            const qd_dspark_lm *lm, char *error, size_t esz) {
  json_t *tc = json_object_get(root, "text_config");
  json_t *mtp = json_is_object(tc) ? json_object_get(tc, "mtp_config") : NULL;
  if (!json_is_object(mtp))
    mtp = json_object_get(root, "mtp_config");
  if (!json_is_object(mtp))
    return 1; // no mtp_config -> optional absent

  const char *mh_type = json_string_value(json_object_get(mtp, "markov_head_type"));
  ds->hidden = positive_dimension(mtp, "hidden_size");
  ds->inter = positive_dimension(mtp, "intermediate_size");
  ds->num_layers = positive_dimension(mtp, "num_hidden_layers");
  ds->n_heads = positive_dimension(mtp, "num_attention_heads");
  ds->n_kv = positive_dimension(mtp, "num_key_value_heads");
  ds->head_dim = positive_dimension(mtp, "head_dim");
  ds->block_size = positive_dimension(mtp, "block_size");
  ds->rank = positive_dimension(mtp, "markov_rank");
  ds->window = positive_dimension(mtp, "sliding_window_size");
  ds->eps = (float)json_number_value(json_object_get(mtp, "rms_norm_eps"));
  ds->rope_theta = (float)json_number_value(json_object_get(mtp, "rope_theta"));
  ds->unpadded_vocab = lm->vocab;
  ds->vocab_size = json_is_object(tc)
                       ? (uint32_t)json_integer_value(json_object_get(tc, "vocab_size"))
                       : lm->vocab;

  json_t *taps = json_object_get(mtp, "target_layer_ids");
  json_t *locals = json_object_get(mtp, "local_layer_ids");
  ds->num_taps = json_is_array(taps) ? (uint32_t)json_array_size(taps) : 0;

  int bad = !mh_type || strcmp(mh_type, "rnn_hidden") ||
            ds->hidden != lm->k || qd_dspark_config_supported(ds) ||
            (locals && !json_is_array(locals));
  if (bad)
    return check_fail(error, esz, "unsupported DSpark mtp_config");

  for (uint32_t i = 0; i < ds->num_taps; ++i) {
    json_t *id = json_array_get(taps, i);
    json_int_t v = json_integer_value(id);
    // The final target state is available after the last visit.
    if (!json_is_integer(id) || v < 0 || v > lm->last_tap)
      return check_fail(error, esz, "invalid DSpark target_layer_ids[%u]", i);
    ds->tap_ids[i] = (uint32_t)v;
  }
  for (size_t i = 0; i < json_array_size(locals); ++i) {
    json_t *id = json_array_get(locals, i);
    json_int_t v = json_integer_value(id);
    if (!json_is_integer(id) || v < 0 || v >= ds->num_layers)
      return check_fail(error, esz, "invalid DSpark local_layer_ids[%zu]", i);
    ds->is_local[v] = 1;
  }
  return 0;
}

int qd_dspark_layout(const qd_dspark_config *ds, const char *name, const json_t *tensor) {
  uint32_t h = ds->hidden, r = ds->rank;
  uint32_t q = ds->n_heads * ds->head_dim, kv = ds->n_kv * ds->head_dim;
  if (!strcmp(name, "markov_head.markov_w1.weight")) {
    // The checkpoint may pad the embedding beyond the target vocabulary.
    json_t *dims = json_object_get(tensor, "shape");
    return json_array_size(dims) == 2 &&
           json_integer_value(json_array_get(dims, 0)) >= ds->unpadded_vocab &&
           json_integer_value(json_array_get(dims, 1)) == r;
  }
  const qd_draft_layout layouts[] = {
      {"fuse_weight", ds->num_layers + 1, ds->num_taps, 0},
      {"mask_embed", h, 0, 0},
      {"norm.weight", h, 0, 0},
      {"markov_head.dflare_norm.weight", h, 0, 0},
      {"markov_head.rnn_proj.weight", 3 * r, 2 * (r + h), 0},
      {"markov_head.rnn_proj.bias", 3 * r, 0, 0},
      {"markov_head.hidden_out.weight", h, r, 0},
      {"markov_head.hidden_out.bias", h, 0, 0},
      {"dflare_norm.weight", h, 0, 0},
      {"input_layernorm.weight", h, 0, 0},
      {"post_attention_layernorm.weight", h, 0, 0},
      {"self_attn.q_proj.weight", q, h, 0},
      {"self_attn.k_proj.weight", kv, h, 0},
      {"self_attn.v_proj.weight", kv, h, 0},
      {"self_attn.k_proj_ctx.weight", kv, h, 0},
      {"self_attn.v_proj_ctx.weight", kv, h, 0},
      {"self_attn.o_proj.weight", h, q, 0},
      {"self_attn.q_norm.weight", ds->head_dim, 0, 0},
      {"self_attn.k_norm.weight", ds->head_dim, 0, 0},
      {"self_attn.k_norm_ctx.weight", ds->head_dim, 0, 0},
      {"mlp.gate_proj.weight", ds->inter, h, 0},
      {"mlp.up_proj.weight", ds->inter, h, 0},
      {"mlp.down_proj.weight", h, ds->inter, 0},
      {0},
  };
  return qd_matches_draft_layout(layouts, name, tensor);
}

int qd_dspark_check(const char *directory, const qd_dspark_lm *lm, char *error, size_t size) {
  if (size)
    error[0] = 0;
  if (qd_dspark_wants_gguf(directory)) {
    qd_dspark_gguf f;
    int status = qd_dspark_gguf_open(&f, directory, lm, error, size);
    qd_dspark_gguf_close(&f);
    return status;
  }
  char path[4096];
  snprintf(path, sizeof path, "%s/mtp.safetensors", directory);
  if (access(path, R_OK) != 0)
    return 1;
  char config[4096];
  snprintf(config, sizeof config, "%s/config.json", directory);
  json_t *root = json_load_file(config, 0, NULL);
  if (!root)
    return 1;
  qd_dspark_config ds = {0};
  int status = qd_dspark_decode_config(root, &ds, lm, error, size);
  json_decref(root);
  if (status)
    return status;
  int fd = open(path, O_RDONLY);
  if (fd < 0)
    return check_fail(error, size, "%s: %s", path, strerror(errno));
  struct stat st;
  uint64_t header_len = 0;
  char *text = NULL;
  if (fstat(fd, &st) || st.st_size < 16 || pread(fd, &header_len, 8, 0) != 8 || !header_len ||
      header_len > (16ull << 20) || 8 + header_len > (uint64_t)st.st_size ||
      !(text = malloc(header_len + 1)) ||
      pread(fd, text, header_len, 8) != (ssize_t)header_len)
    status = check_fail(error, size, "%s: invalid header", path);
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
  uint64_t payload = (uint64_t)st.st_size - 8 - header_len;
  const char *key;
  json_t *val;
  json_object_foreach(hdr, key, val) {
    if (!strcmp(key, "__metadata__"))
      continue;
    uint64_t o0, o1;
    if (qd_draft_range(key, val, payload, &o0, &o1, error, size)) {
      status = -1;
      break;
    }
    if (!qd_dspark_layout(&ds, key, val)) {
      status = check_fail(error, size, "%s: unexpected DSpark shape for %s", path, key);
      break;
    }
  }
  // Every tensor qd_dspark_open looks up, and the CPU-read fuse_weight.
  static const char *const top[] = {
      "mask_embed", "norm.weight", "markov_head.dflare_norm.weight",
      "markov_head.markov_w1.weight", "markov_head.rnn_proj.weight", "markov_head.rnn_proj.bias",
      "markov_head.hidden_out.weight", "markov_head.hidden_out.bias"};
  static const char *const per_layer[] = {
      "dflare_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
      "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
      "self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight", "self_attn.o_proj.weight",
      "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.k_norm_ctx.weight",
      "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"};
  const json_t *fuse = json_object_get(hdr, "fuse_weight");
  uint64_t f0, f1;
  if (!status && (!fuse || qd_draft_range("fuse_weight", fuse, payload, &f0, &f1, NULL, 0) ||
                  f1 - f0 != (uint64_t)(ds.num_layers + 1) * ds.num_taps * 2))
    status = check_fail(error, size, "%s: invalid fuse_weight size", path);
  for (size_t i = 0; !status && i < sizeof top / sizeof *top; ++i)
    if (!json_object_get(hdr, top[i]))
      status = check_fail(error, size, "missing DSpark tensor %s", top[i]);
  for (uint32_t l = 0; !status && l < ds.num_layers; ++l)
    for (size_t i = 0; !status && i < sizeof per_layer / sizeof *per_layer; ++i) {
      char name[128];
      snprintf(name, sizeof name, "layers.%u.%s", l, per_layer[i]);
      if (!json_object_get(hdr, name))
        status = check_fail(error, size, "missing DSpark tensor %s", name);
    }
  json_decref(hdr);
  return status;
}
