// Check the exact ModelOpt export before exposing any mapped pointer.
#include "decision_internal.h"
#include "checkpoint.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int equal(json_t *o, const char *key, const char *s) {
  const char *v = json_string_value(json_object_get(o, key));
  return v && !strcmp(v, s);
}

static double number(json_t *o, const char *key) {
  return json_number_value(json_object_get(o, key));
}

static int is_decision(json_t *cfg) {
  const char *arch = json_string_value(json_array_get(json_object_get(cfg, "architectures"), 0));
  return arch && !strcmp(arch, "NemotronForDecision");
}

int decision_is_checkpoint(const char *dir) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_t *cfg = json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  int match = is_decision(cfg);
  json_decref(cfg);
  return match;
}

static int supported(json_t *cfg, json_t *meta) {
  json_t *rope = json_object_get(cfg, "rope_parameters");
  json_t *quant = json_object_get(cfg, "quantization_config");
  return is_decision(cfg) && equal(cfg, "model_type", "ministral3") &&
         json_is_false(json_object_get(cfg, "is_causal")) &&
         json_is_null(json_object_get(cfg, "sliding_window")) &&
         json_is_false(json_object_get(cfg, "attention_bias")) &&
         json_is_false(json_object_get(cfg, "mlp_bias")) &&
         equal(cfg, "hidden_act", "silu") && number(cfg, "num_hidden_layers") == LAYERS &&
         number(cfg, "hidden_size") == HIDDEN && number(cfg, "intermediate_size") == FF &&
         number(cfg, "num_attention_heads") == HIDDEN / HEAD &&
         number(cfg, "num_key_value_heads") == KV / HEAD && number(cfg, "head_dim") == HEAD &&
         number(cfg, "vocab_size") == VOCAB && number(cfg, "rms_norm_eps") == 1e-5 &&
         number(cfg, "mask_token_id") == 100 && number(cfg, "state_end_token_id") == 101 &&
         equal(rope, "rope_type", "yarn") && number(rope, "rope_theta") == 5000000 &&
         number(rope, "factor") == 16 && number(rope, "original_max_position_embeddings") == 16384 &&
         number(rope, "beta_fast") == 32 && number(rope, "beta_slow") == 1 &&
         number(rope, "mscale") == 1 && number(rope, "mscale_all_dim") == 1 &&
         equal(quant, "quant_method", "modelopt") && equal(quant, "quant_algo", "MIXED_PRECISION") &&
         number(meta, "readout_token_id") == 100 && number(meta, "state_end_token_id") == 101 &&
         equal(meta, "decision_attention_layout", "state_sees_own_question") &&
         number(meta, "max_input_tokens") >= DECISION_CONTEXT &&
         number(meta, "max_candidates_per_read") >= OPTIONS && number(meta, "max_questions") >= 512;
}

typedef struct {
  qd_checkpoint *index;
  decision *d;
  json_t *quant;
  char *error;
  size_t size;
  int used, packed;
} loader;

static const void *tensor(loader *l, const char *base, const char *suffix, int type,
                          int rows, int cols) {
  char name[192];
  snprintf(name, sizeof name, "%s.%s", base, suffix);
  for (uint32_t i = 0; i < qd_checkpoint_count(l->index); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(l->index, i);
    if (strcmp(name, t->name))
      continue;
    unsigned rank = cols ? 2 : rows ? 1 : 0;
    if (t->dtype != type || t->rank != rank || t->rows != (uint64_t)(rows ? rows : 1) ||
        t->columns != (uint64_t)cols || (type == QD_TYPE_BF16 && t->offset % 2))
      break;
    ++l->used;
    return (const uint8_t *)l->d->map + t->offset;
  }
  snprintf(l->error, l->size, "missing or incompatible tensor %s", name);
  return NULL;
}

static int scalar(loader *l, const char *name, const char *suffix, float *value) {
  const void *data = tensor(l, name, suffix, QD_TYPE_F32, 0, 0);
  if (!data)
    return -1;
  memcpy(value, data, sizeof *value);
  if (!isfinite(*value) || *value <= 0) {
    snprintf(l->error, l->size, "invalid scale %s.%s", name, suffix);
    return -1;
  }
  return 0;
}

static int bind_linear(loader *l, projection *p, int i, const char *suffix, int rows, int cols) {
  char name[128];
  snprintf(name, sizeof name, "model.layers.%d.%s_proj", i, suffix);
  json_t *q = json_object_get(l->quant, name);
  int packed = equal(q, "quant_algo", "NVFP4");
  if (packed ? number(q, "group_size") != BLOCK : !equal(q, "quant_algo", "FP8")) {
    snprintf(l->error, l->size, "unsupported quantization for %s", name);
    return -1;
  }
  p->rows = rows;
  p->cols = cols;
  p->weight = tensor(l, name, "weight", packed ? QD_TYPE_U8 : QD_TYPE_E4M3,
                     rows, packed ? cols / 2 : cols);
  if (!p->weight || scalar(l, name, "input_scale", &p->input) ||
      scalar(l, name, packed ? "weight_scale_2" : "weight_scale", &p->scale))
    return -1;
  if (packed) {
    ++l->packed;
    p->blocks = tensor(l, name, "weight_scale", QD_TYPE_E4M3, rows, cols / BLOCK);
    if (!p->blocks)
      return -1;
  }
  return 0;
}

static int bind_weights(loader *l) {
  decision *d = l->d;
  d->embedding = tensor(l, "model.embed_tokens", "weight", QD_TYPE_BF16, VOCAB, HIDDEN);
  d->head = tensor(l, "lm_head", "weight", QD_TYPE_BF16, VOCAB, HIDDEN);
  d->norm = tensor(l, "model.norm", "weight", QD_TYPE_BF16, HIDDEN, 0);
  if (!d->embedding || !d->head || !d->norm)
    return -1;
  for (int i = 0; i < LAYERS; i++) {
    decision_layer *a = &d->layers[i];
    char name[64];
    snprintf(name, sizeof name, "model.layers.%d", i);
    a->pre = tensor(l, name, "input_layernorm.weight", QD_TYPE_BF16, HIDDEN, 0);
    a->post = tensor(l, name, "post_attention_layernorm.weight", QD_TYPE_BF16, HIDDEN, 0);
    if (!a->pre || !a->post ||
        bind_linear(l, &a->q, i, "self_attn.q", HIDDEN, HIDDEN) ||
        bind_linear(l, &a->k, i, "self_attn.k", KV, HIDDEN) ||
        bind_linear(l, &a->v, i, "self_attn.v", KV, HIDDEN) ||
        bind_linear(l, &a->o, i, "self_attn.o", HIDDEN, HIDDEN) ||
        bind_linear(l, &a->gate, i, "mlp.gate", FF, HIDDEN) ||
        bind_linear(l, &a->up, i, "mlp.up", FF, HIDDEN) ||
        bind_linear(l, &a->down, i, "mlp.down", HIDDEN, FF))
      return -1;
  }
  if (l->packed != 139 || (uint32_t)l->used != qd_checkpoint_count(l->index)) {
    snprintf(l->error, l->size, "unexpected Decision projection mix or extra tensors");
    return -1;
  }
  return 0;
}

static int check_labels(decision *d, json_t *meta) {
  const char *kinds[] = {"noul", "choice", "score"};
  if (qt_vocab(d->tok) != VOCAB || qt_special(d->tok, "<SPECIAL_100>") != 100 ||
      qt_special(d->tok, "<SPECIAL_101>") != 101)
    return -1;
  for (int kind = 0; kind < 3; ++kind) {
    json_t *labels = json_object_get(d->labels, kinds[kind]);
    if (json_array_size(labels) != (kind ? OPTIONS : 2) ||
        number(json_object_get(meta, "temperature"), kinds[kind]) != 1)
      return -1;
    size_t i;
    json_t *code;
    json_array_foreach(labels, i, code) {
      qt_ids ids = {0};
      if (!json_is_string(code) ||
          qt_encode(d->tok, json_string_value(code), json_string_length(code), 0, &ids) ||
          ids.count != 1 || ids.ids[0] < 1000 || ids.ids[0] >= VOCAB) {
        qt_ids_free(&ids);
        return -1;
      }
      d->codes[kind][i] = ids.ids[0];
      qt_ids_free(&ids);
      for (size_t j = 0; j < i; ++j)
        if (d->codes[kind][i] == d->codes[kind][j])
          return -1;
    }
  }
  return 0;
}

decision *decision_open(const char *dir, char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_t *cfg = json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  snprintf(path, sizeof path, "%s/decision.json", dir);
  json_t *meta = json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  decision *d = calloc(1, sizeof *d);
  if (d)
    d->fd = -1;
  qd_checkpoint *index = NULL;
  if (!d || !supported(cfg, meta)) {
    snprintf(error, size, "expected Nemotron Decision 8B NVFP4 config.json and decision.json");
    goto fail;
  }
  index = qd_checkpoint_open(dir, error, size);
  if (!index)
    goto fail;
  if (qd_checkpoint_shards(index) != 1 ||
      strcmp(qd_checkpoint_shard(index, 0), "model.safetensors")) {
    snprintf(error, size, "expected a single model.safetensors");
    goto fail;
  }
  d->bytes = qd_checkpoint_disk_bytes(index);
  int fd = openat(qd_checkpoint_directory(index), "model.safetensors", O_RDONLY);
  struct stat st;
  if (fd >= 0 && !fstat(fd, &st) && (size_t)st.st_size == d->bytes)
    d->map = mmap(NULL, d->bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  d->fd = fd;
  if (!d->map || d->map == MAP_FAILED) {
    snprintf(error, size, "cannot map Decision weights");
    goto fail;
  }
  json_t *quant = json_object_get(json_object_get(cfg, "quantization_config"), "quantized_layers");
  loader l = {index, d, quant, error, size, 0, 0};
  if (bind_weights(&l))
    goto fail;
  d->tok = qt_open(dir, error, size);
  if (!d->tok)
    goto fail;
  d->labels = json_incref(json_object_get(meta, "labels"));
  if (check_labels(d, meta)) {
    snprintf(error, size, "incompatible Decision tokenizer or label table");
    goto fail;
  }
  for (int i = 0; i < 128; ++i) {
    int exponent = i >> 3, mantissa = i & 7;
    float v = exponent ? ldexpf(8 + mantissa, exponent - 10) : ldexpf(mantissa, -9);
    d->fp8[i] = i == 127 ? NAN : v;
    d->fp8[i + 128] = -d->fp8[i];
  }
  goto done;
fail:
  decision_close(d);
  d = NULL;
done:
  qd_checkpoint_close(index);
  json_decref(cfg);
  json_decref(meta);
  return d;
}

void decision_close(decision *d) {
  if (!d)
    return;
  decision_metal_unload(d);
  if (d->fd >= 0)
    close(d->fd);
  if (d->map && d->map != MAP_FAILED)
    munmap(d->map, d->bytes);
  qt_free(d->tok);
  json_decref(d->labels);
  free(d);
}
