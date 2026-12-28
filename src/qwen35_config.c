// Qwen3.5 config.json, ACE and Sabi loop sidecars, and checkpoint manifest
// check. CPU only: no Metal, no tensor payloads (see qwen35.h).
#include "affine_format.h"
#include "checkpoint.h"
#include "expert_layer.h"
#include "exl3.h"
#include "gguf_model.h"
#include "qwen35.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// 0 found, 1 absent (optional), -1 invalid or absent (required).
static int get_u32(json_t *o, const char *key, uint32_t *out, int required,
                   char *error, size_t size) {
  json_t *v = json_object_get(o, key);
  if (!v || json_is_null(v))
    return required ? fail(error, size, "config.json: missing %s", key) : 1;
  if (!json_is_integer(v) || json_integer_value(v) < 0 ||
      json_integer_value(v) > (json_int_t)UINT32_MAX)
    return fail(error, size, "config.json: %s is not a nonnegative integer",
                key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

// The MLX quantization block of config.json, or NULL.
static const json_t *quantization_of(const json_t *root) {
  const json_t *q = json_object_get(root, "quantization");
  if (!q)
    q = json_object_get(root, "quantization_config");
  return json_is_null(q) ? NULL : q;
}

int q35_exl3_keep(const char *name) {
  return !strstr(name, ".mtp.");
}

// The recurrence reads A_log in F32. Other vectors and the convolution
// use BF16. The two per-channel EXL3 factors stay F16.
int q35_exl3_convert(const char *name, uint32_t rank, uint32_t dtype) {
  if (dtype != QD_TYPE_F16 && dtype != QD_TYPE_F32)
    return 0;
  const char *field = strrchr(name, '.');
  return field && ((rank == 1 && !strcmp(field, ".dt_bias")) ||
                   ((rank == 1 || rank == 3) && !strcmp(field, ".weight")));
}

// One setting for the whole file, or per-module settings.
static int is_mixed(const json_t *quantization) {
  const char *name;
  json_t *entry;
  json_object_foreach((json_t *)quantization, name, entry) {
    if (json_is_object(entry))
      return 1;
  }
  return 0;
}

// The format of a packed matrix. A file with one 4 or 8-bit setting may also
// have groups of 32 or 128.
static int format_of(const json_t *quantization, const char *module,
                     qd_affine *out, char *error, size_t size) {
  uint32_t bits = 4, group = 64;
  const json_t *mode = json_object_get(quantization, "mode");
  if (!is_mixed(quantization) &&
      (!mode || (json_is_string(mode) &&
                 !strcmp(json_string_value(mode), "affine"))) &&
      get_u32((json_t *)quantization, "bits", &bits, 0, error, size) >= 0 &&
      get_u32((json_t *)quantization, "group_size", &group, 0, error, size) >= 0 &&
      (bits == 4 || bits == 8) && (group == 32 || group == 128)) {
    *out = (qd_affine){.bits = (uint8_t)bits, .group = (uint16_t)group};
    return 0;
  }
  if (qd_affine_parse(quantization, module, NULL, out, error, size))
    return -1;
  if (out->lut)
    return fail(error, size, "%s uses lut4; this adapter reads MLX affine codes", module);
  return 0;
}

// Match the checkpoint reader's file precedence even when a folder holds
// both exports. A config.json setting alone cannot opt an MLX file into GGML.
static int gguf_source(const char *directory) {
  char path[4096], file[NAME_MAX + 1], why[1];
  struct stat info;
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", directory);
  if (!stat(path, &info))
    return 0;
  snprintf(path, sizeof path, "%s/model.safetensors", directory);
  return stat(path, &info) && qd_gguf_find(directory, file, why, sizeof why);
}

// A normalized top-k softmax router and one gated shared expert in every layer.
static int check_moe(const q35_config *c, json_t *tc, const json_t *quant,
                     char *error, size_t size) {
  uint32_t step = 1;
  if (get_u32(tc, "decoder_sparse_step", &step, 0, error, size) < 0)
    return -1;
  json_t *dense = json_object_get(tc, "mlp_only_layers");
  json_t *norm = json_object_get(tc, "norm_topk_prob");
  json_t *act = json_object_get(tc, "hidden_act");
  if (step != 1 || (dense && (!json_is_array(dense) || json_array_size(dense))) ||
      (norm && !json_is_true(norm)) ||
      (act && (!json_is_string(act) || strcmp(json_string_value(act), "silu"))))
    return fail(error, size, "Qwen3.5 MoE requires normalized top-k and SiLU experts in every layer");
  if (!c->experts || c->experts > QD_EXPERTS_MAX || c->experts % 64 ||
      !c->top_k || c->top_k > c->experts || c->top_k > QD_EXPERTS_TOP_MAX ||
      !c->hidden || c->hidden % 64 || !c->inter || c->inter % 64 ||
      !c->moe_inter || c->moe_inter % 64 ||
      (uint64_t)c->moe_inter * c->hidden > UINT32_MAX / c->experts ||
      (uint64_t)c->inter * c->hidden > UINT32_MAX ||
      c->inter > UINT32_MAX / QD_MAX_CHUNK) // SwiGLU takes rows * shared width as uint32_t.
    return fail(error, size, "unsupported Qwen3.5 MoE shape (hidden %u, experts %u, top %u, "
                "routed %u, shared %u)", c->hidden, c->experts, c->top_k, c->moe_inter, c->inter);
  if (c->exl3) {
    if (c->hidden != 2048 || c->experts != 256 || c->top_k != 8 ||
        c->moe_inter != 512 || c->inter != 512)
      return fail(error, size, "Qwen3.5 MoE EXL3 requires 8 of 256 experts, routed and shared "
                               "widths 512, hidden 2048");
    return 0;
  }
  // GGUF uses 8-bit affine only for converted narrow matrices. Its
  // expert banks are checked per tensor against their GGML block sizes.
  if (c->gguf) {
    json_t *gate = json_object_get(tc, "expert_gating_func");
    json_t *scale = json_object_get(tc, "routed_scaling_factor");
    json_t *shared = json_object_get(tc, "n_shared_experts");
    if ((gate && json_integer_value(gate) != 1) || (scale && json_number_value(scale) != 1.0) ||
        (shared && json_integer_value(shared) != 1))
      return fail(error, size, "Qwen3.5 MoE requires a unit-scale softmax router and one shared expert");
    return 0;
  }
  if (!quant || c->quant_group != 64 ||
      (!c->qwen3_next && json_integer_value(json_object_get(quant, "bits")) != 4))
    return fail(error, size, "Qwen3.5 MoE requires 4-bit MLX affine weights in groups of 64");
  return 0;
}

int q35_config_load(const char *directory, q35_config *c, char *error,
                    size_t error_size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = qd_load_model_json(path, 0, &je);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, error_size, "cannot read %s: %s", path, je.text);
  }
  json_t *tc = json_object_get(root, "text_config");
  if (!json_is_object(tc))
    tc = root;
  int st = 0;
  const char *mt = json_string_value(json_object_get(root, "model_type"));
  const char *tmt = json_string_value(json_object_get(tc, "model_type"));
  int qnext = mt && !strcmp(mt, "qwen3_next");
  int moe = qnext || (mt && (!strcmp(mt, "qwen3_5_moe") || !strcmp(mt, "qwen3_5_moe_text")));
  if (qnext) {
    c->qwen3_next = 1;
  } else if (moe || (tmt && !strcmp(tmt, "qwen3_5_moe_text"))) {
    if (!moe || !tmt || strcmp(tmt, "qwen3_5_moe_text"))
      st = fail(error, error_size, "%s: inconsistent Qwen3.5 MoE model_type", path);
  } else if (!((mt && (!strcmp(mt, "qwen3_5") || !strcmp(mt, "qwen3_5_text"))) ||
               (tmt && !strcmp(tmt, "qwen3_5_text"))))
    st = fail(error, error_size, "%s: model_type is not qwen3_5", path);

  const json_t *quant = quantization_of(root);
  c->exl3 = qd_exl3_config(root);
  c->gguf = !c->exl3 && gguf_source(directory);
  if (!st && quant && !c->exl3) {
    // All packed matrices of a file have the same group size. With per-module
    // settings that is 64, and q35_manifest_check reads each matrix's own.
    qd_affine f = {.group = 64};
    if (!json_is_object(quant) || !is_mixed(quant))
      st = format_of(quant, "the model", &f, error, error_size);
    c->quant_group = f.group;
  }

#define U32(key, field)                                                        \
  if (!st && get_u32(tc, key, &c->field, 1, error, error_size))                \
  st = -1
  U32("hidden_size", hidden);
  U32("num_hidden_layers", layers);
  U32("vocab_size", vocab);
  if (moe) {
    U32("shared_expert_intermediate_size", inter);
    U32("moe_intermediate_size", moe_inter);
    U32("num_experts", experts);
    U32("num_experts_per_tok", top_k);
    if (!st)
      st = check_moe(c, tc, quant, error, error_size);
  } else {
    U32("intermediate_size", inter);
    if (!st && get_u32(tc, "num_experts", &c->experts, 0, error, error_size) < 0)
      st = -1;
    if (!st && c->experts)
      st = fail(error, error_size, "config.json: num_experts requires a Qwen3.5 MoE model_type");
  }
  U32("num_attention_heads", n_heads);
  U32("num_key_value_heads", n_kv);
  U32("linear_num_key_heads", k_heads);
  U32("linear_num_value_heads", v_heads);
  U32("linear_key_head_dim", k_dim);
  U32("linear_value_head_dim", v_dim);
  U32("linear_conv_kernel_dim", conv_kernel);
#undef U32
  if (!st) {
    int r = get_u32(tc, "head_dim", &c->head_dim, 0, error, error_size);
    if (r < 0)
      st = -1;
    else if (r == 1)
      c->head_dim = c->n_heads ? c->hidden / c->n_heads : 0;
  }
  json_t *eps = json_object_get(tc, "rms_norm_eps");
  c->eps = json_is_number(eps) ? (float)json_number_value(eps) : 1e-6f;

  // mlx_lm TextModelArgs: rope_parameters (default type, theta 100000,
  // partial factor 0.25 when absent) decides the rotary embedding; the
  // multimodal sections reduce to one standard rotation for text positions.
  double theta = 100000.0, factor = 0.25;
  json_t *rp = json_object_get(tc, "rope_parameters");
  if (!st && json_is_object(rp)) {
    const char *type = json_string_value(json_object_get(rp, "type"));
    if (!type)
      type = json_string_value(json_object_get(rp, "rope_type"));
    if (type && strcmp(type, "default"))
      st = fail(error, error_size, "config.json: rope type %s is not supported",
                type);
    json_t *v = json_object_get(rp, "rope_theta");
    if (json_is_number(v))
      theta = json_number_value(v);
    v = json_object_get(rp, "partial_rotary_factor");
    if (json_is_number(v))
      factor = json_number_value(v);
  } else if (!st && c->qwen3_next) {
    json_t *v = json_object_get(tc, "rope_theta");
    if (json_is_number(v))
      theta = json_number_value(v);
    v = json_object_get(tc, "partial_rotary_factor");
    if (json_is_number(v))
      factor = json_number_value(v);
  } else if (!st) {
    json_t *v = json_object_get(tc, "rope_theta");
    if (json_is_number(v) && json_number_value(v) != theta)
      st = fail(error, error_size,
                "config.json: rope_theta without rope_parameters (mlx_lm "
                "would ignore it)");
  }
  c->rope_theta = (float)theta;
  c->rot_dims = (uint32_t)(c->head_dim * factor);

  // Not a setting of the original: src/gguf_qwen35.c writes it.
  const char *order = json_string_value(json_object_get(tc, "linear_value_head_order"));
  c->tiled_heads = order && !strcmp(order, "tiled");
  if (!st && order && !c->tiled_heads)
    st = fail(error, error_size, "config.json: linear_value_head_order %s is not supported", order);

  json_t *gate = json_object_get(tc, "attn_output_gate");
  if (!st && gate && json_is_false(gate))
    st = fail(error, error_size, "config.json: attention without output gate");
  if (!st && json_is_true(json_object_get(tc, "attention_bias")))
    st = fail(error, error_size, "config.json: attention_bias is not supported");
  json_t *tied = json_object_get(tc, "tie_word_embeddings");
  if (!tied)
    tied = json_object_get(root, "tie_word_embeddings");
  c->tied = json_is_true(tied);

  json_t *eos = json_object_get(tc, "eos_token_id");
  if (!eos || json_is_null(eos))
    eos = json_object_get(root, "eos_token_id");
  if (json_is_integer(eos)) {
    c->eos[c->eos_count++] = (uint32_t)json_integer_value(eos);
  } else if (json_is_array(eos)) {
    for (size_t i = 0; i < json_array_size(eos) && c->eos_count < Q35_MAX_EOS;
         ++i)
      if (json_is_integer(json_array_get(eos, i)))
        c->eos[c->eos_count++] =
            (uint32_t)json_integer_value(json_array_get(eos, i));
  }

  // Layer kinds as mlx_lm decides them ((i + 1) % interval); layer_types,
  // when given, must agree.
  uint32_t interval = 4;
  if (!st && get_u32(tc, "full_attention_interval", &interval, 0, error,
                     error_size) < 0)
    st = -1;
  if (!st && (!interval || !c->layers || c->layers > Q35_MAX_LAYERS))
    st = fail(error, error_size, "config.json: %u layers, interval %u",
              c->layers, interval);
  json_t *types = json_object_get(tc, "layer_types");
  for (uint32_t i = 0; !st && i < c->layers; ++i) {
    c->kind[i] = (i + 1) % interval ? 'L' : 'A';
    if (json_is_array(types)) {
      const char *s = json_string_value(json_array_get(types, i));
      char want = !s ? 0
                  : !strcmp(s, "linear_attention") ? 'L'
                  : !strcmp(s, "full_attention")   ? 'A'
                                                   : 0;
      if (json_array_size(types) != c->layers || want != c->kind[i])
        st = fail(error, error_size,
                  "config.json: layer_types disagrees with "
                  "full_attention_interval %u at layer %u",
                  interval, i);
    }
    c->n_linear += c->kind[i] == 'L';
    c->n_attn += c->kind[i] == 'A';
  }
  json_decref(root);
  if (st)
    return -1;

  // What the kernels assume (src/layer_ops.metal).
  if (!c->n_kv || c->n_heads % c->n_kv || c->head_dim % 32 ||
      c->head_dim > 256 || c->rot_dims % 2 || c->rot_dims > c->head_dim ||
      !c->rot_dims)
    return fail(error, error_size,
                "unsupported attention shape (%u heads, %u KV heads, head_dim "
                "%u, rotary %u)",
                c->n_heads, c->n_kv, c->head_dim, c->rot_dims);
  if (!c->k_heads || c->v_heads % c->k_heads || c->k_dim % 32 ||
      c->k_dim > 256 || !c->v_dim || c->v_dim % 4 || c->v_dim > 1024 || !c->conv_kernel ||
      c->conv_kernel > 8)
    return fail(error, error_size,
                "unsupported GatedDeltaNet shape (%u key heads of %u, %u value "
                "heads of %u, conv %u)",
                c->k_heads, c->k_dim, c->v_heads, c->v_dim, c->conv_kernel);
  if (c->hidden % 8 || c->inter % 8 || q35_value_dim(c) % 8 ||
      (c->n_heads * c->head_dim) % 8)
    return fail(error, error_size, "unsupported widths (hidden %u, MLP %u)",
                c->hidden, c->inter);
  if (!c->vocab)
    return fail(error, error_size, "config.json: no vocabulary");
  return 0;
}

// ---- Loop sidecar ----------------------------------------------------------

static int count_rows(void *context, const char *name, const char *dtype,
                      uint32_t dims, const uint64_t *shape, uint64_t offset,
                      uint64_t bytes) {
  (void)dtype, (void)offset, (void)bytes;
  if (!strcmp(name, "initial_state") && dims == 2)
    *(uint64_t *)context = shape[0];
  return 0;
}

// Sabi-Noema 1.5 stores 64 layers. A second pass through layers 16..47
// routes before each four-layer block and once before the final 16 layers.
// Pin the trained schedule: changing its depth or source set changes logits.
static int load_loopres(const char *directory, uint32_t depth, q35_loop *l,
                        char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/loopres_adapter/adapter_config.json", directory);
  json_t *root = json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  static const char contract[] =
      "{\"mixer_type\":\"loopres\",\"loop_start\":16,\"loop_end\":48,"
      "\"state_policy\":\"A_FULL\",\"kv_policy\":\"a_full\",\"num_loops\":2,"
      "\"max_loops\":3,\"loopres_granularity\":\"superblock\",\"loopres_window\":2,"
      "\"loopres_num_heads\":8,\"loopres_query_rank\":128,\"loopres_exit_attn\":true,"
      "\"loopres_include_prelude\":true,\"lora_rank\":0,\"gate_lora_rank\":0,"
      "\"coda_lora_rank\":0,\"per_pass_lora\":false}";
  json_t *spec = json_loads(contract, 0, NULL);
  int ok = json_is_object(root) && spec && (!depth || depth == 2);
  const char *key;
  json_t *value;
  json_object_foreach(spec, key, value) {
    if (!json_equal(json_object_get(root, key), value))
      ok = 0;
  }
  json_decref(spec);
  json_decref(root);
  if (!ok)
    return fail(error, size, "expected Sabi LoopRes depth 2 configuration in %s", path);
  *l = (q35_loop){.present = 1, .loopres = 1, .layout = {16, 32, 16},
                  .depth = 2, .default_depth = 2};
  return 0;
}

int q35_loop_load(const char *directory, uint32_t depth, q35_loop *l,
                  char *error, size_t error_size) {
  memset(l, 0, sizeof *l);
  char path[4096];
  struct stat info;
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *config = qd_load_model_json(path, 0, NULL);
  int required = json_object_get(config, "quench_loopres") != NULL;
  json_decref(config);
  snprintf(path, sizeof path, "%s/loopres_adapter", directory);
  int routed = !lstat(path, &info) || errno != ENOENT || required;
  snprintf(path, sizeof path, "%s/loop/config.json", directory);
  if (routed) {
    if (!stat(path, &info))
      return fail(error, error_size, "conflicting ACE and LoopRes sidecars");
    return load_loopres(directory, depth, l, error, error_size);
  }
  if (stat(path, &info))
    return depth > 1 ? fail(error, error_size,
                            "loop depth %u needs %s", depth, path)
                     : 0;
  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, error_size, "cannot read %s: %s", path, je.text);
  }
  int st = 0;
  json_t *layout = json_object_get(root, "layout");
  if (!json_is_array(layout) || json_array_size(layout) != 3)
    st = fail(error, error_size, "%s: layout must be three counts", path);
  for (size_t i = 0; !st && i < 3; ++i) {
    json_t *v = json_array_get(layout, i);
    if (!json_is_integer(v) || json_integer_value(v) <= 0 ||
        json_integer_value(v) > Q35_MAX_LAYERS)
      st = fail(error, error_size, "%s: invalid layout", path);
    else
      l->layout[i] = (uint32_t)json_integer_value(v);
  }
  if (!st && get_u32(root, "depth", &l->default_depth, 1, error, error_size))
    st = -1;
  const char *inj = json_string_value(json_object_get(root, "injection"));
  l->ortho = inj && !strcmp(inj, "orthoinj");
  if (!st && l->ortho) {
    json_t *e = json_object_get(root, "ortho_eps");
    double v = json_is_number(e) ? json_number_value(e) : NAN;
    if (!isfinite(v) || v <= 0)
      st = fail(error, error_size, "%s: ortho_eps must be positive", path);
    l->eps = (float)v;
  }
  json_decref(root);
  if (st)
    return -1;
  l->depth = depth ? depth : l->default_depth;
  if (l->depth < 1 || l->depth > 3)
    return fail(error, error_size, "loop depth %u (1 to 3 allowed)", l->depth);
  l->present = 1;
  snprintf(path, sizeof path, "%s/loop/initial_state.safetensors", directory);
  uint64_t rows = 0;
  if (!stat(path, &info) &&
      q35_read_header(path, count_rows, &rows, error, error_size))
    return -1;
  l->initial_rows = rows > UINT32_MAX ? UINT32_MAX : (uint32_t)rows;
  return 0;
}

uint32_t q35_visits(const q35_config *c, const q35_loop *l, uint16_t *visits) {
  uint32_t n = 0;
  if (!l || !l->present) {
    for (uint32_t i = 0; i < c->layers; ++i)
      visits[n++] = (uint16_t)i;
    return n;
  }
  uint32_t a = l->layout[0], b = l->layout[1];
  for (uint32_t i = 0; i < a; ++i)
    visits[n++] = (uint16_t)i;
  for (uint32_t d = 0; d < l->depth; ++d)
    for (uint32_t i = a; i < a + b; ++i)
      visits[n++] = (uint16_t)i;
  for (uint32_t i = a + b; i < c->layers; ++i)
    visits[n++] = (uint16_t)i;
  return n;
}

uint32_t q35_core_entry(const q35_loop *l, uint32_t v) {
  if (!l || !l->present || v >= l->depth)
    return UINT32_MAX;
  return l->layout[0] + v * l->layout[1];
}

// ---- Safetensors headers ---------------------------------------------------

static int read_all(int fd, void *buffer, size_t size) {
  char *p = buffer;
  while (size) {
    ssize_t n = read(fd, p, size);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    size -= (size_t)n;
    p += n;
  }
  return 0;
}

static uint64_t dtype_size(const char *dtype) {
  if (!strcmp(dtype, "U8") || !strcmp(dtype, "I8") || !strcmp(dtype, "BOOL"))
    return 1;
  if (!strcmp(dtype, "BF16") || !strcmp(dtype, "F16") || !strcmp(dtype, "I16"))
    return 2;
  if (!strcmp(dtype, "F32") || !strcmp(dtype, "U32") || !strcmp(dtype, "I32"))
    return 4;
  if (!strcmp(dtype, "F64") || !strcmp(dtype, "I64") || !strcmp(dtype, "U64"))
    return 8;
  return 0;
}

int q35_read_header(const char *path, q35_header_visit visit, void *context,
                    char *error, size_t error_size) {
  int fd = open(path, O_RDONLY);
  if (fd < 0)
    return fail(error, error_size, "%s: %s", path, strerror(errno));
  struct stat info;
  unsigned char prefix[8];
  if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size < 8 ||
      read_all(fd, prefix, 8)) {
    close(fd);
    return fail(error, error_size, "%s: not a safetensors file", path);
  }
  uint64_t n = 0;
  for (unsigned i = 0; i < 8; ++i)
    n |= (uint64_t)prefix[i] << (8 * i);
  uint64_t size = (uint64_t)info.st_size;
  if (!n || n > 100000000 || n > size - 8) {
    close(fd);
    return fail(error, error_size, "%s: invalid header length", path);
  }
  char *bytes = malloc((size_t)n);
  if (!bytes || read_all(fd, bytes, (size_t)n)) {
    free(bytes);
    close(fd);
    return fail(error, error_size, "%s: cannot read header", path);
  }
  close(fd);
  json_error_t je;
  json_t *h = json_loadb(bytes, (size_t)n, JSON_REJECT_DUPLICATES, &je);
  free(bytes);
  if (!json_is_object(h)) {
    json_decref(h);
    return fail(error, error_size, "%s: %s", path, je.text);
  }
  uint64_t base = 8 + n, payload = size - base;
  int st = 0;
  const char *key;
  json_t *t;
  json_object_foreach(h, key, t) {
    if (st)
      break;
    if (!strcmp(key, "__metadata__"))
      continue;
    const char *dtype = json_string_value(json_object_get(t, "dtype"));
    json_t *shape = json_object_get(t, "shape");
    json_t *range = json_object_get(t, "data_offsets");
    uint64_t width = dtype ? dtype_size(dtype) : 0;
    if (!width || !json_is_array(shape) || json_array_size(shape) > Q35_MAX_DIMS ||
        !json_is_array(range) || json_array_size(range) != 2) {
      st = fail(error, error_size, "%s: %s: unsupported entry", path, key);
      break;
    }
    uint64_t dims[Q35_MAX_DIMS] = {0}, count = 1;
    uint32_t nd = (uint32_t)json_array_size(shape);
    for (uint32_t i = 0; i < nd && !st; ++i) {
      json_t *d = json_array_get(shape, i);
      if (!json_is_integer(d) || json_integer_value(d) < 0 ||
          ckd_mul(&count, count, (uint64_t)json_integer_value(d)))
        st = fail(error, error_size, "%s: %s: invalid shape", path, key);
      else
        dims[i] = (uint64_t)json_integer_value(d);
    }
    json_t *b0 = json_array_get(range, 0), *b1 = json_array_get(range, 1);
    if (!st && (count > UINT64_MAX / width || !json_is_integer(b0) || !json_is_integer(b1) ||
                json_integer_value(b0) < 0 ||
                json_integer_value(b1) < json_integer_value(b0) ||
                (uint64_t)json_integer_value(b1) > payload ||
                (uint64_t)(json_integer_value(b1) - json_integer_value(b0)) !=
                    count * width))
      st = fail(error, error_size, "%s: %s: payload range disagrees with shape",
                path, key);
    if (!st)
      st = visit(context, key, dtype, nd, dims,
                 base + (uint64_t)json_integer_value(b0), count * width);
  }
  json_decref(h);
  return st;
}

// ---- Manifest --------------------------------------------------------------

typedef struct {
  q35_manifest *m;
  uint32_t file;
  char *error;
  size_t size;
} collect;

static int add_tensor(void *context, const char *name, const char *dtype,
                      uint32_t dims, const uint64_t *shape, uint64_t offset,
                      uint64_t bytes) {
  collect *x = context;
  q35_manifest *m = x->m;
  if (strlen(name) >= sizeof m->tensors[0].name)
    return fail(x->error, x->size, "tensor name too long: %s", name);
  q35_tensor *grown = realloc(m->tensors, (m->count + 1) * sizeof *grown);
  if (!grown)
    return fail(x->error, x->size, "out of memory");
  m->tensors = grown;
  q35_tensor *t = &m->tensors[m->count++];
  memset(t, 0, sizeof *t);
  snprintf(t->name, sizeof t->name, "%s", name);
  snprintf(t->dtype, sizeof t->dtype, "%s", dtype);
  t->file = x->file;
  t->offset = offset;
  t->bytes = bytes;
  t->dims = dims;
  for (uint32_t i = 0; i < dims; ++i) {
    if (shape[i] > UINT32_MAX)
      return fail(x->error, x->size, "%s: dimension too large", name);
    t->shape[i] = (uint32_t)shape[i];
  }
  return 0;
}

static int read_file(q35_manifest *m, const char *directory, const char *name,
                     char *error, size_t size) {
  if (m->file_count == Q35_MAX_FILES)
    return fail(error, size, "too many safetensors files");
  snprintf(m->files[m->file_count], sizeof m->files[0], "%s", name);
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", directory, name);
  collect x = {m, m->file_count++, error, size};
  return q35_read_header(path, add_tensor, &x, error, size);
}

// The shared checkpoint index retains the first two dimensions. Recover
// the last dimension of each bank from whole GGML blocks per output row.
static int read_checkpoint(q35_manifest *m, const char *directory, char *error, size_t size) {
  if (!(m->checkpoint = qd_checkpoint_open(directory, error, size)) ||
      qd_checkpoint_runnable(m->checkpoint, error, size))
    return -1;
  m->file_count = qd_checkpoint_shards(m->checkpoint);
  if (m->file_count > Q35_MAX_FILES)
    return fail(error, size, "too many checkpoint files");
  for (uint32_t i = 0; i < m->file_count; ++i)
    snprintf(m->files[i], sizeof m->files[0], "%s", qd_checkpoint_shard(m->checkpoint, i));
  for (uint32_t i = 0; i < qd_checkpoint_count(m->checkpoint); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(m->checkpoint, i);
    const int packed = t->dtype >= QD_TYPE_GGML;
    const char *dtype = packed                       ? qg_type_name(t->dtype - (uint32_t)QD_TYPE_GGML)
                        : t->dtype == QD_TYPE_BF16 ? "BF16"
                        : t->dtype == QD_TYPE_U32  ? "U32"
                        : t->dtype == QD_TYPE_F16  ? "F16"
                        : t->dtype == QD_TYPE_F32  ? "F32"
                        : t->dtype == QD_TYPE_I16  ? "I16"
                        : t->dtype == QD_TYPE_I32  ? "I32"
                                                   : "other";
    uint64_t shape[Q35_MAX_DIMS] = {t->rows, t->columns};
    if (t->rank == 3 && t->rows && t->columns) {
      uint64_t row = t->bytes / t->rows / t->columns;
      if (packed) {
        uint64_t block, bytes;
        if (!t->in_place || t->stored || t->bytes > UINT32_MAX ||
            qg_type_geometry(t->dtype - (uint32_t)QD_TYPE_GGML, &block, &bytes) ||
            t->bytes % t->rows || (t->bytes / t->rows) % t->columns || row % bytes ||
            ckd_mul(&shape[2], row / bytes, block))
          return fail(error, size, "%s: invalid packed GGUF expert bank", t->name);
      } else
        shape[2] = row / (t->dtype == QD_TYPE_F32 ? 4u : 2u);
    }
    collect x = {m, t->shard, error, size};
    if (t->rank > Q35_MAX_DIMS)
      return fail(error, size, "%s: unexpected shape", t->name);
    if (add_tensor(&x, t->name, dtype, t->rank, shape, t->offset, t->bytes))
      return -1;
    m->tensors[m->count - 1].bits = packed ? t->dtype : 0;
  }
  return 0;
}

void q35_manifest_free(q35_manifest *m) {
  if (m) {
    qd_checkpoint_close(m->checkpoint);
    m->checkpoint = NULL;
    free(m->tensors);
    m->tensors = NULL;
    m->count = 0;
  }
}

static q35_tensor *find(const q35_manifest *m, const char *name) {
  for (uint32_t i = 0; i < m->count; ++i)
    if (!strcmp(m->tensors[i].name, name))
      return &m->tensors[i];
  return NULL;
}

const q35_tensor *q35_manifest_find(const q35_manifest *m, const char *name) {
  return find(m, name);
}

typedef struct {
  q35_manifest *m;
  const json_t *quantization; // NULL in an unquantized file
  char *error;
  size_t size;
  int moe, qwen3_next;
  int exl3, trellis;
  uint32_t gate_type, gate_group;
} checker;

// EXL3 replaces a logical .weight with several tensors. Claim exactly
// those validated by the shared reader so unknown siblings still fail.
static int exl3_matrix(checker *k, char *name, uint32_t experts, uint32_t n, uint32_t K) {
  size_t base = strlen(name) - strlen(".weight");
  name[base] = 0;
  uint32_t expected = 0, used = 0;
  if (experts ? qd_exl3_check_bank(k->m->checkpoint, name, experts, K, n, &expected,
                                   k->error, k->size)
              : qd_exl3_check_matrix(k->m->checkpoint, name, K, n,
                                     strstr(name, "embed_tokens") != NULL,
                                     &expected, k->error, k->size))
    return -1;
  for (uint32_t i = 0; i < k->m->count; ++i) {
    q35_tensor *t = &k->m->tensors[i];
    if (strncmp(t->name, name, base) || t->name[base] != '.')
      continue;
    if (t->role++)
      return fail(k->error, k->size, "%s bound twice", t->name);
    k->trellis |= !strcmp(t->name + base, ".trellis");
    ++used;
    ++k->m->bound;
    k->m->bound_bytes += t->bytes;
  }
  if (used != expected)
    return fail(k->error, k->size, "%s: unexpected EXL3 tensor", name);
  return 0;
}

// Bind the logical BF16 shape, including packed affine matrices.
static int expect(checker *k, uint32_t dims, uint32_t d0, uint32_t d1,
                  uint32_t d2, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  if (k->exl3 && dims == 2)
    return exl3_matrix(k, name, 0, d0, d1);
  if (k->exl3 && dims == 3 && strstr(name, ".mlp.switch_mlp."))
    return exl3_matrix(k, name, d0, d1, d2);
  q35_tensor *t = find(k->m, name);
  if (!t)
    return fail(k->error, k->size, "missing tensor %s", name);
  uint32_t want[3] = {d0, d1, d2};
  int ok = t->dims == dims && !strcmp(t->dtype, "BF16");
  size_t len = strlen(name);
  if (k->exl3 && t->dims == dims && q35_exl3_convert(name, dims,
        qd_checkpoint_tensor(k->m->checkpoint, (uint32_t)(t - k->m->tensors))->dtype))
    ok = 1;
  // MLX exports the per-head decay vector in either BF16 or F32.
  if (dims == 1 && t->dims == 1 && len >= 6 &&
      !strcmp(name + len - 6, ".A_log") && !strcmp(t->dtype, "F32"))
    ok = 1;
  int weight = len > 7 && !strcmp(name + len - 7, ".weight");
  int expert = k->moe && weight && strstr(name, ".mlp.");
  int bank = expert && dims == 3;
  if ((bank || (expert && !k->qwen3_next)) && !k->m->checkpoint && strcmp(t->dtype, "U32"))
    return fail(k->error, k->size, "%s: expected packed U32 expert weights", name);
  if (bank && k->m->checkpoint && t->bits < QD_TYPE_GGML)
    return fail(k->error, k->size, "%s: expected packed GGUF expert weights", name);
  if (k->quantization && (dims == 2 || expert) && !strcmp(t->dtype, "U32") && weight) {
    char module[256];
    snprintf(module, sizeof module, "%.*s", (int)len - 7, name);
    qd_affine f;
    if (format_of(k->quantization, module, &f, k->error, k->size))
      return -1;
    if (dims == 3 && f.bits == 3u)
      return fail(k->error, k->size, "%s: 3-bit expert banks are not supported yet", name);
    // The switch MLP stacks [N,K] matrices as [experts,N,K]. Only K is packed.
    uint32_t columns = want[dims - 1];
    if (dims == 3 && (t->dims != 3 || columns % f.group || t->shape[0] != d0 ||
                      t->shape[1] != d1 || t->shape[2] != qd_affine_words(f, columns)))
      return fail(k->error, k->size, "%s: expected U32 [%u, %u, %u] for %u experts", name,
                  d0, d1, (uint32_t)qd_affine_words(f, columns), d0);
    if (dims == 2 && (t->dims != 2 || d1 % f.group || t->shape[0] != d0 ||
                      t->shape[1] != qd_affine_words(f, d1)))
      return fail(k->error, k->size,
                  "%s is U32 [%u, %u], but config.json gives %u-bit codes in "
                  "groups of %u for [%u, %u] weights",
                  name, t->shape[0], t->shape[1], f.bits, f.group, d0, d1);
    char sibling[256];
    for (int i = 0; i < 2; ++i) {
      snprintf(sibling, sizeof sibling, "%.240s.%s", module,
               i ? "biases" : "scales");
      uint32_t groups = (uint32_t)qd_affine_groups(f, columns);
      if (expect(k, dims, d0, dims == 3 ? d1 : groups, dims == 3 ? groups : 0, "%s", sibling))
        return -1;
      uint32_t index = (uint32_t)(find(k->m, sibling) - k->m->tensors);
      if (i)
        t->bias_index = index;
      else
        t->scale_index = index;
    }
    t->bits = f.bits;
    t->group = f.group;
    if (bank && strstr(name, ".gate_proj.")) {
      k->gate_type = t->bits;
      k->gate_group = t->group;
    }
    if (bank && strstr(name, ".up_proj.") &&
        (t->bits != k->gate_type || t->group != k->gate_group))
      return fail(k->error, k->size, "%s: expert gate and up formats must match", name);
    want[dims - 1] = t->shape[dims - 1];
    ok = 1;
  }
  if (t->bits >= QD_TYPE_GGML) {
    // What the kernels of affine_format.h take.
    if (dims == 2 && (d0 % 64 || d1 % 64 || (uint64_t)d0 * d1 > UINT32_MAX))
      return fail(k->error, k->size, "%s: no kernels for %s [%u, %u]", name, t->dtype, d0, d1);
    // The fused gate/up product has one unpacker. Down is independent.
    if (bank && (t->dims != 3 || t->shape[0] != d0 || t->shape[1] != d1 || t->shape[2] != d2))
      return fail(k->error, k->size, "%s: expected packed GGUF [%u, %u, %u]", name, d0, d1, d2);
    if (bank && strstr(name, ".gate_proj."))
      k->gate_type = t->bits;
    if (bank && strstr(name, ".up_proj.") && t->bits != k->gate_type)
      return fail(k->error, k->size, "%s: GGUF expert gate and up types must match", name);
    ok = t->dims == dims && (dims == 2 || bank);
    t->scale_index = t->bias_index = (uint32_t)(t - k->m->tensors);
  }
  for (uint32_t i = 0; ok && i < dims; ++i)
    ok = t->shape[i] == want[i];
  if (!ok)
    return fail(k->error, k->size,
                "%s: %s [%u, %u, %u] (%u dims), expected BF16 [%u, %u, %u]",
                name, t->dtype, t->shape[0], t->shape[1], t->shape[2], t->dims,
                d0, d1, d2);
  if (t->role++)
    return fail(k->error, k->size, "%s bound twice", name);
  ++k->m->bound;
  k->m->bound_bytes += t->bytes;
  return 0;
}

static int starts(const char *s, const char *prefix) {
  return !strncmp(s, prefix, strlen(prefix));
}

int q35_manifest_check(const char *directory, const q35_config *c,
                       const q35_loop *l, q35_manifest *m, char *error,
                       size_t error_size) {
  memset(m, 0, sizeof *m);
  if (c->experts && l && l->present)
    return fail(error, error_size, "Qwen3.5 MoE takes no loop sidecar");
  char path[4096];
  struct stat info;
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", directory);
  int st = 0;
  if (c->exl3 || c->gguf) {
    if (c->exl3 && l && l->present)
      return fail(error, error_size, "Qwen3.5 EXL3 does not support loop sidecars");
    st = read_checkpoint(m, directory, error, error_size);
  } else if (!stat(path, &info)) {
    json_error_t je;
    json_t *index = json_load_file(path, 0, &je);
    json_t *map = json_object_get(index, "weight_map");
    if (!json_is_object(map)) {
      json_decref(index);
      return fail(error, error_size, "%s: no weight_map", path);
    }
    // Distinct shard names, each read once.
    const char *key;
    json_t *v;
    json_object_foreach(map, key, v) {
      const char *shard = json_string_value(v);
      int known = 0;
      if (!shard || strchr(shard, '/')) {
        st = fail(error, error_size, "%s: bad shard for %s", path, key);
        break;
      }
      for (uint32_t i = 0; i < m->file_count && !known; ++i)
        known = !strcmp(m->files[i], shard);
      if (!known && (st = read_file(m, directory, shard, error, error_size)))
        break;
    }
    uint32_t indexed = st ? 0 : (uint32_t)json_object_size(map);
    json_decref(index);
    if (!st && indexed != m->count)
      st = fail(error, error_size, "index lists %u tensors, shards hold %u",
                indexed, m->count);
  } else {
    snprintf(path, sizeof path, "%s/model.safetensors", directory);
    st = read_file(m, directory, "model.safetensors", error, error_size);
  }
  uint32_t model_tensors = m->count;
  if (!st && l && l->loopres) {
    st = read_file(m, directory, "loopres_adapter/adapter.safetensors", error, error_size);
    if (!st && (m->count - model_tensors != 23 || c->layers != 64 ||
                c->hidden != 5120 || c->n_attn != 16))
      st = fail(error, error_size, "Sabi LoopRes requires 23 tensors, 64 layers (16 attention) and width 5120");
  } else if (!st && l && l->present) {
    st = read_file(m, directory, "loop/weights.safetensors", error, error_size);
    snprintf(path, sizeof path, "%s/loop/initial_state.safetensors", directory);
    if (!st && !stat(path, &info))
      st = read_file(m, directory, "loop/initial_state.safetensors", error,
                     error_size);
  }
  if (st) {
    q35_manifest_free(m);
    return -1;
  }

  // The model prefix: where embed_tokens lives.
  static const char *const prefixes[] = {"model.language_model.",
                                         "language_model.model.", "model."};
  for (size_t i = 0; i < 3 && !m->prefix[0]; ++i) {
    char name[160];
    snprintf(name, sizeof name, "%sembed_tokens.weight", prefixes[i]);
    if (find(m, name))
      snprintf(m->prefix, sizeof m->prefix, "%s", prefixes[i]);
  }
  if (!m->prefix[0]) {
    q35_manifest_free(m);
    return fail(error, error_size, "%s: no embed_tokens.weight", directory);
  }
  const char *P = m->prefix;
  // q35_config_load has checked the file; this is for its per-module widths.
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *root = qd_load_model_json(path, 0, NULL);
  checker k = {.m = m, .quantization = quantization_of(root), .error = error,
               .size = error_size, .moe = c->experts != 0, .qwen3_next = c->qwen3_next,
               .exl3 = c->exl3};
  uint32_t H = c->hidden, V = c->vocab, I = c->inter, cd = q35_conv_dim(c);
  uint32_t vd = q35_value_dim(c), q = c->n_heads * c->head_dim;
  uint32_t kv = c->n_kv * c->head_dim;
  st = expect(&k, 2, V, H, 0, "%sembed_tokens.weight", P) ||
       expect(&k, 1, H, 0, 0, "%snorm.weight", P);
  // Without tied embeddings mlx_lm reads lm_head beside the model prefix.
  static const char *const heads[] = {"lm_head.weight",
                                      "language_model.lm_head.weight"};
  const char *head = NULL;
  static const char *const trellises[] = {"lm_head.trellis", "language_model.lm_head.trellis"};
  for (size_t i = 0; i < 2 && !head; ++i)
    if (find(m, heads[i]) || (c->exl3 && find(m, trellises[i])))
      head = heads[i];
  // EXL3 can export a separate quantized head despite tie_word_embeddings.
  if (!st && (!c->tied || (c->exl3 && head))) {
    st = head ? expect(&k, 2, V, H, 0, "%s", head)
              : fail(error, error_size, "missing lm_head.weight");
    if (!st)
      snprintf(m->head, sizeof m->head, "%s", head);
  }
  int offset = -1;
  for (uint32_t i = 0; c->qwen3_next && i < c->layers; ++i) {
    if (c->kind[i] != 'L')
      continue;
    char probe[256];
    snprintf(probe, sizeof probe, "%slayers.%u.linear_attn.in_proj_qkvz.weight", P, i);
    m->fused_qkvz = find(m, probe) != NULL;
    snprintf(probe, sizeof probe, "%slayers.%u.linear_attn.in_proj_ba.weight", P, i);
    m->fused_ba = find(m, probe) != NULL;
    break;
  }
  for (uint32_t i = 0; !st && i < c->layers; ++i) {
    const char *shared = c->experts ? "shared_expert." : "";
    st = expect(&k, 1, H, 0, 0, "%slayers.%u.input_layernorm.weight", P, i) ||
         expect(&k, 1, H, 0, 0, "%slayers.%u.post_attention_layernorm.weight",
                P, i) ||
         expect(&k, 2, I, H, 0, "%slayers.%u.mlp.%sgate_proj.weight", P, i, shared) ||
         expect(&k, 2, I, H, 0, "%slayers.%u.mlp.%sup_proj.weight", P, i, shared) ||
         expect(&k, 2, H, I, 0, "%slayers.%u.mlp.%sdown_proj.weight", P, i, shared);
    if (!st && c->experts) {
      uint32_t E = c->experts, F = c->moe_inter;
      st = expect(&k, 2, E, H, 0, "%slayers.%u.mlp.gate.weight", P, i) ||
           expect(&k, 2, 1, H, 0, "%slayers.%u.mlp.shared_expert_gate.weight", P, i) ||
           expect(&k, 3, E, F, H, "%slayers.%u.mlp.switch_mlp.gate_proj.weight", P, i) ||
           expect(&k, 3, E, F, H, "%slayers.%u.mlp.switch_mlp.up_proj.weight", P, i) ||
           expect(&k, 3, E, H, F, "%slayers.%u.mlp.switch_mlp.down_proj.weight", P, i);
    }
    if (st)
      break;
    if (c->kind[i] == 'L') {
      // HF stores conv1d as [C, 1, K], mlx_lm as [C, K, 1]; the bytes agree.
      char name[256];
      snprintf(name, sizeof name, "%slayers.%u.linear_attn.conv1d.weight", P, i);
      const q35_tensor *t = find(m, name);
      int hf = t && t->dims == 3 && t->shape[2] != 1;
      if (offset < 0 || hf)
        offset = hf; // mlx_lm: any unsanitized conv1d means HF norms
      st = (m->fused_qkvz
                ? expect(&k, 2, cd + vd, H, 0, "%slayers.%u.linear_attn.in_proj_qkvz.weight", P, i)
                : (expect(&k, 2, cd, H, 0, "%slayers.%u.linear_attn.in_proj_qkv.weight", P, i) ||
                   expect(&k, 2, vd, H, 0, "%slayers.%u.linear_attn.in_proj_z.weight", P, i))) ||
           (m->fused_ba
                ? expect(&k, 2, 2u * c->v_heads, H, 0, "%slayers.%u.linear_attn.in_proj_ba.weight",
                         P, i)
                : (expect(&k, 2, c->v_heads, H, 0, "%slayers.%u.linear_attn.in_proj_a.weight", P,
                          i) ||
                   expect(&k, 2, c->v_heads, H, 0, "%slayers.%u.linear_attn.in_proj_b.weight", P,
                          i))) ||
           expect(&k, 1, c->v_heads, 0, 0, "%slayers.%u.linear_attn.A_log", P,
                  i) ||
           expect(&k, 1, c->v_heads, 0, 0, "%slayers.%u.linear_attn.dt_bias", P,
                  i) ||
           expect(&k, 3, cd, hf ? 1 : c->conv_kernel, hf ? c->conv_kernel : 1,
                  "%s", name) ||
           expect(&k, 1, c->v_dim, 0, 0, "%slayers.%u.linear_attn.norm.weight",
                  P, i) ||
           expect(&k, 2, H, vd, 0, "%slayers.%u.linear_attn.out_proj.weight", P,
                  i);
    } else {
      st = expect(&k, 2, 2 * q, H, 0, "%slayers.%u.self_attn.q_proj.weight", P,
                  i) ||
           expect(&k, 2, kv, H, 0, "%slayers.%u.self_attn.k_proj.weight", P, i) ||
           expect(&k, 2, kv, H, 0, "%slayers.%u.self_attn.v_proj.weight", P, i) ||
           expect(&k, 2, H, q, 0, "%slayers.%u.self_attn.o_proj.weight", P, i) ||
           expect(&k, 1, c->head_dim, 0, 0,
                  "%slayers.%u.self_attn.q_norm.weight", P, i) ||
           expect(&k, 1, c->head_dim, 0, 0,
                  "%slayers.%u.self_attn.k_norm.weight", P, i);
    }
  }
  m->offset_norms = offset > 0;
  if (!st && l && l->loopres) {
    for (uint32_t i = model_tensors; !st && i < m->count; ++i) {
      const q35_tensor *t = &m->tensors[i];
      if (!starts(t->name, "loopres.") || strcmp(t->dtype, "BF16"))
        st = fail(error, error_size, "unexpected LoopRes tensor %s (%s)", t->name, t->dtype);
    }
    for (uint32_t i = 0; !st && i < 9; ++i)
      st = expect(&k, 2, 128, H, 0, "loopres.A_q.%u", i) ||
           expect(&k, 2, H, 128, 0, "loopres.B_q.%u", i);
    if (!st)
      st = expect(&k, 1, H, 0, 0, "loopres.norm_key.weight") ||
           expect(&k, 1, H, 0, 0, "loopres.norm_query.weight") ||
           expect(&k, 2, 25, H, 0, "loopres.k_loop") ||
           expect(&k, 3, 9, 8, 25, "loopres.rel_bias") ||
           expect(&k, 3, 2, 9, H, "loopres.w_pseudo");
  } else if (!st && l && l->present) {
    uint32_t sum = l->layout[0] + l->layout[1] + l->layout[2];
    if (sum != c->layers)
      st = fail(error, error_size, "loop layout %u+%u+%u != %u layers",
                l->layout[0], l->layout[1], l->layout[2], c->layers);
    for (uint32_t i = model_tensors; !st && i < m->count; ++i) {
      q35_tensor *t = &m->tensors[i];
      if (strcmp(m->files[t->file], "loop/weights.safetensors"))
        continue;
      if (!strcmp(t->name, "projection.weight"))
        st = expect(&k, 2, H, H, 0, "projection.weight");
      else if (!strcmp(t->name, "dt_bias"))
        st = expect(&k, 1, H, 0, 0, "dt_bias");
      else if (!strcmp(t->name, "log_a"))
        st = expect(&k, 1, H, 0, 0, "log_a");
    }
    for (uint32_t i = model_tensors; !st && i < m->count; ++i) {
      q35_tensor *t = &m->tensors[i];
      if (!strcmp(m->files[t->file], "loop/initial_state.safetensors") &&
          !strcmp(t->name, "initial_state"))
        st = expect(&k, 2, t->shape[0], H, 0, "initial_state");
    }
    const char *need[] = {"projection.weight", "dt_bias", "log_a"};
    for (size_t i = 0; !st && i < 3; ++i) {
      const q35_tensor *t = find(m, need[i]);
      if (!t || !t->role)
        st = fail(error, error_size, "loop/weights.safetensors: missing %s",
                  need[i]);
    }
  }
  json_decref(root);
  // Every other tensor must be one we know to skip.
  if (!st && c->exl3 && !k.trellis)
    st = fail(error, error_size, "Qwen3.5 EXL3 checkpoint contains no trellis matrices");
  for (uint32_t i = 0; !st && i < m->count; ++i) {
    const q35_tensor *t = &m->tensors[i];
    if (t->role)
      continue;
    const char *n = t->name;
    int vision = starts(n, "model.visual.") || starts(n, "visual.") ||
                 starts(n, "vision_tower.") || starts(n, "model.vision_tower.");
    int mtp = starts(n, "mtp.") || strstr(n, ".mtp.") != NULL;
    int tied_head = c->tied && head && !strcmp(n, head);
    if (i < model_tensors && (vision || mtp || tied_head))
      ++m->skipped;
    else
      st = fail(error, error_size, "unexpected tensor %s in %s", n,
                m->files[t->file]);
  }
  if (st) {
    q35_manifest_free(m);
    return -1;
  }
  return 0;
}
