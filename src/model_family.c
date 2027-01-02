// Model family registry. See model_family.h.
#include "model_family.h"
#include "docs_url.h"
#include "engine.h"
#include "gguf_model.h"

#include <jansson.h>

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

const char QD_ABSENT[] = "";

int qd_is_dust(const json_t *config, const char *directory) {
  const char *id = json_string_value(json_object_get(config, "_name_or_path"));
  if (id && !strcmp(id, "Sandflow/dust-research-v1-9b"))
    return 1;
  const char *end = directory + strlen(directory);
  while (end > directory && end[-1] == '/')
    --end;
  const char *base = end;
  while (base > directory && base[-1] != '/')
    --base;
  static const char name[] = "dust-research-v1-9b";
  if ((size_t)(end - base) == sizeof name - 1 &&
      !memcmp(base, name, sizeof name - 1))
    return 1;
  // A Hub cache snapshot uses the revision hash as its final component.
  static const char cache[] = "models--Sandflow--dust-research-v1-9b/snapshots/";
  size_t n = sizeof cache - 1;
  if (base == end || (size_t)(base - directory) < n)
    return 0;
  const char *repo = base - n;
  return (repo == directory || repo[-1] == '/') && !memcmp(repo, cache, n);
}

#define MATCHES(...)                                                           \
  .matches = (const qd_family_match[]){__VA_ARGS__},                            \
  .match_count = sizeof((const qd_family_match[]){__VA_ARGS__}) /               \
                 sizeof(qd_family_match)

// Exact names only: a successor (qwen4_5, gemma5, ...) must not be claimed by
// an engine that was never validated on it.
static const qd_model_family k_families[] = {
    {
        .arch = QD_ARCH_QWEN4,
        .name = "qwen4",
        .display_name = "Qwen4",
        MATCHES({"qwen4_moe", NULL, NULL}, {NULL, "qwen4_moe_text", NULL},
                {"qwen4_moe_text", NULL, NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_PARK_DISK | QD_CAP_NVFP4 |
                        QD_CAP_KV_Q8 | QD_CAP_COPIES | QD_CAP_MTP | QD_CAP_DFLASH |
                        QD_CAP_IMAGE | QD_CAP_INT8_PREFILL,
        .dflash_min_rows = 3,
        .dflash_max_rows = 8,
    },
    {
        .arch = QD_ARCH_INKLING2,
        .name = "inkling2_loop",
        .display_name = "Inkling-2",
        MATCHES({"inkling2_loop", NULL, NULL}, {NULL, "inkling2_loop_text", NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_PARK_DISK | QD_CAP_NVFP4 |
                        QD_CAP_COPIES | QD_CAP_DSPARK | QD_CAP_IMAGE,
    },
    {
        .arch = QD_ARCH_NEMOTRON_H,
        .name = "nemotron_h",
        .display_name = "Nemotron-H",
        MATCHES({"nemotron_h", NULL, NULL}, {"nemotron_h_puzzle", NULL, NULL},
                {"nemotron_h_omni", "nemotron_h", NULL},
                {"nemotron_h_omni", "nemotron_h_puzzle", NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_PARK_DISK | QD_CAP_NVFP4 |
                        QD_CAP_KV_Q8 | QD_CAP_COPIES | QD_CAP_SSD_EXPERTS,
        .tokenizer_quirks = QD_TOK_NEMOTRON_H,
    },
    {
        .arch = QD_ARCH_QWEN35,
        .name = "qwen3_5",
        .display_name = "Qwen3.5",
        MATCHES({"qwen3_5", NULL, NULL}, {"qwen3_5_text", NULL, NULL},
                {NULL, "qwen3_5_text", NULL},
                {"qwen3_5_moe", "qwen3_5_moe_text", "Qwen3_5MoeForConditionalGeneration"},
                {"qwen3_5_moe_text", QD_ABSENT, "Qwen3_5MoeForCausalLM"},
                {"qwen3_next", QD_ABSENT, "Qwen3NextForCausalLM"}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION | QD_CAP_REUSE |
                        QD_CAP_PARK | QD_CAP_PARK_DISK | QD_CAP_IMAGE | QD_CAP_LOOP_DEPTH | QD_CAP_COPIES |
                        QD_CAP_NVFP4 | QD_CAP_KV_Q8 | QD_CAP_DFLASH | QD_CAP_SSD_EXPERTS |
                        QD_CAP_INT8_PREFILL,
        .dflash_min_rows = 2,
        .dflash_max_rows = 8, // Q35_VERIFY_ROWS
    },
    {
        .arch = QD_ARCH_GEMMA4,
        .name = "gemma4",
        .display_name = "Gemma 4",
        MATCHES({"gemma4_unified", "gemma4_unified_text", NULL},
                {"gemma4", "gemma4_text", NULL}, {"gemma4_text", QD_ABSENT, NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_SAMPLING | QD_CAP_REPETITION | QD_CAP_COPIES |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_PARK_DISK | QD_CAP_IMAGE |
                        QD_CAP_AUDIO | QD_CAP_VIDEO | QD_CAP_TOOLS | QD_CAP_DFLASH |
                        QD_CAP_INT8_PREFILL,
        .tokenizer_quirks = QD_TOK_GEMMA_BPE,
        .dflash_min_rows = 2,
        .dflash_max_rows = 8, // GEMMA4_STEP_ROWS
        .draft = "mtp",       // Google's assistant models (src/gemma4_draft.h)
    },
    {
        // Mistral 5 hybrid (NemoChonk Nano 95B-A7B Preview): consolidated
        // params.json or an oQ export's config.json, tekken tokenizer. The
        // engine runs converted checkpoints, oQ4e and GGUF, and drafts with the
        // MTP head of each. Images need a GGUF companion (docs/nemochonk.md).
        .arch = QD_ARCH_MISTRAL5,
        .name = "mistral_large5",
        .display_name = "Mistral 5 NemoChonk",
        MATCHES({"mistral_large5", NULL, NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REUSE |
                        QD_CAP_PARK | QD_CAP_PARK_DISK | QD_CAP_COPIES | QD_CAP_SSD_EXPERTS |
                        QD_CAP_MTP | QD_CAP_IMAGE,
        .tokenizer_quirks = QD_TOK_TEKKEN,
        .consolidated = 1,
    },
    {
        // Meta Muse Glimmer 1.5 (30B dense multimodal): text engine for the
        // publisher's INT4 file and MLX affine conversions, with DFlash-2.
        .arch = QD_ARCH_MUSE_GLIMMER,
        .name = "muse_glimmer",
        .display_name = "Muse Glimmer 1.5",
        MATCHES({"muse_glimmer", "muse_glimmer_text", NULL},
                {"muse_glimmer_text", QD_ABSENT, NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_PARK_DISK | QD_CAP_COPIES | QD_CAP_DFLASH |
                        QD_CAP_INT8_PREFILL,
        .dflash_min_rows = 2,
        .dflash_max_rows = 16,
    },
    {
        // Liquid LFM3-VL (docs/lfm3.md): original BF16 and MLX affine text
        // decoders.
        .arch = QD_ARCH_LFM3,
        .name = "lfm3",
        .display_name = "LFM3",
        MATCHES({"lfm3_vl", "lfm3", NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_COPIES |
                        QD_CAP_DFLASH | QD_CAP_IMAGE,
        .dflash_min_rows = 2,
        .dflash_max_rows = 16, // LFM3_VERIFY_ROWS
    },
    {
        .arch = QD_ARCH_QWEN3,
        .name = "qwen3",
        .display_name = "Qwen3",
        MATCHES({"qwen3", NULL, NULL},
                {"qwen3_moe", QD_ABSENT, "Qwen3MoeForCausalLM"}),
        .architecture = "Qwen3ForCausalLM",
        .engine = QD_ENGINE_DECODER,
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_COPIES | QD_CAP_KV_Q8 |
                        QD_CAP_SSD_EXPERTS | QD_CAP_INT8_PREFILL,
    },
    {
        .arch = QD_ARCH_LLAMA,
        .name = "llama",
        .display_name = "Llama 3",
        MATCHES({"llama", NULL, NULL}),
        .architecture = "LlamaForCausalLM",
        .engine = QD_ENGINE_DECODER,
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_COPIES | QD_CAP_KV_Q8 |
                        QD_CAP_INT8_PREFILL,
    },
    {
        .arch = QD_ARCH_GLM,
        .name = "glm",
        .display_name = "GLM-4.7-Flash",
        MATCHES({"glm4_moe_lite", NULL, NULL}),
        .architecture = "Glm4MoeLiteForCausalLM",
        .engine = QD_ENGINE_DECODER,
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_COPIES | QD_CAP_SSD_EXPERTS |
                        QD_CAP_INT8_PREFILL,
    },
    {
        .arch = QD_ARCH_GPT_OSS,
        .name = "gpt_oss",
        .display_name = "GPT-OSS",
        MATCHES({"gpt_oss", NULL, NULL}),
        .architecture = "GptOssForCausalLM",
        .engine = QD_ENGINE_DECODER,
        .capabilities = QD_CAP_CHAT | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_COPIES | QD_CAP_SSD_EXPERTS |
                        QD_CAP_INT8_PREFILL,
    },
    {
        .arch = QD_ARCH_MISTRAL4,
        .name = "mistral4",
        .display_name = "Mistral Small 4",
        MATCHES({"mistral3", "mistral4", "Mistral3For" "ConditionalGeneration"},
                {"mistral4", QD_ABSENT, "Mistral4ForCausalLM"}),
        .engine = QD_ENGINE_DECODER,
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_COPIES | QD_CAP_SSD_EXPERTS |
                        QD_CAP_INT8_PREFILL,
        .tokenizer_quirks = QD_TOK_TEKKEN,
    },
    {
        .arch = QD_ARCH_QWEN4_EXP,
        .name = "qwen4_exp",
        .display_name = "Qwen4-Exp",
        MATCHES({"qwen4_exp", NULL, NULL}, {NULL, "qwen4_exp_text", NULL},
                {"qwen4_exp_text", NULL, NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_NVFP4 | QD_CAP_SSD_EXPERTS,
    },
    {
        // NVIDIA Nemotron-Labs-Dory2.0 (docs/dory2.md): the BF16 and NVFP4 releases.
        .arch = QD_ARCH_DORY2,
        .name = "dory2",
        .display_name = "Dory2.0",
        MATCHES({"dory2", NULL, NULL}),
        .capabilities = QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REPETITION |
                        QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_COPIES,
        .tokenizer_quirks = QD_TOK_NEMOTRON_H,
    },
};

// Checkpoints that reuse a family's tokenizer and chat format but run on
// their own engine (they are not engine families).
static const struct {
  const char *model_type;
  qd_arch chat_family;
} k_chat_aliases[] = {
    {"fish_omni", QD_ARCH_QWEN35},
};

uint32_t qd_family_count(void) {
  return (uint32_t)(sizeof k_families / sizeof *k_families);
}

const qd_model_family *qd_family_at(uint32_t i) {
  return i < qd_family_count() ? &k_families[i] : NULL;
}

const qd_model_family *qd_family(qd_arch arch) {
  for (uint32_t i = 0; i < qd_family_count(); ++i)
    if (k_families[i].arch == arch)
      return &k_families[i];
  return NULL;
}

const char *qd_family_draft(qd_arch arch) {
  const qd_model_family *family = qd_family(arch);
  return family && family->draft ? family->draft : "dflash2";
}

const char *qd_arch_name(qd_arch arch) {
  const qd_model_family *f = qd_family(arch);
  return f ? f->name : "unknown";
}

uint32_t qd_capabilities(qd_arch arch) {
  const qd_model_family *f = qd_family(arch);
  return f ? f->capabilities : 0;
}


static int field_matches(const char *want, const char *have) {
  if (!want)
    return 1;
  if (want == QD_ABSENT)
    return !have;
  return have && !strcmp(want, have);
}

static int names_class(const json_t *config, const char *want) {
  const json_t *listed = json_object_get(config, "architectures"), *one;
  size_t i;
  json_array_foreach((json_t *)listed, i, one)
    if (json_is_string(one) && !strcmp(json_string_value(one), want))
      return 1;
  return 0;
}

static void types_of(const json_t *config, const char **mt, const char **tmt) {
  json_t *tc = json_object_get(config, "text_config");
  if (!json_is_object(tc))
    tc = json_object_get(config, "llm_config");
  *mt = json_string_value(json_object_get(config, "model_type"));
  *tmt = json_is_object(tc)
             ? json_string_value(json_object_get(tc, "model_type"))
             : NULL;
}

const qd_model_family *qd_family_match_config(const json_t *config) {
  if (!json_is_object(config))
    return NULL;
  const char *mt, *tmt;
  types_of(config, &mt, &tmt);
  if (!mt && !tmt)
    return NULL;
  const char *architecture =
      json_string_value(json_array_get(json_object_get(config, "architectures"), 0));
  const qd_model_family *found = NULL;
  for (uint32_t i = 0; i < qd_family_count(); ++i) {
    const qd_model_family *f = &k_families[i];
    for (uint32_t j = 0; j < f->match_count; ++j) {
      const qd_family_match *m = &f->matches[j];
      int root = field_matches(m->model_type, mt), text = field_matches(m->text_model_type, tmt);
      if (m->first_class) {
        // A sparse alias belongs to its exact class. A crossed alias must
        // never fall through to a dense model's wildcard match.
        int named = field_matches(m->first_class, architecture);
        if (root || named || (text && m->text_model_type != QD_ABSENT))
          return root && text && named ? f : NULL;
      } else if (!found && root && text && (!f->architecture || names_class(config, f->architecture)))
        found = f;
    }
  }
  return found;
}

const char *qd_consolidated_model_type(const json_t *params) {
  // vLLM: bool(hybrid_layer_pattern) and bool(gdp).
  const json_t *pattern = json_object_get(params, "hybrid_layer_pattern");
  const json_t *gdp = json_object_get(params, "gdp");
  if (json_is_string(pattern) && json_string_length(pattern) && json_is_object(gdp) &&
      json_object_size(gdp))
    return "mistral_large5";
  return NULL;
}

const qd_model_family *qd_family_match_params(const json_t *params) {
  const char *mt = json_is_object(params) ? qd_consolidated_model_type(params) : NULL;
  for (uint32_t i = 0; mt && i < qd_family_count(); ++i) {
    const qd_model_family *f = &k_families[i];
    for (uint32_t j = 0; f->consolidated && j < f->match_count; ++j)
      if (field_matches(f->matches[j].model_type, mt))
        return f;
  }
  return NULL;
}

json_t *qd_load_model_config(const char *directory, int *consolidated, char *error,
                             size_t error_size) {
  char path[4096];
  struct stat st;
  *consolidated = 0;
  snprintf(path, sizeof path, "%s/config.json", directory);
  if (stat(path, &st) < 0 && errno == ENOENT) {
    char params[4096];
    snprintf(params, sizeof params, "%s/params.json", directory);
    if (!stat(params, &st)) {
      snprintf(path, sizeof path, "%s", params);
      *consolidated = 1;
    }
  }
  json_error_t je;
  json_t *root = qd_load_model_json(path, 0, &je);
  if (!root || !json_is_object(root)) {
    json_decref(root);
    if (error_size)
      snprintf(error, error_size, "cannot read %s: %s", path,
               root ? "not an object" : je.text);
    return NULL;
  }
  return root;
}

uint32_t qd_config_positions(const json_t *config, uint32_t *named) {
  const json_t *text = json_object_get(config, "text_config");
  if (!json_is_object(text))
    text = json_object_get(config, "llm_config");
  const json_t *const values[] = {
      json_object_get(text, "max_position_embeddings"),
      json_object_get(config, "max_position_embeddings"),
      json_object_get(text, "model_max_length"), // Inkling-2
  };
  json_int_t own = 0;
  for (size_t i = 0; i < sizeof values / sizeof *values && own <= 0; ++i)
    own = json_integer_value(values[i]);
  if (own < 0)
    own = 0;
  if (named)
    *named = own > UINT32_MAX ? UINT32_MAX : (uint32_t)own;
  return !own ? QD_BASE_POSITIONS
              : own < QD_ENGINE_MAX_CAPACITY ? (uint32_t)own : QD_ENGINE_MAX_CAPACITY;
}

uint32_t qd_model_positions(const char *directory) {
  int consolidated;
  json_t *config = qd_load_model_config(directory, &consolidated, NULL, 0);
  uint32_t positions = qd_config_positions(config, NULL);
  json_decref(config);
  return positions;
}

int qd_nemochonk_gguf(const char *directory) {
  int consolidated;
  json_t *config = qd_load_model_config(directory, &consolidated, NULL, 0);
  int gguf = json_is_object(json_object_get(config, "nemochonk_gguf"));
  json_decref(config);
  return gguf;
}

qd_arch qd_chat_family_of_config(const json_t *config) {
  const qd_model_family *f = qd_family_match_config(config);
  if (f)
    return f->arch;
  const char *mt, *tmt;
  types_of(config, &mt, &tmt);
  for (size_t i = 0; mt && i < sizeof k_chat_aliases / sizeof *k_chat_aliases;
       ++i)
    if (!strcmp(mt, k_chat_aliases[i].model_type))
      return k_chat_aliases[i].chat_family;
  return QD_ARCH_UNKNOWN;
}

static void put(char *error, size_t size, size_t *n, const char *format, ...) {
  if (!size || *n >= size)
    return;
  va_list args;
  va_start(args, format);
  int k = vsnprintf(error + *n, size - *n, format, args);
  va_end(args);
  if (k > 0)
    *n += (size_t)k < size - *n ? (size_t)k : size - *n - 1;
}

qd_arch qd_detect_arch(const char *directory, char *error, size_t error_size) {
  char path[4096];
  int consolidated;
  json_t *root = qd_load_model_config(directory, &consolidated, error, error_size);
  if (!root)
    return QD_ARCH_UNKNOWN;
  snprintf(path, sizeof path, "%s/%s", directory, consolidated ? "params.json" : "config.json");
  const qd_model_family *f =
      consolidated ? qd_family_match_params(root) : qd_family_match_config(root);
  if (!f && error_size) {
    const char *mt, *tmt;
    types_of(root, &mt, &tmt);
    size_t n = 0;
    if (consolidated)
      put(error, error_size, &n,
          "%s: a Mistral consolidated checkpoint without a hybrid_layer_pattern and gdp block "
          "(not a Mistral 5 hybrid)",
          path);
    else
      put(error, error_size, &n, "%s: unsupported model_type '%s'", path, mt ? mt : "");
    if (tmt)
      put(error, error_size, &n, " (text_config '%s')", tmt);
    json_t *arches = json_object_get(root, "architectures");
    if (json_array_size(arches)) {
      put(error, error_size, &n, ", architectures");
      size_t i;
      json_t *v;
      json_array_foreach(arches, i, v) put(error, error_size, &n, "%s%s",
                                           i ? ", " : " ",
                                           json_string_value(v)
                                               ? json_string_value(v)
                                               : "?");
    }
    put(error, error_size, &n, "; supported:");
    for (uint32_t i = 0; i < qd_family_count(); ++i) {
      const qd_model_family *g = &k_families[i];
      const qd_family_match *m = &g->matches[0];
      put(error, error_size, &n, "%s %s (%s)", i ? "," : "", g->display_name,
          m->model_type ? m->model_type : m->text_model_type);
    }
    put(error, error_size, &n,
        ". A new family needs an adapter (" QD_DOCS "adding-a-model.md)");
  }
  json_decref(root);
  return f ? f->arch : QD_ARCH_UNKNOWN;
}
