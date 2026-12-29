// Model family registry: the one place that names the language-model families
// Quench runs and how to recognise them from config.json. Pure C23 plus
// jansson (no Metal), so the tokenizer, chat tools and portable checks share
// it with the engine.
//
// Adding a family (see docs/adding-a-model.md): append a QD_ARCH_* value and
// one row in src/model_family.c, then the rows the other layers key by it
// (src/provider_policy.c, the chat table in src/chat.c and the adapter table
// in src/adapter.c). tests/model_family_test.c fails until every layer has its
// row.
#ifndef QUENCH_MODEL_FAMILY_H
#define QUENCH_MODEL_FAMILY_H

#include "kv_cache.h"

#include <stddef.h>
#include <stdint.h>

// jansson's object type, declared here so including this header needs no
// jansson include path.
typedef struct json_t json_t;

typedef enum {
  QD_ARCH_UNKNOWN = 0,
  QD_ARCH_QWEN4 = 1,
  QD_ARCH_INKLING2 = 2,
  QD_ARCH_NEMOTRON_H = 3,
  QD_ARCH_QWEN35 = 4,
  QD_ARCH_GEMMA4 = 5,
  QD_ARCH_MISTRAL5 = 6,
  QD_ARCH_MUSE_GLIMMER = 7,
  QD_ARCH_LFM3 = 8,
  QD_ARCH_QWEN3 = 9,
  QD_ARCH_LLAMA = 10,
  QD_ARCH_GLM = 11,
  QD_ARCH_GPT_OSS = 12,
  QD_ARCH_MISTRAL4 = 13,
  QD_ARCH_QWEN4_EXP = 14,
  QD_ARCH_DORY2 = 15,
  QD_ARCH_COUNT
} qd_arch;

// What runs a family: an adapter and planner of its own, or the shared decoder
// (src/decoder.c, src/plan_decoder.c), which reads its shape from the config.
typedef enum { QD_ENGINE_OWN, QD_ENGINE_DECODER } qd_engine_kind;

// Static family support. Configured modes and loaded weights are separate;
// media bits are further narrowed per checkpoint by its connector.
enum {
  QD_CAP_CHAT = 1u, QD_CAP_SAMPLING = 2u, QD_CAP_REUSE = 4u, QD_CAP_PARK = 8u,
  QD_CAP_NVFP4 = 16u, QD_CAP_COPIES = 32u, QD_CAP_MTP = 64u, QD_CAP_DFLASH = 128u,
  QD_CAP_DSPARK = 256u, QD_CAP_IMAGE = 512u, QD_CAP_AUDIO = 1024u,
  QD_CAP_VIDEO = 2048u, QD_CAP_TOOLS = 4096u,
  QD_CAP_REPETITION = 16384u, // applies qd_engine_sampling.repetition
  QD_CAP_LOOP_DEPTH = 8192u, // accepts --loop-depth (an ACE loop sidecar)
  QD_CAP_INT8_PREFILL = 32768u, // accepts --prefill int8 (src/int8_prefill.h)
  QD_CAP_SSD_EXPERTS = 65536u, // can read experts from the SSD (src/expert_store.h)
  QD_CAP_PARK_DISK = 131072u, // keeps parked prefixes on disk (--park-dir)
  QD_CAP_KV_Q8 = 262144u // accepts --kv-cache q8 and k8v4 (src/kv_cache.h)
};

// Whether a family capability mask supports KV precision mode (qd_kv_mode).
static inline int qd_kv_supported(uint32_t caps, int mode) {
  if (mode == QD_KV_BF16)
    return 1;
  if (mode == QD_KV_NVFP4)
    return (caps & QD_CAP_NVFP4) != 0;
  if (mode == QD_KV_Q8 || mode == QD_KV_K8V4)
    return (caps & QD_CAP_KV_Q8) != 0;
  return 0;
}

// Tokenizer behaviours that differ by family (tokenizer.json path only).
enum {
  QD_TOK_GEMMA_BPE = 1u,     // Gemma 4 Unicode BPE with byte fallback
  QD_TOK_NEMOTRON_H = 2u,    // [INST]-style specials
  QD_TOK_DUST = 4u,          // Sandflow single-turn Sand3D template
  QD_TOK_TEKKEN = 8u,        // Mistral tekken.json: specials at IDs 0-999
  QD_TOK_QWEN38_TEMPLATE = 64u, // Qwen3.8 chat_template.jinja on qwen3_5
  QD_TOK_CASCADE3_TEMPLATE = 128u, // Cascade-3 chat_template.jinja on nemotron_h
  QD_TOK_LFM3_TRIM_TEMPLATE = 256u, // LFM3 template revision that trims system
                                    // and user text (MLX exports)
  QD_TOK_GEMMA_PLAIN_REPLY = 512u, // Gemma 4 E2B and E4B templates: no empty
                                   // thought block before a reply
  QD_TOK_QWEN35_THINKS = 1024u, // Qwen3.5 template that thinks unless told not to
  QD_TOK_QWEN3_NEXT = 2048u,    // Qwen3-Next: JSON <tool_call> ChatML template
};

// Dust ships a stock Qwen3.5 config. Only opt in by exact checkpoint
// identity, never by the dimensions shared with ordinary 9B models.
int qd_is_dust(const json_t *config, const char *directory);

// One config.json match. NULL matches anything and QD_ABSENT requires a
// missing type. Drafts can declare a target's type with a different class.
typedef struct {
  const char *model_type, *text_model_type;
  const char *first_class; // if present, an exclusive type pair and architectures[0]
} qd_family_match;
extern const char QD_ABSENT[];

typedef struct {
  qd_arch arch;
  const char *name;         // stable identifier, reported as the engine arch
  const char *display_name; // human-readable
  const qd_family_match *matches;
  uint32_t match_count;
  // Ordinary matches require this class anywhere in architectures, if set.
  const char *architecture;
  qd_engine_kind engine;
  uint32_t capabilities;     // QD_CAP_*
  uint32_t tokenizer_quirks; // QD_TOK_*
  // Target rows a DFlash2 step may verify, including the pending token. The
  // maximum is the default. Zero without QD_CAP_DFLASH.
  uint8_t dflash_min_rows, dflash_max_rows;
  const char *draft; // the kind of draft model that --dflash loads, if not DFlash2
  // Also matches the model_type derived from a Mistral consolidated
  // params.json (qd_consolidated_model_type).
  uint8_t consolidated;
} qd_model_family;

// The family with this arch, or NULL (QD_ARCH_UNKNOWN or out of range).
const qd_model_family *qd_family(qd_arch arch);
// The mode a model decodes in with --dflash: "dflash2", or the family's own.
const char *qd_family_draft(qd_arch arch);
// Families in registry order, for listing and tests.
uint32_t qd_family_count(void);
const qd_model_family *qd_family_at(uint32_t i);
// The family whose rows match a parsed config.json, or NULL.
const qd_model_family *qd_family_match_config(const json_t *config);
// A Mistral consolidated checkpoint has params.json and no config.json. Its
// model_type is the one vLLM derives (transformers_utils/configs/mistral.py):
// "mistral_large5" for a hybrid_layer_pattern with a gdp block, else NULL.
const char *qd_consolidated_model_type(const json_t *params);
// The family whose consolidated rows match a parsed params.json, or NULL.
const qd_model_family *qd_family_match_params(const json_t *params);
// The checkpoint's configuration: config.json, or params.json when the
// directory is a Mistral consolidated checkpoint (*consolidated set to 1).
// NULL with the reason when neither is readable.
json_t *qd_load_model_config(const char *directory, int *consolidated, char *error,
                             size_t error_size);

// The most context positions a model runs at: the maximum its configuration
// names (*named, 0 for none), up to QD_ENGINE_MAX_CAPACITY (engine.h). With no
// maximum it is QD_BASE_POSITIONS.
uint32_t qd_config_positions(const json_t *config, uint32_t *named);
uint32_t qd_model_positions(const char *directory);

// Companions belong to the active Nano GGUF. A directory can also contain
// unrelated GGUFs beside a converted or MLX checkpoint.
int qd_nemochonk_gguf(const char *directory);
// Inspect <directory>/config.json (or params.json, as above). On no match the
// error names the model_type, the declared architectures and the supported
// model types.
qd_arch qd_detect_arch(const char *directory, char *error, size_t error_size);
const char *qd_arch_name(qd_arch arch);
uint32_t qd_capabilities(qd_arch arch);

// The chat protocol a tokenizer.json directory speaks: its family, or a
// tokenizer-only alias (a checkpoint that reuses a family's chat format
// without its engine), else QD_ARCH_UNKNOWN (plain encoding, no chat).
qd_arch qd_chat_family_of_config(const json_t *config);

#endif
