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
  QD_ARCH_COUNT
} qd_arch;

// Static family support. Configured modes and loaded weights are separate;
// media bits are further narrowed per checkpoint by its connector.
enum {
  QD_CAP_CHAT = 1u, QD_CAP_SAMPLING = 2u, QD_CAP_REUSE = 4u, QD_CAP_PARK = 8u,
  QD_CAP_NVFP4 = 16u, QD_CAP_COPIES = 32u, QD_CAP_MTP = 64u, QD_CAP_DFLASH = 128u,
  QD_CAP_DSPARK = 256u, QD_CAP_IMAGE = 512u, QD_CAP_AUDIO = 1024u,
  QD_CAP_VIDEO = 2048u, QD_CAP_TOOLS = 4096u,
  QD_CAP_LOOP_DEPTH = 8192u // accepts --loop-depth (an ACE loop sidecar)
};

// Tokenizer behaviours that differ by family (tokenizer.json path only).
enum {
  QD_TOK_GEMMA_BPE = 1u,     // Gemma 4 Unicode BPE with byte fallback
  QD_TOK_NEMOTRON_H = 2u,    // ignore_merges, [INST]-style specials
  QD_TOK_DUST = 4u,          // Sandflow single-turn Sand3D template
};

// Dust ships a stock Qwen3.5 config. Only opt in by exact checkpoint
// identity, never by the dimensions shared with ordinary 9B models.
int qd_is_dust(const json_t *config, const char *directory);

// One config.json match: model_type and text_config.model_type. NULL matches
// anything; QD_ABSENT requires the key to be missing.
typedef struct {
  const char *model_type, *text_model_type;
} qd_family_match;
extern const char QD_ABSENT[];

typedef struct {
  qd_arch arch;
  const char *name;         // stable identifier, reported as the engine arch
  const char *display_name; // human-readable
  const qd_family_match *matches;
  uint32_t match_count;
  uint32_t capabilities;     // QD_CAP_*
  uint32_t tokenizer_quirks; // QD_TOK_*
} qd_model_family;

// The family with this arch, or NULL (QD_ARCH_UNKNOWN or out of range).
const qd_model_family *qd_family(qd_arch arch);
// Families in registry order, for listing and tests.
uint32_t qd_family_count(void);
const qd_model_family *qd_family_at(uint32_t i);
// The family whose rows match a parsed config.json, or NULL.
const qd_model_family *qd_family_match_config(const json_t *config);
// Inspect <directory>/config.json. On no match the error names the model_type,
// the declared architectures and the supported model types.
qd_arch qd_detect_arch(const char *directory, char *error, size_t error_size);
const char *qd_arch_name(qd_arch arch);
uint32_t qd_capabilities(qd_arch arch);

// The chat protocol a tokenizer.json directory speaks: its family, or a
// tokenizer-only alias (a checkpoint that reuses a family's chat format
// without its engine), else QD_ARCH_UNKNOWN (plain encoding, no chat).
qd_arch qd_chat_family_of_config(const json_t *config);

#endif
