// A snapshot contains metadata only. Inference never holds the directory lock.
#ifndef QUENCH_SERVER_CATALOG_H
#define QUENCH_SERVER_CATALOG_H

#include <limits.h>
#include "chat_thinking.h"
#include "server_plan.h"
#include "vision_input.h"

typedef struct qs_catalog qs_catalog;
typedef struct {
  qs_model_plan plan;
  qv_connector vision;
  int nemo_head;
  qd_arch arch;
  qc_thinking thinking;
  char dir[PATH_MAX];
  char draft[PATH_MAX]; // its companions folder, when that has a draft to use unasked
  uint64_t stamp;
  int hidden; // another folder has this ID and is offered instead
} qs_entry;

// 1 for a validated head, -1 for a NemoChonk GGUF with a missing or
// unusable companion, 0 for other checkpoints.
int qs_nemo_head(qd_arch arch, const char *directory, char *error, size_t size);

// The request's chunk, dspark and tuning policy apply to newly found models.
// Named registrations have priority both by ID and by checkpoint directory.
qs_catalog *qs_catalog_open(const char *root, const char *const *names, size_t count,
                            const char *const *dirs, size_t n_dirs,
                            qs_model defaults, const qd_hardware *hw);
void qs_catalog_close(qs_catalog *catalog);

// A private copy survives a refresh on another connection. Free with free().
int qs_catalog_list(qs_catalog *catalog, qs_entry **entries);
int qs_catalog_find(qs_catalog *catalog, const char *id, qs_entry *out);
int qs_checkpoint_current(const char *dir, uint64_t signature);

// OpenRouter-compatible chat discovery for OpenCode.
json_t *qs_opencode_model(const char *id, uint32_t capacity, uint32_t flags,
                          const qc_thinking *thinking);
// One entry of the catalog that Codex reads from model_catalog_url (server_codex.c).
json_t *qs_codex_model(const char *id, uint32_t capacity, uint32_t flags,
                       const qc_thinking *thinking);
extern const char qs_codex_instructions[]; // server_codex_text.c
#endif
