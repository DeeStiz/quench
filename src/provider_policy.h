// Table-driven server policy per model architecture (pure C23, zero Metal or
// JSON dependencies). Replaces scattered architecture switches in server_main.c
// so adding a new provider registers one policy row instead of modifying the
// HTTP/request control plane.
#ifndef QUENCH_PROVIDER_POLICY_H
#define QUENCH_PROVIDER_POLICY_H

#include "adapter.h"
#include "tokenizer.h"

#include <stdint.h>

// How the server prepares media for a family's prompts.
typedef enum {
  QD_MEDIA_IMAGES = 0,      // image connectors (vision_input.h)
  QD_MEDIA_GEMMA_BLOCKS = 1 // Gemma image/audio/video blocks (gemma_media.m)
} qd_media_kind;

// Optional defaults for short answers. Only a model with a safe reasoning
// close token can set a numeric limit. A null effort retains the native prompt.
typedef struct {
  const char *effort;
  uint32_t limit;
  const char *otherwise; // for a checkpoint of the family without that effort
} qd_reasoning_profile;

// The model's own defaults instead of a number of tokens. Coding is auto with
// the family's coding_effort.
#define QD_REASONING_AUTO UINT32_MAX
#define QD_REASONING_CODING (UINT32_MAX - 1)
static inline int qd_reasoning_by_model(uint32_t budget) {
  return budget >= QD_REASONING_CODING;
}
int qd_parse_reasoning_budget(const char *text, uint32_t *out);
qd_reasoning_profile qd_reasoning_for(qd_arch arch, uint32_t budget);

// Server and generator behaviour per family. What a family can do is its
// capability set in model_family.c; this table holds defaults and protocol
// details only.
typedef struct {
  qd_arch arch;
  const char *display_name;         // Human-readable name for diagnostics
  const char *media_label;          // Log label ("images" or "media blocks")
  uint32_t default_chunk;           // Server prefill chunk default
  uint32_t default_capacity;        // Default capacity when not auto-tuned
  // The longest context to suggest, where an M5 Max read a prompt that long in
  // about two minutes (docs/experiments.md). 0 suggests the default.
  uint32_t long_context;
  uint32_t default_copy_gram;       // 0 disables copy drafting
  uint32_t default_mtp_depth;       // MTP draft depth when no DFlash2
  uint32_t default_mtp_vocab_limit; // Draft head shortlist when MTP active
  uint8_t batch_verify;
  uint8_t overlap;
  // quench-generate turns on the family's drafts (default MTP depth and
  // vocabulary, copy drafts) for long requests unless --mtp is given.
  uint8_t auto_drafts;
  uint8_t supports_tuning;
  uint8_t supports_reasoning_budget;
  qd_reasoning_profile short_answer;
  const char *coding_effort; // where coding needs more than short_answer has
  uint8_t supports_compact_tools;
  uint8_t supports_omlx_tool_desc;
  uint8_t supports_early_mark;
  uint8_t preserves_thinking_by_default;
  uint8_t accepts_truncate_thinking;
  uint8_t loop_guard_always;
  uint8_t loop_detect_cycles;
  uint8_t prefill_progress_sse;
  qd_media_kind media_kind;
  uint8_t reject_loop_sidecar;
  // NVFP4 KV only when named for this model (or for the primary): an
  // unqualified server-wide --kv-cache nvfp4 leaves such an alternate on BF16.
  uint8_t nvfp4_named_only;
  // Default sampling when neither request nor server CLI overrides:
  float think_temp, think_top_p, think_presence;
  uint32_t think_top_k;
  float plain_temp, plain_top_p, plain_presence;
  uint32_t plain_top_k;
  float repetition; // default repetition penalty; 0 for none
} qd_provider_policy;

// Policy by family. Always non-NULL: QD_ARCH_UNKNOWN (an alternate whose
// config could not be read yet) gets a conservative row with no features.
const qd_provider_policy *qd_provider_policy_for_arch(qd_arch arch);
// 1 when the policy's family has every capability bit in caps.
int qd_policy_has(const qd_provider_policy *p, uint32_t caps);
// 1 when a known family has no policy row (tests use this to keep the
// registry and this table in step).
int qd_provider_policy_missing(qd_arch arch);

#endif
