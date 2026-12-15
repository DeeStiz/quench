// Table-driven server policy per model architecture (pure C23, zero Metal or
// JSON dependencies). Replaces scattered architecture switches in server_main.c
// so adding a new provider registers one policy row instead of modifying the
// HTTP/request control plane.
#ifndef QUENCH_PROVIDER_POLICY_H
#define QUENCH_PROVIDER_POLICY_H

#include "adapter.h"
#include "tokenizer.h"

#include <stdint.h>

typedef struct {
  qd_arch arch;
  int tokenizer_format;             // QT_FORMAT_*
  const char *display_name;         // Human-readable name for diagnostics
  const char *media_label;          // Log label ("images" or "media blocks")
  uint32_t default_chunk;           // Server prefill chunk default
  uint32_t default_capacity;        // Default capacity when not auto-tuned
  uint32_t default_copy_gram;       // 0 disables copy drafting
  uint32_t default_mtp_depth;       // MTP draft depth when no DFlash2
  uint32_t default_mtp_vocab_limit; // Draft head shortlist when MTP active
  uint8_t batch_verify;
  uint8_t overlap;
  uint8_t supports_reuse;
  uint8_t supports_nvfp4;
  uint8_t supports_dflash;
  uint8_t supports_tuning;
  uint8_t supports_reasoning_budget;
  uint8_t supports_compact_tools;
  uint8_t supports_omlx_tool_desc;
  uint8_t supports_early_mark;
  uint8_t preserves_thinking_by_default;
  uint8_t accepts_truncate_thinking;
  uint8_t native_effort_names;
  uint8_t loop_guard_always;
  uint8_t loop_detect_cycles;
  uint8_t prefill_progress_sse;
  uint8_t uses_gemma_media;
  uint8_t reject_loop_sidecar;
  uint8_t require_matching_tokenizer;
  // Default sampling when neither request nor server CLI overrides:
  float think_temp, think_top_p, think_presence;
  uint32_t think_top_k;
  float plain_temp, plain_top_p, plain_presence;
  uint32_t plain_top_k;
} qd_provider_policy;

// Look up policy by detected architecture or loaded tokenizer format.
// Always returns a non-NULL policy (falls back to a safe BF16 default for
// QD_ARCH_UNKNOWN so callers never dereference NULL).
const qd_provider_policy *qd_provider_policy_for_arch(qd_arch arch);
const qd_provider_policy *qd_provider_policy_for_format(int tokenizer_format);

#endif
