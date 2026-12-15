// Unit tests for src/provider_policy.c (table-driven server policy per provider).
#include "../src/provider_policy.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  // 1. Every known architecture round-trips identically by arch and format.
  const qd_arch arches[] = {QD_ARCH_QWEN4, QD_ARCH_INKLING2, QD_ARCH_NEMOTRON_H,
                            QD_ARCH_QWEN35, QD_ARCH_GEMMA4};
  for (size_t i = 0; i < sizeof arches / sizeof *arches; ++i) {
    const qd_provider_policy *by_arch = qd_provider_policy_for_arch(arches[i]);
    const qd_provider_policy *by_fmt =
        qd_provider_policy_for_format(by_arch->tokenizer_format);
    assert(by_arch == by_fmt);
    assert(by_arch->arch == arches[i]);
    assert(by_arch->display_name && by_arch->display_name[0]);
    assert(by_arch->media_label && by_arch->media_label[0]);
    assert(by_arch->default_chunk >= 1024);
    assert(by_arch->default_capacity == 65536);
  }

  // 2. Fallback for unknown values is non-NULL and conservative.
  const qd_provider_policy *unk = qd_provider_policy_for_arch(QD_ARCH_UNKNOWN);
  assert(unk == qd_provider_policy_for_format(999));
  assert(unk->arch == QD_ARCH_UNKNOWN);
  assert(!unk->supports_nvfp4 && !unk->supports_dflash && !unk->supports_reuse);

  // 3. Key per-provider invariants preserved from server_main.c:
  const qd_provider_policy *q4 = qd_provider_policy_for_arch(QD_ARCH_QWEN4);
  assert(q4->default_chunk == 2048 && q4->default_mtp_depth == 2 &&
         q4->default_mtp_vocab_limit == 32768 && q4->default_copy_gram == 8);
  assert(q4->supports_dflash && q4->supports_tuning && q4->supports_nvfp4 &&
         q4->supports_reasoning_budget && q4->supports_compact_tools &&
         q4->supports_omlx_tool_desc && q4->supports_early_mark);
  assert(q4->think_temp == 0.6f && q4->plain_temp == 0.7f &&
         q4->plain_presence == 1.5f);

  const qd_provider_policy *ink = qd_provider_policy_for_arch(QD_ARCH_INKLING2);
  assert(ink->default_chunk == 1024 && ink->default_copy_gram == 8 &&
         ink->native_effort_names && ink->overlap && ink->batch_verify);
  assert(ink->think_temp == 1.0f && ink->think_top_p == 1.0f &&
         ink->think_top_k == 0u);

  const qd_provider_policy *nh = qd_provider_policy_for_arch(QD_ARCH_NEMOTRON_H);
  assert(nh->supports_reuse && nh->supports_nvfp4 && !nh->batch_verify &&
         nh->default_copy_gram == 0 && nh->accepts_truncate_thinking &&
         !nh->preserves_thinking_by_default);

  const qd_provider_policy *q35 = qd_provider_policy_for_arch(QD_ARCH_QWEN35);
  assert(!q35->supports_reuse && !q35->supports_nvfp4 &&
         q35->reject_loop_sidecar && !strcmp(q35->display_name, "Qwen3.5"));

  const qd_provider_policy *g4 = qd_provider_policy_for_arch(QD_ARCH_GEMMA4);
  assert(g4->supports_reuse && !g4->supports_nvfp4 && g4->batch_verify &&
         g4->default_copy_gram == 8 && !g4->overlap && g4->loop_guard_always &&
         g4->loop_detect_cycles && g4->prefill_progress_sse &&
         g4->uses_gemma_media && g4->require_matching_tokenizer);
  assert(!strcmp(g4->display_name, "Gemma 4") &&
         !strcmp(g4->media_label, "media blocks"));
  assert(g4->think_temp == 1.0f && g4->think_top_p == 0.95f &&
         g4->think_top_k == 64u);

  puts("provider_policy_test: all checks passed");
  return 0;
}
