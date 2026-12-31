// Unit tests for src/provider_policy.c (table-driven server policy per provider).
#include "../src/provider_policy.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void reasoning_profiles(void) {
  uint32_t n;
  assert(!qd_parse_reasoning_budget("auto", &n) && n == QD_REASONING_AUTO);
  assert(!qd_parse_reasoning_budget("coding", &n) && n == QD_REASONING_CODING);
  assert(!qd_parse_reasoning_budget("unlimited", &n) && !n);
  assert(!qd_parse_reasoning_budget("1", &n) && n == 1);
  assert(!qd_parse_reasoning_budget("1048576", &n) && n == 1048576);
  const char *bad[] = {"", "0", "1.5", " 32", "4 ", "+4", "-1", "1048577",
                       "18446744073709551616", "steps"};
  assert(qd_parse_reasoning_budget(NULL, &n));
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i)
    assert(qd_parse_reasoning_budget(bad[i], &n));

  qd_reasoning_profile q4 = qd_reasoning_for(QD_ARCH_QWEN4, QD_REASONING_AUTO);
  assert(!strcmp(q4.effort, "low") && q4.limit == 32);
  q4 = qd_reasoning_for(QD_ARCH_QWEN4, QD_REASONING_CODING);
  assert(!strcmp(q4.effort, "low") && q4.limit == 32 && !q4.otherwise);
  assert(qd_reasoning_for(QD_ARCH_QWEN4, 128).limit == 128);
  assert(!qd_reasoning_for(QD_ARCH_QWEN4, 0).effort);
  assert(!qd_reasoning_for(QD_ARCH_GPT_OSS, QD_REASONING_AUTO).effort);
  const qd_arch others[] = {QD_ARCH_QWEN35, QD_ARCH_GEMMA4, QD_ARCH_MUSE_GLIMMER};
  for (size_t i = 0; i < sizeof others / sizeof *others; ++i) {
    qd_reasoning_profile p = qd_reasoning_for(others[i], QD_REASONING_AUTO);
    assert(!p.limit && !p.otherwise);
    assert(!strcmp(p.effort, others[i] == QD_ARCH_MUSE_GLIMMER ? "low" : "none"));
    // Coding differs for Qwen3.8, which has low. Qwen3.5 falls back to none.
    p = qd_reasoning_for(others[i], QD_REASONING_CODING);
    assert(!p.limit && !strcmp(p.effort, others[i] == QD_ARCH_GEMMA4 ? "none" : "low"));
    assert(others[i] == QD_ARCH_QWEN35 ? !strcmp(p.otherwise, "none") : !p.otherwise);
    assert(!qd_reasoning_for(others[i], 32).effort);
  }
}

int main(void) {
  reasoning_profiles();
  // 1. Every known family has its own row.
  const qd_arch arches[] = {QD_ARCH_QWEN4, QD_ARCH_INKLING2, QD_ARCH_NEMOTRON_H,
                            QD_ARCH_QWEN35, QD_ARCH_GEMMA4, QD_ARCH_MISTRAL5,
                            QD_ARCH_MUSE_GLIMMER, QD_ARCH_LFM3, QD_ARCH_QWEN3,
                            QD_ARCH_LLAMA, QD_ARCH_GLM, QD_ARCH_GPT_OSS, QD_ARCH_MISTRAL4,
                            QD_ARCH_QWEN4_EXP};
  for (size_t i = 0; i < sizeof arches / sizeof *arches; ++i) {
    const qd_provider_policy *by_arch = qd_provider_policy_for_arch(arches[i]);
    assert(!qd_provider_policy_missing(arches[i]));
    assert(by_arch->arch == arches[i]);
    assert(by_arch->display_name && by_arch->display_name[0]);
    assert(by_arch->media_label && by_arch->media_label[0]);
    assert(by_arch->default_chunk >= 1024);
    // The first Qwen3 models end at 40,960 positions.
    assert(by_arch->default_capacity == (arches[i] >= QD_ARCH_QWEN3 ? 32768 : 65536));
    // Every adapter reports progress and honours cancellation between
    // prefill chunks (qd_engine_request.prefill_progress).
    assert(by_arch->prefill_progress_sse);
  }

  // 2. Fallback for unknown values is non-NULL and conservative.
  const qd_provider_policy *unk = qd_provider_policy_for_arch(QD_ARCH_UNKNOWN);
  assert(unk == qd_provider_policy_for_arch((qd_arch)999));
  assert(unk->arch == QD_ARCH_UNKNOWN);
  assert(!qd_policy_has(unk, QD_CAP_NVFP4) && !qd_policy_has(unk, QD_CAP_DFLASH) &&
         !qd_policy_has(unk, QD_CAP_REUSE) && !unk->auto_drafts &&
         !unk->prefill_progress_sse);

  // 3. Key per-provider invariants preserved from server_main.c:
  const qd_provider_policy *q4 = qd_provider_policy_for_arch(QD_ARCH_QWEN4);
  assert(q4->default_chunk == 2048 && q4->default_mtp_depth == 2 &&
         q4->default_mtp_vocab_limit == 32768 && q4->default_copy_gram == 8);
  assert(qd_policy_has(q4, QD_CAP_DFLASH | QD_CAP_NVFP4) && q4->supports_tuning && q4->auto_drafts &&
         q4->supports_reasoning_budget && q4->supports_compact_tools &&
         q4->supports_omlx_tool_desc && q4->supports_early_mark);
  assert(q4->think_temp == 0.6f && q4->plain_temp == 0.7f &&
         q4->plain_presence == 1.5f);

  const qd_provider_policy *ink = qd_provider_policy_for_arch(QD_ARCH_INKLING2);
  assert(ink->default_chunk == 1024 && ink->default_copy_gram == 8 &&
         ink->overlap && ink->batch_verify &&
         ink->auto_drafts && ink->supports_early_mark);
  assert(ink->think_temp == 1.0f && ink->think_top_p == 1.0f &&
         ink->think_top_k == 0u);

  const qd_provider_policy *nh = qd_provider_policy_for_arch(QD_ARCH_NEMOTRON_H);
  // The hybrid recurrent families verify copied drafts in one multi-row
  // forward and roll their recurrent state back to the accepted rows.
  assert(qd_policy_has(nh, QD_CAP_REUSE | QD_CAP_NVFP4 | QD_CAP_COPIES) && !nh->auto_drafts &&
         nh->batch_verify && nh->default_copy_gram == 8 && !nh->default_mtp_depth &&
         nh->accepts_truncate_thinking && !nh->preserves_thinking_by_default &&
         nh->supports_early_mark);

  const qd_provider_policy *q35 = qd_provider_policy_for_arch(QD_ARCH_QWEN35);
  assert(qd_policy_has(q35, QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_NVFP4) && q35->nvfp4_named_only &&
         qd_policy_has(q35, QD_CAP_COPIES) && q35->batch_verify &&
         q35->default_copy_gram == 8 && !q35->default_mtp_depth && !q35->auto_drafts &&
         q35->reject_loop_sidecar && q35->supports_early_mark &&
         !strcmp(q35->display_name, "Qwen3.5"));

  const qd_provider_policy *g4 = qd_provider_policy_for_arch(QD_ARCH_GEMMA4);
  assert(qd_policy_has(g4, QD_CAP_REUSE) && !qd_policy_has(g4, QD_CAP_NVFP4) && !g4->auto_drafts && g4->batch_verify &&
         g4->default_copy_gram == 8 && !g4->overlap && g4->loop_guard_always &&
         g4->loop_detect_cycles && g4->prefill_progress_sse &&
         g4->supports_early_mark &&
         g4->media_kind == QD_MEDIA_GEMMA_BLOCKS);
  assert(!strcmp(g4->display_name, "Gemma 4") &&
         !strcmp(g4->media_label, "media blocks"));
  assert(g4->think_temp == 1.0f && g4->think_top_p == 0.95f &&
         g4->think_top_k == 64u);
  // Only LFM3's checkpoint asks for a repetition penalty.
  assert(qd_provider_policy_for_arch(QD_ARCH_LFM3)->repetition == 1.1f &&
         !g4->repetition && !q35->repetition && !q4->repetition);

  // Mistral 5's engine is text only: copied drafts but no MTP, tuning or
  // NVFP4.
  const qd_provider_policy *m5 = qd_provider_policy_for_arch(QD_ARCH_MISTRAL5);
  assert(!qd_policy_has(m5, QD_CAP_NVFP4) && qd_policy_has(m5, QD_CAP_MTP | QD_CAP_IMAGE) &&
         qd_policy_has(m5, QD_CAP_COPIES) && m5->batch_verify && m5->default_copy_gram == 8 &&
         !m5->auto_drafts && !m5->supports_tuning && !m5->default_mtp_depth &&
         m5->default_chunk == 2048);
  // Live reuse plus host-RAM parking. Preserve reasoning across turns and
  // calls to tools.
  assert(qd_policy_has(m5, QD_CAP_REUSE | QD_CAP_PARK) &&
         qd_policy_has(m5, QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING) &&
         m5->preserves_thinking_by_default &&
         !m5->supports_reasoning_budget && !m5->accepts_truncate_thinking &&
         m5->supports_early_mark && m5->media_kind == QD_MEDIA_IMAGES &&
         !m5->supports_compact_tools);

  const qd_provider_policy *mg = qd_provider_policy_for_arch(QD_ARCH_MUSE_GLIMMER);
  assert(!qd_policy_has(mg, QD_CAP_NVFP4) && !qd_policy_has(mg, QD_CAP_MTP) &&
         !mg->auto_drafts && !mg->supports_tuning &&
         mg->preserves_thinking_by_default && mg->supports_compact_tools &&
         mg->default_chunk == 2048 && mg->prefill_progress_sse);
  assert(mg->supports_early_mark && mg->default_copy_gram == 8 && mg->batch_verify &&
         qd_policy_has(mg, QD_CAP_CHAT | QD_CAP_TOOLS | QD_CAP_SAMPLING | QD_CAP_REUSE |
                       QD_CAP_PARK | QD_CAP_COPIES | QD_CAP_DFLASH));
  assert(mg->think_temp == 1.0f && mg->think_top_p == 0.95f && mg->think_top_k == 64u);

  // 4. Quantized KV cache parsing, row layouts and capability gates.
  int kv_mode = -1;
  assert(!qd_kv_parse("bf16", &kv_mode) && kv_mode == QD_KV_BF16);
  assert(!qd_kv_parse("nvfp4", &kv_mode) && kv_mode == QD_KV_NVFP4);
  assert(!qd_kv_parse("q8", &kv_mode) && kv_mode == QD_KV_Q8);
  assert(!qd_kv_parse("k8v4", &kv_mode) && kv_mode == QD_KV_K8V4);
  assert(qd_kv_parse("fp8", &kv_mode) != 0);
  assert(qd_kv_k_row_bytes(QD_KV_Q8, 128) == 136u && qd_kv_v_row_bytes(QD_KV_Q8, 128) == 136u);
  assert(qd_kv_k_row_bytes(QD_KV_K8V4, 128) == 136u && qd_kv_v_row_bytes(QD_KV_K8V4, 128) == 80u);
  assert(qd_kv_k_row_bytes(QD_KV_Q8, 256) == 272u && qd_kv_v_row_bytes(QD_KV_K8V4, 256) == 160u);
  assert(qd_kv_supported(qd_capabilities(QD_ARCH_QWEN4), QD_KV_Q8) &&
         qd_kv_supported(qd_capabilities(QD_ARCH_QWEN4), QD_KV_K8V4) &&
         qd_kv_supported(qd_capabilities(QD_ARCH_NEMOTRON_H), QD_KV_Q8) &&
         qd_kv_supported(qd_capabilities(QD_ARCH_QWEN35), QD_KV_K8V4) &&
         qd_kv_supported(qd_capabilities(QD_ARCH_LLAMA), QD_KV_Q8) &&
         qd_kv_supported(qd_capabilities(QD_ARCH_QWEN3), QD_KV_K8V4) &&
         !qd_kv_supported(qd_capabilities(QD_ARCH_GEMMA4), QD_KV_Q8) &&
         !qd_kv_supported(qd_capabilities(QD_ARCH_INKLING2), QD_KV_Q8));

  puts("provider_policy_test: all checks passed");
  return 0;
}
