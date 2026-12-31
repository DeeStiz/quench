#include "provider_policy.h"
#include "engine.h"

#include <stdlib.h>
#include <string.h>

int qd_parse_reasoning_budget(const char *text, uint32_t *out) {
  if (!text || !*text)
    return -1;
  if (!strcmp(text, "auto"))
    *out = QD_REASONING_AUTO;
  else if (!strcmp(text, "coding"))
    *out = QD_REASONING_CODING;
  else if (!strcmp(text, "unlimited"))
    *out = 0;
  else {
    if (text[strspn(text, "0123456789")])
      return -1;
    unsigned long n = strtoul(text, NULL, 10);
    if (!n || n > QD_ENGINE_MAX_CAPACITY)
      return -1;
    *out = (uint32_t)n;
  }
  return 0;
}

qd_reasoning_profile qd_reasoning_for(qd_arch arch, uint32_t budget) {
  const qd_provider_policy *pol = qd_provider_policy_for_arch(arch);
  if (!budget || (!qd_reasoning_by_model(budget) && !pol->supports_reasoning_budget))
    return (qd_reasoning_profile){0};
  qd_reasoning_profile profile = pol->short_answer;
  if (!qd_reasoning_by_model(budget))
    profile.limit = budget;
  if (budget == QD_REASONING_CODING && pol->coding_effort) {
    profile.otherwise = profile.effort;
    profile.effort = pol->coding_effort;
  }
  return profile;
}

static const qd_provider_policy k_fallback = {
    .arch = QD_ARCH_UNKNOWN,
    .display_name = "Unknown",
    .media_label = "images",
    .default_chunk = 2048,
    .default_capacity = 65536,
    .think_temp = 0.0f,
    .think_top_p = 0.95f,
    .think_top_k = 20u,
    .plain_temp = 0.0f,
    .plain_top_p = 0.8f,
    .plain_top_k = 20u,
};

static const qd_provider_policy k_policies[] = {
    {
        .arch = QD_ARCH_QWEN4,
        .short_answer = {.effort = "low", .limit = 32},
        .display_name = "Qwen4",
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .long_context = 262144,
        .prefill_progress_sse = 1,
        .default_copy_gram = 8,
        .default_mtp_depth = 2,
        .default_mtp_vocab_limit = 32768,
        .batch_verify = 1,
        .auto_drafts = 1,
        .overlap = 1,
        .supports_tuning = 1,
        .supports_reasoning_budget = 1,
        .supports_compact_tools = 1,
        .supports_omlx_tool_desc = 1,
        .supports_early_mark = 1,
        .preserves_thinking_by_default = 1,
        .think_temp = 0.6f,
        .think_top_p = 0.95f,
        .think_top_k = 20u,
        .think_presence = 0.0f,
        .plain_temp = 0.7f,
        .plain_top_p = 0.8f,
        .plain_top_k = 20u,
        .plain_presence = 1.5f,
    },
    {
        .arch = QD_ARCH_INKLING2,
        .display_name = "Inkling-2",
        .media_label = "images",
        .default_chunk = 1024,
        .default_capacity = 65536,
        .long_context = 131072,
        .prefill_progress_sse = 1,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .auto_drafts = 1,
        .overlap = 1,
        .preserves_thinking_by_default = 1,
        .supports_early_mark = 1,
        .think_temp = 1.0f,
        .think_top_p = 1.0f,
        .think_top_k = 0u,
        .think_presence = 0.0f,
        .plain_temp = 1.0f,
        .plain_top_p = 1.0f,
        .plain_top_k = 0u,
        .plain_presence = 0.0f,
    },
    {
        .arch = QD_ARCH_NEMOTRON_H,
        .display_name = "Nemotron-H",
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .long_context = 131072,
        .prefill_progress_sse = 1,
        // Copied drafts (BF16 KV only; NVFP4 KV decodes plainly).
        .default_copy_gram = 8,
        .batch_verify = 1,
        .accepts_truncate_thinking = 1,
        .supports_early_mark = 1,
        .think_temp = 0.0f,
        .think_top_p = 0.95f,
        .think_top_k = 20u,
        .think_presence = 0.0f,
        .plain_temp = 0.0f,
        .plain_top_p = 0.8f,
        .plain_top_k = 20u,
        .plain_presence = 0.0f,
    },
    {
        .arch = QD_ARCH_QWEN35,
        // Only Qwen3.8's template has low. With it, that model passed 18 of 25
        // repairs instead of none, and none of 20 Lean proofs instead of six.
        .short_answer = {.effort = "none"},
        .coding_effort = "low",
        .display_name = "Qwen3.5",
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .prefill_progress_sse = 1,
        // Copied drafts on text requests with BF16 KV (image prompts and
        // NVFP4 KV decode plainly).
        .default_copy_gram = 8,
        .batch_verify = 1,
        .accepts_truncate_thinking = 1,
        .reject_loop_sidecar = 1,
        .supports_early_mark = 1,
        // Opt-in NVFP4 KV (full-attention layers, head_dim 256).
        .nvfp4_named_only = 1,
        .think_temp = 0.0f,
        .think_top_p = 0.95f,
        .think_top_k = 20u,
        .think_presence = 0.0f,
        .plain_temp = 0.0f,
        .plain_top_p = 0.8f,
        .plain_top_k = 20u,
        .plain_presence = 0.0f,
    },
    {
        .arch = QD_ARCH_GEMMA4,
        .short_answer = {.effort = "none"},
        .display_name = "Gemma 4",
        .media_label = "media blocks",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .accepts_truncate_thinking = 1,
        .loop_guard_always = 1,
        .loop_detect_cycles = 1,
        .prefill_progress_sse = 1,
        .supports_early_mark = 1,
        .media_kind = QD_MEDIA_GEMMA_BLOCKS,
        .think_temp = 1.0f,
        .think_top_p = 0.95f,
        .think_top_k = 64u,
        .think_presence = 0.0f,
        .plain_temp = 1.0f,
        .plain_top_p = 0.95f,
        .plain_top_k = 64u,
        .plain_presence = 0.0f,
    },
    {
        // The converted checkpoint's text engine (src/nemochonk.c) keeps
        // one live prefix and its prompt snapshot, and parks the others in
        // host memory (src/nemochonk_park.c). GGUF MTP is opt-in.
        // Sampling is provisional until the model card says
        // more (docs/nemochonk.md#chat-server).
        .arch = QD_ARCH_MISTRAL5,
        .display_name = "Mistral 5 NemoChonk",
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .prefill_progress_sse = 1,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .preserves_thinking_by_default = 1,
        .supports_early_mark = 1,
        .think_temp = 0.7f,
        .think_top_p = 0.95f,
        .think_top_k = 0u,
        .think_presence = 0.0f,
        .plain_temp = 0.7f,
        .plain_top_p = 0.95f,
        .plain_top_k = 0u,
        .plain_presence = 0.0f,
    },
    {
        // Meta Muse Glimmer 1.5 (text engine): sampling defaults from
        // generation_config.json / model card (T=1.0, top_p=0.95, top_k=64).
        .arch = QD_ARCH_MUSE_GLIMMER,
        .short_answer = {.effort = "low"},
        .display_name = "Muse Glimmer 1.5",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .preserves_thinking_by_default = 1,
        .supports_compact_tools = 1,
        .supports_early_mark = 1,
        .think_temp = 1.0f,
        .think_top_p = 0.95f,
        .think_top_k = 64u,
        .think_presence = 0.0f,
        .plain_temp = 1.0f,
        .plain_top_p = 0.95f,
        .plain_top_k = 64u,
        .plain_presence = 0.0f,
    },
    {
        // generation_config.json.
        .arch = QD_ARCH_DORY2,
        .display_name = "Dory2.0",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .accepts_truncate_thinking = 1,
        .supports_early_mark = 1,
        .think_temp = 1.0f,
        .think_top_p = 0.95f,
        .plain_temp = 1.0f,
        .plain_top_p = 0.95f,
    },
    {
        // Liquid LFM3-VL: generation_config.json. Without the penalty the 4-bit
        // model can reason about a coding request until it runs out of tokens.
        .arch = QD_ARCH_LFM3,
        .display_name = "LFM3",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 65536,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .think_temp = 0.1f,
        .think_top_p = 1.0f,
        .think_top_k = 50u,
        .plain_temp = 0.1f,
        .plain_top_p = 1.0f,
        .plain_top_k = 50u,
        .repetition = 1.1f,
    },
    {
        // generation_config.json, and the model card for replies without thinking.
        .arch = QD_ARCH_QWEN3,
        .display_name = "Qwen3",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 32768,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .think_temp = 0.6f,
        .think_top_p = 0.95f,
        .think_top_k = 20u,
        .plain_temp = 0.7f,
        .plain_top_p = 0.8f,
        .plain_top_k = 20u,
    },
    {
        // generation_config.json of Meta's Llama 3.1 and 3.2 files.
        .arch = QD_ARCH_LLAMA,
        .display_name = "Llama 3",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 32768,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .think_temp = 0.6f,
        .think_top_p = 0.9f,
        .plain_temp = 0.6f,
        .plain_top_p = 0.9f,
    },
    {
        // generation_config.json, and the model card for top-p.
        .arch = QD_ARCH_GLM,
        .display_name = "GLM-4.7-Flash",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 32768,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .think_temp = 1.0f,
        .think_top_p = 0.95f,
        .plain_temp = 1.0f,
        .plain_top_p = 0.95f,
    },
    {
        .arch = QD_ARCH_GPT_OSS,
        .display_name = "GPT-OSS",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 32768,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .think_temp = 1.0f,
        .think_top_p = 1.0f,
        .plain_temp = 1.0f,
        .plain_top_p = 1.0f,
    },
    {
        .arch = QD_ARCH_MISTRAL4,
        .display_name = "Mistral Small 4",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 32768,
        .default_copy_gram = 8,
        .batch_verify = 1,
        .preserves_thinking_by_default = 1,
        .think_temp = 0.7f,
        .think_top_p = 0.95f,
        .plain_temp = 0.7f,
        .plain_top_p = 0.95f,
    },
    {
        .arch = QD_ARCH_QWEN4_EXP,
        .display_name = "Qwen4-Exp",
        .prefill_progress_sse = 1,
        .media_label = "images",
        .default_chunk = 2048,
        .default_capacity = 32768,
        .preserves_thinking_by_default = 1,
        .think_temp = 0.6f,
        .think_top_p = 0.95f,
        .think_top_k = 20u,
        .plain_temp = 0.7f,
        .plain_top_p = 0.8f,
        .plain_top_k = 20u,
        .plain_presence = 1.5f,
    },
};

const qd_provider_policy *qd_provider_policy_for_arch(qd_arch arch) {
  for (size_t i = 0; i < sizeof k_policies / sizeof *k_policies; ++i)
    if (k_policies[i].arch == arch)
      return &k_policies[i];
  return &k_fallback;
}

int qd_policy_has(const qd_provider_policy *p, uint32_t caps) {
  return caps && (qd_capabilities(p->arch) & caps) == caps;
}

int qd_provider_policy_missing(qd_arch arch) {
  return qd_family(arch) && qd_provider_policy_for_arch(arch) == &k_fallback;
}
