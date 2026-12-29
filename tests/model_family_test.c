// Registry checks (CPU only): every family is detected from its own
// config.json shapes and nothing else, and every family-keyed table (policy,
// chat) has its row. The engine table in src/adapter.c links Metal, so
// tests/manifest_lint_test.py looks for its rows, and tests/server_plan_test.c
// for the planners.
#include "../src/chat_grammar.h"
#include "../src/chat_internal.h"
#include "../src/chat_thinking.h"
#include "../src/model_family.h"
#include "../src/provider_policy.h"

#include <assert.h>
#include <jansson.h>
#include <stdio.h>
#include <string.h>

static qd_arch detect(const char *config) {
  json_error_t e;
  json_t *j = json_loads(config, 0, &e);
  assert(j);
  const qd_model_family *f = qd_family_match_config(j);
  json_decref(j);
  return f ? f->arch : QD_ARCH_UNKNOWN;
}

static qd_arch detect_params(const char *params) {
  json_t *j = json_loads(params, 0, NULL);
  assert(j);
  const qd_model_family *f = qd_family_match_params(j);
  json_decref(j);
  return f ? f->arch : QD_ARCH_UNKNOWN;
}

static qd_arch chat_family(const char *config) {
  json_t *j = json_loads(config, 0, NULL);
  assert(j);
  qd_arch a = qd_chat_family_of_config(j);
  json_decref(j);
  return a;
}

static void positions(const char *config, uint32_t named, uint32_t most) {
  json_t *j = json_loads(config, 0, NULL);
  uint32_t own;
  assert(j && qd_config_positions(j, &own) == most && own == named);
  json_decref(j);
}

int main(void) {
  // 1. Every family is complete across layers.
  assert(qd_family_count() == QD_ARCH_COUNT - 1);
  for (uint32_t i = 0; i < qd_family_count(); ++i) {
    const qd_model_family *f = qd_family_at(i);
    assert(f->arch > QD_ARCH_UNKNOWN && f->arch < QD_ARCH_COUNT);
    assert(qd_family(f->arch) == f);
    assert(f->name && f->name[0] && f->display_name && f->display_name[0]);
    assert(f->match_count > 0);
    assert(f->capabilities & QD_CAP_CHAT);
    assert(!strcmp(qd_arch_name(f->arch), f->name));
    assert(f->capabilities & QD_CAP_DFLASH
               ? f->dflash_min_rows >= 2 && f->dflash_max_rows > f->dflash_min_rows
               : !f->dflash_min_rows && !f->dflash_max_rows);
    assert(qd_capabilities(f->arch) == f->capabilities);
    const qd_provider_policy *p = qd_provider_policy_for_arch(f->arch);
    assert(!qd_provider_policy_missing(f->arch) && p->arch == f->arch);
    assert(!strcmp(p->display_name, f->display_name));
    assert(!(f->capabilities & QD_CAP_REPETITION) || (f->capabilities & QD_CAP_SAMPLING));
    if (f->arch == QD_ARCH_QWEN4 || f->arch == QD_ARCH_INKLING2) {
      assert(f->capabilities & QD_CAP_REPETITION);
      assert(!p->repetition || p->repetition == 1);
    }
    assert(!(f->capabilities & QD_CAP_PARK_DISK) || (f->capabilities & QD_CAP_PARK));
    assert(!p->repetition || (p->repetition >= 1 && (f->capabilities & QD_CAP_REPETITION)));
    const qc_chat_ops *c = qc_chat_ops_for_format((int)f->arch);
    assert(c && c->format == (int)f->arch && c->render && c->parser_init);
    assert(qc_has_reply_grammar((int)f->arch));
    assert(qc_thinking_known(f->arch));
    for (uint32_t j = i + 1; j < qd_family_count(); ++j)
      assert(strcmp(f->name, qd_family_at(j)->name));
  }
  assert(!qd_family(QD_ARCH_UNKNOWN) && !qd_family(QD_ARCH_COUNT));
  assert(!qc_chat_ops_for_format(QD_ARCH_UNKNOWN));
  assert(qd_capabilities(QD_ARCH_UNKNOWN) == 0);
  // A model runs to the maximum its configuration names, wherever that is.
  positions("{\"max_position_embeddings\":40960}", 40960, 40960);
  positions("{\"text_config\":{\"max_position_embeddings\":262144}}", 262144, 262144);
  positions("{\"llm_config\":{\"max_position_embeddings\":1048576}}", 1048576, 1048576);
  positions("{\"text_config\":{\"model_max_length\":1048576}}", 1048576, 1048576);
  positions("{\"max_position_embeddings\":4194304}", 4194304, QD_ENGINE_MAX_CAPACITY);
  positions("{\"model_max_length\":131073}", 0, QD_BASE_POSITIONS);
  positions("{\"max_position_embeddings\":-1}", 0, QD_BASE_POSITIONS);
  assert(!strcmp(qd_arch_name(QD_ARCH_UNKNOWN), "unknown"));

  // 2. Shipped config shapes map to their family.
  assert(detect("{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe_text\"}}") == QD_ARCH_QWEN4);
  assert(detect("{\"model_type\":\"qwen4_moe_text\"}") == QD_ARCH_QWEN4);
  assert(detect("{\"model_type\":\"inkling2_loop\",\"text_config\":{\"model_type\":\"inkling2_loop_text\"}}") == QD_ARCH_INKLING2);
  assert(detect("{\"model_type\":\"nemotron_h\"}") == QD_ARCH_NEMOTRON_H);
  assert(detect("{\"model_type\":\"qwen3_5\",\"text_config\":{\"model_type\":\"qwen3_5_text\"}}") == QD_ARCH_QWEN35);
  assert(detect("{\"model_type\":\"qwen3_5_text\"}") == QD_ARCH_QWEN35);
  assert(detect("{\"model_type\":\"qwen3_5\"}") == QD_ARCH_QWEN35);
  assert(detect("{\"model_type\":\"wrapper\",\"text_config\":{\"model_type\":\"qwen3_5_text\"}}") ==
         QD_ARCH_QWEN35);
  assert(detect("{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"model_type\":\"qwen3_5_moe_text\"},"
                "\"architectures\":[\"Qwen3_5MoeForConditionalGeneration\"]}") == QD_ARCH_QWEN35);
  assert(detect("{\"model_type\":\"qwen3_5_moe_text\",\"architectures\":[\"Qwen3_5MoeForCausalLM\"]}") ==
         QD_ARCH_QWEN35);
  assert(detect("{\"model_type\":\"qwen3_next\",\"architectures\":[\"Qwen3NextForCausalLM\"]}") ==
         QD_ARCH_QWEN35);
  assert(detect("{\"model_type\":\"qwen3_next\",\"architectures\":[\"DFlash2DraftModel\"]}") ==
         QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"gemma4_unified\",\"text_config\":{\"model_type\":\"gemma4_unified_text\"}}") == QD_ARCH_GEMMA4);
  assert(detect("{\"model_type\":\"gemma4\",\"text_config\":{\"model_type\":\"gemma4_text\"}}") == QD_ARCH_GEMMA4);
  assert(detect("{\"model_type\":\"gemma4_text\"}") == QD_ARCH_GEMMA4);
  assert(detect("{\"model_type\":\"muse_glimmer\",\"text_config\":{\"model_type\":\"muse_glimmer_text\"}}") == QD_ARCH_MUSE_GLIMMER);
  assert(detect("{\"model_type\":\"muse_glimmer_text\"}") == QD_ARCH_MUSE_GLIMMER);
  assert(detect("{\"model_type\":\"lfm3_vl\",\"text_config\":{\"model_type\":\"lfm3\"}}") == QD_ARCH_LFM3);
  assert(detect("{\"model_type\":\"lfm3\"}") == QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"dory2\",\"architectures\":[\"Dory2ForCausalLM\"]}") == QD_ARCH_DORY2);
  // Draft models declare their target's model_type, so the class decides.
  assert(detect("{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"]}") == QD_ARCH_QWEN3);
  assert(detect("{\"model_type\":\"qwen3\",\"architectures\":[\"Other\",\"Qwen3ForCausalLM\"]}") ==
         QD_ARCH_QWEN3);
  assert(detect("{\"model_type\":\"qwen3_moe\",\"architectures\":[\"Qwen3MoeForCausalLM\"]}") ==
         QD_ARCH_QWEN3);
  assert(detect("{\"model_type\":\"qwen3\",\"architectures\":[\"DFlash2DraftModel\"]}") == QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3DSparkModel\"]}") == QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"qwen3\",\"architectures\":[]}") == QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"]}") == QD_ARCH_LLAMA);
  assert(detect("{\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLMEagle3\"]}") == QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"glm4_moe_lite\",\"architectures\":[\"Glm4MoeLiteForCausalLM\"]}") == QD_ARCH_GLM);
  assert(detect("{\"model_type\":\"gpt_oss\",\"architectures\":[\"GptOssForCausalLM\"]}") == QD_ARCH_GPT_OSS);
  assert(detect("{\"model_type\":\"mistral3\",\"text_config\":{\"model_type\":\"mistral4\"},"
                "\"architectures\":[\"Mistral3ForConditionalGeneration\"]}") == QD_ARCH_MISTRAL4);
  assert(detect("{\"model_type\":\"mistral4\",\"architectures\":[\"Mistral4ForCausalLM\"]}") ==
         QD_ARCH_MISTRAL4);
  assert(detect("{\"model_type\":\"mistral3\",\"text_config\":{\"model_type\":\"mistral\"},"
                "\"architectures\":[\"Mistral3ForConditionalGeneration\"]}") == QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"nemotron_h_puzzle\"}") == QD_ARCH_NEMOTRON_H);
  assert(detect("{\"model_type\":\"nemotron_h_omni\",\"llm_config\":{\"model_type\":\"nemotron_h\"}}") ==
         QD_ARCH_NEMOTRON_H);
  assert(detect("{\"model_type\":\"nemotron_h_omni\",\"llm_config\":{\"model_type\":\"other\"}}") ==
         QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"qwen4_exp\",\"text_config\":{\"model_type\":\"qwen4_exp_text\"}}") ==
         QD_ARCH_QWEN4_EXP);
  assert(detect("{\"model_type\":\"qwen4_exp_text\"}") == QD_ARCH_QWEN4_EXP);
  assert(detect("{\"model_type\":\"glm4_moe\",\"architectures\":[\"Glm4MoeForCausalLM\"]}") == QD_ARCH_UNKNOWN);
  assert(detect("{\"model_type\":\"lfm3_dflash2_draft\"}") == QD_ARCH_UNKNOWN);
  // Mistral consolidated checkpoints are matched from params.json, by the
  // model_type vLLM derives (a hybrid pattern with a gdp block).
  assert(detect_params("{\"hybrid_layer_pattern\":\"M-*E\",\"gdp\":{\"n_heads\":24},"
                       "\"dim\":3072}") == QD_ARCH_MISTRAL5);

  assert(qd_is_dust(NULL, "/models/dust-research-v1-9b/"));
  assert(qd_is_dust(NULL, "models--Sandflow--dust-research-v1-9b/snapshots/abc"));
  assert(!qd_is_dust(NULL, "/models/dust-research-v1-9b-copy"));
  assert(!qd_is_dust(NULL, "/models/Qwen3.5-9B"));
  json_t *dust = json_pack("{s:s}", "_name_or_path", "Sandflow/dust-research-v1-9b");
  assert(qd_is_dust(dust, "/models/renamed"));
  json_decref(dust);

  // 3. Successors and look-alikes are not claimed by an existing engine.
  const char *unclaimed[] = {
      "{\"model_type\":\"qwen4_5_moe\"}",
      "{\"model_type\":\"qwen4\"}",
      "{\"model_type\":\"qwen5_moe\",\"text_config\":{\"model_type\":\"qwen5_moe_text\"}}",
      "{\"model_type\":\"gemma5\",\"text_config\":{\"model_type\":\"gemma5_text\"}}",
      "{\"model_type\":\"gemma4_unified\"}",
      "{\"model_type\":\"gemma4_text\",\"text_config\":{\"model_type\":\"other\"}}",
      "{\"model_type\":\"qwen3\"}",
      "{\"model_type\":\"qwen3_moe\"}",
      "{\"model_type\":\"qwen3_moe\",\"architectures\":[\"Qwen3ForCausalLM\"]}",
      "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3MoeForCausalLM\"]}",
      "{\"model_type\":\"qwen3_moe\",\"architectures\":[\"DFlash2DraftModel\",\"Qwen3MoeForCausalLM\"]}",
      "{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"model_type\":\"qwen3_5_text\"},"
      "\"architectures\":[\"Qwen3_5MoeForConditionalGeneration\"]}",
      "{\"model_type\":\"qwen3_5\",\"text_config\":{\"model_type\":\"qwen3_5_moe_text\"}}",
      "{\"model_type\":\"qwen3_5_text\",\"architectures\":[\"Qwen3_5MoeForCausalLM\"]}",
      "{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"model_type\":\"qwen3_5_moe_text\"},"
      "\"architectures\":[\"Qwen3_5ForConditionalGeneration\"]}",
      "{\"model_type\":\"qwen3_5_moe_text\",\"architectures\":[\"DFlash2DraftModel\"]}",
      "{\"model_type\":\"qwen3_5_moe_text\"}",
      "{\"model_type\":\"qwen3_asr\"}",
      "{\"model_type\":\"fish_omni\"}",
      "{\"text_config\":{\"ple_layer_ids\":[1,2]}}",
      "{\"model_type\":\"muse_glimmer\"}",
      "{\"model_type\":\"muse_glimmer_text\",\"text_config\":{\"model_type\":\"other\"}}",
      "{}",
  };
  for (size_t i = 0; i < sizeof unclaimed / sizeof *unclaimed; ++i)
    assert(detect(unclaimed[i]) == QD_ARCH_UNKNOWN);
  // An MLX export of the params.json family has a config.json. Other Mistral
  // consolidated layouts (Large 3/4: MoE and MLA, no gdp) are not it.
  assert(detect("{\"model_type\":\"mistral_large5\"}") == QD_ARCH_MISTRAL5);
  const char *unclaimed_params[] = {
      "{\"dim\":7168,\"moe\":{\"num_experts\":128},\"q_lora_rank\":1536}",
      "{\"hybrid_layer_pattern\":\"M-*E\",\"gdp\":{}}",
      "{\"hybrid_layer_pattern\":\"\",\"gdp\":{\"n_heads\":24}}",
      "{\"gdp\":{\"n_heads\":24}}",
      "{\"model_type\":\"mistral_large5\"}",
      "{}",
  };
  for (size_t i = 0; i < sizeof unclaimed_params / sizeof *unclaimed_params; ++i)
    assert(detect_params(unclaimed_params[i]) == QD_ARCH_UNKNOWN);

  // 4. Chat formats: families speak their own; fish_omni borrows Qwen3.5's;
  // plain text encoders get none.
  assert(chat_family("{\"model_type\":\"nemotron_h\"}") == QD_ARCH_NEMOTRON_H);
  assert(chat_family("{\"model_type\":\"fish_omni\"}") == QD_ARCH_QWEN35);
  assert(chat_family("{\"model_type\":\"qwen3\"}") == QD_ARCH_UNKNOWN);
  assert(chat_family("{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"]}") ==
         QD_ARCH_QWEN3);
  assert(chat_family("{\"model_type\":\"qwen3_moe\",\"architectures\":[\"Qwen3MoeForCausalLM\"]}") ==
         QD_ARCH_QWEN3);
  assert(chat_family("{\"model_type\":\"qwen3_asr\"}") == QD_ARCH_UNKNOWN);

  // 5. Tokenizer quirks belong to exactly the families that need them.
  assert(qd_family(QD_ARCH_GEMMA4)->tokenizer_quirks == QD_TOK_GEMMA_BPE);
  assert(qd_family(QD_ARCH_NEMOTRON_H)->tokenizer_quirks == QD_TOK_NEMOTRON_H);
  assert(qd_family(QD_ARCH_MISTRAL5)->tokenizer_quirks == QD_TOK_TEKKEN &&
         qd_family(QD_ARCH_MISTRAL5)->consolidated);
  assert(qd_family(QD_ARCH_MISTRAL4)->tokenizer_quirks == QD_TOK_TEKKEN &&
         !qd_family(QD_ARCH_MISTRAL4)->consolidated);
  assert(!qd_family(QD_ARCH_QWEN35)->tokenizer_quirks &&
         !qd_family(QD_ARCH_MUSE_GLIMMER)->tokenizer_quirks &&
         !qd_family(QD_ARCH_LFM3)->tokenizer_quirks && !qd_family(QD_ARCH_QWEN4)->tokenizer_quirks &&
         !qd_family(QD_ARCH_QWEN4_EXP)->tokenizer_quirks &&
         !qd_family(QD_ARCH_INKLING2)->tokenizer_quirks);

  puts("model family registry: ok");
  return 0;
}
