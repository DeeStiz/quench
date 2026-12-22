// Unit tests for Muse Glimmer 1.5 config parser, tensor checker, and graph
// scratch/barrier builder (CPU only, no GPU or model weights needed).
#include "../src/muse_glimmer_config.h"
#include "../src/muse_glimmer_draft.h"
#include "../src/muse_glimmer_graph.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void write_text(const char *dir, const char *name, const char *text) {
  char path[1024];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f);
  assert(fwrite(text, 1, strlen(text), f) == strlen(text));
  assert(!fclose(f));
}

static int count_alloc(void *ctx, uint64_t bytes) {
  int *next = ctx;
  (void)bytes;
  return ++(*next);
}

// Records the size behind each handle.
static uint64_t sizes_by_handle[256];
static int sized_alloc(void *ctx, uint64_t bytes) {
  int handle = count_alloc(ctx, bytes);
  assert(handle < 256);
  sizes_by_handle[handle] = bytes;
  return handle;
}

static void write_synthetic_shard(const char *dir, int align_pad_bytes) {
  // Tiny valid Muse Glimmer 1.5 checkpoint: H=256, FF=256, V=64, L=2
  // (layer 0 sliding, layer 1 full NoPE), heads=2, kv_heads=2, hd=128.
  const char *hdr_tmpl =
      "{"
      "\"__metadata__\":{\"format\":\"pt\"},"
      "\"model.language_model.embed_tokens.weight_packed\":{\"dtype\":\"U8\",\"shape\":[64,128],\"data_offsets\":[%llu,%llu]},"
      "\"model.language_model.embed_tokens.weight_scale\":{\"dtype\":\"F16\",\"shape\":[64,1],\"data_offsets\":[%llu,%llu]},"
      "\"model.language_model.embed_tokens.weight_offset\":{\"dtype\":\"F16\",\"shape\":[64,1],\"data_offsets\":[%llu,%llu]},"
      "\"lm_head.weight_packed\":{\"dtype\":\"U8\",\"shape\":[64,128],\"data_offsets\":[%llu,%llu]},"
      "\"lm_head.weight_scale\":{\"dtype\":\"F16\",\"shape\":[64,1],\"data_offsets\":[%llu,%llu]},"
      "\"lm_head.weight_offset\":{\"dtype\":\"F16\",\"shape\":[64,1],\"data_offsets\":[%llu,%llu]},"
      "\"model.language_model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[256],\"data_offsets\":[%llu,%llu]}";
  (void)hdr_tmpl;
  (void)align_pad_bytes;
  // Build dynamically with a simple list of tensors.
  struct entry {
    char name[160];
    const char *dtype;
    uint64_t r, c;
    int rank;
    uint64_t bytes;
  } list[128];
  size_t n = 0;
#define ADD(nm, dt, rr, cc, rk, by)                                            \
  do {                                                                         \
    assert(n < sizeof list / sizeof *list);                                    \
    snprintf(list[n].name, sizeof list[n].name, "%s", (nm));                   \
    list[n].dtype = (dt);                                                      \
    list[n].r = (rr);                                                          \
    list[n].c = (cc);                                                          \
    list[n].rank = (rk);                                                       \
    list[n].bytes = (by);                                                      \
    ++n;                                                                       \
  } while (0)
#define ADD_Q4(prefix, rr, kk)                                                 \
  do {                                                                         \
    char tmp[160];                                                             \
    snprintf(tmp, sizeof tmp, "%s.weight_packed", (prefix));                   \
    ADD(tmp, "U8", (rr), (kk) / 2, 2, (uint64_t)(rr) * ((kk) / 2));            \
    snprintf(tmp, sizeof tmp, "%s.weight_scale", (prefix));                    \
    ADD(tmp, "F16", (rr), (kk) / 256, 2, (uint64_t)(rr) * ((kk) / 256) * 2);   \
    snprintf(tmp, sizeof tmp, "%s.weight_offset", (prefix));                   \
    ADD(tmp, "F16", (rr), (kk) / 256, 2, (uint64_t)(rr) * ((kk) / 256) * 2);   \
  } while (0)
  ADD_Q4("model.language_model.embed_tokens", 64, 256);
  ADD_Q4("lm_head", 64, 256);
  ADD("model.language_model.norm.weight", "BF16", 256, 0, 1, 512);
  for (int l = 0; l < 2; ++l) {
    char p[160];
    snprintf(p, sizeof p, "model.language_model.layers.%d.input_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.post_attention_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.pre_feedforward_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.post_feedforward_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.q_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.k_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.v_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.gate_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.o_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.mlp.gate_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.mlp.up_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.mlp.down_proj", l);
    ADD_Q4(p, 256, 256);
  }
  // Vision tensor should be classified as QD_VISION and ignored by backbone check.
  ADD("model.vision_tower.ln_pre.weight", "BF16", 64, 0, 1, 128);
  ADD("model.vision_adapter.fc1.weight", "BF16", 16, 16, 2, 512);
  ADD("model.vision_projection.weight", "BF16", 16, 16, 2, 512);

  char hdr[32768];
  size_t pos = 0;
  pos += (size_t)snprintf(hdr + pos, sizeof hdr - pos, "{");
  uint64_t off = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i)
      pos += (size_t)snprintf(hdr + pos, sizeof hdr - pos, ",");
    if (list[i].rank == 1)
      pos += (size_t)snprintf(
          hdr + pos, sizeof hdr - pos,
          "\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu],\"data_offsets\":[%llu,%llu]}",
          list[i].name, list[i].dtype, (unsigned long long)list[i].r,
          (unsigned long long)off, (unsigned long long)(off + list[i].bytes));
    else
      pos += (size_t)snprintf(
          hdr + pos, sizeof hdr - pos,
          "\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu,%llu],\"data_offsets\":[%llu,%llu]}",
          list[i].name, list[i].dtype, (unsigned long long)list[i].r,
          (unsigned long long)list[i].c, (unsigned long long)off,
          (unsigned long long)(off + list[i].bytes));
    off += list[i].bytes;
  }
  pos += (size_t)snprintf(hdr + pos, sizeof hdr - pos, "}");
  // Pad header with spaces to hit 8-byte alignment (or intentionally misalign).
  while (((8 + pos) % 8) != (size_t)(align_pad_bytes & 7))
    hdr[pos++] = ' ';
  hdr[pos] = 0;

  char path[1024];
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  uint64_t hlen = (uint64_t)pos;
  assert(fwrite(&hlen, 8, 1, f) == 1);
  assert(fwrite(hdr, 1, pos, f) == pos);
  uint8_t *zeros = calloc(1, off);
  assert(zeros);
  assert(fwrite(zeros, 1, off, f) == off);
  free(zeros);
  assert(!fclose(f));
}

// Exercise the assistant and target graphs with production dimensions and
// counting handles. These tests require neither the weights nor Metal.
static void test_assistant(qd_op *ops, uint8_t *plan) {
  char err[256];
  json_t *root = json_loads(
      "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\","
      "\"hidden_size\":6656,\"intermediate_size\":19968,\"vocab_size\":202048,"
      "\"num_hidden_layers\":5,\"num_attention_heads\":32,\"num_key_value_heads\":8,"
      "\"head_dim\":128,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
      "\"rope_parameters\":{\"rope_theta\":500000,\"rope_type\":\"default\"},"
      "\"attention_bias\":false,\"tie_word_embeddings\":false,\"is_causal\":false,"
      "\"dtype\":\"bfloat16\",\"num_target_layers\":52,\"max_position_embeddings\":1048576,"
      "\"sliding_window\":2048,\"use_sliding_window\":true,\"max_window_layers\":5,"
      "\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\","
      "\"sliding_attention\",\"sliding_attention\"],"
      "\"dflash_config\":{\"target_layer_ids\":[1,13,25,37,49],\"block_size\":16,"
      "\"mask_token_id\":201818,\"conv_kernel_size\":2,\"conv_group_size\":16,"
      "\"selector_rank\":256,\"selector_top_k\":16},"
      "\"quantization_config\":{\"quant_method\":\"fractional_q4\","
      "\"format\":\"packed\",\"bits\":4,\"group_size\":256}}", 0, NULL);
  assert(root && !mgdf_config(root, err, sizeof err));
  json_t *cfg = json_object_get(root, "dflash_config");
  assert(!json_object_set_new(cfg, "block_size", json_integer(8)));
  assert(mgdf_config(root, err, sizeof err) && strstr(err, "block_size"));
  assert(!json_object_set_new(cfg, "block_size", json_integer(16)));
  assert(!json_array_set_new(json_object_get(cfg, "target_layer_ids"), 3, json_integer(36)));
  assert(mgdf_config(root, err, sizeof err) && strstr(err, "target_layer_ids"));
  json_decref(root);
  assert(mgdf_config(NULL, err, sizeof err));

  // Groups stay unique and sorted, including the last bit of a word,
  // the first bit of the next word and the transition to protocol IDs.
  static uint32_t groups[MGDF_VOCAB / 4u];
  const uint32_t seen[] = {123456, 65536, 65539, 65535, 65660, 65665, 199935,
                           199936, MGDF_MASK, MGDF_VOCAB - 1};
  uint32_t selected = mgdf_channels(seen, sizeof seen / sizeof *seen, groups);
  assert(selected == 65536 + 5 * 4 + MGDF_VOCAB - 199936);
  for (uint32_t i = 0; i < selected / 4; ++i) {
    assert(groups[i] % 4 == 0 && groups[i] < MGDF_VOCAB);
    assert(!i || groups[i] > groups[i - 1]);
  }
  assert(groups[0] == 0 && groups[16383] == 65532);
  assert(groups[16384] == 65536 && groups[16385] == 65660);
  assert(groups[16386] == 65664 && groups[16387] == 123456);
  assert(groups[16388] == 199932 && groups[16389] == 199936);
  assert(groups[selected / 4 - 1] == MGDF_VOCAB - 4);
  uint64_t misses = 0;
  for (uint32_t i = 0; i < sizeof seen / sizeof *seen; ++i)
    assert(mgdf_covered(groups, selected, seen[i], &misses));
  assert(!misses);
  for (uint32_t i = 0; i < 7; ++i)
    assert(mgdf_covered(groups, selected, 87654, &misses));
  assert(misses == 127u);
  assert(!mgdf_covered(groups, selected, 123455, &misses));
  for (uint32_t i = 0; i < 64; ++i)
    assert(mgdf_covered(groups, selected, 123457, &misses));
  assert(!misses);
  static uint32_t all[MGDF_VOCAB / 4u];
  for (uint32_t i = 0; i < MGDF_VOCAB / 4u; ++i)
    all[i] = 4u * i;
  assert(mgdf_channels(all, MGDF_VOCAB / 4u, groups) == MGDF_VOCAB);
  assert(!memcmp(groups, all, sizeof groups));

  float confident[MGDF_MAX_VERIFY - 1], uncertain[MGDF_MAX_VERIFY - 1];
  float mixed[MGDF_MAX_VERIFY - 1], likely[MGDF_MAX_VERIFY - 1];
  for (uint32_t i = 0; i < MGDF_MAX_VERIFY - 1u; ++i) {
    confident[i] = 1;
    uncertain[i] = i ? 0.1f : 0.2f;
    mixed[i] = i != 3u;
    likely[i] = 0.995f;
  }
  for (uint32_t n = 1; n <= MGDF_MAX_VERIFY; ++n) {
    assert(mgdf_verify_rows(confident, n, 0) == n);
    assert(mgdf_verify_rows(uncertain, n, 0) == (n < 2u ? n : 2u));
    assert(mgdf_verify_rows(mixed, n, 0) == (n < 4u ? n : 4u));
  }
  // Attention makes each extra row dearer in a long conversation.
  assert(mgdf_verify_rows(likely, MGDF_MAX_VERIFY, 100000) <
         mgdf_verify_rows(likely, MGDF_MAX_VERIFY, 1000));
  float third[] = {1.0f, 0.5f, 0.3f, 0.5f};
  float fallback[] = {0.25f, 0.9f, 0.95f, 0.9f};
  assert(mgdf_verify_rows(third, 5, 0) == 3);
  assert(mgdf_verify_rows(fallback, 5, 0) == 2);
  assert(mgdf_verify_rows(confident, MGDF_MAX_VERIFY + 1u, 0) == MGDF_MAX_VERIFY);
  mg15_draft d = {.slots = 4095 + MGDF_BLOCK};
  mg15_graph g = {.capacity = 65536, .draft = &d};
  g.cfg = (mg15_config){.layers = 52, .hidden = MGDF_H, .vocab = MGDF_VOCAB,
                         .intermediate = MGDF_FF, .heads = 32, .kv_heads = 2,
                         .head_dim = 128, .sliding_window = MGDF_WINDOW};
  for (uint32_t i = 0; i < g.cfg.layers; ++i) {
    g.cfg.is_sliding[i] = i % 4 != 3;
    g.layers[i].slots = g.cfg.is_sliding[i] ? 4095 : g.capacity;
    g.layers[i].input_norm = 3000 + i;
    g.layers[i].post_attn_norm = 3100 + i;
    g.layers[i].pre_ff_norm = 3200 + i;
    g.layers[i].post_ff_norm = 3300 + i;
  }
  int next = 1;
  g.scratch = (qd_scratch_pool){.context = &next, .create = count_alloc, .lowest_handle = 1};
  assert(!mg15_graph_prime(&g, 2048u, ops, MG15_MAX_OPS));
  uint64_t primed = g.scratch.bytes;
  assert(primed > 0);
  uint32_t n = 0;
  // Test the prefill threshold, partial and exact 32-row tiles, and a
  // full chunk. The assistant also appends five pairs of K/V projections.
  static const uint32_t sizes[] = {16, 1023, 1024, 1025, 1055, 1056, 1087, 1088, 2048};
  g.tap = 4096u; // Full-layer inspection retains every projection.
  for (size_t t = 0; t < sizeof sizes / sizeof sizes[0]; ++t) {
    uint32_t rows = sizes[t];
    assert(!mg15_graph_build(&g, 32019u, rows, 1, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
    uint32_t fused = 0, direct = 0, staged = 0, gate_staged = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const qd_op *op = &ops[i];
      uint32_t k = op->params[0], channels = op->params[1];
      int gate = !strcmp(op->kernel, "mg15_direct_swiglu");
      if (gate || !strcmp(op->kernel, "mg15_direct_q4")) {
        assert(k == MGDF_H || (k == MGDF_Q && channels == MGDF_H));
        assert(op->params[2] == rows && op->count == (gate ? 8u : 5u));
        assert(op->groups[0] * (gate ? 32u : 64u) == channels);
        assert(op->groups[1] == (rows + 31u) / 32u);
        assert(op->groups[2] == 1u && op->width == 64u);
        if (gate) {
          assert(channels == MGDF_FF);
          ++fused;
        } else {
          ++direct;
        }
      } else if (!strcmp(op->kernel, "mg15_q4_staged")) {
        if (rows >= 1024u) {
          assert(k == MGDF_FF || k == MGDF_TAPS * MGDF_H);
          assert(channels == MGDF_H && op->width == 128u);
        }
        ++staged;
      } else if (!strcmp(op->kernel, "mg15_q4_swiglu")) {
        ++gate_staged;
      }
    }
    uint32_t expected = 5u * g.cfg.layers + 2u * MGDF_LAYERS;
    assert(fused == (rows < 1024u ? 0u : g.cfg.layers));
    assert(direct == (rows < 1024u ? 0u : expected));
    assert(fused + gate_staged == g.cfg.layers);
    assert(direct + staged == expected + g.cfg.layers + 1u);
  }
  // Only the final output tile may shrink. The target and assistant
  // append every prompt row, including intermediate chunks with no logits.
  g.tap = 0;
  for (size_t t = 0; t < sizeof sizes / sizeof sizes[0]; ++t) {
    uint32_t rows = sizes[t];
    for (int logits = 0; logits <= 1; ++logits) {
      assert(!mg15_graph_build(&g, 2305u, rows, logits, ops, MG15_MAX_OPS, &n));
      assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
      uint32_t keep = rows >= 1024u ? 64u + rows % 64u : rows;
      uint32_t appends = 0, copies = 0, attn = 0, taps = 0, outputs = 0;
      for (uint32_t j = 0; j < n; ++j) {
        const qd_op *op = &ops[j];
        if (!strcmp(op->kernel, "mg15_draft_tap")) {
          assert(op->groups[1] == rows);
          ++taps;
        } else if (!strcmp(op->kernel, "mg15_kv_append")) {
          assert(op->params[1] == rows && op->params[2] == 2305u);
          ++appends;
        } else if (!strcmp(op->kernel, "mg15_copy_row") && op->buffers[0] == op->buffers[1]) {
          uint32_t dim = copies ? MGDF_Q : MGDF_H;
          assert(op->params[0] == keep * dim && op->params[1] == (rows - keep) * dim);
          assert(op->params[2] == 0 && op->params[1] >= op->params[0]);
          ++copies;
        } else if (!strncmp(op->kernel, "mg15_prefill_", 13)) {
          uint32_t m = ++attn == g.cfg.layers ? keep : rows;
          assert(op->params[0] == 2305u + rows - m && op->params[1] == m);
          assert(op->groups[1] == (m + 15u) / 16u);
        } else if (!strcmp(op->kernel, "mg15_argmax")) {
          ++outputs;
        }
      }
      assert(appends == g.cfg.layers + MGDF_LAYERS && taps == MGDF_TAPS);
      assert(copies == (logits && keep < rows ? 3u : 0u));
      assert(attn == g.cfg.layers - !logits && outputs == (uint32_t)logits);
    }
  }
  for (uint32_t rows = 2; rows <= MGDF_MAX_VERIFY; ++rows) {
    assert(!mg15_graph_build(&g, 32019u, rows, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    uint32_t taps = 0, head = 0, inputs = 0, projections = 0, residuals = 0;
    uint32_t attention = 0;
    uint32_t sum = 0, input = 0, elements = 0, tiles = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const qd_op *op = &ops[i];
      if (!strcmp(op->kernel, "mg15_verify_sums")) {
        input = op->buffers[0];
        sum = op->buffers[1];
        elements = op->groups[0] * op->width * 16u;
        assert(sum && op->count == 2);
        ++inputs;
      } else if (!strncmp(op->kernel, "mg15_verify_", 12)) {
        assert(op->count == 6 && op->buffers[0] == input && op->buffers[5] == sum);
        assert(elements == rows * op->params[0] && op->params[2] == rows);
        assert((uint64_t)op->params[0] * op->params[1] <= UINT32_MAX);
        assert(!(op->params[0] % 512u) && !(op->params[1] % 4u));
        assert(op->groups[0] * (op->width / 32u) * 2u == op->params[1]);
        ++projections;
      } else if (!strcmp(op->kernel, "mg15_tile_q4")) {
        assert(rows >= MGDF_TILE && op->count == 5 && op->params[2] == rows);
        assert((uint64_t)op->params[0] * op->params[1] <= UINT32_MAX);
        assert(!(op->params[0] % 256u) && op->width == 32u);
        assert(op->groups[0] * 32u == op->params[1]);
        ++tiles;
      } else {
        sum = 0;
      }
      if (strstr(op->kernel, "_gqa_")) {
        assert(attention < g.cfg.layers);
        int local = g.cfg.is_sliding[attention++];
        uint32_t pack = rows >= 5u ? 4u : local ? 1u : 2u;
        const char *name = local
            ? (pack == 4u ? "mg15_local_gqa_quad" : "mg15_local_gqa_parts")
            : (pack == 4u ? "mg15_global_gqa_quad" : "mg15_global_gqa_pair");
        assert(!strcmp(op->kernel, name));
        assert(op->groups[0] * (op->width / 32u) * pack == g.cfg.heads);
        assert(op->groups[1] == op->params[1] && op->groups[2] == rows);
      }
      if (!strcmp(op->kernel, "mg15_residual_norm")) {
        uint32_t j = residuals / 2u;
        int ff = residuals & 1u;
        assert(j < g.cfg.layers);
        uint32_t next = !ff ? g.layers[j].pre_ff_norm :
                        j + 1u < g.cfg.layers ? g.layers[j + 1u].input_norm : g.dummy;
        assert(op->buffers[2] == (ff ? g.layers[j].post_ff_norm : g.layers[j].post_attn_norm));
        assert(op->buffers[3] == next && op->params[3] == (next != g.dummy));
        assert(op->width == 256 && op->groups[1] == rows);
        ++residuals;
      }
      if (!strcmp(ops[i].kernel, "mg15_draft_tap")) {
        assert(ops[i].params[2] == taps && ops[i].groups[1] == rows);
        ++taps;
      }
      if (!strcmp(ops[i].kernel, "mg15_argmax")) {
        assert(ops[i].groups[1] == rows);
        ++head;
      }
    }
    assert(taps == MGDF_TAPS && head == 1);
    assert(attention == g.cfg.layers);
    assert(residuals == g.cfg.layers * 2u);
    if (rows < MGDF_TILE)
      assert(inputs && projections > inputs && !tiles);
    else
      assert(!inputs && !projections && tiles > 8u * g.cfg.layers);
    assert(!mgdf_graph(&g, 32019u, rows - 1u, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    const qd_op *vocab = &ops[n - 4];
    if (rows == 2u) {
      assert(!strcmp(vocab->kernel, "mg15_q4_matvec_m1"));
    } else if (rows > MGDF_TILE) {
      assert(!strcmp(vocab->kernel, "mg15_tile_q4") && vocab->params[2] == rows - 1u);
    } else {
      assert(!strcmp(ops[n - 5].kernel, "mg15_verify_sums"));
      assert(!strncmp(vocab->kernel, "mg15_verify_", 12));
      assert(vocab->params[2] == rows - 1u);
    }
    assert(vocab->params[1] == MGDF_VOCAB);
    assert(!strcmp(ops[n - 1].kernel, "vocab_topk_pass2_16"));
    assert(ops[n - 1].groups[1] == rows - 1u && g.scratch.bytes == primed);
    d.shortlist = 69732u;
    d.channels = 4096u;
    assert(!mgdf_graph(&g, 32019u, rows - 1u, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    vocab = &ops[n - 4];
    if (rows == 2u) {
      assert(!strcmp(vocab->kernel, "mg15_q4_matvec_m1"));
      assert(vocab->params[1] == MGDF_VOCAB);
    } else if (rows > MGDF_TILE) {
      assert(!strcmp(vocab->kernel, "mg15_tile_short"));
      assert(vocab->params[1] == d.shortlist && vocab->params[2] == rows - 1u);
      assert(vocab->count == 6 && vocab->buffers[5] == d.channels);
      assert(vocab->groups[0] == (d.shortlist + 31u) / 32u);
      assert(ops[n - 2].params[0] == d.shortlist);
    } else {
      char name[32];
      snprintf(name, sizeof name, "mg15_short_%u", rows - 1u);
      assert(!strcmp(vocab->kernel, name));
      assert(vocab->params[1] == d.shortlist && vocab->params[2] == rows - 1u);
      assert(vocab->count == 7 && vocab->buffers[6] == d.channels);
      assert(vocab->groups[0] * (vocab->width / 32u) * 2u == d.shortlist);
      assert(ops[n - 2].params[0] == d.shortlist);
    }
    assert(g.scratch.bytes == primed);
    d.shortlist = d.channels = 0u;
  }
  d.shortlist = 63;
  d.channels = 4096;
  assert(mgdf_graph(&g, 0, 3, ops, MG15_MAX_OPS, &n));
  d.shortlist = MGDF_VOCAB + 4u;
  assert(mgdf_graph(&g, 0, 3, ops, MG15_MAX_OPS, &n));
  d.shortlist = 65536;
  d.channels = 0;
  assert(mgdf_graph(&g, 0, 3, ops, MG15_MAX_OPS, &n));
  d.shortlist = 0;
  assert(mgdf_graph(&g, 0, 0, ops, MG15_MAX_OPS, &n));
  // Exercise both sides of the first tile and the partition cap,
  // then the window limit and the ring crossing with a partial tail.
  static const struct {
    uint32_t prefix, parts;
  } spans[] = {{0, 1}, {16, 1}, {17, 2}, {464, 15}, {465, 16},
               {2047, 16}, {2048, 16}, {4105, 16}, {32019, 16}};
  for (size_t i = 0; i < sizeof spans / sizeof spans[0]; ++i) {
    assert(!mgdf_graph(&g, spans[i].prefix, 4u, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
    uint32_t matrices = 0, merges = 0;
    for (uint32_t j = 0; j < n; ++j) {
      const qd_op *op = &ops[j];
      if (!strcmp(op->kernel, "mg15_draft_q4")) {
        assert(!(op->params[0] % 256u) && op->params[2] == MGDF_BLOCK);
        assert(op->groups[0] * op->width == op->params[1]);
        assert(op->groups[1] == 1u && op->groups[2] == 1u);
        assert(op->width == 32u || op->width == 64u);
        ++matrices;
      } else if (!strcmp(op->kernel, "mg15_draft_parts")) {
        assert(op->groups[2] == spans[i].parts && op->params[6] == spans[i].parts);
        assert(op->params[0] == spans[i].prefix && op->params[1] == MGDF_BLOCK);
        assert(j + 1u < n);
        const qd_op *merge = &ops[j + 1u];
        assert(!strcmp(merge->kernel, "mg15_attn_merge"));
        assert(merge->buffers[0] == op->buffers[3]);
        assert(merge->params[0] == spans[i].parts && merge->groups[1] == MGDF_BLOCK);
        ++merges;
      }
    }
    assert(matrices == 7u * MGDF_LAYERS && merges == MGDF_LAYERS);
  }
  assert(mgdf_graph(&g, 0, MGDF_MAX_VERIFY, ops, MG15_MAX_OPS, &n));
  assert(mg15_graph_build(&g, 0, MGDF_MAX_VERIFY + 1, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  // Even with aligned dimensions a larger vocabulary could wrap the
  // 32-bit weight index. Reject that shape before GPU submission.
  g.cfg.vocab = (UINT32_MAX / MGDF_H + 64u) & ~63u;
  assert(mg15_graph_build(&g, 0, 2, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  assert(strstr(g.error, "invalid verification matrix"));
  g.cfg.vocab = MGDF_VOCAB;
  g.draft = NULL;
  assert(mg15_graph_build(&g, 0, 2, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  qd_scratch_free(&g.scratch);
}

// Prompt batches on 8-bit inputs: every target projection from 64 rows up, one
// pack per distinct input, and nothing else.
static void test_int8(qd_op *ops, uint8_t *plan) {
  mg15_draft d = {.slots = 4095 + MGDF_BLOCK};
  mg15_graph g = {.capacity = 65536, .draft = &d, .int8_prefill = 1};
  g.cfg = (mg15_config){.layers = 52, .hidden = MGDF_H, .vocab = MGDF_VOCAB,
                         .intermediate = MGDF_FF, .heads = 32, .kv_heads = 2,
                         .head_dim = 128, .sliding_window = MGDF_WINDOW};
  for (uint32_t i = 0; i < g.cfg.layers; ++i) {
    mg15_layer_handles *l = &g.layers[i];
    g.cfg.is_sliding[i] = i % 4 != 3;
    l->slots = g.cfg.is_sliding[i] ? 4095 : g.capacity;
    l->mlp_gate = (mg15_q4){5001, 5002, 5003};
    l->mlp_up = (mg15_q4){5004, 5005, 5006};
  }
  int next = 0;
  g.scratch = (qd_scratch_pool){.context = &next, .create = sized_alloc, .lowest_handle = 1};
  assert(!mg15_graph_prime(&g, 2048u, ops, MG15_MAX_OPS));
  uint64_t primed = g.scratch.bytes;
  static const uint32_t sizes[] = {1,  8,   15,  16,   63,   64,   65,   127,
                                   128, 500, 1023, 1024, 1025, 1087, 2047, 2048};
  for (size_t t = 0; t < sizeof sizes / sizeof *sizes; ++t)
    for (int logits = 0; logits <= 1; ++logits) {
      uint32_t rows = sizes[t], n = 0, packs = 0, products = 0, glu = 0, bf16 = 0;
      uint32_t input = 0, codes = 0, steps = 0, m = 0, k = 0;
      assert(!mg15_graph_build(&g, 2305u, rows, logits, ops, MG15_MAX_OPS, &n));
      assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
      for (uint32_t i = 0; i < n; ++i) {
        const qd_op *op = &ops[i];
        if (!strcmp(op->kernel, "int8_pack")) {
          input = op->buffers[0], codes = op->buffers[1], steps = op->buffers[2];
          k = op->params[0], m = op->params[2];
          assert(op->groups[0] == k / 256u && op->groups[1] == (m + 63u) / 64u * 64u);
          assert(sizes_by_handle[input] >= (uint64_t)k * m * 2u);
          assert(sizes_by_handle[codes] >= (uint64_t)k * op->groups[1]);
          assert(sizes_by_handle[steps] >= (uint64_t)k / 256u * op->groups[1] * 16u);
          ++packs;
        } else if (!strncmp(op->kernel, "int8_", 5)) {
          // It reads the codes last packed, for the same shape.
          assert(op->count == 6 && op->buffers[0] == codes && op->buffers[5] == steps);
          assert(op->params[0] == k && op->params[2] == m && op->width == 128u);
          assert(op->groups[0] * 64u == op->params[1] && op->groups[1] == (m + 63u) / 64u);
          assert(op->buffers[4] != codes && op->buffers[4] != steps);
          if (strcmp(op->kernel, "int8_packed_q4")) {
            // The gate's product is in place before the up projection folds it.
            assert(!strcmp(ops[i - 1].kernel, "int8_packed_q4") && plan[i]);
            assert(ops[i - 1].buffers[4] == op->buffers[4] && ops[i - 1].buffers[1] == 5001);
            assert(op->buffers[1] == 5004 && op->params[1] == MGDF_FF);
            ++glu;
          }
          ++products;
        } else if (!strcmp(op->kernel, "mg15_q4_staged") || !strcmp(op->kernel, "mg15_direct_q4") ||
                   !strcmp(op->kernel, "mg15_q4_swiglu") || !strcmp(op->kernel, "mg15_direct_swiglu")) {
          ++bf16;
        } else {
          assert(!codes || (op->buffers[0] != codes && op->buffers[0] != steps));
        }
      }
      // Without logits the last layer stops at its keys and values.
      uint32_t full = g.cfg.layers - !logits, assistant = 1u + 2u * MGDF_LAYERS;
      int on = rows >= 64u;
      assert(packs == (on ? 4u * full + !logits : 0u));
      assert(products == (on ? 8u * full + 2u * !logits : 0u) && glu == (on ? full : 0u));
      if (rows >= 16u)
        assert(bf16 == assistant + (on ? 0u : 7u * full + 2u * !logits));
    }
  // Drafts are verified on the decode path.
  uint32_t n = 0;
  assert(!mg15_graph_build(&g, 100u, MGDF_MAX_VERIFY, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  for (uint32_t i = 0; i < n; ++i)
    assert(strncmp(ops[i].kernel, "int8_", 5));
  qd_scratch_free(&g.scratch);
}


int main(void) {
  const char *tmp = getenv("TMPDIR");
  char dir[1024];
  snprintf(dir, sizeof dir, "%s/quench-mg15-test-XXXXXX", tmp && *tmp ? tmp : "/tmp");
  assert(mkdtemp(dir));

  const char *good_cfg =
      "{"
      "\"model_type\":\"muse_glimmer\","
      "\"quantization_config\":{\"quant_method\":\"fractional_q4\",\"format\":\"packed\",\"bits\":4,\"group_size\":256},"
      "\"text_config\":{"
      "\"model_type\":\"muse_glimmer_text\","
      "\"hidden_size\":256,\"intermediate_size\":256,\"vocab_size\":64,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
      "\"head_dim\":128,\"sliding_window\":2048,\"max_position_embeddings\":4096,"
      "\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,"
      "\"output_multiplier\":0.19611613513818404,\"final_logit_softcapping\":20.0,"
      "\"hidden_activation\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false,"
      "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
      "\"layer_rope_theta\":[500000.0,0]"
      "}}";
  write_text(dir, "config.json", good_cfg);
  write_synthetic_shard(dir, 0);

  char err[512];
  mg15_config c;
  assert(!mg15_parse_config(dir, &c, err, sizeof err));
  assert(c.layers == 2 && c.is_sliding[0] && !c.is_sliding[1]);
  assert(c.rope_theta[0] == 500000.0f && c.rope_theta[1] == 0.0f);
  assert(mg15_sliding_layers(&c) == 1);
  assert(mg15_sliding_slots(&c, 4096, 64) == 2048 + 63);
  assert(mg15_sliding_slots(&c, 1024, 64) == 1024);
  assert(!mg15_validate_checkpoint(dir, err, sizeof err));

  // Verify misaligned packed tensor is rejected.
  write_synthetic_shard(dir, 4);
  assert(mg15_validate_checkpoint(dir, err, sizeof err) != 0);
  assert(strstr(err, "8-byte aligned"));

  // Verify bad quant_method, group_size, and NoPE mismatch are rejected.
  write_text(dir, "config.json",
             "{\"model_type\":\"muse_glimmer_text\","
             "\"quantization_config\":{\"quant_method\":\"nvfp4\",\"format\":\"packed\",\"bits\":4,\"group_size\":256}}");
  assert(mg15_parse_config(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "fractional_q4"));

  write_text(dir, "config.json",
             "{\"model_type\":\"muse_glimmer_text\","
             "\"quantization_config\":{\"quant_method\":\"fractional_q4\",\"format\":\"packed\",\"bits\":4,\"group_size\":64}}");
  assert(mg15_parse_config(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "group_size"));

  // Verify graph builder, scratch pool reuse across lengths, and barrier planning.
  mg15_graph g = {0};
  g.cfg = c;
  write_text(dir, "config.json", good_cfg);
  assert(!mg15_parse_config(dir, &g.cfg, err, sizeof err));
  g.capacity = 4096;
  g.dummy = g.io_ids = g.logits = g.token = 1u;
  int next = 1;
  g.scratch = (qd_scratch_pool){.create = count_alloc, .context = &next, .lowest_handle = 1};
  for (uint32_t i = 0; i < g.cfg.layers; ++i) {
    g.layers[i].kc = g.layers[i].vc = 1u;
    g.layers[i].slots = g.cfg.is_sliding[i] ? 2048 + 255 : 4096;
    g.layers[i].input_norm = g.layers[i].post_attn_norm = 1u;
    g.layers[i].pre_ff_norm = g.layers[i].post_ff_norm = 1u;
    g.layers[i].q = g.layers[i].k = g.layers[i].v = g.layers[i].gate = g.layers[i].o = (mg15_q4){1, 1, 1};
    g.layers[i].mlp_gate = g.layers[i].mlp_up = g.layers[i].mlp_down = (mg15_q4){1, 1, 1};
  }
  g.embed = g.head = (mg15_q4){1, 1, 1};
  g.final_norm = 1u;

  qd_op *ops = calloc(MG15_MAX_OPS, sizeof *ops);
  uint8_t *plan = calloc(MG15_MAX_OPS, sizeof *plan);
  assert(ops && plan);
  assert(!mg15_graph_prime(&g, 256u, ops, MG15_MAX_OPS));
  uint64_t primed = g.scratch.bytes;
  assert(primed > 0);
  uint32_t nops = 0;
  uint32_t shapes[] = {1, 2, 7, 15, 16, 33, 64, 127, 128, 129, 255, 256};
  for (size_t i = 0; i < sizeof shapes / sizeof *shapes; ++i) {
    assert(!mg15_graph_build(&g, 0u, shapes[i], 1, ops, MG15_MAX_OPS, &nops));
    assert(nops > 0);
    unsigned staged = 0, prefill = 0, fused = 0;
    for (uint32_t j = 0; j < nops; ++j) {
      if (!strcmp(ops[j].kernel, "mg15_q4_staged")) {
        ++staged;
        assert(ops[j].groups[1] == (shapes[i] + 63) / 64);
        assert(ops[j].width == 128);
      } else if (!strcmp(ops[j].kernel, "mg15_q4_swiglu")) {
        ++fused;
        assert(ops[j].groups[0] == g.cfg.intermediate / 32);
        assert(ops[j].groups[1] == (shapes[i] + 63) / 64);
        assert(ops[j].width == 128 && ops[j].count == 8);
      } else if (!strncmp(ops[j].kernel, "mg15_prefill_", 13)) {
        ++prefill;
        assert(ops[j].groups[0] == g.cfg.heads && ops[j].width == 32);
        assert(ops[j].groups[1] == (shapes[i] + 15) / 16);
      }
    }
    assert(staged == (shapes[i] >= 16 ? 6 * g.cfg.layers : 0));
    assert(fused == (shapes[i] >= 16 ? g.cfg.layers : 0));
    assert(prefill == (shapes[i] >= 16 ? g.cfg.layers : 0));
    assert(!qd_plan_ops(ops, nops, plan));
    assert(g.scratch.bytes == primed);
    assert(!mg15_graph_build(&g, 2500u, shapes[i], 1, ops, MG15_MAX_OPS, &nops));
    assert(!qd_plan_ops(ops, nops, plan));
    assert(g.scratch.bytes == primed);
  }
  assert(mg15_decode_parts(100, 1, 1, 2048) == 1);
  assert(mg15_decode_parts(3000, 1, 1, 2048) == 16);
  assert(mg15_decode_parts(4096, 1, 0, 2048) == 64);

  qd_scratch_free(&g.scratch);
  g.scratch = (qd_scratch_pool){.create = count_alloc, .context = &next, .lowest_handle = 1};
  // Production GQA ratio, including an incomplete final query tile.
  g.cfg.heads = 32;
  g.cfg.kv_heads = 2;
  assert(!mg15_graph_build(&g, 2500u, 129u, 1, ops, MG15_MAX_OPS, &nops));
  unsigned local = 0, global = 0;
  for (uint32_t j = 0; j < nops; ++j) {
    if (!strcmp(ops[j].kernel, "mg15_prefill_local")) {
      ++local;
      assert(ops[j].groups[0] == 16 && ops[j].width == 64);
    } else if (!strcmp(ops[j].kernel, "mg15_prefill_global")) {
      ++global;
      assert(ops[j].groups[0] == 8 && ops[j].width == 128);
    }
  }
  assert(local == 1 && global == 1);
  // Verify exactly one output for each contiguous query head, including
  // non-power-of-two head ratios where packing must fall back.
  for (uint32_t group = 1; group <= 16; ++group) {
    g.cfg.heads = 2 * group;
    for (uint32_t m = 1; m <= 4; ++m) {
      assert(!mg15_graph_build(&g, 2500u, m, 1, ops, MG15_MAX_OPS, &nops));
      unsigned seen = 0;
      for (uint32_t j = 0; j < nops; ++j) {
        const qd_op *op = &ops[j];
        if (!strstr(op->kernel, "_gqa_"))
          continue;
        ++seen;
        uint32_t pack = strstr(op->kernel, "quad") ? 4 : strstr(op->kernel, "pair") ? 2 : 1;
        uint32_t queries = pack * (op->width / 32u);
        assert(queries && group % queries == 0);
        assert(op->groups[0] * queries == g.cfg.heads && op->groups[2] == m);
      }
      assert(seen == g.cfg.layers);
    }
  }
  qd_scratch_free(&g.scratch);
  test_assistant(ops, plan);
  test_int8(ops, plan);
  free(ops);
  free(plan);
  char rm[1100];
  snprintf(rm, sizeof rm, "%s/config.json", dir);
  unlink(rm);
  snprintf(rm, sizeof rm, "%s/model.safetensors", dir);
  unlink(rm);
  rmdir(dir);
  puts("muse_glimmer_config_test: ok");
  return 0;
}
