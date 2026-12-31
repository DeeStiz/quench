// GPU-free. Runs the Qwen4 graph builder (src/decode_build.c) on synthetic
// checkpoints of several layer counts and layer-kind patterns, against a
// counting stand-in for the stage device: no Metal, no weights, no model.
// It checks that the builder's per-layer tables follow the configured layer
// count (docs/qwen4-dimensions.md), and that the largest accepted model stays
// inside the fixed limits: the binding table, the decode loop's op buffer and
// the scratch the planner assumes.
//
//   qwen4_graph_test          run the checks
//   qwen4_graph_test --dump   print one line per built graph (op count and a
//                             hash of every op) for an A/B of two builds
#include "../src/ple_layout.h"
#include "../src/decode_graph.h"
#include "../src/checkpoint.h"
#include "../src/exl3_banks.h"
#include "../src/dflash.h"
#include "../src/ggml_types.h"
#include "../src/gguf.h"
#include "../src/qwen4_config.h"
#include "../src/tuning.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The sizes are written out here rather than taken from src/qwen4_config.h:
// they are the released checkpoints' tensor shapes, which the builder must
// keep accepting.
enum {
  TEST_MAX_LAYERS = Q4_MAX_LAYERS,
  TEST_MAX_OPS = QD_MAX_OPS,
  HIDDEN = 2048,
  STREAMS = 8192,
  VOCAB = 248320,
  CAPACITY = 8192,
  CHUNK = 2048,
};

// ---- Stage device stand-in --------------------------------------------------

enum { MAX_BUFFERS = 1 << 17 };
static struct {
  size_t size;
  void *data;
} buffers[MAX_BUFFERS];
static uint32_t buffer_count = 1; // handle 0 stays unused
static const char *architecture = "applegpu_g17s";

static int mock_buffer(void *ctx, size_t bytes) {
  (void)ctx;
  if (buffer_count == MAX_BUFFERS)
    return -1;
  buffers[buffer_count].size = bytes;
  return (int)buffer_count++;
}

// Roles are checked for a mapping when created; nothing here reads or writes
// one, so every role shares a page.
static void *mock_data(void *ctx, unsigned index) {
  (void)ctx;
  static uint8_t page[16384];
  return index && index < buffer_count ? page : NULL;
}

static const void *mock_mapped_data(void *ctx, unsigned index) {
  return mock_data(ctx, index);
}

static int mock_seal_buffer(void *ctx, unsigned index) {
  (void)ctx;
  return index && index < buffer_count ? 0 : -1;
}

static const char *mock_architecture(void *ctx) {
  (void)ctx;
  return architecture;
}

static const qd_stage_hooks mock_hooks = {
    .buffer = mock_buffer,
    .data = mock_data,
    .mapped_data = mock_mapped_data,
    .seal_buffer = mock_seal_buffer,
    .architecture = mock_architecture,
};

static void reset_device(void) {
  memset(buffers, 0, (size_t)buffer_count * sizeof *buffers);
  buffer_count = 1;
}

// ---- Synthetic checkpoint -----------------------------------------------------

typedef struct {
  uint32_t layers;
  uint8_t kinds[Q4_MAX_LAYERS];
  int q8_projections; // 35B oQ4 attention and DeltaNet projections
  int exl3;    // EXL3 after packing each expert bank
  int trellis; // every projection the builder accepts as oQh trellis words
  int head;    // the MTP draft head
  int dflash;  // the DFlash2 draft model
  int aligned; // "@aligned" copies of the shared down projection
} spec;

static uint32_t bound;
static qd_model *model;

static void die(const char *what) {
  fprintf(stderr, "qwen4_graph_test: %s: %s\n", what, model ? qd_error(model) : "");
  exit(1);
}

static void bind(uint64_t bytes, const char *format, ...) {
  char name[256];
  va_list args;
  va_start(args, format);
  vsnprintf(name, sizeof name, format, args);
  va_end(args);
  int handle = mock_buffer(NULL, bytes);
  if (handle < 0 || qd_bind_weight(model, name, (uint32_t)handle, bytes, 0))
    die(name);
  ++bound;
}

// base.{weight,scales,biases}<suffix> of experts stacked [n, k] matrices.
static uint64_t hyper_group = 64; // weights a scale in the hyper-connections
static uint32_t shared_bits = 8, shared_group = 128;
static uint32_t expert_type[3]; // GGML types of gate, up and down, or 0 for MLX's 4 bits

static void affine(const char *base, const char *suffix, uint64_t experts, uint64_t k,
                   uint64_t n, uint64_t bits, uint64_t group) {
  bind(experts * n * k * bits / 8, "%s.weight%s", base, suffix);
  bind(experts * n * (k / group) * 2, "%s.scales%s", base, suffix);
  bind(experts * n * (k / group) * 2, "%s.biases%s", base, suffix);
}

// 256 stacked [n, k] matrices in ggml's blocks, as the binder describes them.
static void packed(const char *base, uint32_t type, uint64_t k, uint64_t n) {
  const uint64_t shape[] = {k, n, 256};
  uint64_t values, bytes;
  char name[256];
  if (qg_tensor_bytes(type, 3, shape, &values, &bytes))
    die(base);
  snprintf(name, sizeof name, "%s.weight", base);
  bind(bytes, "%s", name);
  qd_db_set_meta(model, name, (uint8_t)(QD_TYPE_GGML + type), 3, 256, n);
}

// base.tq_{words,rscale,isign,osign}: 24-bit codes per 256-value tile.
static void trellis(const char *base, uint64_t experts, uint64_t k, uint64_t full) {
  int routed = experts > 1;
  bind(24 * (experts * full * k / 256) * 4, "%s.tq_words", base);
  bind(experts * full * 4, "%s.tq_rscale", base);
  bind((routed && k == 512 ? experts : 1) * (k / 32) * 4, "%s.tq_isign", base);
  bind(experts * (full / 128) * 4 * 4, "%s.tq_osign", base);
}

static void exl3_tensor(const char *base, const char *field, uint8_t type, uint64_t rows,
                        uint64_t columns, uint64_t depth) {
  char name[256];
  snprintf(name, sizeof name, "%s.%s", base, field);
  uint64_t count = rows * (columns ? columns : 1) * (depth ? depth : 1);
  bind(count * (type == QD_TYPE_U32 || type == QD_TYPE_I32 ? 4 : 2), "%s", name);
  qd_db_set_meta(model, name, type, depth ? 3 : columns ? 2 : 1, rows, columns);
}

static void exl3_matrix(const char *base, uint64_t k, uint64_t n, uint32_t bits) {
  if (!bits) {
    exl3_tensor(base, "weight", QD_TYPE_F16, n, k, 0);
    return;
  }
  exl3_tensor(base, "trellis", QD_TYPE_I16, k / 16, n / 16, bits * 16);
  exl3_tensor(base, "suh", QD_TYPE_F16, k, 0, 0);
  exl3_tensor(base, "svh", QD_TYPE_F16, n, 0, 0);
  exl3_tensor(base, "mul1", QD_TYPE_I32, 1, 0, 0);
}

// A projection the builder takes as trellis words when they exist.
static void projection(const spec *s, const char *base, uint64_t k, uint64_t n,
                       uint64_t bits, uint64_t group) {
  if (s->exl3)
    exl3_matrix(base, k, n, n % 128 || strstr(base, ".ple.") ? 0 : 8);
  else if (s->trellis && n % 128 == 0)
    trellis(base, 1, k, n);
  else
    affine(base, "", 1, k, n, bits, group);
}

static void hyper(const spec *s, const char *base, int inject) {
  char name[200];
  bind(STREAMS * 2, "%s.hc_norm.weight", base);
  if (s->exl3) {
    exl3_tensor(base, "input_mix_weight_down.weight", QD_TYPE_F16, 256, STREAMS, 0);
    exl3_tensor(base, "input_mix_weight_up.weight", QD_TYPE_F16, STREAMS, 256, 0);
    if (inject)
      exl3_tensor(base, "block_inject_weight.weight", QD_TYPE_F16, 4, STREAMS, 0);
    return;
  }
  snprintf(name, sizeof name, "%s.input_mix_weight_down", base);
  affine(name, "", 1, STREAMS, 256, 8, hyper_group);
  snprintf(name, sizeof name, "%s.input_mix_weight_up", base);
  affine(name, "", 1, 256, STREAMS, 8, hyper_group);
  if (inject) {
    snprintf(name, sizeof name, "%s.block_inject_weight", base);
    affine(name, "", 1, STREAMS, 4, 8, hyper_group);
  }
}

static void layer(const spec *s, const char *base, uint32_t kind) {
  char name[200];
  snprintf(name, sizeof name, "%s.attn_hyper_connection", base);
  hyper(s, name, 1);
  snprintf(name, sizeof name, "%s.mlp_hyper_connection", base);
  hyper(s, name, 1);
  uint32_t bits = s->q8_projections ? 8 : 4;
  if (kind == QD_LINEAR) {
    static const struct {
      const char *name;
      uint64_t k, n;
    } p[] = {{"in_proj_qkv", HIDDEN, 8192}, {"in_proj_z", HIDDEN, 4096},
             {"in_proj_a", HIDDEN, 32},     {"in_proj_b", HIDDEN, 32},
             {"out_proj", 4096, HIDDEN}};
    for (size_t j = 0; j < sizeof p / sizeof *p; ++j) {
      snprintf(name, sizeof name, "%s.linear_attn.%s", base, p[j].name);
      projection(s, name, p[j].k, p[j].n, bits, 64);
    }
    bind(STREAMS * 4 * 2, "%s.linear_attn.conv1d.weight", base);
    bind(32 * 2, "%s.linear_attn.A_log", base);
    bind(32 * 2, "%s.linear_attn.dt_bias", base);
    bind(128 * 2, "%s.linear_attn.norm.weight", base);
  } else {
    static const struct {
      const char *name;
      uint64_t k, n;
    } p[] = {{"q_proj", HIDDEN, 8192}, {"k_proj", HIDDEN, 512},
             {"v_proj", HIDDEN, 512},  {"o_proj", 4096, HIDDEN}};
    for (size_t j = 0; j < sizeof p / sizeof *p; ++j) {
      snprintf(name, sizeof name, "%s.self_attn.%s", base, p[j].name);
      projection(s, name, p[j].k, p[j].n, bits, 64);
    }
    snprintf(name, sizeof name, "%s.self_attn.indexer.index_qk_proj", base);
    if (s->exl3) {
      exl3_matrix(name, HIDDEN, 640, 8);
    } else if (s->trellis) {
      trellis(name, 1, HIDDEN, 640);
    } else {
      affine(name, "", 1, HIDDEN, 640, bits, 64);
      affine(name, "[512:640]", 1, HIDDEN, 128, bits, 64); // the binder's derived view
    }
    bind(256 * 2, "%s.self_attn.q_norm.weight", base);
    bind(256 * 2, "%s.self_attn.k_norm.weight", base);
    bind(128 * 2, "%s.self_attn.indexer.k_layernorm.weight", base);
    bind(128 * 2, "%s.self_attn.indexer.q_layernorm.weight", base);
  }
  bind(256 * HIDDEN * 2, "%s.mlp.gate.weight", base);
  snprintf(name, sizeof name, "%s.mlp.shared_expert_gate", base);
  if (s->exl3)
    exl3_matrix(name, HIDDEN, 1, 0);
  else
    affine(name, "", 1, HIDDEN, 1, 8, 64);
  if (s->trellis) {
    snprintf(name, sizeof name, "%s.mlp.switch_mlp.gate_up_proj", base);
    trellis(name, 256, HIDDEN, 1024);
    snprintf(name, sizeof name, "%s.mlp.switch_mlp.down_proj", base);
    trellis(name, 256, 512, HIDDEN);
    snprintf(name, sizeof name, "%s.mlp.shared_expert.gate_up_proj", base);
    trellis(name, 1, HIDDEN, 1024);
    snprintf(name, sizeof name, "%s.mlp.shared_expert.down_proj", base);
    trellis(name, 1, 512, HIDDEN);
    return;
  }
  static const char *const parts[] = {"gate_proj", "up_proj", "down_proj"};
  for (int shared = 0; shared < 2; ++shared)
    for (int j = 0; j < 3; ++j) {
      snprintf(name, sizeof name, "%s.mlp.%s.%s", base,
               shared ? "shared_expert" : "switch_mlp", parts[j]);
      if (s->exl3) {
        uint64_t k = j == 2 ? 512 : HIDDEN, n = j == 2 ? HIDDEN : 512;
        if (shared)
          exl3_matrix(name, k, n, 8);
        else {
          exl3_tensor(name, "trellis", QD_TYPE_I16, 256 * k * n / 4, 0, 0);
          exl3_tensor(name, "offsets", QD_TYPE_U32, 256, 3, 0);
          exl3_tensor(name, "suh", QD_TYPE_F16, 256, k, 0);
          exl3_tensor(name, "svh", QD_TYPE_F16, 256, n, 0);
        }
        continue;
      }
      if (!shared && expert_type[j]) {
        packed(name, expert_type[j], j == 2 ? 512 : HIDDEN, j == 2 ? HIDDEN : 512);
        continue;
      }
      affine(name, "", shared ? 1 : 256, j == 2 ? 512 : HIDDEN, j == 2 ? HIDDEN : 512,
             shared ? shared_bits : 4, shared ? shared_group : 64);
    }
  if (s->aligned) {
    bind((uint64_t)HIDDEN * 512 * shared_bits / 8, "%s.mlp.shared_expert.down_proj.weight@aligned", base);
    bind((uint64_t)HIDDEN * (512 / shared_group) * 2, "%s.mlp.shared_expert.down_proj.scales@aligned", base);
    bind((uint64_t)HIDDEN * (512 / shared_group) * 2, "%s.mlp.shared_expert.down_proj.biases@aligned", base);
  }
}

static void draft_model(void) {
  bind((uint64_t)HIDDEN * 5 * HIDDEN * 2, "dflash.fc.weight");
  bind(HIDDEN * 2, "dflash.hidden_norm.weight");
  bind(HIDDEN * 2, "dflash.norm.weight");
  bind(256 * HIDDEN * 2, "dflash.candidate_selector.hidden_projection.weight");
  for (uint32_t l = 0; l < QD_DFLASH_LAYERS; ++l) {
    static const struct {
      const char *name;
      uint64_t values;
    } t[] = {{"input_layernorm.weight", HIDDEN},
             {"post_attention_layernorm.weight", HIDDEN},
             {"attention_conv.base_kernel", 4 * HIDDEN},
             {"attention_conv.kernel_projection.weight", 512 * HIDDEN},
             {"self_attn.q_proj.weight", (uint64_t)HIDDEN * HIDDEN},
             {"self_attn.k_proj.weight", 256 * HIDDEN},
             {"self_attn.v_proj.weight", 256 * HIDDEN},
             {"self_attn.o_proj.weight", (uint64_t)HIDDEN * HIDDEN},
             {"self_attn.q_norm.weight", 128},
             {"self_attn.k_norm.weight", 128},
             {"mlp_conv.base_kernel", 4 * HIDDEN},
             {"mlp_conv.kernel_projection.weight", 512 * HIDDEN},
             {"mlp.gate_proj.weight", 6144ull * HIDDEN},
             {"mlp.up_proj.weight", 6144ull * HIDDEN},
             {"mlp.down_proj.weight", 6144ull * HIDDEN}};
    for (size_t j = 0; j < sizeof t / sizeof *t; ++j)
      bind(t[j].values * 2, "dflash.layers.%u.%s", l, t[j].name);
  }
}

static uint32_t ple_row = QD_PLE_ROW_Q4;

// The engine's settings (src/engine.c setup) on a synthetic checkpoint.
static void open_capacity(const spec *s, uint32_t capacity, int fast, int quant) {
  reset_device();
  bound = 0;
  model = qd_model_new_hooks(capacity, s->layers, s->kinds, 1, &mock_hooks);
  if (!model)
    die("qd_model_new");
  if (qd_model_set_ple_row(model, ple_row))
    die("qd_model_set_ple_row");
  char name[200];
  for (uint32_t i = 0; i < s->layers; ++i) {
    snprintf(name, sizeof name, "language_model.model.layers.%u", i);
    layer(s, name, s->kinds[i]);
  }
  hyper(s, "language_model.model.hyper_connection_mixer", 0);
  const char *ple = "language_model.model.layers.1.ple";
  if (s->exl3)
    exl3_tensor(ple, "ple_embedding.ngram_embedding.head_bias", QD_TYPE_F16, 16, 128, 0);
  if (ple_row == QD_PLE_ROW_Q4)
    bind(2, "%s.ple_embedding.ngram_embedding.weight_scale", ple);
  bind(STREAMS * 4 * 2, "%s.conv1d.weight", ple);
  snprintf(name, sizeof name, "%s.key_proj", ple);
  projection(s, name, HIDDEN, 8192, 8, 64);
  snprintf(name, sizeof name, "%s.value_proj", ple);
  projection(s, name, HIDDEN, HIDDEN, 8, 64);
  bind(STREAMS * 2, "%s.norm_key.weight", ple);
  bind(STREAMS * 2, "%s.norm_query.weight", ple);
  bind(STREAMS * 2, "%s.norm_conv.weight", ple);
  static const char *const tables[] = {"language_model.model.embed_tokens",
                                       "language_model.lm_head"};
  if (s->exl3) {
    exl3_tensor(tables[0], "trellis", QD_TYPE_I16, VOCAB, 776, 0);
    exl3_tensor(tables[0], "signs", QD_TYPE_F16, 8, 256, 0);
    exl3_matrix(tables[1], HIDDEN, VOCAB, 5);
  } else {
    for (int j = 0; j < 2; ++j) {
      bind((uint64_t)VOCAB * (j ? 384 : 512) * 4, "%s.weight", tables[j]);
      bind((uint64_t)VOCAB * 32 * 2, "%s.scales", tables[j]);
      bind((uint64_t)VOCAB * 32 * 2, "%s.biases", tables[j]);
    }
  }
  if (s->head) {
    layer(s, "mtp.layers.0", QD_ATTENTION);
    hyper(s, "mtp.hyper_connection_mixer", 0);
    bind(HIDDEN * 2, "mtp.pre_fc_norm_embedding.weight");
    bind(STREAMS * 2, "mtp.pre_fc_norm_hidden.weight");
    if (s->exl3) {
      exl3_matrix("mtp.fc_embedding", HIDDEN, HIDDEN, 6);
      exl3_matrix("mtp.fc_hidden", HIDDEN, HIDDEN, 6);
    } else {
      affine("mtp.fc_embedding", "", 1, HIDDEN, HIDDEN, 8, 64);
      affine("mtp.fc_hidden", "", 1, HIDDEN, HIDDEN, 8, 64);
    }
  }
  if (s->dflash) {
    // The taps of the released draft on 40 layers; the first layers otherwise.
    static const uint32_t released[QD_DFLASH_TAPS] = {1, 24, 28, 32, 39};
    static const uint32_t first[QD_DFLASH_TAPS] = {1, 2, 3, 4, 5};
    draft_model();
    qd_model_dflash(model, 248319, s->layers == 40 ? released : first);
  }
  if (qd_model_max_rows(model, CHUNK))
    die("qd_model_max_rows");
  qd_model_long_attention(model, 32, 1);
  qd_model_fast_decode(model, fast);
  qd_model_quant_kv(model, quant);
  qd_model_deferred_delta(model, 1);
  qd_model_own_state(model, 1);
  if (qd_prepare(model))
    die("qd_prepare");
  for (uint32_t i = 0; i < s->layers; ++i) {
    if (s->kinds[i] != QD_ATTENTION)
      continue;
    uint32_t unused = 0;
    snprintf(name, sizeof name, "state.layers.%u.pooled", i);
    if (!qd_binding(model, name, &unused))
      die("own_state allocated dead pooled buffer");
    snprintf(name, sizeof name, "state.layers.%u.block_positions", i);
    if (!qd_binding(model, name, &unused))
      die("own_state allocated dead block_positions buffer");
    break;
  }
}

static void close_model(void) {
  qd_model_free(model);
  model = NULL;
}

// ---- Graphs ---------------------------------------------------------------------

static qd_op ops[TEST_MAX_OPS];
static uint32_t most_ops;
static int dumping;
static const char *label_prefix;

static uint64_t fnv(uint64_t h, const void *data, size_t size) {
  const uint8_t *p = data;
  for (size_t i = 0; i < size; ++i)
    h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

static uint32_t built(int status, uint32_t count, const char *format, ...) {
  char label[128];
  va_list args;
  va_start(args, format);
  vsnprintf(label, sizeof label, format, args);
  va_end(args);
  if (status)
    die(label);
  if (count > most_ops)
    most_ops = count;
  if (dumping) {
    uint64_t h = 14695981039346656037ull;
    for (uint32_t i = 0; i < count; ++i) {
      h = fnv(h, ops[i].kernel, strlen(ops[i].kernel) + 1);
      h = fnv(h, ops[i].buffers, ops[i].count * sizeof *ops[i].buffers);
      h = fnv(h, ops[i].params, sizeof ops[i].params);
      h = fnv(h, ops[i].groups, sizeof ops[i].groups);
      h = fnv(h, &ops[i].width, sizeof ops[i].width);
    }
    printf("%s %s ops=%u hash=%016llx\n", label_prefix, label, count,
           (unsigned long long)h);
  }
  return count;
}

// Every graph shape the decode loop builds: prefill chunks, single- and
// multi-row verification, plain decode, rollback and the draft blocks, at
// positions that take dense, masked and selected attention.
static void build_all(const spec *s) {
  static const uint32_t positions[] = {0, 3, 1028, 1031, 2600, 6000};
  static const uint32_t chunks[] = {1, 8, 9, 43, 64, 512, CHUNK};
  uint32_t count, starts[8], segments;
  for (size_t p = 0; p < sizeof positions / sizeof *positions; ++p) {
    uint32_t at = positions[p];
    for (uint32_t bank = 0; bank < 2; ++bank) {
      for (uint32_t rows = 1; rows <= QD_VERIFY_ROWS; ++rows) {
        qd_model_pending_delta(model, rows > 1 && bank ? rows - 1 : 0);
        built(qd_build_verify_rows(model, at, bank, rows, ops, TEST_MAX_OPS, &count),
              count, "verify position=%u bank=%u rows=%u", at, bank, rows);
      }
      qd_model_pending_delta(model, 0);
      built(qd_build(model, at, bank, ops, TEST_MAX_OPS, &count), count,
            "decode position=%u bank=%u", at, bank);
    }
    for (size_t c = 0; c < sizeof chunks / sizeof *chunks; ++c)
      for (uint32_t remaining = 0; remaining <= 4096; remaining += 4096) {
        if (at + chunks[c] > CAPACITY)
          continue;
        built(qd_build_prefill_chunk(model, at, (uint32_t)(p & 1), chunks[c], remaining,
                                     ops, TEST_MAX_OPS, &count),
              count, "prefill position=%u rows=%u remaining=%u", at, chunks[c],
              remaining);
      }
  }
  for (uint32_t keep = 1; keep < QD_VERIFY_ROWS; ++keep)
    built(qd_build_restore(model, 1028, keep & 1, keep, ops, TEST_MAX_OPS, &count),
          count, "restore rows=%u", keep);
  if (s->head) {
    qd_block b = {.vocab_limit = 32768};
    for (uint32_t keep = 1; keep <= 3; ++keep) {
      b.restore_count = keep, b.restore_position = 1028, b.flush_delta = keep;
      b.fold_rows = keep, b.fold_offset = 1028, b.predicts = keep, b.predict_offset = 1031;
      built(qd_build_block(model, &b, ops, TEST_MAX_OPS, &count, starts, &segments), count,
            "block rows=%u", keep);
    }
    built(qd_build_head(model, 2600, 1, 1, VOCAB, ops, TEST_MAX_OPS, &count, NULL), count,
          "head predict");
    built(qd_build_prime(model, 2600, CHUNK, 1, ops, TEST_MAX_OPS, &count), count,
          "head prime rows=%u", (unsigned)CHUNK);
  }
  if (s->dflash) {
    static const uint32_t commits[] = {1, 8, 16, 17, 512, CHUNK};
    for (size_t c = 0; c < sizeof commits / sizeof *commits; ++c)
      built(qd_build_dflash_commit(model, 1028, commits[c], ops, TEST_MAX_OPS, &count),
            count, "dflash commit rows=%u", commits[c]);
    for (uint32_t keep = 0; keep < QD_VERIFY_ROWS; ++keep) {
      qd_dflash_block b = {.restore_count = keep, .restore_position = 1028,
                           .flush_delta = keep, .commit_rows = keep + 1,
                           .commit_position = 1028, .draft_prefix = 1029 + keep,
                           .do_draft = 1};
      built(qd_build_dflash_block(model, &b, ops, TEST_MAX_OPS, &count, starts, &segments),
            count, "dflash block rows=%u", keep);
      b.shortlist = 1;
      built(qd_build_dflash_block(model, &b, ops, TEST_MAX_OPS, &count, starts, &segments),
            count, "dflash shortlist block rows=%u", keep);
    }
  }
}

// kinds from a pattern of 'L' and 'A', repeated to layers.
static spec make(uint32_t layers, const char *pattern, int trellis, int head, int dflash) {
  spec s = {.layers = layers, .trellis = trellis, .head = head, .dflash = dflash,
            .aligned = !trellis};
  size_t n = strlen(pattern);
  for (uint32_t i = 0; i < layers; ++i)
    s.kinds[i] = pattern[i % n] == 'A' ? QD_ATTENTION : QD_LINEAR;
  return s;
}

typedef struct {
  uint32_t bound, most_ops, prefill_ops, verify_ops, buffers;
  uint64_t scratch;
} totals;

static totals run(const spec *s, const char *prefix) {
  char label[96];
  snprintf(label, sizeof label, "%s layers=%u %s%s%s", prefix, s->layers,
           s->exl3 ? "EXL3" : s->trellis ? "trellis" : "affine", s->head ? "+mtp" : "",
           s->dflash ? "+dflash" : "");
  label_prefix = label;
  most_ops = 0;
  open_capacity(s, CAPACITY, 1, 0);
  build_all(s);
  totals t = {.bound = bound, .most_ops = most_ops, .buffers = buffer_count,
              .scratch = qd_model_scratch_bytes(model)};
  // One full prefill chunk and one eight-row verification, for the per-layer
  // checks: every op belongs to a layer the configuration names.
  uint32_t count;
  if (qd_build_prefill_chunk(model, 0, 0, 43, 0, ops, TEST_MAX_OPS, &count))
    die("prefill");
  t.prefill_ops = count;
  int last = -1;
  for (uint32_t i = 0; i < count; ++i) {
    int at = qd_prefill_layer(model, i);
    if (at < last || at > (int)s->layers) {
      fprintf(stderr, "%s: op %u belongs to layer %d after %d\n", label, i, at, last);
      exit(1);
    }
    last = at;
  }
  if (last != (int)s->layers) {
    fprintf(stderr, "%s: the last op belongs to layer %d, not the head\n", label, last);
    exit(1);
  }
  if (qd_build_verify_rows(model, 1028, 0, 8, ops, TEST_MAX_OPS, &count))
    die("verify");
  t.verify_ops = count;
  if (dumping)
    printf("%s bindings=%u buffers=%u scratch=%llu most_ops=%u\n", label, t.bound,
           t.buffers, (unsigned long long)t.scratch, t.most_ops);
  close_model();
  return t;
}

#define CHECK(condition, ...)                                                    \
  do {                                                                           \
    if (!(condition)) {                                                          \
      fprintf(stderr, "qwen4_graph_test: " __VA_ARGS__);                         \
      fprintf(stderr, " (%s)\n", #condition);                                    \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

static void score_bands(int fast, int quant) {
  // Exercise the largest op count and the four query heads on padded tails.
  spec s = make(TEST_MAX_LAYERS, "A", 0, !quant, quant);
  open_capacity(&s, QD_ENGINE_MAX_CAPACITY, fast, quant);
  qd_kv_split cuts[TEST_MAX_LAYERS];
  qd_kv_schedule schedule = {.capacity = TEST_MAX_LAYERS, .splits = cuts};
  qd_model_kv_schedule(model, &schedule);
  static const uint32_t lengths[][2] = {
      {16384, 1024}, {16388, 1024}, {32768, 1024}, {32772, 1024},
      {16384, 2048}, {16388, 2048}, {32768, 2048}, {32772, 2048},
      {32769, 2047}, {65536, 2043},
      {65536, 512},  {65536, 513},  {131072, 2048}, {QD_BASE_POSITIONS, 2048},
      {QD_ENGINE_MAX_CAPACITY, 2048}};
  for (size_t c = 0; c < sizeof lengths / sizeof *lengths; ++c) {
    uint32_t end = lengths[c][0], rows = lengths[c][1], count;
    uint32_t width = (end / 4 + 31) / 32 * 32;
    uint32_t limit = (rows == 2048 && !quant ? 64u : 32u) << 20;
    int split = fast && (uint64_t)rows * width * 4 > limit;
    if (qd_build_prefill_chunk(model, end - rows, 0, rows, 0, ops, TEST_MAX_OPS, &count))
      die("long prefill");
    uint32_t layers = 0, first = 0, combined = 0, picks = 0;
    for (uint32_t i = 0; i < count; ++i) {
      const qd_op *score = &ops[i];
      if (strcmp(score->kernel, "index_scores_reduced_32x128") &&
          strcmp(score->kernel, "index_scores_band_32x128"))
        continue;
      if (i + 1 == count)
        die("missing selector");
      const qd_op *pick = &ops[i + 1];
      uint32_t take = score->params[2];
      if (!first) {
        combined = score->buffers[2];
        picks = pick->buffers[1];
      }
      if (strcmp(score->kernel, split ? "index_scores_band_32x128"
                                      : "index_scores_reduced_32x128") ||
          !take || take > rows - first || (!split && take != rows) ||
          first % 8 || score->params[3] != first || score->params[1] != width ||
          score->params[0] != ((take + 7) / 8) * 32 ||
          score->groups[1] != (take + 7) / 8 || score->buffers[2] != combined ||
          buffers[combined].size < (uint64_t)take * width * 4 ||
          (fast && buffers[combined].size > limit))
        die("score band shape");
      if (strncmp(pick->kernel, "select_blocks", 13) || pick->groups[0] != take ||
          pick->params[0] != end - rows + first || pick->params[1] != width ||
          pick->params[2] != first || pick->buffers[0] != combined ||
          pick->buffers[1] != picks)
        die("score band output");
      first += take;
      if (first == rows) {
        CHECK(layers < schedule.count && cuts[layers].end == i + 2 &&
              cuts[layers].picks == picks, "KV split before last selection band");
        ++layers;
        first = 0;
      }
    }
    CHECK(!first && layers == s.layers, "covered %u layers at %u rows", layers, rows);
    CHECK(schedule.start == end - rows && schedule.rows == rows && schedule.count == layers,
          "KV backing schedule changed");
  }
  for (uint32_t pos = 2050; pos <= 2052; ++pos) {
    uint32_t count;
    if (qd_build(model, pos, 0, ops, TEST_MAX_OPS, &count))
      die("backed decode");
    CHECK(schedule.count == s.layers && schedule.start == pos && schedule.rows == 1,
          "decode schedule");
    for (uint32_t i = 0; i < schedule.count; ++i) {
      CHECK(cuts[i].end < count && (cuts[i].picks == UINT32_MAX) == (pos < 2051),
            "dense to sparse KV split");
    }
  }
  close_model();
}

// Seven rows are the first to take the matrix units, and only when asked to.
static uint32_t matrix_ops(uint32_t rows, const char *kernel) {
  uint32_t count, found = 0;
  if (qd_build_verify_rows(model, 1028, 0, rows, ops, TEST_MAX_OPS, &count))
    die("matrix verify");
  for (uint32_t i = 0; i < count; ++i)
    found += !strncmp(ops[i].kernel, kernel, strlen(kernel));
  return found;
}

// The oQ4 checkpoint stores attention and DeltaNet projections in Q8
// and the routed experts in Q4. Cross the dense-to-sparse index boundary.
static void narrow_projections(void) {
  spec s = make(40, "LLLA", 0, 0, 1);
  s.q8_projections = 1;
  open_capacity(&s, CAPACITY, 1, 0);
  qd_model_matrix_verify(model, 1);
  for (uint32_t rows = 3; rows <= 4; ++rows) {
    for (uint32_t sparse = 0; sparse <= 1; ++sparse) {
      uint32_t count, full = 0, output = 0, z = 0, gates = 0, kv = 0, index = 0;
      uint32_t routed = 0, down = 0;
      uint32_t start = (sparse ? 2052 : 2051) - rows;
      if (qd_build_verify_rows(model, start, 0, rows, ops, TEST_MAX_OPS, &count))
        die("narrow projections");
      for (uint32_t i = 0; i < count; ++i) {
        const qd_op *op = &ops[i];
        const char *name = op->kernel;
        if (!strcmp(name, rows == 3 ? "affine_vector_three_q8_r2" : "affine_vector_four_q8_r2")) {
          uint32_t k = op->params[0], n = op->params[1];
          CHECK(op->params[2] == 8 && op->params[3] == 64 && op->width == 64 &&
                op->groups[0] == n / 4, "Q8 geometry at %u rows", rows);
          full += k == HIDDEN && n == 8192;
          output += k == 4096 && n == HIDDEN;
          z += k == HIDDEN && n == 4096;
          gates += k == HIDDEN && n == 32;
          kv += k == HIDDEN && n == 512;
          index += k == HIDDEN && n == (sparse ? 640u : 128u);
        }
        routed += !strcmp(name, "moe_routed_glu") && op->groups[0] == 128 &&
                  op->groups[1] == 8 && op->groups[2] == rows && op->width == 128;
        down += !strcmp(name, "moe_routed_down_combine") && op->groups[0] == 512 &&
                op->groups[1] == rows && op->width == 128;
      }
      // The PLE key projection adds one HIDDEN-to-8192 dispatch.
      CHECK(full == 41 && output == 40 && z == 30 && gates == 60 && kv == 20 && index == 10,
            "Q8 projections at %u rows, sparse=%u: %u %u %u %u %u %u",
            rows, sparse, full, output, z, gates, kv, index);
      CHECK(routed == s.layers && down == s.layers, "Q4 experts at %u rows: %u %u", rows,
            routed, down);
    }
  }
  close_model();
}

// Every parallel group covers two columns with one SIMD group per rank.
static int expert_down(const qd_op *op, uint32_t rows, int parallel) {
  const char *kernel = parallel ? "moe_routed_down_parallel" : "moe_routed_down_combine";
  if (parallel && rows == 3)
    kernel = "moe_routed_down_parallel_r3";
  return !strcmp(op->kernel, kernel) && op->count == 8 &&
         op->groups[0] == (parallel ? 1024u : 512u) && op->groups[1] == rows &&
         op->groups[2] == 1 && op->width == (parallel ? 256u : 128u);
}

// Check ordinary decode (zero here) separately from one-row verification.
static void expert_route(const spec *s, int parallel) {
  for (uint32_t rows = 0; rows <= QD_VERIFY_ROWS; ++rows) {
    uint32_t count, down = 0;
    if (rows ? qd_build_verify_rows(model, 1028, 0, rows, ops, TEST_MAX_OPS, &count)
             : qd_build(model, 1028, 0, ops, TEST_MAX_OPS, &count))
      die("expert route");
    for (uint32_t i = 0; i < count; ++i)
      down += expert_down(&ops[i], rows ? rows : 1, parallel);
    CHECK(down == s->layers, "parallel=%d, verify rows=%u: %u expert projections", parallel,
          rows, down);
  }
}

static void rows_mtp_route(const spec *s) {
  open_capacity(s, CAPACITY, 1, 0);
  qd_model_matrix_verify(model, 1);
  CHECK(!qd_model_rows_mtp(model, NULL, 2, 1, 0) &&
        !qd_model_rows_mtp(model, "rows", 2, 1, 0) &&
        !qd_model_rows_mtp(model, "rows-mtp", 3, 1, 0) &&
        !qd_model_rows_mtp(model, "rows-mtp", 2, 0, 0) &&
        !qd_model_rows_mtp(model, "rows-mtp", 2, 1, 1), "unexpected opt-in");
  expert_route(s, 0);
  CHECK(!matrix_ops(3, "moe_routed_down_parallel") && matrix_ops(7, "qt_"),
        "unexpected change to normal verification");
  CHECK(qd_model_rows_mtp(model, "rows-mtp", 2, 1, 0), "no depth-two opt-in");
  expert_route(s, 1);
  CHECK(!matrix_ops(7, "qt_"), "wrong rows-mtp verify route");
  const qd_sampling modes[] = {
      {0},
      {.temperature = 1, .top_k = 1},
      {.temperature = .7f, .top_k = 1, .presence = .5f},
      {.temperature = .7f, .top_k = 20, .top_p = .95f},
  };
  for (size_t mode = 0; mode < sizeof modes / sizeof *modes; ++mode) {
    qd_model_sampling_mode(model, 1, &modes[mode]);
    for (uint32_t n = 1; n <= 2; ++n) {
      qd_block b = {.predicts = n, .predict_offset = 1028, .vocab_limit = 32768};
      uint32_t count, starts[8], segments, corrections = 0, draws = 0, down = 0;
      if (qd_build_block(model, &b, ops, TEST_MAX_OPS, &count, starts, &segments))
        die("rows-mtp predictions");
      for (uint32_t i = 0; i < count; ++i) {
        corrections += !strcmp(ops[i].kernel, "mtp_correct_residual");
        draws += !strcmp(ops[i].kernel, "vocab_topk_sample");
        down += expert_down(&ops[i], 1, 1);
      }
      CHECK(down == n, "mode %zu, %u predictions: %u parallel expert projections", mode, n, down);
      CHECK(corrections == (mode <= 1 ? n - 1 : 0) && draws == (mode ? n : 0),
            "mode %zu, %u predictions: %u corrections and %u draws", mode, n, corrections, draws);
    }
  }
  close_model();
}

static void matrix_route(const spec *s) {
  open_capacity(s, CAPACITY, 1, 0);
  uint32_t off = matrix_ops(7, "qt_") + matrix_ops(7, "affine_short_nax_fast");
  qd_model_matrix_verify(model, 1);
  uint32_t narrow = matrix_ops(6, "qt_") + matrix_ops(6, "affine_short_nax_fast");
  uint32_t projections = matrix_ops(7, "affine_short_nax_fast"), hyper = matrix_ops(7, "qt_hc_");
  if (off || narrow || projections < s->layers || hyper < 4 * s->layers ||
      matrix_ops(8, "affine_short_nax_fast") != projections || matrix_ops(8, "qt_hc_") != hyper) {
    fprintf(stderr, "matrix verification: %u ops off, %u at six rows, %u + %u at seven\n",
            off, narrow, projections, hyper);
    exit(1);
  }
  close_model();
  // The hyper-connection tiles read one scale for each 64 weights.
  hyper_group = 32;
  open_capacity(s, CAPACITY, 1, 0);
  qd_model_matrix_verify(model, 1);
  if (matrix_ops(8, "qt_hc_") || matrix_ops(8, "affine_short_nax_fast") != projections)
    die("groups of 32 on the hyper-connection tiles");
  // 4-bit g64 shared experts take the fused fast-decode path (no moe_scatter,
  // no Q8-only qt_shared_down) and fall back to moe_grouped when fast_decode=0.
  shared_bits = 4;
  shared_group = 64;
  open_capacity(s, CAPACITY, 1, 0);
  qd_model_matrix_verify(model, 1);
  if (matrix_ops(8, "moe_shared_glu_q4_r8") != s->layers ||
      matrix_ops(8, "moe_shared_down_q4_r8") != s->layers ||
      matrix_ops(8, "qt_shared_down") != 0 ||
      matrix_ops(8, "moe_scatter") != 0 ||
      matrix_ops(3, "moe_shared_glu_q4_r3") != s->layers ||
      matrix_ops(3, "moe_shared_down_q4_r3") != s->layers)
    die("Q4 shared-expert fast_decode route");
  close_model();
  open_capacity(s, CAPACITY, 0, 0);
  if (matrix_ops(4, "moe_scatter") != s->layers ||
      matrix_ops(4, "moe_one_glu") != 0)
    die("Q4 shared-expert non-fast fallback");
  close_model();
  shared_bits = 8;
  shared_group = 128;
}

// Prompt chunks of 64 rows or more take the 8-bit kernels when asked to, and
// nothing else does.
static uint32_t chunk_ops(uint32_t start, uint32_t rows, const char *kernel) {
  uint32_t count, found = 0;
  if (qd_build_prefill_chunk(model, start, 0, rows, 0, ops, TEST_MAX_OPS, &count))
    die("8-bit prompt graph");
  for (uint32_t i = 0; i < count; ++i)
    found += !strcmp(ops[i].kernel, kernel);
  return found;
}

static void int8_prompts(void) {
  static const char *const direct[] = {
      "int8_direct_pack", "int8_direct_q8", "int8_direct_q4_glu", "int8_direct_q4", "hc_merge_int8",
      "hc_up_int8", "delta_blocks_solve", "delta_blocks_scan"};
  static const char *const plain[] = {"affine_staged_q4_glu_dual32", "hc_merge_norm"};
  spec s = make(40, "LLLA", 0, 0, 1);
  s.q8_projections = 1;
  hyper_group = 64;
  open_capacity(&s, CAPACITY, 1, 0);
  CHECK(!qd_model_has_int8_prefill(model), "8-bit prompts without asking");
  uint32_t mixers = chunk_ops(4096, CHUNK, "hc_merge_norm");
  qd_model_int8_prefill(model, 1);
  CHECK(qd_model_has_int8_prefill(model), "8-bit prompts are off");
  for (uint32_t start = 0; start <= 4096; start += 4096)
    for (uint32_t rows = 64; rows <= CHUNK; rows = rows < 100 ? rows + 35 : rows < CHUNK ? CHUNK : rows + 1) {
      CHECK(chunk_ops(start, rows, "int8_direct_q4_glu") == 40 &&
            chunk_ops(start, rows, "int8_direct_q4") == 40, "%u experts of %u rows", chunk_ops(start, rows, "int8_direct_q4_glu"), rows);
      CHECK(chunk_ops(start, rows, "delta_blocks_scan") == 30 &&
            chunk_ops(start, rows, "delta_blocks_solve") == 30 &&
            chunk_ops(start, rows, "delta_scan_prefill_4") == (rows % 16 ? 30 : 0),
            "DeltaNet scans of %u rows", rows);
      CHECK(chunk_ops(start, rows, "hc_merge_int8") == mixers &&
            chunk_ops(start, rows, "hc_up_int8") == mixers, "hyper-connections of %u rows", rows);
      // One table for every product. qkv, z and out; q, k, v, index and o; the
      // shared gate and up; the hyper-connections' down.
      uint32_t dense = 30 * 3 + 10 * 5 + 40 * 2 + mixers, found = chunk_ops(start, rows, "int8_direct_q8");
      CHECK(found == dense && chunk_ops(start, rows, "int8_direct_columns") == dense + mixers,
            "%u dense projections of %u rows, expected %u", found, rows, dense);
      for (size_t i = 0; i < sizeof plain / sizeof *plain; ++i)
        CHECK(!chunk_ops(start, rows, plain[i]), "%s at %u rows", plain[i], rows);
      // The mixers with no branch to merge first keep the BF16 kernels.
      uint32_t kept = chunk_ops(start, rows, "hc_up_combine");
      CHECK(kept == chunk_ops(start, rows, "hc_norm") && kept <= 2, "%u BF16 mixers at %u rows", kept, rows);
    }
  for (size_t i = 0; i < sizeof direct / sizeof *direct; ++i)
    CHECK(!chunk_ops(4096, 63, direct[i]) && !matrix_ops(8, direct[i]), "%s in a short graph", direct[i]);
  close_model();
  // The hyper-connection kernels read one scale for each 64 weights.
  hyper_group = 32;
  open_capacity(&s, CAPACITY, 1, 0);
  qd_model_int8_prefill(model, 1);
  CHECK(!qd_model_has_int8_prefill(model), "8-bit prompts on groups of 32");
  close_model();
}

// Every graph that appends to the caches asks for their memory first, and is
// not built without it.
static uint32_t asked, granted;
static int reserve(void *ctx, uint32_t end) {
  (void)ctx;
  asked = end > asked ? end : asked;
  return end > granted;
}

static void reserves(const spec *s) {
  uint32_t count, starts[8], segments;
  open_capacity(s, CAPACITY, 1, 0);
  qd_model_reserve(model, reserve, NULL);
  for (int memory = 1; memory >= 0; --memory) {
    granted = memory ? UINT32_MAX : 100;
    asked = 0;
    int status = qd_build_prefill_chunk(model, 64, 0, 43, 5, ops, TEST_MAX_OPS, &count);
    CHECK((status == 0) == memory && asked == 107, "prefill asked for %u positions", asked);
    asked = 0;
    status = qd_build_verify_rows(model, 200, 0, 3, ops, TEST_MAX_OPS, &count);
    CHECK((status == 0) == memory && asked == 203, "verification asked for %u positions", asked);
    asked = 0;
    status = qd_build(model, 300, 0, ops, TEST_MAX_OPS, &count);
    CHECK((status == 0) == memory && asked == 301, "a step asked for %u positions", asked);
    asked = 0;
    status = qd_build_prime(model, 400, 20, 0, ops, TEST_MAX_OPS, &count);
    CHECK((status == 0) == memory && asked == 420, "the draft head asked for %u positions", asked);
    qd_block b = {.predicts = 2, .predict_offset = 500, .vocab_limit = 32768};
    asked = 0;
    status = qd_build_block(model, &b, ops, TEST_MAX_OPS, &count, starts, &segments);
    CHECK((status == 0) == memory && asked >= 501, "drafts asked for %u positions", asked);
  }
  close_model();
}

// GGUF's n-gram rows change one operation and the size of its input.
static void ngram_rows(const spec *s) {
  static const struct {
    uint32_t bytes;
    const char *kernel;
  } kinds[] = {{QD_PLE_ROW_Q4, "ple_dequantize"},
               {QD_PLE_ROW_Q8_0, "ple_rows_q8_0"},
               {QD_PLE_ROW_BF16, "ple_rows_bf16"}};
  uint32_t first = 0;
  for (size_t i = 0; i < sizeof kinds / sizeof *kinds; ++i) {
    ple_row = kinds[i].bytes;
    open_capacity(s, 4096, 1, 0);
    uint32_t packed, count = 0, seen = 0;
    if (qd_binding(model, "ple.packed", &packed) ||
        qd_build_prefill(model, 0, 0, CHUNK, 1, ops, TEST_MAX_OPS, &count))
      die("n-gram rows");
    CHECK(buffers[packed].size == (uint64_t)CHUNK * 16 * ple_row, "%u-byte rows get %llu bytes",
          ple_row, (unsigned long long)buffers[packed].size);
    for (uint32_t k = 0; k < count; ++k)
      seen += !strcmp(ops[k].kernel, kinds[i].kernel);
    first = i ? first : count;
    CHECK(seen == 1 && count == first, "%s runs %u times in %u ops", kinds[i].kernel, seen, count);
    close_model();
  }
  ple_row = QD_PLE_ROW_Q4;
}

// Restoring a partial full-K prompt must not split the reduction in the
// short suffix, or change the plan for any subsequent prompt chunk.
static void resume_projection(void) {
  spec s = make(40, "LLLA", 0, 0, 1);
  open_capacity(&s, CAPACITY, 1, 0);
  CHECK(qd_model_can_resume_q8(model), "expected affine Q8 DFlash");
  uint32_t suffix = 387, start = 3 * CHUNK - suffix;
  qd_model_resume_at(model, start);
  for (int i = 0; i < 3; ++i) {
    uint32_t count, at = i == 1 ? start + suffix : start;
    if (i == 2)
      qd_model_resume_at(model, 0);
    if (qd_build_prefill_chunk(model, at, 0, suffix, 1, ops, TEST_MAX_OPS, &count))
      die("resume graph");
    unsigned split = 0, half = 0, taps = 0;
    for (uint32_t j = 0; j < count; ++j) {
      const qd_op *op = &ops[j];
      split += !strcmp(op->kernel, "sum_partitions");
      half += !strcmp(op->kernel, "projection_32x64");
      taps += !strcmp(op->kernel, "dflash_capture_tap");
      CHECK(strcmp(op->kernel, "vocab_argmax"), "checkpoint projected logits");
    }
    CHECK(i ? split > 0 : !split && half, "wrong Q8 plan after resume");
    CHECK(taps == QD_DFLASH_TAPS, "missing draft taps at checkpoint");
  }
  close_model();
}

static uint32_t prompt_ops(uint32_t rows, const char *kernel) {
  uint32_t count, found = 0;
  if (qd_build_prefill_chunk(model, 0, 0, rows, 0, ops, TEST_MAX_OPS, &count))
    die("prompt");
  for (uint32_t i = 0; i < count; ++i)
    found += !strcmp(ops[i].kernel, kernel);
  return found;
}

// The fast MLX prompt path gathers expert rows directly from row 9.
// Verify and prompt use the same small kernels but select different reductions.
static void prompt_experts(const spec *s) {
  open_capacity(s, CAPACITY, 1, 0);
  for (uint32_t rows = 1; rows <= 8; ++rows) {
    for (int verify = 0; verify < 2; ++verify) {
      uint32_t count, routed = 0;
      if (verify ? qd_build_verify_rows(model, 32, 0, rows, ops, TEST_MAX_OPS, &count)
                 : qd_build_prefill_chunk(model, 32, 0, rows, 0, ops, TEST_MAX_OPS, &count))
        die("small expert rows");
      for (uint32_t i = 0; i < count; ++i)
        if (!strcmp(ops[i].kernel, "route_rows")) {
          CHECK(ops[i].params[0] == (verify ? 1 : rows), "routing at %u rows", rows);
          ++routed;
        }
      CHECK(routed == s->layers, "missing router at %u rows", rows);
    }
  }
  for (uint32_t rows = 9; rows <= 64; ++rows) {
    uint32_t count, maps = 0, fused = 0;
    if (qd_build_prefill_chunk(model, 512, 0, rows, 0, ops, TEST_MAX_OPS, &count))
      die("expert tail");
    for (uint32_t i = 0; i < count; ++i) {
      const qd_op *op = &ops[i];
      CHECK(strcmp(op->kernel, "pack_tokens"), "packed %u input rows", rows);
      if (!strcmp(op->kernel, "expert_row_map")) {
        CHECK(op->params[0] == rows * 8 && op->params[1] == 16, "row map at %u", rows);
        ++maps;
      }
      if (!strcmp(op->kernel, "affine_staged_q4_glu_dual32")) {
        CHECK(op->params[4] == 2 && op->params[5] == 1, "expert tiles at %u", rows);
        ++fused;
      }
    }
    CHECK(maps == s->layers && fused == s->layers, "unfused experts at %u", rows);
  }
  close_model();
  open_capacity(s, CAPACITY, 0, 0);
  CHECK(prompt_ops(63, "pack_tokens") == s->layers &&
        prompt_ops(63, "expert_offsets32_parallel") == s->layers, "non-fast expert tail");
  close_model();
}

// Experts in ggml's blocks change only the kernels that read them.
static void packed_experts(const spec *s) {
  static const struct {
    uint32_t type;
    const char *name;
  } types[] = {
#define X(TYPE, NAME) {TYPE, #NAME},
      QD_GGML_TYPES(X)
#undef X
  };
  enum { TYPES = sizeof types / sizeof *types - 1 }; // the last is nvfp4_wide, which GGUF lacks
  uint32_t count, plain[2];
  open_capacity(s, CAPACITY, 1, 0);
  for (int large = 0; large < 2; ++large) {
    if (large ? qd_build_prefill_chunk(model, 0, 0, 512, 0, ops, TEST_MAX_OPS, &count)
              : qd_build_verify_rows(model, 1028, 0, 3, ops, TEST_MAX_OPS, &count))
      die("MLX experts");
    plain[large] = count;
  }
  close_model();
  for (int i = 0; i < TYPES; ++i) {
    const int j = (i + 1) % TYPES; // the down projection's
    char glu[64], down[64], parallel[64], prompt[64], linear[64];
    snprintf(glu, sizeof glu, "moe_routed_glu_%s", types[i].name);
    snprintf(down, sizeof down, "moe_routed_down_combine_%s", types[j].name);
    snprintf(parallel, sizeof parallel, "moe_routed_down_parallel_%s", types[j].name);
    snprintf(prompt, sizeof prompt, "affine_staged_%s_glu_dual32", types[i].name);
    snprintf(linear, sizeof linear, "affine_staged_%s", types[j].name);
    expert_type[0] = expert_type[1] = types[i].type, expert_type[2] = types[j].type;
    open_capacity(s, CAPACITY, 1, 0);
    for (uint32_t rows = 1; rows <= QD_VERIFY_ROWS; ++rows)
      CHECK(matrix_ops(rows, glu) == s->layers && matrix_ops(rows, down) == s->layers,
            "%s: %u rows of packed experts", types[i].name, rows);
    CHECK(prompt_ops(5, glu) == s->layers && prompt_ops(5, down) == s->layers, "%s: a short prompt",
          types[i].name);
    CHECK(prompt_ops(63, "pack_tokens") == s->layers &&
          prompt_ops(63, "expert_offsets32_parallel") == s->layers, "%s: a tail", types[i].name);
    CHECK(prompt_ops(512, prompt) == s->layers && prompt_ops(512, linear) == s->layers,
          "%s: a prompt", types[i].name);
    for (int large = 0; large < 2; ++large) {
      if (large ? qd_build_prefill_chunk(model, 0, 0, 512, 0, ops, TEST_MAX_OPS, &count)
                : qd_build_verify_rows(model, 1028, 0, 3, ops, TEST_MAX_OPS, &count))
        die("packed experts");
      CHECK(count == plain[large], "%s: %u ops, not %u", types[i].name, count, plain[large]);
    }
    qd_model_matrix_verify(model, 1);
    CHECK(qd_model_rows_mtp(model, "rows-mtp", 2, 1, 0) && matrix_ops(3, parallel) == s->layers,
          "%s: rows-mtp", types[i].name);
    close_model();
  }
  memset(expert_type, 0, sizeof expert_type);
}

// Published 4.17bpw layout. Exercise the prompt, the draft and both sides
// of the dense-to-sparse indexer transition, including unaligned tail rows.
static void exl3_graphs(void) {
  const char *offsets = "language_model.model.layers.0.mlp.switch_mlp.up_proj.offsets";
  qd_stored generated = {.change = QD_EXL3_BANK};
  CHECK(!qd_q4_valid_offsets(offsets, NULL) && qd_q4_valid_offsets(offsets, &generated),
        "only generated expert offsets may address an EXL3 bank");
  spec s = make(40, "LLLA", 0, 1, 0);
  s.exl3 = 1;
  s.aligned = 0;
  ple_row = 130;
  run(&s, "published");
  open_capacity(&s, CAPACITY, 1, 0);
  CHECK(prompt_ops(43, "exl3_ple") == 1 && prompt_ops(43, "exl3_embed_tokens") == 1,
        "expected packed EXL3 tables");
  CHECK(prompt_ops(43, "exl3_expert_product_grouped") == 3 * s.layers &&
            prompt_ops(43, "expert_plan") == s.layers &&
            prompt_ops(43, "exl3_q4_combine_grouped") == s.layers &&
            matrix_ops(1, "exl3_expert_product") == 3 * s.layers,
        "each layer uses three routed EXL3 banks");
  uint32_t count;
  if (qd_build_head(model, 1028, 1, 1, 32768, ops, TEST_MAX_OPS, &count, NULL))
    die("EXL3 MTP head");
  unsigned head = 0, picks = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *op = &ops[i];
    head += !strcmp(op->kernel, "exl3_product") && op->params[1] == VOCAB &&
            op->params[2] == 10 && op->params[3] == 2;
    picks += !strcmp(op->kernel, "vocab_argmax") && op->params[0] == 32768;
  }
  CHECK(head == 1 && picks == 1, "EXL3 head or MTP vocabulary limit");
  close_model();
  ple_row = QD_PLE_ROW_Q4;
}

int main(int argc, char **argv) {
  score_bands(1, 0);
  score_bands(1, 1);
  score_bands(0, 0);
  dumping = argc > 1 && !strcmp(argv[1], "--dump");
  static const char *const architectures[] = {"applegpu_g17s", "applegpu_g17g"};
  // The released shape: 40 layers, three linear then one attention.
  totals released[4];
  for (int a = 0; a < 2; ++a) {
    architecture = architectures[a];
    for (int variant = 0; variant < 4; ++variant) {
      spec s = make(40, "LLLA", variant & 1, !(variant & 2), variant & 2);
      totals t = run(&s, architectures[a] + 9);
      if (!a)
        released[variant] = t;
    }
  }
  architecture = architectures[0];

  spec wide = make(40, "LLLA", 0, 1, 0);
  resume_projection();
  matrix_route(&wide);
  narrow_projections();
  int8_prompts();
  rows_mtp_route(&wide);
  reserves(&wide);
  ngram_rows(&wide);
  prompt_experts(&wide);
  packed_experts(&wide);
  exl3_graphs();

  // Layer counts. Each added LLLA group adds the same ops and bindings and no
  // scratch: nothing in the builder is sized for 40.
  totals by[4];
  static const uint32_t counts[4] = {36, 40, 44, TEST_MAX_LAYERS};
  for (int i = 0; i < 4; ++i) {
    spec s = make(counts[i], "LLLA", 0, 1, 0);
    by[i] = run(&s, "g17s");
  }
  CHECK(by[1].prefill_ops - by[0].prefill_ops == by[2].prefill_ops - by[1].prefill_ops &&
            by[1].prefill_ops > by[0].prefill_ops,
        "prefill ops do not grow by a fixed amount per layer");
  CHECK(by[1].verify_ops - by[0].verify_ops == by[2].verify_ops - by[1].verify_ops &&
            by[1].verify_ops > by[0].verify_ops,
        "verification ops do not grow by a fixed amount per layer");
  CHECK(by[1].bound - by[0].bound == by[2].bound - by[1].bound, "bindings per layer");
  CHECK((by[3].prefill_ops - by[1].prefill_ops) * 4 ==
            (by[1].prefill_ops - by[0].prefill_ops) * (TEST_MAX_LAYERS - 40),
        "the largest model's prefill ops are off the per-layer line");
  for (int i = 0; i < 4; ++i)
    CHECK(by[i].scratch == by[1].scratch,
          "scratch changes with the layer count: %u layers take %llu bytes, 40 take %llu",
          counts[i], (unsigned long long)by[i].scratch, (unsigned long long)by[1].scratch);

  // Other layer-kind patterns, including attention at the PLE layer (1), a
  // linear last layer and the smallest model with both kinds.
  static const struct {
    uint32_t layers;
    const char *pattern;
  } patterns[] = {{2, "LA"}, {2, "AL"}, {8, "LLLA"}, {12, "LALLLL"}, {40, "AL"},
                  {40, "LLLLLLLA"}, {TEST_MAX_LAYERS, "ALLL"}};
  for (size_t i = 0; i < sizeof patterns / sizeof *patterns; ++i)
    for (int draft = 0; draft < (patterns[i].layers >= 8 ? 2 : 1); ++draft) {
      spec s = make(patterns[i].layers, patterns[i].pattern, 0, !draft, draft);
      totals t = run(&s, patterns[i].pattern);
      CHECK(t.scratch <= by[1].scratch,
            "%u layers of %s take %llu bytes of scratch, more than the released shape's %llu",
            patterns[i].layers, patterns[i].pattern, (unsigned long long)t.scratch,
            (unsigned long long)by[1].scratch);
    }

  // The largest accepted model in its most demanding forms stays inside the
  // fixed limits: trellis words everywhere (the most ops and bindings per
  // layer) with either draft, and the affine form with its aligned copies.
  uint32_t most = 0, names = 0;
  for (int variant = 0; variant < 4; ++variant) {
    spec s = make(TEST_MAX_LAYERS, "LLLA", variant & 1, !(variant & 2), variant & 2);
    totals t = run(&s, "limit");
    // Trellis words and the DFlash2 graphs take other scratch than the affine
    // MTP form above, and no more of it with more layers.
    CHECK(t.scratch == released[variant].scratch,
          "%u layers take %llu bytes of scratch, 40 take %llu (variant %d)",
          (unsigned)TEST_MAX_LAYERS, (unsigned long long)t.scratch,
          (unsigned long long)released[variant].scratch, variant);
    most = t.most_ops > most ? t.most_ops : most;
    names = t.bound > names ? t.bound : names;
  }
  CHECK(most <= TEST_MAX_OPS, "%u ops in one graph", most);
  printf("qwen4 graph: 40-layer and %u-layer synthetic models built on %zu patterns; "
         "at %u layers at most %u of %u ops per graph and %u bound weights\n",
         (unsigned)TEST_MAX_LAYERS, sizeof patterns / sizeof *patterns,
         (unsigned)TEST_MAX_LAYERS, most, (unsigned)TEST_MAX_OPS, names);
  return 0;
}
