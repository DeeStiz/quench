// The graph of a Gemma 4 decode step (src/gemma4_step.c), without Metal: its
// kernels match their signatures and src/gemma4_step.metal, and a verify block
// runs the operations of a one-row step.
#include "../src/gemma4_step.h"

#include <assert.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_OPS = 2048, H = 3840, FF = 15360, V = 262144, LAYERS = 48 };

// Registered by src/gemma4.c when it opens a model.
static const qd_signature adapter[] = {
    {"gemma_embed_scale", 2, 1, 0},      {"gemma_softcap", 1, 1, 0},
    {"gemma_global_gqa_parts", 4, 8, 0}, {"gemma_global_merge", 2, 2, 0},
    {"gemma_local_gqa_parts", 4, 8, 0},  {"gemma_local_merge", 2, 2, 0},
    {"gemma_pick", 2, 2, 0},             {"gemma_layer_inputs", 3, 1, 0},
    {"gemma_input_glu", 2, 1, 0},        {"gemma_local_gqa_parts_w512", 4, 8, 0}};

static gemma4_config config;
static gemma4_roles roles;
static const gemma4_step_buffers buffers = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, {17, {18, 19, 20, 4, 64}, 21}, NULL, 0};
static qd_op one[MAX_OPS], block[MAX_OPS];

static uint32_t handle = 100;
static qd_matrix matrix(uint32_t bits) {
  handle += 3;
  return (qd_matrix){handle, handle + 1, handle + 2, bits, 64};
}

static void model(void) {
  config = (gemma4_config){.hidden = H, .ff = FF, .vocab = V, .layers = LAYERS, .heads = 16,
                           .kv_heads = 8, .global_kv_heads = 1, .head_dim = 256,
                           .global_head_dim = 512, .window = 1024, .embed_scale = 62,
                           .rms_eps = 1e-6f};
  roles.table = matrix(4);
  for (uint32_t i = 0; i < LAYERS; ++i) {
    config.layer_is_full[i] = i % 6 == 5;
    gemma4_layer *l = &roles.layers[i];
    qd_matrix *w[] = {&l->q, &l->k, &l->v, &l->o, &l->gate, &l->up, &l->down};
    for (size_t j = 0; j < sizeof w / sizeof *w; ++j)
      *w[j] = matrix(4);
    handle += 3;
    uint32_t *v[] = {&l->input, &l->post,   &l->pre_ff, &l->post_ff, &l->qn,
                     &l->kn,    &l->scalar, &l->kc,     &l->vc};
    for (size_t j = 0; j < sizeof v / sizeof *v; ++j)
      *v[j] = handle++;
    l->slots = config.layer_is_full[i] ? 65536 : 3071;
  }
  roles.norm = ++handle;
}

// E2B: 35 layers, every fifth one full, and the last 20 without a cache.
static void small_model(void) {
  config = (gemma4_config){.hidden = 1536, .ff = 6144, .vocab = V, .layers = 35, .heads = 8,
                           .kv_heads = 1, .global_kv_heads = 1, .head_dim = 256,
                           .global_head_dim = 512, .window = 512, .embed_scale = 39.25f,
                           .rms_eps = 1e-6f, .shared = 20, .shared_ff = 12288,
                           .layer_inputs = 256, .full_values = 1};
  memset(&roles, 0, sizeof roles);
  roles.table = matrix(4);
  roles.input_proj = matrix(4);
  handle += 3;
  roles.input_norm = handle++;
  for (uint32_t i = 0; i < config.layers; ++i) {
    config.layer_is_full[i] = i % 5 == 4;
    gemma4_layer *l = &roles.layers[i];
    int owner = gemma4_owns_kv(&config, i);
    qd_matrix *w[] = {&l->q, &l->o, &l->gate, &l->up, &l->down, &l->input_gate, &l->input_proj,
                      &l->k, &l->v};
    for (size_t j = 0; j < (owner ? 9u : 7u); ++j)
      *w[j] = matrix(4);
    handle += 3;
    uint32_t *v[] = {&l->input, &l->post, &l->pre_ff, &l->post_ff, &l->qn, &l->scalar,
                     &l->post_input, &l->kn, &l->kc, &l->vc};
    for (size_t j = 0; j < (owner ? 10u : 7u); ++j)
      *v[j] = handle++;
    l->slots = config.layer_is_full[i] ? 65536 : 2559;
    if (!owner) {
      l->kc = roles.layers[gemma4_kv_layer(&config, i)].kc;
      l->vc = roles.layers[gemma4_kv_layer(&config, i)].vc;
    }
  }
  roles.norm = ++handle;
}

static uint32_t build(qd_op *ops, uint32_t pos, uint32_t rows, int verify) {
  char error[256] = "";
  qd_graph g = {.ops = ops, .max = MAX_OPS, .error = error, .error_size = sizeof error};
  gemma4_step_build(&g, &config, &roles, &buffers, pos, rows, verify);
  if (g.failed)
    fprintf(stderr, "%s\n", error);
  assert(!g.failed);
  for (uint32_t i = 0; i < g.count; ++i) {
    const qd_signature *s = qd_lookup(ops[i].kernel);
    if (!s)
      fprintf(stderr, "%s has no signature\n", ops[i].kernel);
    assert(s && s->count == ops[i].count);
    for (uint32_t j = 0; j < ops[i].count; ++j)
      assert(ops[i].buffers[j]);
  }
  return g.count;
}

// The device arguments of each kernel in the shader source: how many, and
// which ones it may write.
static void check_source(void) {
  static char source[1 << 16];
  FILE *f = fopen("src/gemma4_step.metal", "rb");
  assert(f);
  size_t n = fread(source, 1, sizeof source - 1, f);
  assert(n && n < sizeof source - 1);
  fclose(f);
  uint32_t count;
  const qd_signature *table = gemma4_step_signatures(&count);
  for (uint32_t i = 0; i < count; ++i) {
    char name[96];
    snprintf(name, sizeof name, "kernel void %s(", table[i].name);
    const char *at = strstr(source, name);
    if (!at) { // an instance of a macro, gemma_step_out_##NAME
      char *format = strstr(name, "_q");
      assert(format);
      snprintf(format, sizeof name - (size_t)(format - name), "_##NAME(");
      at = strstr(source, name);
    }
    assert(at);
    uint32_t slots = 0, writes = 0;
    for (const char *p = at, *stop = strstr(at, "STEP_P"); p < stop; ++p) {
      if (!strncmp(p, "STEP_WEIGHTS", 12)) {
        slots += 3;
      } else if (!strncmp(p, "device ", 7) && !isalnum((unsigned char)p[-1])) {
        if (strncmp(p + 7, "const", 5))
          writes |= 1u << slots;
        ++slots;
      }
    }
    if (slots != table[i].count || writes != table[i].writes)
      fprintf(stderr, "%s: %u slots, writes %x\n", table[i].name, slots, writes);
    assert(slots == table[i].count && writes == table[i].writes);
  }
}

static int is(const qd_op *op, const char *prefix) {
  return !strncmp(op->kernel, prefix, strlen(prefix));
}

// Whether parameter 2 of an op is its number of rows.
static int counts_rows(const qd_op *op) {
  return is(op, "q35_step_project") || is(op, "gemma_step_out") || is(op, "gemma_step_geglu");
}

static void check_blocks(void) {
  static const uint32_t starts[] = {0, 1, 100, 127, 511, 1020, 4096, 40000};
  for (size_t s = 0; s < sizeof starts / sizeof *starts; ++s) {
    uint32_t pos = starts[s], n = build(one, pos, 1, 0);
    // Embedding, its scale and the first norm; eleven ops for a sliding layer
    // and ten for a full one; the head, the cap and the greedy ID.
    uint32_t head = n - (3 + 40 * 11 + 8 * 10);
    assert(n > 3 + 40 * 11 + 8 * 10 && head >= 3);
    for (uint32_t rows = 1; rows <= GEMMA4_STEP_ROWS; ++rows) {
      assert(build(block, pos, rows, 1) == n - head + 3);
      for (uint32_t i = 0; i < n - head + 1; ++i) {
        const qd_op *a = &one[i], *b = &block[i];
        size_t name = strlen(a->kernel);
        assert(!strncmp(a->kernel, b->kernel, name));
        const char *suffix = rows <= 2 ? "_rows2" : rows <= 4 ? "_rows4" : "_rows";
        assert(!strcmp(b->kernel + name, counts_rows(a) ? suffix : ""));
        assert(a->count == b->count && !memcmp(a->buffers, b->buffers, sizeof a->buffers));
        if (is(a, "gemma_embed_scale"))
          continue; // counts elements
        for (int j = 0; j < 8; ++j)
          assert(a->params[j] == b->params[j] ||
                 (j == 2 && counts_rows(a) && b->params[j] == rows));
        // Attention splits a row's keys the same way at every length.
        if (is(a, "gemma_local_gqa_parts") || is(a, "gemma_global_gqa_parts"))
          assert(a->groups[1] == a->params[1] && b->groups[1] == a->groups[1] &&
                 b->groups[2] == rows);
      }
    }
  }
}

// Stages that wait for an earlier one: nine per layer, where the row kernels
// have fifteen.
static void check_stages(void) {
  uint8_t plan[MAX_OPS];
  uint32_t n = build(one, 4096, 1, 0), barriers = 0, inside = 0;
  assert(!qd_plan_ops(one, n, plan));
  for (uint32_t i = 0; i < n; ++i) {
    barriers += plan[i] != 0;
    inside += plan[i] != 0 && i >= 3 && i < 3 + 40 * 11 + 8 * 10;
  }
  printf("%u ops, %u barriers\n", n, barriers);
  assert(inside == LAYERS * 9);
}

static void check_formats(void) {
  assert(gemma4_step_shapes(&config) && gemma4_step_formats(&config, &roles));
  gemma4_layer *l = &roles.layers[7];
  l->down.bits = 8; // each projection picks its own kernel
  assert(gemma4_step_formats(&config, &roles));
  build(one, 0, 1, 0);
  uint32_t n = build(block, 0, 2, 1);
  uint32_t found = 0;
  for (uint32_t i = 0; i < n; ++i)
    if (is(&block[i], "gemma_step_out") && block[i].buffers[1] == l->down.weight) {
      assert(!strcmp(block[i].kernel, "gemma_step_out_q8_rows"));
      ++found;
    }
  assert(found == 1);
  l->down.bits = 6; // 3/5/6-bit supported on fused decode steps
  assert(gemma4_step_formats(&config, &roles));
  l->down.bits = 7; // unsupported width
  assert(!gemma4_step_formats(&config, &roles));
  l->down.bits = 4;
  l->gate.bits = 8; // gate and up share a kernel
  assert(!gemma4_step_formats(&config, &roles));
  l->gate.bits = 4;
  config.enable_moe = 1;
  config.moe_ff = 704;
  assert(gemma4_step_shapes(&config));
  config.moe_ff = 700; // not a multiple of 16
  assert(!gemma4_step_shapes(&config) && !gemma4_step_formats(&config, &roles));
  config.enable_moe = 0;
  config.moe_ff = 0;
  assert(gemma4_step_part_bytes(&config, 8) == 8ull * 16 * 64 * 514 * 4);
}

static uint32_t count(const qd_op *ops, uint32_t n, const char *prefix) {
  uint32_t found = 0;
  for (uint32_t i = 0; i < n; ++i)
    found += is(&ops[i], prefix);
  return found;
}

static void check_small(void) {
  small_model();
  assert(gemma4_step_shapes(&config) && gemma4_step_formats(&config, &roles));
  uint32_t n = build(one, 700, 1, 0);
  // 15 layers write their caches, 20 only turn queries. Sliding layers take the
  // kernel of their window.
  assert(count(one, n, "gemma_step_heads") == 15 && count(one, n, "gemma_step_query") == 20);
  assert(count(one, n, "gemma_local_gqa_parts") == 28 &&
         count(one, n, "gemma_local_gqa_parts_w512") == 28 &&
         count(one, n, "gemma_global_gqa_parts") == 7);
  assert(count(one, n, "gemma_layer_inputs") == 1 && count(one, n, "gemma_input_glu") == 35 &&
         count(one, n, "gemma_step_join") == 3 * 35);
  uint32_t layer = 0, geglu = 0, seen = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (is(&one[i], "gemma_step_geglu")) {
      assert(one[i].params[1] == (geglu < 15 ? 6144u : 12288u));
      ++geglu;
    } else if (is(&one[i], "gemma_input_glu")) {
      // Between the feed-forward and the layer's scale: gate, GLU, projection
      // and the only join that applies the scale.
      assert(one[i].params[1] == layer && is(&one[i - 1], "gemma_step_out") &&
             one[i - 1].buffers[0] == buffers.x && is(&one[i - 2], "gemma_step_join") &&
             !one[i - 2].params[2] && is(&one[i + 1], "gemma_step_out") &&
             is(&one[i + 2], "gemma_step_join") && one[i + 2].params[2] &&
             one[i + 2].buffers[3] == roles.layers[layer].scalar);
      ++layer;
    } else if (is(&one[i], "gemma_local_gqa_parts") || is(&one[i], "gemma_global_gqa_parts")) {
      uint32_t from = gemma4_kv_layer(&config, seen++);
      assert(one[i].buffers[1] == roles.layers[from].kc && one[i].buffers[2] == roles.layers[from].vc);
    }
  }
  // A verify block runs the same operations.
  for (uint32_t rows = 1; rows <= GEMMA4_STEP_ROWS; ++rows) {
    uint32_t m = build(block, 700, rows, 1), same = 0;
    while (same < m && same < n && !strncmp(one[same].kernel, block[same].kernel,
                                            strlen(one[same].kernel)))
      ++same;
    assert(same == m - 1 || same == m); // all but the greedy pick
  }
  roles.layers[20].input_gate.bits = 7;
  assert(!gemma4_step_formats(&config, &roles));
  roles.layers[20].input_gate.bits = 4;
}

int main(void) {
  assert(!qd_ops_register() && !gemma4_step_register() && !gemma4_step_register());
  assert(!qd_register_signatures(adapter, sizeof adapter / sizeof *adapter));
  model();
  check_source();
  check_blocks();
  check_stages();
  check_formats();
  check_small();
  puts("gemma4 decode graph: ok");
  return 0;
}
