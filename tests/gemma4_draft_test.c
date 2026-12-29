// Gemma 4's draft model (src/gemma4_draft.c) without Metal: the files of the five
// sizes and the ones it must refuse, its graph beside the target's, its shaders'
// signatures and how many tokens it drafts.
#include "../src/gemma4_draft.h"
#include "../src/gemma4_ops.h"
#include "../src/gemma4_step.h"

#include <assert.h>
#include <ctype.h>
#include <jansson.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  const char *type;
  uint32_t target, hidden, ff, heads, target_heads, kv, full_kv, window, layers, shared, period;
  int clusters;
} release;

static const release releases[] = {
    {"gemma4_assistant", 1536, 256, 2048, 4, 8, 1, 1, 512, 35, 20, 5, 1},           // E2B
    {"gemma4_assistant", 2560, 256, 2048, 4, 8, 2, 2, 512, 42, 18, 6, 1},           // E4B
    {"gemma4_unified_assistant", 3840, 1024, 8192, 16, 16, 8, 1, 1024, 48, 0, 6, 0}, // 12B
    {"gemma4_assistant", 2816, 1024, 8192, 16, 16, 8, 2, 1024, 30, 0, 6, 0},        // 26B-A4B
    {"gemma4_assistant", 5376, 1024, 8192, 32, 32, 16, 4, 1024, 60, 0, 6, 0},       // 31B
};

static char g_root[] = "/tmp/quench_gemma4_draft_XXXXXX", error[512];

static const char *in(const char *file) {
  static char path[2][128];
  static int turn;
  turn = !turn;
  snprintf(path[turn], sizeof path[turn], "%s/%s", g_root, file);
  return path[turn];
}

static gemma4_config target(const release *r) {
  gemma4_config c = {.hidden = r->target, .vocab = 262144, .layers = r->layers,
                     .heads = r->target_heads, .kv_heads = r->kv, .global_kv_heads = r->full_kv,
                     .head_dim = 256, .global_head_dim = 512, .window = r->window,
                     .shared = r->shared, .embed_scale = sqrtf((float)r->target),
                     .rms_eps = 1e-6f};
  for (uint32_t i = 0; i < c.layers; ++i)
    c.layer_is_full[i] = i % r->period == r->period - 1;
  return c;
}

static json_t *settings(const release *r) {
  json_t *root = json_pack(
      "{s:s,s:i,s:{s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:f,s:s,s:b,s:b,s:b,s:i,s:n,s:[ssss],"
      "s:{s:{s:s,s:f},s:{s:s,s:f,s:f}}}}",
      "model_type", r->type, "backbone_hidden_size", (int)r->target, "text_config", "hidden_size",
      (int)r->hidden, "intermediate_size", (int)r->ff, "num_hidden_layers", 4,
      "num_attention_heads", (int)r->heads, "num_key_value_heads", (int)r->kv, "head_dim", 256,
      "global_head_dim", 512, "vocab_size", 262144, "sliding_window", (int)r->window,
      "rms_norm_eps", 1e-6, "hidden_activation", "gelu_pytorch_tanh", "tie_word_embeddings", 1,
      "attention_bias", 0, "enable_moe_block", 0, "hidden_size_per_layer_input", 0,
      "final_logit_softcapping", "layer_types", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "rope_parameters", "sliding_attention", "rope_type",
      "default", "rope_theta", 10000.0, "full_attention", "rope_type", "proportional",
      "rope_theta", 1000000.0, "partial_rotary_factor", 0.25);
  assert(root);
  // Google's E2B leaves this out, since all layers have the same.
  json_t *text = json_object_get(root, "text_config");
  json_object_set_new(text, "num_global_key_value_heads",
                      r->kv == r->full_kv ? json_null() : json_integer(r->full_kv));
  return root;
}

static void write_config(json_t *root) {
  assert(!json_dump_file(root, in("config.json"), 0));
  json_decref(root);
}

typedef struct {
  json_t *header;
  uint64_t at;
} layout;

static void add(layout *l, const char *name, uint64_t rows, uint64_t columns) {
  uint64_t bytes = rows * (columns ? columns : 1) * 2;
  json_t *shape = columns ? json_pack("[I,I]", (json_int_t)rows, (json_int_t)columns)
                          : json_pack("[I]", (json_int_t)rows);
  json_object_set_new(l->header, name,
                      json_pack("{s:s,s:o,s:[I,I]}", "dtype", "BF16", "shape", shape,
                                "data_offsets", (json_int_t)l->at, (json_int_t)(l->at + bytes)));
  l->at += bytes;
}

// The tensors of Google's file, over a payload that takes no space on the disk.
static void write_weights(const release *r, const char *without) {
  layout l = {json_object(), 0};
  uint32_t H = r->hidden, T = r->target;
  add(&l, "model.embed_tokens.weight", 262144, H);
  add(&l, "model.norm.weight", H, 0);
  add(&l, "pre_projection.weight", H, 2 * T);
  add(&l, "post_projection.weight", T, H);
  if (r->clusters)
    add(&l, "masked_embedding.centroids.weight", 2048, H);
  for (int i = 0; i < 4; ++i) {
    uint32_t d = i == 3 ? 512 : 256, Q = r->heads * d;
    const struct {
      const char *name;
      uint64_t rows, columns;
    } t[] = {{"input_layernorm.weight", H, 0}, {"post_attention_layernorm.weight", H, 0},
             {"pre_feedforward_layernorm.weight", H, 0}, {"post_feedforward_layernorm.weight", H, 0},
             {"layer_scalar", 1, 0}, {"self_attn.q_norm.weight", d, 0},
             {"self_attn.q_proj.weight", Q, H}, {"self_attn.o_proj.weight", H, Q},
             {"mlp.gate_proj.weight", r->ff, H}, {"mlp.up_proj.weight", r->ff, H},
             {"mlp.down_proj.weight", H, r->ff}};
    for (size_t j = 0; j < sizeof t / sizeof *t; ++j) {
      char name[96];
      snprintf(name, sizeof name, "model.layers.%d.%s", i, t[j].name);
      if (!without || strcmp(name, without))
        add(&l, name, t[j].rows, t[j].columns);
    }
  }
  char *text = json_dumps(l.header, JSON_COMPACT);
  uint64_t n = (strlen(text) + 7) / 8 * 8;
  FILE *f = fopen(in("model.safetensors"), "wb");
  assert(f && fwrite(&n, 8, 1, f) == 1 && fprintf(f, "%-*s", (int)n, text) == (int)n);
  assert(!fflush(f) && !ftruncate(fileno(f), (off_t)(8 + n + l.at)) && !fclose(f));
  free(text);
  json_decref(l.header);
}

static void refuses(const gemma4_config *c, const char *why) {
  gemma4_draft d;
  assert(!gemma4_draft_open(g_root, c, &d, error, sizeof error));
  if (!strstr(error, why)) {
    fprintf(stderr, "'%s' has no '%s'\n", error, why);
    abort();
  }
}

static uint32_t next_handle(void *context, const char *name) {
  (void)name;
  return ++*(uint32_t *)context;
}

static int count_matrix(void *context, qd_matrix *w, const char *name, uint32_t rows,
                        uint32_t columns) {
  uint32_t *handles = context;
  assert(name && rows && columns % GEMMA4_DRAFT_GROUP == 0);
  *w = (qd_matrix){.weight = handles[0] + 1, .scales = handles[0] + 2, .biases = handles[0] + 3,
                   .bits = GEMMA4_DRAFT_BITS, .group = GEMMA4_DRAFT_GROUP};
  handles[0] += 3;
  ++handles[1];
  return 0;
}

// ---- Graph ------------------------------------------------------------------------

enum { MAX_OPS = 512, KV = 5000, NORM = 4999, TAP = 4998 };

// Registered by src/gemma4.c when it opens a model.
static const qd_signature adapter[] = {
    {"gemma_embed_scale", 2, 1, 0},      {"gemma_norm", 3, 4, 0},
    {"gemma_global_gqa_parts", 4, 8, 0}, {"gemma_global_merge", 2, 2, 0},
    {"gemma_local_gqa_parts", 4, 8, 0},  {"gemma_local_merge", 2, 2, 0},
    {"gemma_local_gqa_parts_w512", 4, 8, 0}};

static int is(const qd_op *op, const char *prefix) {
  return !strncmp(op->kernel, prefix, strlen(prefix));
}

static void check_graph(const release *r, const gemma4_config *c, gemma4_draft *d) {
  static gemma4_roles roles;
  static qd_op ops[MAX_OPS];
  memset(&roles, 0, sizeof roles);
  roles.table = (qd_matrix){4000, 4001, 4002, 4, 64};
  roles.norm = NORM;
  for (uint32_t i = 0; i < c->layers; ++i) {
    uint32_t from = gemma4_kv_layer(c, i);
    roles.layers[i].kc = KV + 2 * from, roles.layers[i].vc = KV + 2 * from + 1;
    roles.layers[i].slots = c->layer_is_full[i] ? 65536 : c->window + 2047;
  }
  // The caches it reads: the last layer of each kind that has one.
  uint32_t last[2] = {0, 0};
  for (uint32_t i = 0; i < c->layers - c->shared; ++i)
    last[c->layer_is_full[i]] = i;
  for (uint32_t i = 0; i < G4D_BUFFERS; ++i)
    d->buffer[i] = 3000 + i;
  size_t bytes[G4D_BUFFERS];
  gemma4_draft_sizes(d, 7, bytes);
  for (uint32_t i = 0; i < G4D_BUFFERS; ++i)
    assert(bytes[i]);
  assert(bytes[G4D_PICKS] == 56 && bytes[G4D_PAIR] == r->target * 4u &&
         bytes[G4D_LOGITS] == 262144u * 2u);
  uint32_t per_step = 0;
  for (uint32_t steps = 1; steps <= 7; ++steps) {
    const uint32_t pos = 5000;
    char why[256] = "";
    qd_graph g = {.ops = ops, .max = MAX_OPS, .error = why, .error_size = sizeof why};
    gemma4_draft_build(&g, d, c, &roles, TAP, 2, 3999, pos, steps);
    if (g.failed)
      fprintf(stderr, "%s\n", why);
    assert(!g.failed && g.count <= GEMMA4_DRAFT_OPS * steps);
    uint32_t full = 0, sliding = 0, picks = 0;
    for (uint32_t i = 0; i < g.count; ++i) {
      const qd_op *op = &ops[i];
      const qd_signature *s = qd_lookup(op->kernel);
      if (!s)
        fprintf(stderr, "%s has no signature\n", op->kernel);
      assert(s && s->count == op->count);
      for (uint32_t j = 0; j < op->count; ++j)
        // It writes only its own buffers and the record of parts, never the target's.
        assert(op->buffers[j] && (!(s->writes >> j & 1) ||
                                  (op->buffers[j] >= 3000 && op->buffers[j] < 4000)));
      int is_full = is(op, "gemma_global_gqa_parts");
      if (is_full || is(op, "gemma_local_gqa_parts")) {
        assert(op->buffers[1] == KV + 2 * last[is_full] && op->buffers[2] == KV + 2 * last[is_full] + 1);
        assert(op->params[0] == pos - 1); // the last key there is, in every step
        full += is_full, sliding += !is_full;
      }
      if (is(op, "gemma_draft_pick"))
        assert(op->params[1] == picks++);
    }
    assert(full == steps && sliding == 3 * steps && picks == steps);
    // The tap and its norm come once, and the last step leaves no hidden row.
    uint32_t each = steps > 1 ? (g.count + 1 - 2) / steps : g.count + 1 - 2;
    assert((g.count + 1 - 2) % steps == 0 && (!per_step || each == per_step));
    per_step = each;
  }
}

// The device arguments of each kernel in the shader source.
static void check_source(void) {
  static char source[1 << 14];
  FILE *f = fopen("src/gemma4_draft.metal", "rb");
  assert(f);
  size_t n = fread(source, 1, sizeof source - 1, f);
  assert(n && n < sizeof source - 1 && !fclose(f));
  uint32_t count;
  const qd_signature *table = gemma4_draft_signatures(&count);
  assert(count == 2);
  for (uint32_t i = 0; i < count; ++i) {
    char name[96];
    snprintf(name, sizeof name, "kernel void %s(", table[i].name);
    const char *at = strstr(source, name);
    assert(at);
    uint32_t slots = 0, writes = 0;
    for (const char *p = at, *stop = strstr(at, "constant uint *p"); p < stop; ++p)
      if (!strncmp(p, "device ", 7) && !isalnum((unsigned char)p[-1])) {
        if (strncmp(p + 7, "const", 5))
          writes |= 1u << slots;
        ++slots;
      }
    assert(slots == table[i].count && writes == table[i].writes);
  }
}

static void check_releases(void) {
  static gemma4_config c;
  for (size_t i = 0; i < sizeof releases / sizeof *releases; ++i) {
    const release *r = &releases[i];
    c = target(r);
    write_config(settings(r));
    write_weights(r, NULL);
    gemma4_draft d;
    qd_checkpoint *ck = gemma4_draft_open(g_root, &c, &d, error, sizeof error);
    if (!ck)
      fprintf(stderr, "%s\n", error);
    assert(ck && !d.packed && d.hidden == r->hidden && d.heads == r->heads && d.ff == r->ff);
    assert(!d.layer[0].full && !d.layer[2].full && d.layer[3].full);
    // The loader binds the 25 vectors and packs the 23 matrices.
    int (*keep)(const char *) = gemma4_draft_keep(&d);
    uint32_t kept = 0, handle = 0, matrices[2] = {100, 0};
    for (uint32_t j = 0; j < qd_checkpoint_count(ck); ++j)
      kept += (uint32_t)keep(qd_checkpoint_tensor(ck, j)->name);
    assert(kept == 25 && !gemma4_draft_bind(&d, next_handle, &handle, error, sizeof error) &&
           handle == kept);
    assert(!gemma4_draft_matrices(&d, count_matrix, matrices) && matrices[1] == 23);
    qd_checkpoint_close(ck);
    check_graph(r, &c, &d);
    // No other size takes it.
    for (size_t j = 0; j < sizeof releases / sizeof *releases; ++j)
      if (j != i) {
        c = target(&releases[j]);
        refuses(&c, "belongs to another Gemma 4");
      }
  }
}

static void check_refusals(void) {
  static gemma4_config c;
  const release *r = &releases[0];
  c = target(r);
  static const struct {
    const char *key;
    int value;
  } odd[] = {{"head_dim", 128}, {"sliding_window", 1024}, {"num_key_value_heads", 4},
             {"num_hidden_layers", 5}, {"vocab_size", 262208}, {"final_logit_softcapping", 30},
             {"hidden_size_per_layer_input", 256}, {"num_attention_heads", 16}};
  write_weights(r, NULL);
  for (size_t i = 0; i < sizeof odd / sizeof *odd; ++i) {
    json_t *root = settings(r);
    json_object_set_new(json_object_get(root, "text_config"), odd[i].key, json_integer(odd[i].value));
    write_config(root);
    refuses(&c, "unexpected settings");
  }
  json_t *root = settings(r);
  json_object_set_new(root, "model_type", json_string("gemma4"));
  write_config(root);
  refuses(&c, "not one of Google's");
  write_config(settings(r));
  write_weights(r, "model.layers.2.mlp.up_proj.weight");
  refuses(&c, "missing tensor model.layers.2.mlp.up_proj.weight");
  release wide = *r;
  wide.ff = 1024;
  write_weights(&wide, NULL);
  refuses(&c, "unexpected type or shape of model.layers.0.mlp.gate_proj.weight");
}

// ---- How many tokens to draft -------------------------------------------------------

static void check_pace(void) {
  const gemma4_draft_costs cheap = {0.05f, 0.05f, 0.05f}, dear = {0.6f, 0.5f, 0.5f};
  gemma4_draft_pace p;
  gemma4_draft_begin(&p);
  uint32_t first = gemma4_draft_count(&p, cheap, 7);
  assert(first > 1 && first <= 7 && gemma4_draft_count(&p, cheap, 1) == 1);
  assert(!gemma4_draft_count(&p, cheap, 0) && !p.rest); // no room isn't a verdict
  for (int i = 0; i < 20; ++i)
    gemma4_draft_observe(&p, 7, 7);
  assert(gemma4_draft_count(&p, cheap, 7) == 7);
  // What is never accepted stops, but for a short try now and then.
  uint32_t tried = 0, steps = 0;
  for (; steps < 1000; ++steps) {
    uint32_t n = gemma4_draft_count(&p, cheap, 7);
    if (n) {
      gemma4_draft_observe(&p, n, 0);
      tried += steps >= 500;
    }
  }
  assert(tried >= 10 && tried <= 500 / 24 + 1);
  // It comes back when the text suits the draft again.
  for (int i = 0; i < 200; ++i) {
    uint32_t n = gemma4_draft_count(&p, cheap, 7);
    if (n)
      gemma4_draft_observe(&p, n, n);
  }
  assert(gemma4_draft_count(&p, cheap, 7) == 7);
  gemma4_draft_begin(&p);
  assert(!gemma4_draft_count(&p, dear, 7) && p.rest);

  // Only tokens that the draft is sure of are worth a check.
  const float sure[] = {0.99f, 0.95f, 0.9f, 0.01f, 0.9f}, unsure[] = {0.02f, 0.9f};
  assert(gemma4_draft_check(cheap, sure, 5) == 3 && !gemma4_draft_check(cheap, unsure, 2));
  // The same tokens give the same choices.
  gemma4_draft_pace a, b;
  gemma4_draft_begin(&a), gemma4_draft_begin(&b);
  for (uint32_t i = 0; i < 100; ++i) {
    uint32_t n = gemma4_draft_count(&a, cheap, 7);
    assert(n == gemma4_draft_count(&b, cheap, 7));
    if (n)
      gemma4_draft_observe(&a, n, i % (n + 1)), gemma4_draft_observe(&b, n, i % (n + 1));
  }
  assert(!gemma4_draft_by_default(2048, 1));
  for (size_t i = 0; i < sizeof releases / sizeof *releases; ++i) {
    // Drafting starts for every size and format, or it would never be tried.
    for (int step_kernels = 0; step_kernels <= 1; ++step_kernels) {
      gemma4_draft_costs c = gemma4_draft_cost(releases[i].target, step_kernels);
      gemma4_draft_begin(&p);
      assert(c.draft > 0 && c.row > 0 && c.fixed >= 0 && gemma4_draft_count(&p, c, 7));
    }
    assert(!gemma4_draft_by_default(releases[i].target, 0));
    assert(gemma4_draft_by_default(releases[i].target, 1) == (releases[i].target != 1536));
  }
}

int main(void) {
  assert(mkdtemp(g_root));
  assert(!qd_ops_register() && !gemma4_draft_register() && !gemma4_draft_register());
  assert(!qd_register_signatures(adapter, sizeof adapter / sizeof *adapter));
  check_source();
  check_releases();
  check_refusals();
  check_pace();
  assert(!unlink(in("config.json")) && !unlink(in("model.safetensors")) && !rmdir(g_root));
  puts("gemma4 draft: ok");
  return 0;
}
