// Dory2.0 config reader, weight conversion, loop conditioning, graph builder and
// memory plan on a small synthetic checkpoint. No GPU, no model.
#include "../src/dory2_graph.h"
#include "../src/microscaled.h"
#include "../src/model_family.h"
#include "../src/model_plan.h"
#include "../src/optimization_registry.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
  H = 512, F = 1024, V = 1024, RANK = 64, CONDITION = 64, KEYS = 256, KV = 256,
  FIRST = 3, MIDDLE = 3, LAST = 3, LOOPS = 2, LAYERS = FIRST + MIDDLE + LAST,
  CHANNELS = 3 * H + 4 * KEYS,
};
static const char k_kinds[LAYERS + 1] = "GMAGAMAMM";

static const char k_config[] =
    "{\"model_type\":\"dory2\",\"hidden_size\":512,\"intermediate_size\":1024,\"vocab_size\":1024,"
    "\"num_hidden_layers\":9,\"max_position_embeddings\":4096,\"num_attention_heads\":4,"
    "\"num_key_value_heads\":2,\"head_dim\":128,\"linear_num_value_heads\":16,"
    "\"linear_num_key_heads\":4,\"linear_key_head_dim\":64,\"linear_value_head_dim\":32,"
    "\"linear_num_householder\":%d,\"linear_conv_kernel_dim\":4,\"n_input_layers\":3,"
    "\"n_recurrent_layers\":3,\"n_output_layers\":3,\"n_recurrent_loops\":%d,"
    "\"loop_conditioning_max_loops\":4,\"loop_conditioning_hidden_size\":64,"
    "\"loop_adapter_rank\":64,\"rms_norm_eps\":1e-05,\"hidden_act\":\"relu2\","
    "\"tie_word_embeddings\":false,\"loop_input_mixing\":true,"
    "\"recurrent_kv_cache_mode\":\"%s\",\"layer_types\":[%s]}";

static void write_file(const char *dir, const char *name, const void *data, size_t size) {
  char path[1024];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f && fwrite(data, 1, size, f) == size && !fclose(f));
}

static void write_config(const char *dir, int steps, int loops, const char *cache) {
  char text[4096], kinds[512] = "";
  for (int i = 0; i < LAYERS; ++i)
    snprintf(kinds + strlen(kinds), sizeof kinds - strlen(kinds), "%s\"%s\"", i ? "," : "",
             k_kinds[i] == 'G' ? "linear_attention" : k_kinds[i] == 'A' ? "full_attention" : "mlp");
  const int n = snprintf(text, sizeof text, k_config, steps, loops, cache, kinds);
  assert(n > 0 && n < (int)sizeof text);
  write_file(dir, "config.json", text, (size_t)n);
}

// ---- A checkpoint -----------------------------------------------------------

typedef struct {
  char header[65536];
  size_t length;
  uint8_t *data;
  uint64_t offset;
  const char *skip; // leave this tensor out
} shard;

enum { SHARD_BYTES = 64 << 20 };

// Zeros for the caller to fill in, or NULL for the tensor that is left out.
static void *add(shard *s, const char *name, const char *dtype, const char *shape, uint64_t bytes) {
  if (s->skip && !strcmp(s->skip, name))
    return NULL;
  s->length += (size_t)snprintf(
      s->header + s->length, sizeof s->header - s->length,
      "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
      s->length > 1 ? "," : "", name, dtype, shape, (unsigned long long)s->offset,
      (unsigned long long)(s->offset + bytes));
  void *data = s->data + s->offset;
  s->offset += bytes;
  assert(s->length < sizeof s->header - 64 && s->offset <= SHARD_BYTES);
  return data;
}

static uint16_t *vector(shard *s, const char *stem, const char *name, uint32_t n) {
  char full[200], shape[64];
  snprintf(full, sizeof full, "%s%s", stem, name);
  snprintf(shape, sizeof shape, "%u", n);
  return add(s, full, "BF16", shape, n * 2ull);
}

static uint16_t *matrix(shard *s, const char *stem, const char *name, uint32_t n, uint32_t k) {
  char full[200], shape[64];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  snprintf(shape, sizeof shape, "%u,%u", n, k);
  return add(s, full, "BF16", shape, 2ull * n * k);
}

// NVFP4 with a scale of 1 (E4M3 0x38) times 0.25 and the codes 2, 3, 4, ...
static void nvfp4(shard *s, const char *stem, const char *name, uint32_t n, uint32_t k) {
  char full[200], shape[64];
  const uint64_t values = (uint64_t)n * k;
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  snprintf(shape, sizeof shape, "%u,%u", n, k / 2);
  uint8_t *codes = add(s, full, "U8", shape, values / 2);
  for (uint64_t i = 0; codes && i < values / 2; ++i)
    codes[i] = 0x32;
  snprintf(full, sizeof full, "%s%s.weight_scale", stem, name);
  snprintf(shape, sizeof shape, "%u,%u", n, k / 16);
  memset(add(s, full, "F8_E4M3", shape, values / 16), 0x38, values / 16);
  snprintf(full, sizeof full, "%s%s.weight_scale_2", stem, name);
  *(float *)add(s, full, "F32", "", 4) = 0.25f;
}

// MXFP8 with a scale of 2^-1 and every weight 1.
static void mxfp8(shard *s, const char *stem, const char *name, uint32_t n, uint32_t k) {
  char full[200], shape[64];
  const uint64_t values = (uint64_t)n * k;
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  snprintf(shape, sizeof shape, "%u,%u", n, k);
  memset(add(s, full, "F8_E4M3", shape, values), 0x38, values);
  snprintf(full, sizeof full, "%s%s.weight_scale", stem, name);
  snprintf(shape, sizeof shape, "%u,%u", n, k / 32);
  memset(add(s, full, "U8", shape, values / 32), 126, values / 32);
}

static void add_head(shard *s, const char *stem, const char *name, uint32_t n, uint16_t bias) {
  char full[200];
  matrix(s, stem, name, n, CONDITION);
  snprintf(full, sizeof full, "%s.bias", name);
  uint16_t *b = vector(s, stem, full, n);
  for (uint32_t i = 0; b && i < n; ++i)
    b[i] = bias;
}

enum { HALF = 0x3f00, ONE = 0x3f80 }; // BF16

static void add_layer(shard *s, uint32_t i) {
  char stem[100];
  snprintf(stem, sizeof stem, "model.layers.%u.", i);
  vector(s, stem, "norm.weight", H);
  snprintf(stem, sizeof stem, "model.layers.%u.mixer.", i);
  if (k_kinds[i] == 'M') {
    nvfp4(s, stem, "up_proj", F, H);
    matrix(s, stem, "down_proj", H, F);
  } else if (k_kinds[i] == 'A') {
    matrix(s, stem, "q_proj", H, H), matrix(s, stem, "k_proj", KV, H);
    matrix(s, stem, "v_proj", KV, H), matrix(s, stem, "o_proj", H, H);
  } else {
    matrix(s, stem, "v_proj", 3 * H, H), matrix(s, stem, "k_proj", 3 * KEYS, H);
    matrix(s, stem, "q_proj", KEYS, H), matrix(s, stem, "z_proj", H, H);
    matrix(s, stem, "out_proj", H, H);
    mxfp8(s, stem, "a_proj", 16, H), nvfp4(s, stem, "b_proj", 48, H);
    add(s, strcat(stem, "conv1d.weight"), "BF16", "2560,1,4", 8ull * CHANNELS);
    snprintf(stem, sizeof stem, "model.layers.%u.mixer.", i);
    vector(s, stem, "A_log", 16), vector(s, stem, "dt_bias", 16);
    vector(s, stem, "norm.weight", H);
  }
  if (i < FIRST)
    return;
  snprintf(stem, sizeof stem, "model.layers.%u.loop_conditioning.", i);
  matrix(s, stem, "down_proj", RANK, H), matrix(s, stem, "up_proj", H, RANK);
  add_head(s, stem, "gamma_head", H, HALF), add_head(s, stem, "beta_head", H, HALF);
  add_head(s, stem, "gate_head", H, 0), add_head(s, stem, "adapter_gate", RANK, HALF);
}

static void write_model(const char *dir, const char *skip, const char *extra) {
  static const char seam[] = "model.loop_seam.", loop[] = "model.loop_conditioner.";
  shard *s = calloc(1, sizeof *s);
  assert(s && (s->data = calloc(1, SHARD_BYTES)));
  s->skip = skip;
  s->header[s->length++] = '{';
  matrix(s, "model.", "embed_tokens", V, H);
  matrix(s, "", "lm_head", V, H);
  vector(s, "model.", "norm_f.weight", H);
  matrix(s, loop, "mlp.0", CONDITION, 2 * CONDITION), vector(s, loop, "mlp.0.bias", CONDITION);
  matrix(s, loop, "mlp.2", CONDITION, CONDITION), vector(s, loop, "mlp.2.bias", CONDITION);
  vector(s, seam, "entry_norm.weight", H);
  add_head(s, seam, "entry_gamma", H, HALF), add_head(s, seam, "entry_beta", H, 0);
  add_head(s, seam, "input_mix", H, HALF), add_head(s, seam, "exit_gate", H, HALF);
  vector(s, "model.state_update.", "base_alpha_raw", H);
  matrix(s, "model.state_update.", "proj", H, H);
  uint16_t *bias = vector(s, "model.state_update.", "proj.bias", H);
  bias[7] = ONE;
  for (uint32_t i = 0; i < LAYERS; ++i)
    add_layer(s, i);
  if (extra)
    add(s, extra, "BF16", "8", 16);

  s->header[s->length++] = '}';
  while (s->length % 8)
    s->header[s->length++] = ' ';
  const uint64_t length = s->length, total = 8 + length + s->offset;
  uint8_t *file = malloc(total);
  assert(file);
  memcpy(file, &length, 8);
  memcpy(file + 8, s->header, length);
  memcpy(file + 8 + length, s->data, s->offset);
  write_file(dir, "model.safetensors", file, total);
  free(file), free(s->data), free(s);
}

// ---- Checks -----------------------------------------------------------------

static void check_microscaled(void) {
  enum { N = 128 };
  uint8_t codes[N], scales[8], packed[N / 32 * 34];
  float want[N];
  for (int i = 0; i < N / 2; ++i)
    codes[i] = (uint8_t)(i * 37);
  for (int i = 0; i < 8; ++i)
    scales[i] = (uint8_t)(1 + i * 13); // subnormal, then up to 2^4
  qd_microscaled w = {codes, scales, 0x1p-8f};
  qd_microscaled_floats(&w, N, want);
  // Code 0x25: 5 is 3 and 2 is 1. Scale 1 is E4M3's smallest value.
  assert(want[2] == 3 * 0x1p-9f * 0x1p-8f && want[3] == 0x1p-9f * 0x1p-8f);
  assert(qd_microscaled_type(1) == 100 && qd_microscaled_bytes(1, N) == 80);
  assert(!qd_microscaled_pack(&w, N, packed));
  static const float value[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int i = 0; i < N; ++i) {
    const uint8_t *b = packed + i / 64 * 40, pair = b[8 + i % 64 / 2];
    _Float16 scale;
    memcpy(&scale, b + 2 * (i % 64 / 16), sizeof scale);
    const int code = i % 2 ? pair >> 4 : pair & 15;
    const float got = (code & 8 ? -1.f : 1.f) * value[code & 7] * (float)scale * 0x1p-10f;
    assert(got == want[i]);
  }
  w.global = 1e6f;
  assert(qd_microscaled_pack(&w, N, packed)); // out of F16's range

  for (int i = 0; i < N; ++i)
    codes[i] = (uint8_t)((i * 29) % 126 + (i % 3 ? 0 : 128)); // no NaN
  for (int i = 0; i < 4; ++i)
    scales[i] = (uint8_t)(115 + i);
  w.global = 0;
  qd_microscaled_floats(&w, N, want);
  assert(qd_microscaled_type(0) == 8 && qd_microscaled_bytes(0, N) == 136);
  assert(!qd_microscaled_pack(&w, N, packed));
  for (int i = 0; i < N; ++i) {
    const uint8_t *b = packed + i / 32 * 34;
    _Float16 scale;
    memcpy(&scale, b, sizeof scale);
    assert(fabsf((float)(int8_t)b[2 + i % 32] * (float)scale - want[i]) <= 0.51f * (float)scale);
  }
  memset(codes, 0, sizeof codes);
  assert(!qd_microscaled_pack(&w, N, packed) && !packed[0] && !packed[2]);
}

typedef struct {
  void *data[512];
  uint32_t count;
} memory;

static int allocate(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  memory *m = context;
  assert(m->count + 1u < 512u);
  *handle = ++m->count;
  *data = m->data[*handle] = calloc(1, bytes);
  return *data ? 0 : -1;
}

static float half_value(const uint8_t *at) {
  _Float16 v;
  memcpy(&v, at, sizeof v);
  return (float)v;
}

static void check_weights(const dory2_config *c, const dory2_weights *w, const memory *m) {
  const float *table = m->data[w->table];
  // Heads whose weights are 0 give their bias, plus one for a scale or a gate.
  assert(table[0] == 1 && table[H] == 0 && table[2 * H] == 1 && dory2_block_at(c, 2, 0) == 0);
  for (uint32_t t = 0; t < LOOPS; ++t) {
    const float *b = table + dory2_block_at(c, FIRST + 1, t), *seam = table + dory2_seam_at(c, t);
    assert(b[5] == 1.5f && b[H + 5] == 0.5f && b[2 * H + 5] == 1 && b[3 * H + RANK - 1] == 0.5f);
    assert(seam[1] == 1.5f && seam[H] == 0 && seam[2 * H] == 0.5f);
    assert(fabsf(seam[3 * H + 9] - (t ? 0.5f : 1.5f) * logf(2)) < 1e-6f);
  }
  assert(table[dory2_bias_at(c) + 7] == 1 && table[dory2_bias_at(c) + 8] == 0);
  assert(dory2_block_at(c, LAYERS - 1, 0) + dory2_block_floats(c) == dory2_seam_at(c, 0));

  const qd_matrix *up = &w->layer[1].up, *down = &w->layer[1].down;
  assert(up->bits == QD_TYPE_GGML + 100 && up->group == 64 && !down->bits && !down->scales);
  const uint8_t *packed = m->data[up->weight];
  assert(half_value(packed) == 256 && packed[8] == 0x32 && packed[39] == 0x32);
  // a_proj's rows of 0.5, then b_proj's 1 and 1.5 times a quarter.
  const uint16_t *logits = m->data[w->layer[0].logits.weight];
  assert(logits[0] == HALF && logits[16 * H - 1] == HALF);
  assert(logits[16 * H] == 0x3e80 && logits[16 * H + 1] == 0x3ec0);
}

static int counter(void *context, uint64_t bytes) {
  (void)bytes;
  return ++*(int *)context;
}

static uint32_t count_ops(const qd_op *ops, uint32_t n, const char *kernel) {
  uint32_t found = 0;
  for (uint32_t i = 0; i < n; ++i)
    found += !strcmp(ops[i].kernel, kernel);
  return found;
}

static void check_graph(const char *dir) {
  dory2_graph *g = calloc(1, sizeof *g);
  qd_op *ops = calloc(DORY2_MAX_OPS, sizeof *ops);
  uint8_t *plan = calloc(DORY2_MAX_OPS, 1);
  memory *m = calloc(1, sizeof *m);
  assert(g && ops && plan && m && !dory2_ops_register() && !dory2_ops_register());
  char *error = g->error;
  assert(!dory2_config_load(dir, &g->c, error, sizeof g->error));
  qd_checkpoint *ck = qd_checkpoint_open(dir, error, sizeof g->error);
  assert(ck);
  const dory2_host host = {.context = m, .buffer = allocate};
  if (dory2_weights_load(&g->c, ck, &host, &g->w, error, sizeof g->error))
    fprintf(stderr, "%s\n", error), abort();
  qd_checkpoint_close(ck);
  check_weights(&g->c, &g->w, m);

  int next = (int)m->count;
  assert(!dory2_graph_visits(g));
  // G and A once, then G and A in each loop, then A.
  assert(g->visits == 2 + 2 * LOOPS + 1 && g->visit[2].layer == 3 && g->visit[4].layer == 3);
  g->scratch.create = counter;
  g->scratch.context = &next;
  g->scratch.lowest_handle = 1;
  g->capacity = 1024;
  uint32_t *handles[] = {&g->io_ids, &g->dummy, &g->logits, &g->pairs, &g->token,
                         &g->row_vals, &g->row_ids, &g->row_tokens, &g->spare_a, &g->spare_b};
  for (size_t i = 0; i < sizeof handles / sizeof *handles; ++i)
    *handles[i] = (uint32_t)++next;
  for (uint32_t i = 0; i < g->visits; ++i) {
    dory2_visit *v = &g->visit[i];
    v->a = (uint32_t)++next, v->b = (uint32_t)++next;
    v->rows = (uint32_t)++next, v->logits = (uint32_t)++next;
  }
  assert(!dory2_graph_prime(g, 128, 1, ops, DORY2_MAX_OPS));
  const uint64_t bytes = g->scratch.bytes;
  enum { GDPS = 1 + LOOPS, FULLS = 1 + LOOPS + 1, MLPS = 1 + LOOPS + 2 };
  static const uint32_t rows[] = {1, 2, 5, 15, 16, 17, 63, 64, 65, 127, 128};
  uint32_t n;
  for (size_t i = 0; i < sizeof rows / sizeof *rows; ++i)
    for (int mode = 0; mode <= (rows[i] <= DORY2_VERIFY_ROWS ? DORY2_VERIFY : DORY2_LAST); ++mode) {
      const uint32_t m_rows = rows[i];
      if (dory2_graph_build(g, 1024 - m_rows, m_rows, mode, ops, DORY2_MAX_OPS, &n))
        fprintf(stderr, "%s\n", g->error), abort();
      assert(!qd_plan_ops(ops, n, plan));
      assert(count_ops(ops, n, "dory2_gdp") == GDPS && count_ops(ops, n, "ncg_conv") == GDPS);
      assert(count_ops(ops, n, "mg15_kv_append") == FULLS);
      // Without logits the last block ends at its attention layer.
      assert(count_ops(ops, n, "nh_relu2") == (mode ? MLPS : MLPS - 2));
      assert(count_ops(ops, n, "dory2_norm") == (mode ? GDPS + FULLS + MLPS + 1 : GDPS + FULLS + MLPS - 2));
      assert(count_ops(ops, n, "dory2_loop") == LOOPS + 1);
      assert(count_ops(ops, n, "dory2_entry") == LOOPS - 1);
      assert(count_ops(ops, n, "mg15_prefill_global") == (m_rows >= 16 ? FULLS : 0));
      for (uint32_t k = 0; k < n; ++k) {
        // A verify block must leave the state that it started from.
        const int gdp = !strcmp(ops[k].kernel, "dory2_gdp");
        assert(!gdp || (ops[k].buffers[5] == ops[k].buffers[4]) == (mode != DORY2_VERIFY));
      }
    }
  for (uint32_t r = 1; r <= DORY2_VERIFY_ROWS; ++r) {
    assert(!dory2_graph_commit(g, r, ops, DORY2_MAX_OPS, &n) && n == 2 * GDPS);
    assert(!qd_plan_ops(ops, n, plan));
    assert(ops[0].buffers[0] == g->visit[0].rows && ops[1].buffers[1] == g->visit[0].logits);
    assert(ops[1].buffers[5] == g->visit[0].b && ops[1].params[0] == r);
  }
  assert(g->scratch.bytes == bytes); // the primed pool holds every shape
  assert(dory2_graph_build(g, 1020, 5, DORY2_LAST, ops, DORY2_MAX_OPS, &n));
  assert(dory2_graph_build(g, 0, DORY2_VERIFY_ROWS + 1, DORY2_VERIFY, ops, DORY2_MAX_OPS, &n));
  assert(dory2_graph_commit(g, 0, ops, DORY2_MAX_OPS, &n));
  qd_scratch_free(&g->scratch);
  for (uint32_t i = 1; i <= m->count; ++i)
    free(m->data[i]);
  free(m), free(plan), free(ops), free(g);
}

static void check_plan(const char *dir) {
  char error[512] = "";
  qd_plan_context *p = qd_plan_open(dir, error, sizeof error);
  if (!p)
    fprintf(stderr, "%s\n", error);
  assert(p && qd_plan_arch(p) == QD_ARCH_DORY2);
  qd_memory_plan small, large, plain;
  qd_plan_options o = {.capacity = 1024, .chunk = 128, .kv_nvfp4 = -1, .mtp_depth = -1};
  if (qd_plan_eval(p, &o, &small, error, sizeof error))
    fprintf(stderr, "%s\n", error), abort();
  o.capacity = 4096;
  assert(!qd_plan_eval(p, &o, &large, error, sizeof error));
  assert(large.max_capacity == 4096 && large.per_position == (1u + LOOPS + 1u) * 4u * KV);
  assert(large.kv > small.kv && large.weights && large.scratch);
  // Copied IDs need the rows of a block and a second GDP state.
  o.plain = 1;
  assert(!qd_plan_eval(p, &o, &plain, error, sizeof error));
  assert(!strcmp(large.drafts, "copy") && plain.state < large.state && plain.kv == large.kv);
  o.kv_nvfp4 = 1;
  assert(qd_plan_eval(p, &o, &plain, error, sizeof error) && strstr(error, "bf16"));
  qd_plan_close(p);
}

static void refuse(const char *dir, const char *message) {
  char error[512] = "";
  if (!dory2_validate_checkpoint(dir, error, sizeof error) || !strstr(error, message)) {
    fprintf(stderr, "expected '%s' in '%s'\n", message, error);
    abort();
  }
}

int main(void) {
  check_microscaled();
  char dir[] = "/tmp/dory2-test-XXXXXX", error[512] = "", path[1024];
  assert(mkdtemp(dir));
  write_config(dir, 3, LOOPS, "per_loop");
  write_model(dir, NULL, NULL);
  if (dory2_validate_checkpoint(dir, error, sizeof error))
    fprintf(stderr, "%s\n", error), abort();
  check_graph(dir);
  check_plan(dir);

  write_model(dir, "model.layers.4.mixer.k_proj.weight", NULL);
  refuse(dir, "missing tensor model.layers.4.mixer.k_proj.weight");
  write_model(dir, NULL, "model.layers.4.mixer.bias");
  refuse(dir, "tensors, but Dory2.0 has");
  write_config(dir, 2, LOOPS, "per_loop");
  refuse(dir, "linear_num_householder is 2");
  write_config(dir, 3, 5, "per_loop");
  refuse(dir, "n_recurrent_loops is 5 of at most 4");
  write_config(dir, 3, LOOPS, "last_loop");
  refuse(dir, "recurrent_kv_cache_mode 'last_loop'");

  snprintf(path, sizeof path, "%s/model.safetensors", dir), unlink(path);
  snprintf(path, sizeof path, "%s/config.json", dir), unlink(path);
  rmdir(dir);
  puts("Dory2.0 config, weights, conditioning, graph and memory plan pass");
  return 0;
}
