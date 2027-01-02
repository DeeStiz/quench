// The adapters' forward graph builders, the functions the engines run and
// quench check counts scratch with, on a scratch pool that only counts:
// Nemotron-H's requests against sizes worked out by hand, each family's
// requests over one generation against the scratch_bytes its engine reported,
// a long-lived engine that prefills every length and holds no more than the
// whole chunk's graph took, and the one thing a step's position may change,
// the attention split (nh_graph_parts, ink_graph_parts), which quench check
// builds one graph for.
#include "../src/affine_format.h"
#include "../src/inkling2_graph.h"
#include "../src/int8_prefill.h"
#include "../src/nemotron_h_graph.h"
#include "../src/muse_glimmer_graph.h"
#include "../src/qwen35_forward.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- Counting backend -------------------------------------------------------

typedef struct {
  uint32_t calls;
  uint64_t bytes, size[256]; // each buffer created, in order
} backend;

static int count_buffer(void *context, uint64_t bytes) {
  backend *b = context;
  assert(b->calls < sizeof b->size / sizeof *b->size);
  b->size[b->calls] = bytes;
  b->bytes += bytes;
  return 100 + (int)b->calls++; // weights and state take the handles below
}

enum { STATE = 1 }; // every weight, state and output handle of the graphs here

// ---- Configurations ---------------------------------------------------------

static char root[] = "build/graph_scratch_XXXXXX";

// Writes body as name/config.json under root and returns the directory.
static const char *config(const char *name, const char *body) {
  static char dir[256], path[512];
  snprintf(dir, sizeof dir, "%s/%s", root, name);
  snprintf(path, sizeof path, "%s/config.json", dir);
  assert(!mkdir(dir, 0700));
  FILE *f = fopen(path, "wb");
  assert(f && fwrite(body, 1, strlen(body), f) == strlen(body) && !fclose(f));
  return dir;
}

static void remove_config(const char *name) {
  char path[512];
  snprintf(path, sizeof path, "%s/%s/config.json", root, name);
  assert(!unlink(path));
  snprintf(path, sizeof path, "%s/%s", root, name);
  assert(!rmdir(path));
}

static char error[512];
static qd_op ops[Q35_MAX_OPS];
static_assert(NH_MAX_OPS <= Q35_MAX_OPS && INK_MAX_OPS <= Q35_MAX_OPS);

// ---- The three builders behind one interface -----------------------------------

static nh_graph *nemotron;
static q35_forward *qwen35;
static int qwen35_copies;
static ink_graph *inkling;

// head: 0 none, 1 the last row's, 2 every row's (Inkling-2 verify steps) or a
// decode step's (Qwen3.5, whose verify blocks have more than one row).
static int nemotron_step(uint32_t start, uint32_t rows, int head) {
  uint32_t count;
  return nh_graph_forward(nemotron, start, rows, head != 0, ops, NH_MAX_OPS, &count);
}
static int qwen35_step(uint32_t start, uint32_t rows, int head) {
  uint32_t count;
  int logits = head < 2 ? head : rows > 1 ? Q35_VERIFY : Q35_STEP;
  return q35_forward_build(qwen35, start, rows, logits, ops, Q35_MAX_OPS, &count);
}
static int inkling_step(uint32_t start, uint32_t rows, int head) {
  uint32_t count;
  // With a drafter, prefill steps capture and commit its taps and verify
  // steps capture them, as src/inkling2.c runs them.
  int flags = !inkling->drafter ? 0 : head == 2 ? 1 : 1 | 2;
  return ink_graph_forward(inkling, start, rows, head, head == 2 && rows > 1, flags, ops,
                           INK_MAX_OPS, &count);
}
static int nemotron_prime(uint32_t chunk) {
  return nh_graph_prime(nemotron, chunk, 0, ops, NH_MAX_OPS);
}
static int qwen35_prime(uint32_t chunk) {
  return q35_forward_prime(qwen35, chunk, qwen35_copies, ops, Q35_MAX_OPS);
}
static int inkling_prime(uint32_t chunk) {
  return ink_graph_prime(inkling, chunk, ops, INK_MAX_OPS);
}
static uint32_t nemotron_parts(uint32_t start, uint32_t rows) {
  return nh_graph_parts(nemotron, start, rows);
}
static uint32_t no_parts(uint32_t start, uint32_t rows) {
  (void)start, (void)rows;
  return 0;
}

typedef struct {
  qd_scratch_pool *pool; // the graph's
  int create_first;      // the pool option Inkling-2 sets
  int decode;            // the head of a decode step
  int prewarm;           // builds a decode step when it opens
  int (*step)(uint32_t start, uint32_t rows, int head);
  uint32_t (*parts)(uint32_t start, uint32_t rows);
  int (*prime)(uint32_t chunk); // the graph the engine builds when it opens
} family;

static qd_scratch_pool pool(const family *f, backend *b) {
  *b = (backend){0};
  return (qd_scratch_pool){.create = count_buffer,
                           .context = b,
                           .lowest_handle = f->create_first ? 0 : 1,
                           .create_first = f->create_first};
}

// The pool after one quench-generate run on a new engine: the whole chunk's
// graph the engine builds when it opens, the prompt in chunks with the head on
// the last, then one row for each further output ID.
static uint64_t generation(const family *f, uint32_t prompt, uint32_t tokens, uint32_t chunk) {
  backend b;
  *f->pool = pool(f, &b);
  assert(!f->prime(chunk));
  assert(!f->prewarm || !f->step(0, 1, f->decode));
  for (uint32_t at = 0, rows; at < prompt; at += rows) {
    rows = prompt - at < chunk ? prompt - at : chunk;
    assert(!f->step(at, rows, at + rows == prompt));
  }
  for (uint32_t at = prompt; at + 1 < prompt + tokens; ++at)
    assert(!f->step(at, 1, f->decode));
  uint64_t bytes = f->pool->bytes;
  assert(bytes == b.bytes);
  qd_scratch_free(f->pool);
  return bytes;
}

// A step asks for nothing past what the first step with its rows and its
// split took, wherever it starts. splits: the distinct splits to find.
static void position(const family *f, uint32_t capacity, uint32_t splits) {
  enum { SPLITS = 8 };
  static const uint32_t prefill[] = {9, 32, 33, 452, 2048};
  for (uint32_t i = 0; i < 8 + sizeof prefill / sizeof *prefill; ++i) {
    uint32_t rows = i < 8 ? i + 1 : prefill[i - 8];
    qd_scratch_pool pools[SPLITS];
    backend b[SPLITS];
    uint32_t split[SPLITS], seen = 0;
    // Every start past the last split's threshold, then a few to the end.
    for (uint32_t start = 0; start + rows <= capacity;
         start += rows > 8 ? 2039 : start < 16500 ? 1 : 997) {
      uint32_t parts = f->parts(start, rows), at = 0;
      while (at < seen && split[at] != parts)
        ++at;
      if (at == seen) {
        assert(seen < SPLITS);
        split[seen++] = parts;
        pools[at] = pool(f, &b[at]);
      }
      uint32_t calls = b[at].calls;
      *f->pool = pools[at];
      assert(!f->step(start, rows, i < 8 ? f->decode : 1));
      pools[at] = *f->pool;
      assert(!calls || b[at].calls == calls);
    }
    assert(seen == (rows > 8 ? 1 : splits));
    for (uint32_t at = 0; at < seen; ++at)
      qd_scratch_free(&pools[at]);
  }
  *f->pool = (qd_scratch_pool){0};
}


// ---- A long-lived engine ------------------------------------------------------

// The server keeps an engine open for hours and prefills prompts of every
// length. Before the pool reused larger buffers, each distinct chunk length
// kept buffers of its own sizes: 50 random prompts took Nemotron 3.5
// Lightning's scratch from 495,117,056 B (one 2,048-row chunk) to 14.0 GB,
// past the engines' 6 GiB limit, and every length from 9 to 2,048 rows to
// 120 GB. Now every graph after the whole chunk's runs in its buffers.

static uint32_t replay_seed;
static uint32_t replay_pick(uint32_t n) {
  replay_seed = replay_seed * 1664525u + 1013904223u;
  return (replay_seed >> 8) % n;
}

// A prompt in chunks with the head on the last, then decode steps of one row,
// or of 1 to verify rows when verify is more than 1 (Inkling-2's drafts).
static void request(const family *f, uint32_t prompt, uint32_t chunk, uint32_t decode,
                    uint32_t verify) {
  for (uint32_t at = 0, rows; at < prompt; at += rows) {
    rows = prompt - at < chunk ? prompt - at : chunk;
    assert(!f->step(at, rows, at + rows == prompt));
  }
  for (uint32_t at = prompt, i = 0; i < decode; ++i) {
    uint32_t rows = verify > 1 ? 1 + replay_pick(verify) : 1;
    assert(!f->step(at, rows, f->decode));
    at += rows;
  }
}

// An engine opened with chunk: the whole chunk's graph, then the verify
// widths it prewarms (Inkling-2).
static uint64_t open_engine(const family *f, backend *b, uint32_t chunk, uint32_t verify) {
  *f->pool = pool(f, b);
  assert(!f->prime(chunk));
  uint64_t bytes = f->pool->bytes;
  for (uint32_t rows = 1; f->prewarm && rows <= verify; ++rows)
    assert(!f->step(0, rows, f->decode));
  return bytes;
}

// After the engine opens, no request adds scratch: 50 prompts of 100 to
// 6,000 IDs, each with 1 to 64 decode steps, then every chunk length from 9
// rows to the chunk in ascending and in descending order (the order that
// grew a pool without a whole chunk first the most), each with two decode
// steps, then short prefills and decode steps at late positions. Returns the
// open engine's bytes.
static uint64_t long_lived(const char *name, const family *f, uint32_t chunk, uint32_t verify) {
  backend b;
  uint64_t whole = open_engine(f, &b, chunk, verify), opened = f->pool->bytes;
  replay_seed = 20261217;
  for (uint32_t i = 0; i < 50; ++i)
    request(f, 100 + replay_pick(5901), chunk, 1 + replay_pick(64), verify);
  uint64_t random = f->pool->bytes;
  for (uint32_t i = 9; i <= chunk; ++i)
    request(f, i, chunk, 2, verify);
  for (uint32_t i = chunk; i >= 9; --i)
    request(f, i, chunk, 2, verify);
  // Short suffixes and decode steps across every attention split up to the
  // capacity (65,536 positions here): a reused conversation prefills a few
  // new IDs at a late position.
  static const uint32_t late[] = {250, 300, 600, 1100, 4200, 17000, 40000, 65400};
  for (uint32_t i = 0; i < sizeof late / sizeof *late; ++i)
    for (uint32_t rows = 1; rows <= 12; ++rows) {
      assert(!f->step(late[i], rows, 1));
      for (uint32_t at = late[i] + rows, n = 0; n < 4; ++n, ++at)
        assert(!f->step(at, verify > 1 ? 1 + replay_pick(verify) : 1, f->decode));
    }
  if (getenv("GRAPH_SCRATCH_STATS"))
    printf("%-10s whole chunk %llu, opened %llu, 50 prompts %llu, every length %llu (%u buffers)\n",
           name, (unsigned long long)whole, (unsigned long long)opened,
           (unsigned long long)random, (unsigned long long)f->pool->bytes, b.calls);
  assert(opened == whole && random == whole && f->pool->bytes == whole && b.bytes == whole);
  qd_scratch_free(f->pool);
  return whole;
}

// ---- Nemotron-H -----------------------------------------------------------------

// Nemotron 3.5 Lightning 30B-A3B.
static const char lightning[] =
    "{\"model_type\":\"nemotron_h\",\"hybrid_override_pattern\":"
    "\"MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME\",\"hidden_size\":2688,"
    "\"vocab_size\":131072,\"num_attention_heads\":32,\"num_key_value_heads\":2,"
    "\"head_dim\":128,\"mamba_num_heads\":64,\"mamba_head_dim\":64,\"n_groups\":8,"
    "\"ssm_state_size\":128,\"conv_kernel\":4,\"n_routed_experts\":128,"
    "\"num_experts_per_tok\":6,\"moe_intermediate_size\":1856,"
    "\"moe_shared_expert_intermediate_size\":3712,\"n_shared_experts\":1,"
    "\"layer_norm_epsilon\":1e-5,\"routed_scaling_factor\":2.5,\"use_conv_bias\":true,"
    "\"eos_token_id\":[2,11],\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}";

static void nemotron_h(void) {
  nh_graph *g = nemotron = calloc(1, sizeof *g);
  assert(g && !nh_config_load(config("nemotron", lightning), &g->c, error, sizeof error));
  remove_config("nemotron");
  g->capacity = 65536;
  nh_graph_shape(g);
  g->io_ids = g->dummy = g->logits = g->winners = g->token = STATE;
  const family f = {.pool = &g->scratch, .decode = 1, .step = nemotron_step,
                    .parts = nemotron_parts, .prime = nemotron_prime};

  // A four-row prefill must also reserve a full copied block.
  backend narrow;
  g->scratch = pool(&f, &narrow);
  assert(!nh_graph_prime(g, 4, 1, ops, NH_MAX_OPS));
  uint32_t calls = narrow.calls, verify_count;
  static const uint32_t starts[] = {0, 1016, 4088, 16376, 65528}; // each number of parts
  for (size_t i = 0; i < sizeof starts / sizeof *starts; ++i)
    assert(!nh_graph_forward(g, starts[i], NH_VERIFY_ROWS, NH_VERIFY, ops, NH_MAX_OPS,
                             &verify_count));
  assert(narrow.calls == calls);
  qd_scratch_free(&g->scratch);

  // One row at position 0 takes 17 buffers, created in this order: four
  // residuals; Mamba's in_proj, conv, y, gn and out_proj; MoE's ids, wts, mid,
  // sh_up (fused with relu2 on rows <= 8, eliminating act) and sh_down (routed
  // reuses out_proj's); attention's k, v and four parts (q, att and o reuse).
  static const uint64_t row[] = {5376, 5376, 5376, 5376, 20608, 12288, 8192, 8192, 5376,
                                 64,   64,   22272, 7424, 5376,  512,  512,  66560};
  backend b;
  g->scratch = pool(&f, &b);
  uint32_t row_ops = 0;
  assert(!nh_graph_forward(g, 0, 1, 1, ops, NH_MAX_OPS, &row_ops));
  assert(b.calls == 17 && !memcmp(b.size, row, sizeof row) && g->scratch.bytes == 178944);
  uint32_t n_embed_norm = 0, n_relu2 = 0, n_rmsnorm = 0;
  for (uint32_t i = 0; i < row_ops; ++i) {
    n_embed_norm += !strcmp(ops[i].kernel, "nh_embed_q4_norm");
    n_relu2 += !strcmp(ops[i].kernel, "nh_relu2");
    n_rmsnorm += !strcmp(ops[i].kernel, "nh_rmsnorm");
  }
  assert(n_embed_norm == 1 && !n_relu2 && !n_rmsnorm);
  assert(!nemotron_step(1, 1, 1) && b.calls == 17); // the next ID takes the same buffers
  qd_scratch_free(&g->scratch);

  g->scratch = pool(&f, &b);
  assert(!nemotron_step(0, 40, 0));
  assert(b.calls == 24 && g->scratch.bytes == 82917568);
  qd_scratch_free(&g->scratch);

  // A whole chunk, then decoding from its end (eight attention parts) and a
  // 452-row remainder: with no size of their own in the pool, both run in the
  // chunk's buffers and create none. Before the pool reused larger buffers
  // they added 247,552 and 171,559,616 bytes of their own sizes. A decode
  // step takes the same buffers before and after the remainder, so its
  // recorded graph replays.
  g->scratch = pool(&f, &b);
  g->scratch.limit = 495117056;
  assert(!nemotron_step(0, 2048, 1));
  assert(b.calls == 24 && g->scratch.bytes == 495117056);
  static qd_op decode[NH_MAX_OPS];
  uint32_t count, again;
  assert(!nh_graph_forward(g, 2048, 1, 1, decode, NH_MAX_OPS, &count));
  assert(!nemotron_step(0, 452, 1) && b.calls == 24);
  assert(!nh_graph_forward(g, 2048, 1, 1, ops, NH_MAX_OPS, &again));
  assert(again == count && !memcmp(ops, decode, count * sizeof *ops));
  qd_scratch_free(&g->scratch);
  // The engine's limit stops the graph that passes it.
  g->scratch = pool(&f, &b);
  g->scratch.limit = 495117056 - 1;
  assert(nemotron_step(0, 2048, 1) == -1 && !strcmp(g->error, "scratch limit exceeded"));
  qd_scratch_free(&g->scratch);

  // quench-generate, 64 output IDs: 8 prompt IDs, then 2,500 in chunks of
  // 2,048 and 452 rows. Fusing sh_up + relu2 on rows <= 8 eliminates the
  // 59,392-byte act buffer on 8-row chunks (1,495,680 -> 1,436,288).
  assert(generation(&f, 8, 64, 8) == 1436288);
  assert(generation(&f, 2500, 64, 2048) == 495117056);
  assert(generation(&f, 2048, 1, 2048) == 495117056);
  assert(generation(&f, 2500, 1, 2048) == 495117056);

  // The server's chunk with either KV format, and the engines' default.
  assert(long_lived("nemotron", &f, 2048, 1) == 495117056);
  g->kv_cache_q4 = 1;
  assert(long_lived("nemotron q4", &f, 2048, 1) == 495117056);
  g->kv_cache_q4 = 0;
  long_lived("nemotron", &f, 512, 1);
  assert(nemotron_parts(0, 1) == 4 && nemotron_parts(1023, 1) == 8 &&
         nemotron_parts(4095, 1) == 32 && nemotron_parts(16383, 1) == 64 &&
         nemotron_parts(0, 9) == 0);
  position(&f, 65536, 4);
  g->kv_cache_q4 = 1; // NVFP4 rows: the fused kernel at every position
  position(&f, 65536, 1);
  free(g);
}

// ---- Qwen3.5 --------------------------------------------------------------------

static uint32_t kernels(uint32_t count, const char *name) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < count; ++i)
    n += !strcmp(ops[i].kernel, name);
  return n;
}

static void qwen35_family(const char *name, uint32_t hidden, uint32_t inter, int tied,
                          uint64_t short_bytes, uint64_t long_bytes) {
  char body[1024];
  snprintf(body, sizeof body,
           "{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":%s,\"text_config\":{"
           "\"model_type\":\"qwen3_5_text\",\"num_hidden_layers\":32,"
           "\"full_attention_interval\":4,\"linear_conv_kernel_dim\":4,"
           "\"linear_num_key_heads\":16,\"linear_key_head_dim\":128,"
           "\"linear_num_value_heads\":32,\"linear_value_head_dim\":128,"
           "\"num_key_value_heads\":4,\"num_attention_heads\":16,\"head_dim\":256,"
           "\"vocab_size\":248320,\"hidden_size\":%u,\"intermediate_size\":%u,"
           "\"eos_token_id\":248044,\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":%s,"
           "\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}",
           tied ? "true" : "false", hidden, inter, tied ? "true" : "false");
  q35_forward *g = qwen35 = calloc(1, sizeof *g);
  const char *dir = config(name, body);
  assert(g && !q35_config_load(dir, &g->c, error, sizeof error) &&
         !q35_loop_load(dir, 0, &g->loop, error, sizeof error));
  remove_config(name);
  g->visit_count = q35_visits(&g->c, &g->loop, g->visits);
  assert(g->visit_count == 32);
  g->capacity = 65536;
  g->io_ids = g->dummy = g->logits = g->pairs = g->token = g->allow = STATE;
  g->step = q35_forward_steps(g);
  assert(g->step);
  const family f = {.pool = &g->scratch, .decode = 2, .step = qwen35_step, .parts = no_parts,
                    .prime = qwen35_prime};
  // A one-row chunk takes 19 buffers in this order (2 x hidden and 2 x
  // intermediate bytes among fixed attention and DeltaNet widths), whatever
  // the request adds to the graph: hidden-state taps with offset norms,
  // allowed ID ranges, or a bitmap of blocked IDs.
  const uint64_t h = 2u * hidden, mlp = 2u * inter;
  const uint64_t row[] = {h, h, h,    16384, 8192, 64,  64,  16384, 8192, 8192,
                          h, h, mlp, mlp,   mlp,  h,   2048, 2048, 2048};
  for (int request = 0; request < 4; ++request) {
    g->tap_count = request == 1 ? 3 : 0;
    g->taps[0] = 0, g->taps[1] = 16, g->taps[2] = 31;
    g->tap_buf[0] = g->tap_buf[1] = g->tap_buf[2] = STATE;
    g->norm_flags = request == 1;
    g->allow_count = request == 2 ? 2 : 0;
    g->allow_ranges[0] = (qd_id_range){5, 900};
    g->allow_ranges[1] = (qd_id_range){2000, 2000};
    g->restricted = request >= 2;
    backend b;
    g->scratch = pool(&f, &b);
    assert(!qwen35_step(0, 1, 1));
    assert(b.calls == 19 && !memcmp(b.size, row, sizeof row));
    qd_scratch_free(&g->scratch);
    // A decode step takes 12: the residual row, its weighted copy and its sums
    // of squares, then a linear visit's conv, a, b, z and output rows and the
    // MLP's, then an attention visit's k, v and span records (its query and
    // gate rows, queries and output reuse the linear visit's buffers). A list
    // of allowed IDs adds a normalized row for the head, unless a freed buffer
    // has its size.
    const uint64_t step[] = {h, h, h / 8, 16384, 64, 64, 8192, 8192, mlp, 2048, 2048,
                             16 * 64 * 258 * 4, h};
    g->scratch = pool(&f, &b);
    assert(!qwen35_step(0, 1, 2));
    assert(b.calls == 12u + (request == 2 && h != 8192) &&
           !memcmp(b.size, step, b.calls * sizeof *step));
    qd_scratch_free(&g->scratch);
  }
  g->tap_count = g->allow_count = 0;
  g->norm_flags = 0;
  g->restricted = 0;

  // A step that runs out of ops or scratch while it records the head fails: a
  // graph without its argmax would return the previous step's ID.
  for (uint32_t rows = 1; rows <= Q35_VERIFY_ROWS; rows += Q35_VERIFY_ROWS - 1) {
    int logits = rows > 1 ? Q35_VERIFY : Q35_STEP;
    uint32_t count, left;
    backend b;
    g->scratch = pool(&f, &b);
    assert(!q35_forward_build(g, 0, rows, logits, ops, Q35_MAX_OPS, &count));
    for (uint32_t short_by = 1; short_by <= 3; ++short_by)
      assert(q35_forward_build(g, 0, rows, logits, ops, count - short_by, &left) == -1 && !left &&
             g->error[0]);
    qd_scratch_free(&g->scratch);
  }
  if (hidden != 4096) { // whose normalized row fits a buffer the step has freed
    backend b;
    g->scratch = pool(&f, &b);
    assert(!qwen35_step(0, 1, 2));
    uint64_t limit = g->scratch.bytes;
    qd_scratch_free(&g->scratch);
    g->scratch = pool(&f, &b);
    g->scratch.limit = limit;
    g->allow_count = 1;
    assert(qwen35_step(0, 1, 2) == -1 && !strcmp(g->error, "scratch limit exceeded"));
    g->allow_count = 0;
    assert(!qwen35_step(0, 1, 2) && g->scratch.bytes == limit);
    qd_scratch_free(&g->scratch);
  }

  // A capacity below a whole verify block reserves the longest one it holds.
  for (g->capacity = 1; g->capacity < 10; ++g->capacity) {
    uint32_t longest = q35_verify_rows(g);
    assert(longest == (g->capacity < 8 ? g->capacity : 8));
    backend b;
    qwen35_copies = 1;
    g->scratch = pool(&f, &b);
    assert(!qwen35_prime(2048));
    uint64_t opened = g->scratch.bytes;
    for (uint32_t rows = 1; rows <= longest; ++rows)
      assert(!qwen35_step(0, rows, 1) && !qwen35_step(0, rows, 2) &&
             g->scratch.bytes == opened);
    qd_scratch_free(&g->scratch);
    qwen35_copies = 0;
  }
  g->capacity = 65536;

  assert(generation(&f, 8, 64, 8) == short_bytes);
  assert(generation(&f, 2500, 64, 2048) == long_bytes);
  // The decode step's sizes are the same after any prompt.
  assert(generation(&f, 2048, 2, 2048) == generation(&f, 2048, 64, 2048));
  // With copied drafts the engine also reserves a whole verify block, so steps
  // of 1 to 8 rows add nothing either.
  for (qwen35_copies = 0; qwen35_copies < 2; ++qwen35_copies) {
    assert(long_lived(name, &f, 2048, qwen35_copies ? 8 : 1) == long_bytes);
    long_lived(name, &f, 512, qwen35_copies ? 8 : 1);
  }
  // With a DFlash2 draft every forward taps the five layers it reads and
  // extends its K and V, and its own pass takes no more than was primed.
  block_draft d = {.format = BLOCK_DRAFT_QWEN3, .hidden = hidden, .inter = 2 * hidden,
                   .vocab = 248320, .heads = hidden / 128, .kv_heads = 4, .block = 8,
                   .window = 2048, .tap = {5, 12, 19, 26, 30}, .eps = 1e-6f, .theta = 1e7f};
  const qd_matrix packed = {.weight = STATE, .scales = STATE, .biases = STATE,
                            .bits = BLOCK_DRAFT_BITS, .group = BLOCK_DRAFT_GROUP};
  d.embed = d.head = packed;
  for (uint32_t i = 0; i < BLOCK_DRAFT_LAYERS; ++i)
    d.layer[i].gate = d.layer[i].up = d.layer[i].down = packed;
  assert(!mg15_ops_register());
  g->draft = &d;
  qwen35_copies = 1;
  for (uint32_t chunk = 512; chunk <= 4096; chunk *= 8) {
    block_draft_size(&d, g->capacity, chunk);
    assert(d.slots == (chunk > 2048 ? chunk : 2048) + 8);
    backend b;
    g->scratch = pool(&f, &b);
    assert(!qwen35_prime(chunk));
    uint64_t opened = g->scratch.bytes;
    for (uint32_t rows = 1; rows <= chunk; rows = rows < 9 ? rows + 1 : 2 * rows - 1)
      for (int logits = 0; logits <= (rows > 8 ? 1 : 2); ++logits) {
        uint32_t count;
        assert(!q35_forward_build(g, 0, rows, logits == 2 && rows > 1 ? Q35_VERIFY :
                                  logits == 2 ? Q35_STEP : logits, ops, Q35_MAX_OPS, &count));
        assert(kernels(count, "mg15_draft_tap") == 5 && kernels(count, "mg15_kv_append") == 5);
      }
    for (uint32_t at = 1; at < g->capacity; at *= 3) {
      uint32_t count;
      assert(!block_draft_graph(&d, &g->scratch, at, ops, Q35_MAX_OPS, &count, error,
                                sizeof error));
      assert(kernels(count, "mg15_draft_parts") == 5 && kernels(count, "mg15_draft_conv") == 20 &&
             !kernels(count, "q35_rope"));
    }
    assert(g->scratch.bytes == opened);
    qd_scratch_free(&g->scratch);
  }
  block_draft_size(&d, 1000, 512); // a context shorter than the window
  assert(d.slots == 1008);
  g->draft = NULL;
  qwen35_copies = 0;
  // Opt-in --prefill int8 for MLX g64 models allocates codes + steps once and
  // emits int8_pack_g64 + int8_affine_q4_g64[_swiglu] for chunks >= 64 rows.
  if (hidden == 2560) {
    assert(!qd_int8_register());
    const qd_matrix m4 = {STATE, STATE, STATE, 4, 64};
    for (uint32_t i = 0; i < g->c.layers; ++i) {
      q35_layer *L = &g->layer[i];
      L->q = L->k = L->v = L->o = L->qkv = L->z = L->a = L->b = L->out = m4;
      L->gate = L->up = L->down = m4;
    }
    g->int8_prefill = 1;
    backend b;
    g->scratch = pool(&f, &b);
    assert(!qwen35_prime(512));
    uint64_t opened = g->scratch.bytes;
    uint32_t count = 0;
    assert(!q35_forward_build(g, 0, 64, 1, ops, Q35_MAX_OPS, &count));
    assert(kernels(count, "int8_pack_g64") > 0 &&
           kernels(count, "int8_affine_q4_g64") > 0 &&
           kernels(count, "int8_affine_q4_g64_swiglu") == 32);
    assert(!q35_forward_build(g, 0, 512, 1, ops, Q35_MAX_OPS, &count));
    assert(g->scratch.bytes == opened);
    qd_scratch_free(&g->scratch);
    g->int8_prefill = 0;
  }
  position(&f, 65536, 1);
  free(g);
}

// The EXL3 adapter primes scratch from the config, before its weight handles
// are available. Exercise both mixers at the layer limit and a partial rollback.
static void qwen35_exl3_moe(void) {
  q35_forward *g = calloc(1, sizeof *g);
  assert(g);
  g->capacity = 4096;
  g->c = (q35_config){.exl3 = 1, .hidden = 2048, .layers = Q35_MAX_LAYERS,
                      .vocab = 248320, .inter = 512, .n_heads = 16, .n_kv = 2,
                      .head_dim = 256, .rot_dims = 64, .rope_theta = 1e7f,
                      .k_heads = 16, .v_heads = 32, .k_dim = 128, .v_dim = 128,
                      .conv_kernel = 4, .eps = 1e-6f, .experts = 256,
                      .top_k = 8, .moe_inter = 512};
  for (uint32_t i = 0; i < g->c.layers; ++i)
    g->c.kind[i] = (i + 1) % 4 ? 'L' : 'A';
  g->visit_count = q35_visits(&g->c, &g->loop, g->visits);
  assert(g->visit_count == g->c.layers && !q35_forward_steps(g));
  backend b;
  g->scratch = pool(&(family){0}, &b);
  assert(!q35_forward_prime(g, 512, 1, ops, Q35_MAX_OPS));
  uint64_t bytes = g->scratch.bytes;
  const qd_matrix packed = {1, 2, 3, QD_EXL3_PACKED + 8, 1};
  const qd_matrix half = {.weight = 4, .bits = QD_EXL3_F16};
  g->embed = half;
  g->head = packed;
  for (uint32_t i = 0; i < g->c.layers; ++i) {
    q35_layer *l = &g->layer[i];
    l->q = l->k = l->v = l->o = l->qkv = l->z = l->out = packed;
    l->a = l->b = l->shared_gate = l->experts.router = half;
    l->gate = l->up = l->down = packed;
    l->experts.gate = l->experts.up = l->experts.down = (qd_matrix){5, 6, 7, QD_EXL3_PACKED, 0};
  }
  uint32_t count, layers = g->c.layers;
  const uint32_t sizes[] = {1, Q35_VERIFY_ROWS, 512};
  for (unsigned i = 0; i < 3; ++i) {
    int head = i == 0 ? Q35_STEP : i == 1 ? Q35_VERIFY : 1;
    int grouped = sizes[i] >= 16u;
    assert(!q35_forward_build(g, 0, sizes[i], head, ops, Q35_MAX_OPS, &count));
    assert(kernels(count, "expert_route_softmax") == layers);
    assert(kernels(count, grouped ? "exl3_expert_product_grouped" : "exl3_expert_product") ==
           3 * layers);
    assert(kernels(count, grouped ? "exl3_expert_combine_grouped" : "ink_moe_combine_slots") ==
           layers);
    assert(kernels(count, sizes[i] >= 9u ? "decoder_f16_linear_nax" : "decoder_f16_linear") ==
           2 * layers + 2 * (layers * 3 / 4));
    assert(kernels(count, "q35_gate_mul") == layers + layers / 4);
    assert(kernels(count, "expert_plan") == (grouped ? layers : 0) && g->scratch.bytes == bytes);
  }
  assert(!q35_forward_rollback(g, 3, ops, Q35_MAX_OPS, &count));
  assert(!kernels(count, "exl3_expert_product") && g->scratch.bytes == bytes);
  qd_scratch_free(&g->scratch);
  free(g);
}

// Sabi-Noema 1.5: the same graph with the LoopRes router (loopres_adapter/),
// 96 visits of 64 layers. The router's four buffers come first and stay for
// the step, and nine routed layers take their input norm as an op of its own.
static void sabi_loopres(void) {
  static const char body[] =
      "{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,\"text_config\":{"
      "\"model_type\":\"qwen3_5_text\",\"num_hidden_layers\":64,"
      "\"full_attention_interval\":4,\"linear_conv_kernel_dim\":4,"
      "\"linear_num_key_heads\":16,\"linear_key_head_dim\":128,"
      "\"linear_num_value_heads\":48,\"linear_value_head_dim\":128,"
      "\"num_key_value_heads\":4,\"num_attention_heads\":24,\"head_dim\":256,"
      "\"vocab_size\":248320,\"hidden_size\":5120,\"intermediate_size\":17408,"
      "\"eos_token_id\":248044,\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":false,"
      "\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}";
  static const char adapter[] =
      "{\"mixer_type\":\"loopres\",\"loop_start\":16,\"loop_end\":48,"
      "\"state_policy\":\"A_FULL\",\"kv_policy\":\"a_full\",\"num_loops\":2,"
      "\"max_loops\":3,\"loopres_granularity\":\"superblock\",\"loopres_window\":2,"
      "\"loopres_num_heads\":8,\"loopres_query_rank\":128,\"loopres_exit_attn\":true,"
      "\"loopres_include_prelude\":true,\"lora_rank\":0,\"gate_lora_rank\":0,"
      "\"coda_lora_rank\":0,\"per_pass_lora\":false}";
  q35_forward *g = qwen35 = calloc(1, sizeof *g);
  const char *dir = config("sabi", body);
  char side[512], path[600];
  snprintf(side, sizeof side, "%s/loopres_adapter", dir);
  snprintf(path, sizeof path, "%s/adapter_config.json", side);
  assert(!mkdir(side, 0700));
  FILE *file = fopen(path, "wb");
  assert(file && fwrite(adapter, 1, strlen(adapter), file) == strlen(adapter) && !fclose(file));
  assert(g && !q35_config_load(dir, &g->c, error, sizeof error) &&
         !q35_loop_load(dir, 0, &g->loop, error, sizeof error));
  assert(!unlink(path) && !rmdir(side));
  remove_config("sabi");
  assert(g->loop.loopres && g->loop.depth == 2);
  g->visit_count = q35_visits(&g->c, &g->loop, g->visits);
  assert(g->visit_count == 96);
  g->capacity = 65536;
  g->io_ids = g->dummy = g->logits = g->pairs = g->token = g->allow = STATE;
  g->step = q35_forward_steps(g);
  assert(g->step);
  const family f = {.pool = &g->scratch, .decode = 2, .step = qwen35_step, .parts = no_parts,
                    .prime = qwen35_prime};
  const q35_loop routed = g->loop;
  for (uint32_t rows = 1; rows <= 512; rows += 511) {
    // 17 saved BF16 rows, their FP32 inverse RMS, the rank-128 projection and
    // the FP32 query, after the three hidden-state buffers.
    const uint64_t h = 2ull * 5120 * rows, inverse = (17ull * 4 * rows + 63) / 64 * 64;
    const uint64_t first[] = {h, h, h, 17 * h, inverse, 128ull * 4 * rows, 2 * h};
    backend b;
    uint32_t count, plain;
    g->scratch = pool(&f, &b);
    assert(!q35_forward_build(g, 0, rows, 1, ops, Q35_MAX_OPS, &count));
    assert(b.calls > 7 && !memcmp(b.size, first, sizeof first));
    assert(kernels(count, "q35_lr_save") == 17 && kernels(count, "q35_lr_down") == 9 &&
           kernels(count, "q35_lr_up") == 9 && kernels(count, "q35_lr_mix") == 9);
    uint64_t bytes = g->scratch.bytes;
    assert(bytes == b.bytes);
    qd_scratch_free(&g->scratch);
    // The same 96 visits without the router.
    g->loop = (q35_loop){0};
    g->scratch = pool(&f, &b);
    assert(!q35_forward_build(g, 0, rows, 1, ops, Q35_MAX_OPS, &plain));
    assert(bytes - b.bytes == 17 * h + inverse + 128ull * 4 * rows + 2 * h);
    assert(count == plain + 17 + 3 * 9 + 9);
    qd_scratch_free(&g->scratch);
    g->loop = routed;
  }
  // A decode step routes the same way, and the nine visits after a router
  // that replaced the residual norm it on their own, as the first does.
  uint32_t count;
  backend b;
  g->scratch = pool(&f, &b);
  assert(!q35_forward_build(g, 0, 1, Q35_STEP, ops, Q35_MAX_OPS, &count));
  assert(kernels(count, "q35_lr_save") == 17 && kernels(count, "q35_lr_down") == 9 &&
         kernels(count, "q35_lr_up") == 9 && kernels(count, "q35_lr_mix") == 9 &&
         kernels(count, "q35_step_norm") == 10);
  qd_scratch_free(&g->scratch);
  // A step's requests do not depend on where it starts.
  assert(generation(&f, 2048, 2, 2048) == generation(&f, 2048, 64, 2048));
  long_lived("sabi", &f, 2048, 1);
  long_lived("sabi", &f, 512, 1);
  position(&f, 65536, 1);
  free(g);
}

// ---- Inkling-2 ------------------------------------------------------------------

// Inkling-2 Mini's text_config.
static const char mini[] =
    "{\"model_type\":\"inkling2_loop\",\"text_config\":{\"hidden_size\":2304,"
    "\"num_hidden_layers\":24,\"vocab_size\":201024,\"unpadded_vocab_size\":200058,"
    "\"num_attention_heads\":24,\"num_key_value_heads\":8,\"head_dim\":128,\"d_rel\":16,"
    "\"rel_extent\":1024,\"q_bias\":false,\"o_bias\":false,\"log_scaling_n_floor\":8192,"
    "\"log_scaling_alpha\":0.1,\"rms_norm_eps\":1e-6,\"use_value_norm_no_gamma\":true,"
    "\"qk_l2_clip_threshold\":22.627416997969522,\"rel_l2_clip_threshold\":8,"
    "\"local_layer_ids\":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"
    "\"sconv_kernel_size\":4,\"final_logit_softcapping\":30,\"swa_head_dim\":128,"
    "\"swa_num_attention_heads\":24,\"swa_num_key_value_heads\":8,"
    "\"sliding_window_size\":1024,\"n_layers_per_attn_res_block\":6,"
    "\"attn_res_normalize_values\":true,\"n_routed_experts\":128,"
    "\"num_experts_per_tok\":8,\"n_shared_experts\":0,\"intermediate_size\":1152,"
    "\"mlp_gate_softcap\":4,\"mlp_up_softcap\":25,\"route_scale\":8,\"use_gate_bias\":true,"
    "\"loop_config\":{\"core_start\":6,\"core_end\":18,\"num_passes\":3,\"gate_rank\":64,"
    "\"is_varloop\":false}}}";

// A drafter whose ops are left out: they take no pool scratch.
static int no_capture(void *context, uint32_t x, uint32_t rows, uint32_t tap, qd_op *list,
                      uint32_t *count, uint32_t max) {
  (void)context, (void)x, (void)rows, (void)tap, (void)list, (void)count, (void)max;
  return 0;
}
static int no_commit(void *context, uint32_t start, uint32_t rows, int skip_local,
                     qd_op *list, uint32_t *count, uint32_t max) {
  (void)context, (void)start, (void)rows, (void)skip_local, (void)list, (void)count, (void)max;
  return 0;
}

static ink_graph *inkling_graph(const char *dir, uint32_t chunk, uint32_t capacity) {
  ink_config c;
  ink_graph *g = calloc(1, sizeof *g);
  assert(g && !ink_config_load(&c, dir, chunk, error, sizeof error));
  ink_graph_configure(g, &c);
  g->capacity = capacity;
  g->io_ids = g->dummy = g->logits_buf = g->vocab_token = g->vocab_winners = g->vocab_seen =
      g->topk_p1_vals = g->topk_p1_ids = g->topk_p1_bad = g->topk_vals = g->topk_ids =
          g->topk_meta = STATE;
  return g;
}

static void inkling2(void) {
  const char *dir = config("inkling", mini);
  // quench-generate --mtp 0 (no drafter, one row a step), which prewarms the
  // one-row verify graph and sizes the sliding caches by its chunk. Fusing
  // ink_moe_combine_sconv eliminates moe_out (2,266,560 -> 2,229,696 and
  // 578,851,904 -> 569,414,720 bytes).
  static const struct {
    uint32_t prompt, chunk;
    uint64_t bytes;
  } runs[] = {{8, 8, 2229696}, {2500, 2048, 569414720}};
  for (uint32_t i = 0; i < 2; ++i) {
    ink_graph *g = inkling = inkling_graph(dir, runs[i].chunk, runs[i].prompt + 63);
    const family f = {.pool = &g->scratch, .create_first = 1, .decode = 2, .prewarm = 1,
                      .step = inkling_step, .parts = ink_graph_parts,
                      .prime = inkling_prime};
    assert(generation(&f, runs[i].prompt, 64, runs[i].chunk) == runs[i].bytes);
    free(g);
  }
  assert(ink_graph_parts(255, 1) == 0 && ink_graph_parts(256, 1) == 8 &&
         ink_graph_parts(511, 1) == 16 && ink_graph_parts(4095, 1) == 32 &&
         ink_graph_parts(16383, 1) == 64 && ink_graph_parts(248, 8) == 0 &&
         ink_graph_parts(249, 8) == 8 && ink_graph_parts(4096, 9) == 0);
  // The server's engine verifies up to eight rows and prewarms them at open,
  // with copied drafts or with a DSpark drafter (whose ops take no scratch;
  // its taps are the ones Inkling-2 Mini's sidecar names, the last on the
  // final norm), at the default chunk of 1,024 rows and at 512 and 2,048,
  // with either KV format.
  static const uint32_t taps[] = {12, 24, 36, 48};
  const ink_drafter stub = {.taps = 4, .tap_visits = taps, .capture = no_capture,
                            .commit = no_commit};
  for (uint32_t chunk = 512; chunk <= 2048; chunk *= 2)
    for (int q4 = 0; q4 < 2; ++q4)
      for (int drafts = 0; drafts < 2; ++drafts) {
        ink_graph *served = inkling = inkling_graph(dir, chunk, 65536);
        served->kv_cache_q4 = q4;
        served->drafter = drafts ? &stub : NULL;
        const family f = {.pool = &served->scratch, .create_first = 1, .decode = 2,
                          .prewarm = 1, .step = inkling_step, .parts = ink_graph_parts,
                          .prime = inkling_prime};
        char name[32];
        snprintf(name, sizeof name, "ink %u%s%s", chunk, q4 ? " q4" : "", drafts ? " ds" : "");
        uint64_t bytes = long_lived(name, &f, chunk, 8);
        assert(chunk != 2048 || drafts || bytes == 569414720);
        free(served);
      }
  ink_graph *g = inkling = inkling_graph(dir, 2048, 65536);
  remove_config("inkling");
  const family f = {.pool = &g->scratch, .create_first = 1, .decode = 2,
                    .step = inkling_step, .parts = ink_graph_parts,
                      .prime = inkling_prime};

  // A one-row verify step takes 40 buffers in this order up to position 256
  // (ink_moe_combine_sconv eliminates moe_out, and ink_attn_res_norm3 moves
  // the 27,648-byte 3-query FP32 mixed buffer to the first use_msg full layer),
  // and past it one more, the eight parts of a sliding layer's split
  // attention (24 heads x 8 parts x 130 values x 4 bytes), after the 16th.
  // Sampling, with or without the head's shortlist pass, and the rollback
  // snapshots change the ops and none of the requests.
  static const uint64_t row[] = {
      4608, 4608, 18432, 4608, 4608,  4608,  4608, 6144, 2048, 2048, 768,
      6144, 64,   2048,  2048, 6144,  4608,  9216, 4608, 512,  64,   64,
      18432, 36864, 4608, 4608, 64,   64,    256,  9216, 256,  9216, 256,
      9216,  9216,  9216, 256,  9216, 36864, 27648};
  enum { ROW = sizeof row / sizeof *row, SPLIT_AT = 16 };
  static_assert(ROW == 40);
  for (int request = 0; request < 8; ++request) {
    int snapshot = request & 1, sampling = request >> 1;
    g->sampling = sampling != 0;
    g->sample = (qd_engine_sampling){.temperature = 0.7f};
    if (sampling == 1 || sampling == 2)
      g->sample.top_k = 40; // the shortlist pass
    if (sampling == 2)
      g->sample.presence = 1.5f;
    backend b;
    uint32_t count;
    g->scratch = pool(&f, &b);
    assert(!ink_graph_forward(g, 0, 1, 2, snapshot, 0, ops, INK_MAX_OPS, &count));
    assert(b.calls == ROW && !memcmp(b.size, row, sizeof row));
    qd_scratch_free(&g->scratch);
    g->scratch = pool(&f, &b);
    assert(!ink_graph_forward(g, 300, 1, 2, snapshot, 0, ops, INK_MAX_OPS, &count));
    assert(b.calls == ROW + 1 && !memcmp(b.size, row, SPLIT_AT * sizeof *row) &&
           b.size[SPLIT_AT] == 24 * 8 * 130 * 4 &&
           !memcmp(b.size + SPLIT_AT + 1, row + SPLIT_AT, (ROW - SPLIT_AT) * sizeof *row));
    qd_scratch_free(&g->scratch);
  }
  g->sampling = 0;
  g->sample = (qd_engine_sampling){0};

  position(&f, 65536, 5);
  g->kv_cache_q4 = 1;
  position(&f, 65536, 5);
  free(g);
}

// Qwen3.5-122B-A10B (G=16, 256 experts, top-8, SSD-paged) and Qwen3-Next-80B-A3B
// (fused in_proj_qkvz/ba, 512 experts, top-10, SSD-paged).
static void qwen35_large_moe(void) {
  static const char q122[] =
      "{\"model_type\":\"qwen3_5_moe\",\"architectures\":[\"Qwen3_5MoeForConditionalGeneration\"],"
      "\"quantization\":{\"bits\":4,\"group_size\":64},"
      "\"text_config\":{\"model_type\":\"qwen3_5_moe_text\",\"hidden_size\":3072,"
      "\"shared_expert_intermediate_size\":1024,\"moe_intermediate_size\":1024,"
      "\"num_experts\":256,\"num_experts_per_tok\":8,\"vocab_size\":248320,"
      "\"num_hidden_layers\":48,\"num_attention_heads\":32,\"num_key_value_heads\":2,"
      "\"head_dim\":256,\"linear_num_key_heads\":16,\"linear_num_value_heads\":64,"
      "\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,"
      "\"full_attention_interval\":4,\"rms_norm_eps\":1e-6,\"norm_topk_prob\":true,"
      "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,"
      "\"partial_rotary_factor\":0.25}}}";
  static const char qnext[] =
      "{\"model_type\":\"qwen3_next\",\"architectures\":[\"Qwen3NextForCausalLM\"],"
      "\"quantization\":{\"bits\":4,\"group_size\":64,\"model.layers.0.mlp.gate\":{\"bits\":8}},"
      "\"hidden_size\":2048,\"shared_expert_intermediate_size\":512,\"moe_intermediate_size\":512,"
      "\"num_experts\":512,\"num_experts_per_tok\":10,\"vocab_size\":151936,"
      "\"num_hidden_layers\":48,\"num_attention_heads\":16,\"num_key_value_heads\":2,"
      "\"head_dim\":256,\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,"
      "\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,"
      "\"full_attention_interval\":4,\"rms_norm_eps\":1e-6,\"norm_topk_prob\":true,"
      "\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}";
  assert(!qd_ops_register() && !qd_step_register() && !qd_expert_register());
  for (int which = 0; which < 2; ++which) {
    const char *name = which ? "qwen3-next-80b" : "qwen35-122b";
    const char *dir = config(name, which ? qnext : q122);
    q35_forward *f = calloc(1, sizeof *f);
    assert(f && !q35_config_load(dir, &f->c, error, sizeof error));
    remove_config(name);
    f->capacity = 4096;
    f->visit_count = q35_visits(&f->c, &f->loop, f->visits);
    f->step = q35_forward_steps(f);
    assert(f->step);
    f->fused_qkvz = f->fused_ba = which;
    f->split = 1;
    f->io_ids = f->dummy = f->logits = f->pairs = f->token = f->allow = STATE;
    const qd_matrix m4 = {STATE, STATE, STATE, 4, 64};
    f->embed = f->head = m4;
    for (uint32_t i = 0; i < f->c.layers; ++i) {
      q35_layer *L = &f->layer[i];
      L->gate = L->up = L->down = L->shared_gate = m4;
      L->experts.router = L->experts.gate = L->experts.up = L->experts.down = m4;
      L->qkv = L->z = L->a = L->b = L->qkvz = L->ba = L->out = m4;
      L->q = L->k = L->v = L->o = m4;
    }
    backend b = {0};
    f->scratch = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1};
    uint32_t count = 0;
    assert(!q35_forward_build(f, 0, 1, Q35_STEP, ops, Q35_MAX_OPS, &count));
    assert(f->cut_count == 48 && f->step_mode == 1);
    int saw_spans16 = 0, saw_split = 0;
    for (uint32_t i = 0; i < count; ++i) {
      if (!strcmp(ops[i].kernel, "q35_step_spans_16"))
        saw_spans16 = 1;
      if (!strcmp(ops[i].kernel, "q35_split_qkvz"))
        saw_split = 1;
    }
    assert(which ? saw_split && !saw_spans16 : saw_spans16 && !saw_split);
    assert(!q35_forward_build(f, 0, 32, 1, ops, Q35_MAX_OPS, &count));
    assert(f->cut_count == 48 && f->step_mode == 0);
    assert(!q35_forward_rollback(f, 4, ops, Q35_MAX_OPS, &count));
    assert(f->cut_count == 0);
    qd_scratch_free(&f->scratch);
    free(f);
  }
}

// Nemotron-H Super VL 120B (nemotron_h_omni, LatentMoE 1024, 512 experts,
// top-22, hidden 4096, SSD-paged) and Bolt 74B (nemotron_h_puzzle,
// heterogeneous per-layer MoE widths + NVFP4 experts, SSD-paged).
static void nemotron_h_large(void) {
  static const char super_vl[] =
      "{\"model_type\":\"nemotron_h_omni\",\"llm_config\":{"
      "\"model_type\":\"nemotron_h\",\"hidden_size\":4096,\"vocab_size\":131072,"
      "\"num_attention_heads\":32,\"num_key_value_heads\":2,\"head_dim\":128,"
      "\"mamba_num_heads\":128,\"mamba_head_dim\":64,\"n_groups\":8,\"ssm_state_size\":128,"
      "\"conv_kernel\":4,\"n_routed_experts\":512,\"num_experts_per_tok\":22,"
      "\"moe_intermediate_size\":2688,\"moe_shared_expert_intermediate_size\":5376,"
      "\"moe_latent_size\":1024,\"n_shared_experts\":1,\"routed_scaling_factor\":5.0,"
      "\"norm_topk_prob\":true,\"layer_norm_epsilon\":1e-5,\"use_conv_bias\":true,"
      "\"eos_token_id\":2,\"hybrid_override_pattern\":\"ME*EME\"},"
      "\"quantization\":{\"group_size\":64,\"bits\":4}}";
  static const char bolt[] =
      "{\"model_type\":\"nemotron_h_puzzle\",\"hidden_size\":4096,\"vocab_size\":131072,"
      "\"num_attention_heads\":32,\"num_key_value_heads\":2,\"head_dim\":128,"
      "\"mamba_num_heads\":128,\"mamba_head_dim\":64,\"n_groups\":8,\"ssm_state_size\":128,"
      "\"conv_kernel\":4,\"n_routed_experts\":512,\"num_experts_per_tok\":9,"
      "\"moe_intermediate_size\":2688,\"moe_shared_expert_intermediate_size\":5376,"
      "\"moe_latent_size\":1024,\"n_shared_experts\":1,\"routed_scaling_factor\":5.0,"
      "\"norm_topk_prob\":true,\"layer_norm_epsilon\":1e-5,\"use_conv_bias\":true,"
      "\"eos_token_id\":2,\"hybrid_override_pattern\":\"ME*E\","
      "\"block_configs\":[{},"
      "{\"ffn\":{\"n_routed_experts\":256,\"num_experts_per_tok\":6,\"moe_intermediate_size\":1920}},"
      "{},{\"ffn\":{\"n_routed_experts\":512,\"num_experts_per_tok\":9,\"moe_intermediate_size\":2688}}],"
      "\"quantization\":{\"group_size\":64,\"bits\":4}}";
  assert(!qd_ops_register() && !qd_affine_register());
  for (int which = 0; which < 2; ++which) {
    const char *name = which ? "nemotron-bolt-74b" : "nemotron-super-120b";
    const char *dir = config(name, which ? bolt : super_vl);
    nh_graph *g = calloc(1, sizeof *g);
    assert(g && !nh_config_load(dir, &g->c, error, sizeof error));
    remove_config(name);
    g->capacity = 8192;
    g->split = 1;
    g->io_ids = g->dummy = g->logits = g->winners = g->token = STATE;
    nh_graph_shape(g);
    if (which) {
      // Simulate NVFP4 experts on Bolt layer 1 (heterogeneous width 1920).
      g->layer[1].fc1.bits = QD_TYPE_GGML + 40u;
      g->layer[1].fc2.bits = QD_TYPE_GGML + 40u;
      g->layer[1].fc1.group = g->layer[1].fc2.group = 0;
    }
    backend b = {0};
    g->scratch = (qd_scratch_pool){.create = count_buffer, .context = &b, .lowest_handle = 1};
    uint32_t count = 0;
    assert(!nh_graph_forward(g, 0, 1, 1, ops, NH_MAX_OPS, &count));
    assert(g->cut_count == g->c.n_moe);
    for (uint32_t i = 0; i < g->cut_count; ++i)
      assert(g->cut_is_step[i] == 1);
    assert(!nh_graph_forward(g, 0, 32, 1, ops, NH_MAX_OPS, &count));
    assert(g->cut_count == g->c.n_moe);
    if (which) {
      // Layer 1 has smaller width (1920 < 2688): uses per-slot NVFP4 kernel with slot_elems.
      assert(g->cut_is_step[0] == 1 && g->cut_is_step[1] == 0);
      int saw_nvfp4_fc1 = 0;
      for (uint32_t i = 0; i < count; ++i)
        if (!strcmp(ops[i].kernel, "nh_moe_fc1_nvfp4") && ops[i].params[3] == 2688u * 1024u)
          saw_nvfp4_fc1 = 1;
      assert(saw_nvfp4_fc1);
    } else {
      for (uint32_t i = 0; i < g->cut_count; ++i)
        assert(g->cut_is_step[i] == 0);
    }
    assert(!nh_graph_rollback(g, 2, ops, NH_MAX_OPS, &count));
    assert(g->cut_count == 0);
    qd_scratch_free(&g->scratch);
    free(g);
  }
}

int main(void) {
  assert(mkdtemp(root));
  nemotron_h();
  nemotron_h_large();
  // Before the pool reused larger buffers: 1,313,920 and 374,229,632 bytes
  // (Qwen3.5 4B), 1,645,696 and 466,426,496 bytes (Dust 9B).
  qwen35_family("qwen35-4b", 2560, 9216, 1, 2264064, 306456576); // Qwen3.5 4B
  qwen35_family("dust-9b", 4096, 12288, 0, 2565120, 381960192);  // Dust 9B
  qwen35_exl3_moe();
  qwen35_large_moe();
  sabi_loopres();
  inkling2();
  assert(!rmdir(root));
  puts("graph scratch: ok");
  return 0;
}
