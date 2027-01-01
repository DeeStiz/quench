// Which requests of the Glimmer adapter reach the GPU. The graph, parking and
// sampler code is real. The stage below only records what would be submitted.
#include "../src/muse_glimmer.c"

#include <assert.h>
#include <dirent.h>
#include <unistd.h>

enum { VOCAB = 64, CAP = 4096, CHUNK = 128, IO = 1, LOGITS, TOKEN, BULK_X, BUFFERS, SCRATCH };

static uint32_t io_ids[CHUNK], next_ids[MGDF_MAX_VERIFY];
static uint16_t logits[VOCAB * MGDF_MAX_VERIFY];
static uint32_t handles = SCRATCH, op_count, saved_count, runs, largest_id;
static uint32_t script_tokens[512], script_len, script_pos;
static const char *embed; // the kernel that looks up the token IDs

// ---- Stage and weight binder ------------------------------------------------
void *stage_data(unsigned h) {
  static uint16_t bulk_x[MG15_BULK_MAX * 512];
  static void *const data[BUFFERS] = {
      [IO] = io_ids, [LOGITS] = logits, [TOKEN] = next_ids, [BULK_X] = bulk_x};
  assert(h < BUFFERS && data[h]);
  return data[h];
}

static void submitted(void) {
  ++runs;
  for (uint32_t i = 0; i < CHUNK; ++i)
    if (io_ids[i] > largest_id)
      largest_id = io_ids[i];
  if (script_len) {
    for (uint32_t i = 0; i < MGDF_MAX_VERIFY; ++i)
      next_ids[i] = script_pos + i < script_len ? script_tokens[script_pos + i] : 0u;
  }
}

double stage_run_saved(uint32_t saved, const uint8_t *barrier) {
  (void)saved, (void)barrier;
  submitted();
  return 0.0;
}
int stage_commit_slot(uint32_t slot) {
  (void)slot;
  submitted();
  return 0;
}
int stage_encode_saved_slot(uint32_t slot, uint32_t saved, const uint8_t *barrier) {
  (void)slot, (void)saved, (void)barrier;
  return 0;
}
double stage_wait_slot(uint32_t slot) { (void)slot; return 0.0; }
void stage_discard_slot(uint32_t slot) { (void)slot; }
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids, uint32_t count,
                            const uint32_t *params, uint32_t gx, uint32_t gy, uint32_t gz,
                            uint32_t width, uint32_t read_mask) {
  (void)count, (void)params, (void)gx, (void)gy, (void)gz, (void)width, (void)read_mask;
  if (ids[0] == IO)
    embed = kernel;
  ++op_count;
  return 0;
}
uint32_t stage_op_count(void) { return op_count; }
void stage_truncate_ops(uint32_t count) { op_count = count; }
int stage_save_range(uint32_t begin, uint32_t end) {
  (void)begin, (void)end;
  return (int)saved_count++;
}
int stage_resave_range(uint32_t saved, uint32_t begin, uint32_t end) {
  (void)saved, (void)begin, (void)end;
  return 0;
}
int stage_patch_saved_u32(uint32_t saved, uint32_t op, uint32_t slot, uint32_t value) {
  (void)saved, (void)op, (void)slot, (void)value;
  return 0;
}
int stage_buffer(size_t bytes) { (void)bytes; return (int)handles++; }
static size_t backed;  // bytes that the growing caches have memory for
static int no_memory;
int stage_growing_buffers(size_t bytes, uint32_t parts, uint32_t count) {
  (void)bytes, (void)parts;
  handles += count;
  return (int)(handles - count);
}
int stage_grow(unsigned first, size_t bytes) {
  (void)first;
  if (no_memory)
    return -1;
  backed = bytes;
  return 1;
}
int stage_trim(unsigned first, size_t bytes) {
  (void)first, (void)bytes;
  return -1;
}
int stage_transfer(unsigned h, void *host, size_t bytes, int to_buffer) {
  (void)h, (void)host, (void)bytes, (void)to_buffer;
  return -1;
}
void *stage_span(unsigned h, size_t offset, size_t *bytes) {
  static uint8_t cache[CAP * 512];
  (void)h;
  *bytes = sizeof cache - offset;
  return cache + offset;
}
const void *stage_mapped_data(unsigned h) { return stage_data(h); }
double stage_gpu_seconds(void) { return 0.0; }
int stage_profiling(void) { return 0; }
int stage_open(const char *path) { (void)path; return -1; }
unsigned stage_routes(void) { return 0; }
int stage_thermal(void) { return 0; }
int stage_tile_identity(const char *path, char *key, size_t size) {
  (void)path; (void)key; (void)size;
  return -1;
}
const char *stage_open_error(void) { return "no GPU in this test"; }
void stage_close(void) {}
int stage_compile_pipelines(const char *const *kernels, uint32_t count) {
  (void)kernels, (void)count;
  return -1;
}
double stage_warm_residency(void) { return -1.0; }

qd_weights *qd_weights_bind(const char *directory, uint32_t component, char *error, size_t size) {
  (void)directory, (void)component, (void)error, (void)size;
  return NULL;
}
qd_weights *qd_weights_bind_packed(const struct qd_checkpoint *checkpoint, uint32_t component,
                                   char *error, size_t size) {
  (void)checkpoint, (void)component, (void)error, (void)size;
  return NULL;
}
void qd_weights_free(qd_weights *w) { (void)w; }
uint32_t qd_weights_count(const qd_weights *w) { (void)w; return 0; }
const qd_bound_tensor *qd_weights_tensor(const qd_weights *w, uint32_t i) {
  (void)w, (void)i;
  return NULL;
}

// ---- Requests ---------------------------------------------------------------
static const qd_adapter_ops *const ops = &qd_muse_glimmer_adapter_ops;

static mg15_engine *engine(int affine) {
  mg15_engine *e = calloc(1, sizeof *e);
  assert(e && !mg15_ops_register());
  e->g.cfg = (mg15_config){
      .hidden = 512, .intermediate = 512, .vocab = VOCAB, .layers = 1, .heads = 4, .kv_heads = 2,
      .head_dim = 128, .sliding_window = 2048, .max_positions = CAP, .group_size = 256,
      .rms_norm_eps = 1e-5f, .post_norm_eps = 1e-8f, .qk_scale_factor = 1.0f,
      .output_multiplier = 1.0f, .final_logit_softcapping = 20.0f};
  if (affine) {
    const qd_affine q4 = {.bits = 4, .table = QD_TYPE_BF16, .group = 64};
    e->g.cfg.affine = 1;
    e->g.cfg.embed = e->g.cfg.head = q4;
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w)
      e->g.cfg.projection[0][w] = q4;
  }
  mg15_graph_formats(&e->g);
  e->g.capacity = CAP;
  e->g.io_ids = IO, e->g.logits = LOGITS, e->g.token = TOKEN;
  e->g.layers[0].slots = CAP;
  e->g.scratch = (qd_scratch_pool){.create = stage_scratch_buffer, .lowest_handle = 1,
                                   .limit = QD_ENGINE_SCRATCH_LIMIT};
  e->chunk = e->work_rows = CHUNK;
  e->state.history = calloc(CAP, sizeof *e->state.history);
  e->state.saved_logits = calloc(VOCAB, sizeof *e->state.saved_logits);
  e->chunk_s = calloc(CAP, sizeof *e->chunk_s);
  e->ops = calloc(MG15_MAX_OPS, sizeof *e->ops);
  assert(e->state.history && e->state.saved_logits && e->chunk_s && e->ops);
  return e;
}

static int stream(mg15_engine *e, const uint32_t *ids, uint32_t count, uint32_t tokens,
                  const qd_engine_sampling *sampling, qd_engine_result *r) {
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens, .reuse = 1,
                         .sampling = sampling};
  runs = largest_id = 0;
  memset(io_ids, 0, sizeof io_ids);
  return ops->stream((qd_adapter *)e, &q, r);
}

static void check(int affine) {
  mg15_engine *e = engine(affine);
  const qd_engine_sampling sampling = {.temperature = 1.0f, .top_p = 1.0f, .repetition = 1.1f};
  uint32_t ids[6] = {0, 1, 2, 3, 4, VOCAB - 1}, out[1];
  qd_engine_result r;

  // The last ID of the vocabulary is valid and reaches the GPU.
  assert(!stream(e, ids, 6, 1, NULL, &r));
  assert(r.generated == 1 && runs == 1 && largest_id == VOCAB - 1);
  assert(!strcmp(embed, affine ? "affine_embed" : "mg15_q4_embed"));

  // An ID past it is refused at every position, before any GPU work and
  // without dropping the conversation held for the next request.
  static const uint32_t bad[] = {VOCAB, VOCAB + 1, UINT32_MAX};
  for (uint32_t b = 0; b < 3; ++b)
    for (uint32_t at = 0; at < 6; ++at)
      for (int sampled = 0; sampled <= 1; ++sampled) {
        uint32_t prompt[6];
        memcpy(prompt, ids, sizeof prompt);
        prompt[at] = bad[b];
        e->g.error[0] = 0;
        assert(stream(e, prompt, 6, 1, sampled ? &sampling : NULL, &r));
        assert(!runs && strstr(ops->error((qd_adapter *)e), "outside vocabulary"));
        assert(ops->generate((qd_adapter *)e, prompt, 6, 1, out, &r) && !runs);
        assert(e->state.valid == 6 && e->state.saved_count == 6);
      }

  // The engine still answers, from the state it kept.
  assert(!stream(e, ids, 6, 1, NULL, &r));
  assert(r.reused == 6 && r.generated == 1 && !runs);

  // A generated ID is checked before it becomes the next input, which is also
  // the first ID the assistant reads.
  next_ids[0] = VOCAB;
  ids[0] = 5;
  assert(stream(e, ids, 6, 3, NULL, &r) && runs == 1);
  assert(strstr(ops->error((qd_adapter *)e), "invalid replacement ID"));

  next_ids[0] = 0;
  ops->close((qd_adapter *)e);
}

static int emit_advance(void *ctx, uint32_t *ids, uint32_t count) {
  uint32_t *out = ctx;
  for (uint32_t i = 0; i < count; ++i) {
    out[script_pos++] = ids[i];
  }
  return 0;
}

static void check_bulk_copy(void) {
  mg15_engine *e = engine(0);
  e->g.can_verify = 1;
  e->g.bulk_x = BULK_X;
  e->chunk = 4;
  e->work_rows = qd_work_rows(e->chunk, MG15_BULK_MAX, CAP);
  e->copier.gram = 4;
  e->copier.limit = MG15_BULK_MAX - 1u;
  // Prompt contains a unique 260-token pattern followed by its first 4 tokens.
  uint32_t prompt[264];
  for (uint32_t i = 0; i < 260; ++i)
    prompt[i] = (i * 7u + i / 3u) % (VOCAB - 1u) + 1u;
  memcpy(prompt + 260, prompt, 4u * sizeof(uint32_t));
  // Target reproduces prompt[4..259] verbatim (256 tokens), then switches to 0.
  script_len = 260;
  for (uint32_t i = 0; i < 256; ++i)
    script_tokens[i] = prompt[4u + i];
  for (uint32_t i = 256; i < 260; ++i)
    script_tokens[i] = 0u;
  script_pos = 0;
  uint32_t emitted[260] = {0};
  qd_engine_request q = {
      .ids = prompt, .count = 264, .max_tokens = 260, .reuse = 0,
      .emit = emit_advance, .context = emitted};
  qd_engine_result r;
  runs = 0;
  assert(!ops->stream((qd_adapter *)e, &q, &r));
  assert(r.chunks == 66);
  assert(r.generated == 260 && script_pos == 260);
  assert(!memcmp(emitted, script_tokens, 260u * sizeof(uint32_t)));
  // Ramp 4 -> 16 -> 64 -> 128 accepts > 230 copies across all four stages.
  assert(r.copy[0] >= 4 && r.copy[1] >= 200 && r.copy[2] >= 230);
  script_len = script_pos = 0;
  next_ids[0] = 0;
  ops->close((qd_adapter *)e);
}

// Memory is there before a row is written, and a request that finds none fails
// before any GPU work.
static void check_growing(void) {
  mg15_engine *e = engine(0);
  e->kv = (qd_growing_kv){.name = "Glimmer", .capacity = CAP, .ready = 4, .groups = 1,
                          .group = {{900, 512}}};
  e->g.reserve = qd_kv_reserve;
  e->g.reserve_ctx = &e->kv;
  uint32_t ids[6] = {0, 1, 2, 3, 4, 5};
  qd_engine_result r;
  no_memory = 1;
  assert(stream(e, ids, 6, 1, NULL, &r) && !runs && e->kv.ready == 4);
  assert(strstr(ops->error((qd_adapter *)e), "no memory for position 6"));
  no_memory = 0;
  assert(e->failed); // the server opens it again
  e->failed = 0;
  assert(!stream(e, ids, 6, 1, NULL, &r) && runs == 1);
  assert(e->kv.ready == 8 && backed == 8 * 512);
  ops->close((qd_adapter *)e);
}

static uint32_t saved_files(const char *path, int clear) {
  DIR *d = opendir(path);
  uint32_t n = 0;
  for (struct dirent *e; d && (e = readdir(d));)
    if (strstr(e->d_name, ".qpk")) {
      ++n;
      assert(!clear || !unlinkat(dirfd(d), e->d_name, 0));
    }
  if (d)
    closedir(d);
  return n;
}

static int client_leaves(void *ctx, uint32_t done, uint32_t total) {
  (void)done, (void)total;
  return *(const int *)ctx;
}

// A client that leaves while its prompt is read costs the conversation that the
// prompt continues, unless conversations are saved. Then it goes on from where
// the reading stopped, and is saved when the engine closes.
static void check_saving(void) {
  char dir[] = "build/glimmer-requests-XXXXXX", root[4096], path[4200], error[256];
  assert(mkdtemp(dir) && realpath(dir, root));
  snprintf(path, sizeof path, "%s/glimmer-v1", root);
  static uint32_t ids[3000];
  for (uint32_t i = 0; i < 3000; ++i)
    ids[i] = i * 7u % VOCAB;
  for (int step = 0; step < 4; ++step) { // off, on, the next start, a failed engine
    mg15_engine *e = engine(0);
    e->park = mg15_park_open(&e->g, stage_transfer, 2, 1u << 30);
    assert(e->park && !mg15_prefix_open(&e->disk, root, 1u << 28, error, sizeof error));
    if (step)
      mg15_park_save_chats(e->park, &e->disk, stage_span);
    qd_engine_result r;
    assert(!stream(e, ids, 2500, 1, NULL, &r));
    assert(r.reused == (step == 2 ? 2499 : 0));
    assert(r.reuse_source == (step == 2 ? QD_REUSE_PREFIX_DISK : QD_REUSE_NONE));
    int leaves = 1;
    qd_engine_request q = {.ids = ids, .count = 3000, .max_tokens = 1, .reuse = 1,
                           .prefill_progress = client_leaves, .context = &leaves};
    memset(&r, 0, sizeof r);
    assert(!ops->stream((qd_adapter *)e, &q, &r) && !r.generated);
    assert(e->state.valid == (step ? r.reused + CHUNK : 0) && !e->state.saved_count);
    leaves = 0;
    memset(&r, 0, sizeof r);
    assert(!ops->stream((qd_adapter *)e, &q, &r) && r.generated == 1);
    assert(r.reused == (step ? 2500 + CHUNK : 0));
    assert(r.reuse_source == (step ? QD_REUSE_LIVE : QD_REUSE_NONE));
    e->failed = step == 3;
    ops->close((qd_adapter *)e);
    assert(saved_files(path, step != 1) == (step == 1 || step == 2));
  }
  assert(!rmdir(path) && !rmdir(root));
}

int main(void) {
  check(0); // packed INT4
  check(1); // MLX affine
  check_bulk_copy();
  check_growing();
  check_saving();
  puts("Glimmer requests: token IDs outside the vocabulary never reach the GPU");
  return 0;
}
