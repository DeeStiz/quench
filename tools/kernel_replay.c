// Replay one actual Glimmer projection, with no capture hooks in the engine.
// check MODEL IDS.json LAYER q|k|v|o|down [default|rows|tile16|tile64]
// capture MODEL METALLIB IDS.json LAYER PROJECTION FIXTURE
// replay MODEL METALLIB FIXTURE [RUNS [default|rows|tile16|tile64]]
// Only check is GPU-free. Use an exclusive benchmark window for the other two.
#include "../src/muse_glimmer.c"
#include "../src/gguf.h"
#include "../src/park_store.h"

#include <fcntl.h>
#include <jansson.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { MAX_RUNS = 101, MAX_BYTES = 8 << 20 };
static const char *const projections[MG15_PROJECTIONS] = {
    [MG15_Q] = "q", [MG15_K] = "k", [MG15_V] = "v", [MG15_O] = "o", [MG15_MLP_DOWN] = "down"};
static const char *const routes[] = {
    [QD_PROJECT_DEFAULT] = "default", [QD_PROJECT_EXACT] = "rows",
    [QD_PROJECT_TILE16] = "tile16", [QD_PROJECT_TILE64] = "tile64"};

typedef struct {
  uint8_t binary[32], library[32], tiles[32];
  uint32_t mask;
} build_id;

// Local little-endian format. SHA-256 covers everything after the checksum,
// including the exact BF16 input and reference, never the checkpoint bytes.
typedef struct {
  uint8_t checksum[32];
  uint32_t version, layer, which, m, k, n;
  qd_affine format;
  uint8_t ids[32], model[32], weights[32];
  build_id capture;
  uint16_t data[];
} fixture;

[[noreturn]] static void die(const char *reason) {
  fprintf(stderr, "kernel-replay: %s\n", reason);
  exit(1);
}

static unsigned number(const char *s, unsigned max) {
  if (!*s || strspn(s, "0123456789") != strlen(s) || strtoul(s, NULL, 10) > max)
    die("invalid layer or run count");
  return (unsigned)strtoul(s, NULL, 10);
}

static json_t *hex(const uint8_t hash[32]) {
  char s[65];
  for (int i = 0; i < 32; ++i)
    snprintf(s + 2 * i, 3, "%02x", hash[i]);
  return json_string(s);
}

static json_t *digest(const void *data, size_t bytes) {
  uint8_t hash[32];
  qp_sha256(data, bytes, hash);
  return hex(hash);
}

static void file_digest(const char *path, uint8_t hash[32]) {
  int fd = open(path, O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0)
    die("cannot identify build");
  size_t size = (size_t)st.st_size;
  void *p = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED)
    die("cannot map build for identification");
  qp_sha256(p, size, hash);
  munmap(p, size);
  close(fd);
}

static build_id identify(const char *lib) {
  char host[PATH_MAX], key[256] = "";
  uint32_t len = sizeof host;
  build_id b = {.mask = stage_routes()};
  if (_NSGetExecutablePath(host, &len))
    die("cannot identify running executable");
  file_digest(host, b.binary);
  file_digest(lib, b.library);
  // The active plan can differ from the saved plan or have no cache at all.
  if (b.mask && stage_live_tile_identity(lib, key, sizeof key) < 0)
    die("cannot identify fallback libraries");
  qp_sha256(key, strlen(key), b.tiles);
  return b;
}

static json_t *build_json(const build_id *b) {
  return json_pack("{s:o,s:o,s:o,s:I}", "binary_sha256", hex(b->binary),
                   "metallib_sha256", hex(b->library), "tile_key_sha256", hex(b->tiles),
                   "route_mask", (json_int_t)b->mask);
}

static void checksum(const fixture *f, size_t size, uint8_t out[32]) {
  qp_sha256(&f->version, size - sizeof f->checksum, out);
}

static fixture *load_fixture(const char *path, size_t *size) {
  FILE *file = fopen(path, "rb");
  struct stat st;
  if (!file || fstat(fileno(file), &st) || !S_ISREG(st.st_mode) ||
      st.st_size < (off_t)sizeof(fixture) || st.st_size > MAX_BYTES)
    die("missing or invalid local fixture");
  *size = (size_t)st.st_size;
  fixture *f = malloc(*size);
  if (!f || fread(f, 1, *size, file) != *size || fgetc(file) != EOF || ferror(file))
    die("cannot read complete fixture");
  fclose(file);
  uint8_t hash[32];
  checksum(f, *size, hash);
  if (f->version != 1 || memcmp(hash, f->checksum, 32))
    die("fixture version or checksum mismatch");
  return f;
}

static void save_fixture(const char *path, fixture *f, size_t size) {
  checksum(f, size, f->checksum);
  char tmp[PATH_MAX];
  if (snprintf(tmp, sizeof tmp, "%s.XXXXXX", path) >= (int)sizeof tmp)
    die("fixture path too long");
  int fd = mkstemp(tmp);
  if (fd < 0)
    die("cannot create private fixture");
  int failed = write(fd, f, size) != (ssize_t)size || fsync(fd);
  if (close(fd) || failed || link(tmp, path)) {
    unlink(tmp);
    die("cannot publish fixture (destination must be new)");
  }
  unlink(tmp);
}

static uint32_t read_ids(const char *path, uint32_t *ids, uint32_t vocab) {
  char input[4096];
  FILE *file = fopen(path, "rb");
  if (!file)
    die("cannot open IDs");
  size_t n = fread(input, 1, sizeof input, file);
  if (n == sizeof input || ferror(file))
    die("expected a small JSON array");
  fclose(file);
  json_t *array = json_loadb(input, n, 0, NULL);
  size_t count = json_array_size(array);
  if (!count || count > MGDF_MAX_VERIFY)
    die("expected 1 to 16 token IDs");
  for (size_t i = 0; i < count; ++i) {
    json_t *item = json_array_get(array, i);
    if (!json_is_integer(item) || json_integer_value(item) < 0 || json_integer_value(item) >= vocab)
      die("expected an integer token ID in the vocabulary");
    ids[i] = (uint32_t)json_integer_value(item);
  }
  json_decref(array);
  return (uint32_t)count;
}

// Use the engine's local checkpoint metadata namespace, anchoring it to a
// shard rather than the tested metallib so candidate builds can change.
// Also pin the actual bytes of each bound operand, including affine tables.
static void check_weights(mg15_engine *e, mg15_matrix w, const char *model, fixture *f,
                          int capture) {
  const qd_bound_tensor *first = qd_weights_tensor(e->weights, 0);
  char anchor[PATH_MAX];
  uint8_t key[32], hash[3][32] = {{0}}, weights[32];
  if (!first || snprintf(anchor, sizeof anchor, "%s/%s", model, first->shard) >= (int)sizeof anchor ||
      qp_model_namespace_hash("glimmer-projection", "bf16", 1, model, NULL, anchor, 0, 0, key))
    die("cannot identify local checkpoint");
  uint32_t handles[] = {w.packed, w.scale, w.offset};
  int count = w.format.bits >= QD_TYPE_GGML ? 1 : 3;
  for (int i = 0; i < count; ++i) {
    const void *data = codebook(handles[i]);
    size_t bytes = stage_length(handles[i]);
    if (!data || !bytes)
      die("cannot identify bound weight");
    qp_sha256(data, bytes, hash[i]);
  }
  qp_sha256(hash, sizeof hash, weights);
  if (!capture && (memcmp(key, f->model, 32) || memcmp(weights, f->weights, 32)))
    die("checkpoint or projection weights changed");
  memcpy(f->model, key, 32);
  memcpy(f->weights, weights, 32);
}

// Stop at the original graph's projection, before the pool reuses its
// buffers. Only this stage computes the reference during capture.
static qd_op projection(mg15_engine *e, const fixture *f, mg15_matrix w,
                        const uint32_t *ids) {
  uint32_t count = 0;
  if (mg15_graph_build(&e->g, 0, f->m, f->m == 1 ? 1 : MG15_VERIFY,
                       e->ops, MG15_MAX_OPS, &count))
    die(e->g.error);
  for (uint32_t i = 0; i < count; ++i) {
    qd_op op = e->ops[i];
    if (op.count != 5 || op.buffers[1] != w.packed || op.buffers[2] != w.scale ||
        op.buffers[3] != w.offset)
      continue;
    if (op.buffers[0] == op.buffers[4] || stage_length(op.buffers[0]) < 2ull * f->m * f->k ||
        stage_length(op.buffers[4]) < 2ull * f->m * f->n ||
        !stage_data(op.buffers[0]) || !stage_data(op.buffers[4]))
      die("invalid projection buffers");
    if (ids) {
      memcpy(stage_data(e->g.io_ids), ids, f->m * sizeof *ids);
      if (submit(e, i + 1, MG_GRAPH_PREFILL))
        die(e->g.error);
    }
    return op;
  }
  die("projection missing from graph");
}

static double bf16_value(uint16_t word) {
  union { uint32_t bits; float value; } v = {.bits = (uint32_t)word << 16};
  if (!isfinite(v.value))
    die("non-finite input or output");
  return v.value;
}

static json_t *compare_output(const uint16_t *base, const uint16_t *out, size_t count) {
  size_t changed = 0;
  double worst = 0, diff = 0, norm = 0;
  for (size_t i = 0; i < count; ++i) {
    double target = bf16_value(base[i]), d = bf16_value(out[i]) - target;
    worst = fmax(worst, fabs(d));
    diff += d * d;
    norm += target * target;
    changed += base[i] != out[i];
  }
  return json_pack("{s:b,s:I,s:f,s:o,s:o}", "exact", !changed, "different", (json_int_t)changed,
                   "max_abs", worst, "relative_rms", norm ? json_real(sqrt(diff / norm)) : json_null(),
                   "output_sha256", digest(out, count * 2));
}

static int ascending(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static double median(double *v, unsigned n) {
  qsort(v, n, sizeof *v, ascending);
  return (v[n / 2] + v[(n - 1) / 2]) / 2;
}

static json_t *measure(mg15_engine *e, const fixture *f, qd_op op, qd_op alt,
                       qd_affine_request request, unsigned runs) {
  int arms = request == QD_PROJECT_DEFAULT ? 1 : 2;
  const size_t nx = (size_t)f->m * f->k, ny = (size_t)f->m * f->n;
  uint16_t *in = stage_data(op.buffers[0]), *out = stage_data(op.buffers[4]);
  const uint16_t *reference = f->data + nx;
  for (size_t i = 0; i < nx; ++i)
    bf16_value(f->data[i]);
  memcpy(in, f->data, nx * 2);
  memcpy(alt.buffers, op.buffers, sizeof op.buffers);
  mg15_saved *saved = &e->saved[MG_GRAPH_SINGLE];
  for (int j = 0; j < arms; ++j) {
    e->ops[0] = j ? alt : op;
    if (prepare(e, &saved[j], 1))
      die(e->g.error);
  }

  double gpu[2][MAX_RUNS], wall[2][MAX_RUNS];
  json_t *result[2] = {0};
  // Synchronize each sample. Poison the shared output to catch missing writes.
  // Compile/warm both arms once, then alternate AB/BA. Never time comparisons.
  for (int r = -1; r < (int)runs; ++r) {
    for (int t = 0; t < arms; ++t) {
      int j = arms == 2 && r > 0 && r % 2 ? 1 - t : t;
      mg15_saved *v = &saved[j];
      memset(out, 0xff, ny * 2);
      double start = now();
      if (stage_run_saved(v->handle, v->plan) < 0)
        die("projection failed");
      double elapsed = now() - start, seconds = stage_gpu_seconds();
      if (r >= 0) {
        if (!(seconds > 0) || !isfinite(seconds))
          die("missing GPU timing");
        gpu[j][r] = seconds * 1e6;
        wall[j][r] = elapsed * 1e6;
      }
      if (memcmp(in, f->data, nx * 2) || (!j && memcmp(reference, out, ny * 2)))
        die("input or default output mismatch");
      json_t *stats = compare_output(reference, out, ny);
      if (!stats || (result[j] && !json_equal(stats, result[j])))
        die("inconsistent projection output");
      json_decref(result[j]);
      result[j] = stats;
    }
  }
  json_t *times = json_object();
  for (int j = 0; j < arms; ++j) {
    json_object_set_new(result[j], "kernel", json_string(j ? alt.kernel : op.kernel));
    json_object_set_new(result[j], "median_gpu_us", json_real(median(gpu[j], runs)));
    json_object_set_new(result[j], "median_wall_us", json_real(median(wall[j], runs)));
    json_object_set_new(times, j ? routes[request] : "default", result[j]);
  }
  return times;
}

int main(int argc, char **argv) {
  int check = (argc == 6 || argc == 7) && !strcmp(argv[1], "check");
  int capture = argc == 8 && !strcmp(argv[1], "capture");
  int replay = argc >= 5 && argc <= 7 && !strcmp(argv[1], "replay");
  if (!check && !capture && !replay)
    die("check MODEL IDS.json LAYER PROJECTION [ROUTE]\n"
        "  capture MODEL METALLIB IDS.json LAYER PROJECTION FIXTURE\n"
        "  replay MODEL METALLIB FIXTURE [RUNS [ROUTE]]\n"
        "  PROJECTION=q|k|v|o|down, ROUTE=default|rows|tile16|tile64");
  const char *model = argv[2], *lib = argv[3];
  unsigned runs = capture ? 1 : replay && argc >= 6 ? number(argv[5], MAX_RUNS) : 15;
  if (!runs)
    die("expected 1 to 101 runs");
  qd_affine_request request = QD_PROJECT_DEFAULT;
  if (argc == 7) {
    while (request < QD_PROJECT_SWIGLU && strcmp(argv[6], routes[request]))
      ++request;
    if (request == QD_PROJECT_SWIGLU)
      die("unknown route");
  }

  size_t size = 0;
  fixture *f = replay ? load_fixture(argv[4], &size) : NULL;
  char error[512] = "";
  mg15_config c;
  if (mg15_read_checkpoint(model, &c, error, sizeof error))
    die(error);
  uint32_t ids[MGDF_MAX_VERIFY], layer, which, m;
  if (replay) {
    layer = f->layer;
    which = f->which;
    m = f->m;
  } else {
    int at = check ? 3 : 4;
    m = read_ids(argv[at], ids, c.vocab);
    layer = number(argv[at + 1], MG15_MAX_LAYERS - 1);
    for (which = 0; which < MG15_PROJECTIONS; ++which)
      if (projections[which] && !strcmp(argv[at + 2], projections[which]))
        break;
  }
  if (!m || m > MGDF_MAX_VERIFY || layer >= c.layers || which >= MG15_PROJECTIONS ||
      !projections[which])
    die("invalid row count, layer or projection");
  mg15_projection p = mg15_layer_projection(&c, which);
  uint32_t k = p.columns, n = p.rows;
  qd_affine format = c.projection[layer][which];
  size_t nx = (size_t)m * k, ny = (size_t)m * n, bytes = sizeof *f + (nx + ny) * 2;
  qd_op alt = {0};
  if (bytes > MAX_BYTES || qd_affine_select(format, k, n, m, request, &alt))
    die("unsupported route, format or shape (expected MLX affine or packed GGUF)");
  json_t *report = json_pack("{s:s,s:i,s:s,s:i,s:i,s:i,s:i,s:i,s:i,s:s,s:s}",
                              "action", argv[1], "layer", (int)layer, "projection", p.name,
                              "m", (int)m, "k", (int)k, "n", (int)n, "format_code", format.bits,
                              "table", format.table, "group", format.group, "format",
                              format.bits >= QD_TYPE_GGML ? qg_type_name(format.bits - QD_TYPE_GGML)
                                                          : "mlx_affine",
                              "kernel", alt.kernel);
  if (!report)
    die("cannot prepare JSON report");
  if (replay) {
    if (size != bytes || k != f->k || n != f->n || !qd_affine_equal(format, f->format))
      die("fixture size, shape or format mismatch");
  } else {
    f = calloc(1, bytes);
    if (!f)
      die("out of memory");
    f->version = 1;
    f->which = which;
    f->layer = layer;
    f->m = m;
    f->k = k;
    f->n = n;
    f->format = format;
    qp_sha256(ids, m * sizeof *ids, f->ids);
  }
  json_object_set_new(report, "ids_sha256", hex(f->ids));
  if (!check) {
    qd_engine_options opts = {.capacity = MGDF_MAX_VERIFY, .chunk = MGDF_MAX_VERIFY,
                              .copy_gram = 8, .copy_limit = QD_ENGINE_COPY_LIMIT, .batch_verify = 1};
    qd_adapter *a = mg15_open(model, lib, &opts, error, sizeof error);
    if (!a)
      die(error);
    mg15_engine *e = (mg15_engine *)a;
    mg15_matrix w = *mg15_layer_matrix(&e->g.layers[layer], which);
    if (!qd_affine_equal(format, w.format))
      die("projection format changed");
    check_weights(e, w, model, f, capture);
    build_id build = identify(lib);
    qd_op op = projection(e, f, w, capture ? ids : NULL);
    if (capture) {
      f->capture = build;
      memcpy(f->data, stage_data(op.buffers[0]), nx * 2);
      memcpy(f->data + nx, stage_data(op.buffers[4]), ny * 2);
    }
    int thermal = stage_thermal();
    json_t *times = measure(e, f, op, alt, request, runs);
    if (capture)
      save_fixture(argv[7], f, bytes);
    json_t *extra = json_pack("{s:o,s:o,s:o,s:o,s:o,s:o,s:o,s:i,s:s,s:i,s:i,s:o}",
                              "fixture_sha256", hex(f->checksum), "model_namespace", hex(f->model),
                              "weights_sha256", hex(f->weights), "input_sha256", digest(f->data, nx * 2),
                              "reference_sha256", digest(f->data + nx, ny * 2),
                              "capture_build", build_json(&f->capture), "build", build_json(&build),
                              "runs", (int)runs, "gpu", stage_architecture(),
                              "thermal_before", thermal, "thermal_after", stage_thermal(), "results", times);
    if (!extra || json_object_update(report, extra))
      die("cannot assemble report");
    json_decref(extra);
    mg15_close(a);
  }
  if (json_dumpf(report, stdout, JSON_COMPACT | JSON_SORT_KEYS) || putchar('\n') == EOF ||
      fflush(stdout))
    die("cannot write JSON report");
  json_decref(report);
  free(f);
  return 0;
}
