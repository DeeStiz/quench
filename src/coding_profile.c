// A calibration stores measurements and the identity of a plan, never a
// command to run. Reconstruct the launch from the same bounded options that
// produced the trial, and check memory again with today's other applications.
#include "coding_profile.h"

#include "cli.h"
#include "model_dirs.h"
#include "model_plan.h"
#include "park_store.h"
#include "program_path.h"
#include "provider_policy.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  qd_hardware hw, available;
  char server[PATH_MAX], library[PATH_MAX];
  char engine[65], shaders[65];
} machine;

typedef struct {
  char model[PATH_MAX], draft[PATH_MAX], capacity[16], rows[16];
  int automatic;
  qd_memory_plan memory;
} choice;

static void hex(const uint8_t hash[32], char out[65]) {
  for (int i = 0; i < 32; ++i)
    snprintf(out + 2 * i, 3, "%02x", hash[i]);
}

static int digest(const char *path, char out[65]) {
  struct stat st;
  if (stat(path, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > 256 * 1024 * 1024)
    return -1;
  FILE *f = fopen(path, "rb");
  if (!f)
    return -1;
  size_t size = (size_t)st.st_size;
  void *data = malloc(size);
  int ok = data && fread(data, 1, size, f) == size;
  fclose(f);
  if (ok) {
    uint8_t hash[32];
    qp_sha256(data, size, hash);
    hex(hash, out);
  }
  free(data);
  return ok ? 0 : -1;
}

// The engine can fall back to any peer after qualifying its Metal tiles.
static int shader_digest(const char *library, char out[65]) {
  char all[4][65] = {0};
  const char *peers[] = {"stages-portable.metallib", "stages-mma.metallib",
                         "stages-linear.metallib"};
  if (digest(library, all[0]))
    return -1;
  for (int i = 0; i < 3; ++i) {
    char path[PATH_MAX];
    if (qd_beside(library, peers[i], path, sizeof path))
      return -1;
    if (access(path, F_OK) ? errno != ENOENT : digest(path, all[i + 1]))
      return -1;
  }
  uint8_t hash[32];
  qp_sha256(all, sizeof all, hash);
  hex(hash, out);
  return 0;
}

static int probe(machine *m) {
  // Experimental routes and file-backed cost curves are outside these trials.
  const char *options[] = {"QUENCH_LOOP_DEPTH", "QUENCH_DRAFT_COSTS", "QUENCH_COPY_COST",
                           "QUENCH_GEMMA4_DECODE", "QUENCH_QWEN35_DECODE", "QUENCH_QWEN35_PREFILL",
                           "QUENCH_QWEN4_VERIFY", "QUENCH_DFLASH_SLOPE", "QUENCH_ROUTER_POLICY",
                           "QUENCH_HEAD_RMS", "QUENCH_PROJECT_SIMDS", "QUENCH_PICKED_PARTS",
                           "QUENCH_GROWING_KV", "QUENCH_FUSE_KV"};
  for (size_t i = 0; i < sizeof options / sizeof *options; ++i)
    if (getenv(options[i])) {
      fprintf(stderr, "Unset %s to use calibrated plans.\n", options[i]);
      return -1;
    }
  if (cli_memory_budget(&m->hw, &m->available) || m->hw.simulated ||
      qd_beside_program("quench-server", m->server, sizeof m->server) ||
      qd_beside_program("stages.metallib", m->library, sizeof m->library) ||
      access(m->server, X_OK) || digest(m->server, m->engine) || shader_digest(m->library, m->shaders))
    return -1;
  return 0;
}

int qd_coding_flags(qd_arch arch, const char **args, int n) {
  if (qd_provider_policy_for_arch(arch)->supports_early_mark)
    args[n++] = "--early-prefix-mark";
  if (arch == QD_ARCH_MUSE_GLIMMER)
    args[n++] = "--defer-opencode-background";
  return n;
}

static void command(const machine *m, const choice *c, const char *port, const char **args) {
  int n = 0;
  args[n++] = m->server;
  args[n++] = c->model;
  args[n++] = "--metallib";
  args[n++] = m->library;
  args[n++] = "--capacity";
  args[n++] = c->capacity;
  args[n++] = "--kv-cache";
  args[n++] = "bf16";
  args[n++] = "--prefill";
  args[n++] = "bf16";
  args[n++] = "--no-autotune";
  args[n++] = "--explain";
  if (*c->draft) {
    args[n++] = "--dflash";
    args[n++] = c->draft;
    if (*c->rows) {
      args[n++] = "--dflash-max-rows";
      args[n++] = c->rows;
    }
  }
  if (c->automatic) {
    args[n++] = "--reasoning-budget";
    args[n++] = "coding";
  }
  n = qd_coding_flags(c->memory.arch, args, n);
  if (port) {
    args[n++] = "--port";
    args[n++] = port;
  }
  args[n] = NULL;
}

// The parking key covers top-level regular files. Include nested model
// dependencies too, without walking arbitrary caches or following a full tree.
static int plan_key(const machine *m, const choice *c, const char *reasoning, char key[65]) {
  const char *dirs[] = {"companions", "loop", "loopres_adapter"};
  uint8_t hashes[1 + sizeof dirs / sizeof *dirs][32] = {0}, hash[32];
  char scope[64];
  snprintf(scope, sizeof scope, "coding-v1/%s/%s", reasoning, c->rows);
  if (qp_model_namespace_hash(scope, "bf16", 1, c->model, c->draft, m->library,
                              c->memory.capacity, c->memory.chunk, hashes[0]))
    return -1;
  for (size_t i = 0; i < sizeof dirs / sizeof *dirs; ++i) {
    char path[PATH_MAX];
    struct stat st;
    if (snprintf(path, sizeof path, "%s/%s", c->model, dirs[i]) >= (int)sizeof path)
      return -1;
    if (stat(path, &st)) {
      if (errno == ENOENT)
        continue;
      return -1;
    }
    if (S_ISDIR(st.st_mode) &&
        qp_model_namespace_hash(scope, "bf16", 1, path, NULL, m->library,
                                c->memory.capacity, c->memory.chunk, hashes[i + 1]))
      return -1;
  }
  qp_sha256(hashes, sizeof hashes, hash);
  hex(hash, key);
  return 0;
}

static int prepare(const machine *m, choice *c, const char *model, uint32_t capacity,
                   const char *reasoning, const char *draft, uint32_t rows, int explain, json_t **out) {
  if (!realpath(model, c->model) || (*draft && !realpath(draft, c->draft)))
    return 1;
  c->automatic = !strcmp(reasoning, "auto");
  if ((!c->automatic && strcmp(reasoning, "unlimited")) || (rows && !*draft))
    return 2;
  snprintf(c->capacity, sizeof c->capacity, "%u", capacity);
  if (rows)
    snprintf(c->rows, sizeof c->rows, "%u", rows);
  qd_plan_options o = {.capacity = capacity, .mtp_depth = -1, .hardware = &m->hw,
                       .kv_nvfp4 = QD_KV_BF16, .dflash_dir = *draft ? c->draft : NULL};
  char error[512];
  qd_plan_context *plan = qd_plan_open(c->model, error, sizeof error);
  if (!plan) {
    if (explain)
      fprintf(stderr, "%s\n", error);
    return 1;
  }
  int failed = qd_plan_eval(plan, &o, &c->memory, error, sizeof error);
  if (failed || c->memory.capacity != capacity || qd_plan_fit(&c->memory, &m->available) != QD_FIT_YES) {
    if (explain) {
      if (failed)
        fprintf(stderr, "%s\n", error);
      else
        cli_print_memory(stderr, &c->memory, &m->available);
      if (!failed || capacity > qd_plan_position_limit(plan, NULL))
        cli_fit_advice(plan, o, &m->available);
    }
    qd_plan_close(plan);
    return 1;
  }
  qd_plan_close(plan);
  const qd_model_family *family = qd_family(c->memory.arch);
  if (rows && (!family || rows < family->dflash_min_rows || rows > family->dflash_max_rows))
    return 2;

  char key[65];
  if (plan_key(m, c, reasoning, key))
    return 1;
  *out = json_pack("{s:s,s:s,s:s,s:i,s:i,s:s,s:s,s:s,s:s,s:I,s:i,s:s,s:s}",
                   "model", c->model, "draft", c->draft, "reasoning", reasoning,
                   "capacity", (int)capacity, "rows", (int)rows, "suite", QD_REPAIR_SUITE,
                   "engine", m->engine, "shaders", m->shaders, "gpu", m->hw.gpu,
                   "memory", (json_int_t)m->hw.memory, "family", (int)m->hw.apple_family,
                   "key", key, "drafts", c->memory.drafts);
  return *out ? 0 : 1;
}

int qd_coding_calibration(const char *model, uint32_t capacity, const char *reasoning,
                          const char *draft, uint32_t rows) {
  machine m;
  choice c = {0};
  char dir[PATH_MAX], aux[PATH_MAX] = "";
  if (cli_find_model(model, dir, sizeof dir) || (draft && cli_find_model(draft, aux, sizeof aux)))
    return 1;
  json_t *plan = NULL;
  int rc = probe(&m) ? 1 : prepare(&m, &c, dir, capacity, reasoning, aux, rows, 1, &plan);
  if (rc) {
    fputs("Cannot calibrate this plan. Check the build, draft, row limit and memory headroom.\n", stderr);
    return rc;
  }
  const char *args[24];
  command(&m, &c, NULL, args);
  json_t *argv = json_array();
  for (int i = 0; args[i]; ++i)
    if (json_array_append_new(argv, json_string(args[i])))
      rc = 1;
  json_t *result = json_pack("{s:o,s:o}", "plan", plan, "argv", argv);
  if (rc || json_dumpf(result, stdout, JSON_COMPACT) || putchar('\n') == EOF)
    rc = 1;
  json_decref(result);
  return rc;
}

static json_t *read_profiles(void) {
  const char *path = getenv("QUENCH_CODING_PROFILES");
  char file[PATH_MAX];
  if (!path || !*path) {
    const char *home = getenv("HOME");
    if (!home || !*home || snprintf(file, sizeof file, "%s/.quench/coding.json", home) >= (int)sizeof file)
      return NULL;
    path = file;
  }
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0)
    return NULL;
  struct stat st;
  json_t *root = NULL;
  if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size <= 2 * 1024 * 1024 &&
      st.st_uid == geteuid() && !(st.st_mode & 022))
    root = json_loadfd(fd, JSON_REJECT_DUPLICATES, NULL);
  close(fd);
  json_t *profiles = json_object_get(root, "profiles");
  if (json_integer_value(json_object_get(root, "version")) != 1 || json_array_size(profiles) > 128)
    profiles = NULL;
  json_incref(profiles);
  json_decref(root);
  return profiles;
}

// What differs between a calibrated plan and the same plan made today, or NULL
// when it could not be made.
static void explain_stale(const char *model, const json_t *was, const json_t *now) {
  static const struct {
    const char *key, *what;
  } parts[] = {{"engine", "quench-server"}, {"shaders", "the shaders"}, {"suite", "the repair tasks"},
               {"gpu", "the GPU"}, {"memory", "the memory size"}};
  char name[PATH_MAX];
  qd_model_name(model, name, sizeof name);
  fprintf(stderr, "The calibrated plan for %s no longer applies. ", name);
  int n = 0;
  for (size_t i = 0; now && i < sizeof parts / sizeof *parts; ++i)
    if (!json_equal(json_object_get(was, parts[i].key), json_object_get(now, parts[i].key)))
      fprintf(stderr, "%s%s", n++ ? ", " : "Changed since: ", parts[i].what);
  // The key also covers the shader file, so it says something only on its own.
  fputs(n ? ".\n" : now ? "Its model, draft or macOS changed.\n"
                        : "Its files are gone or it no longer fits.\n", stderr);
}

int qd_coding_select(uint32_t capacity, int recommend, int serve, const char *port) {
  json_t *profiles = read_profiles(), *entry;
  machine m;
  choice best = {0};
  double score = 0, stale_score = 0;
  json_t *stale = NULL, *stale_now = NULL;
  json_int_t peak = 0, tokens = 0;
  if (json_array_size(profiles) && !probe(&m)) {
    size_t i;
    json_array_foreach(profiles, i, entry) {
      const char *model, *draft, *reasoning;
      json_int_t cap, rows, trials, successes, bytes, count;
      double seconds;
      json_t *record, *fresh = NULL;
      if (json_unpack(entry, "{s:o,s:F,s:I,s:I,s:I,s:I,!}", "plan", &record,
                      "seconds_per_success", &seconds, "trials", &trials, "successes", &successes,
                      "peak_bytes", &bytes, "output_tokens", &count) ||
          trials != 2 || successes != 8 || !isfinite(seconds) || seconds <= 0 ||
          (score && seconds >= score) || bytes <= 0 || count <= 0 ||
          json_unpack(record, "{s:s,s:s,s:s,s:I,s:I}", "model", &model, "draft", &draft,
                      "reasoning", &reasoning, "capacity", &cap, "rows", &rows) ||
          *model != '/' || (*draft && *draft != '/') || rows < 0 || rows > UINT32_MAX ||
          cap < 4096 || cap >= UINT32_MAX || (capacity && cap != capacity))
        continue;
      choice c = {0};
      int failed = prepare(&m, &c, model, (uint32_t)cap, reasoning, draft, (uint32_t)rows, 0, &fresh);
      if (failed > 1)
        continue; // not a plan this build could have written
      if (!failed && json_equal(record, fresh)) {
        best = c;
        score = seconds;
        peak = bytes;
        tokens = count;
      } else if (!stale_score || seconds < stale_score) {
        stale_score = seconds;
        stale = record;
        json_decref(stale_now);
        stale_now = json_incref(fresh);
      }
      json_decref(fresh);
    }
  }
  if (!score) {
    if (stale)
      explain_stale(json_string_value(json_object_get(stale, "model")), stale, stale_now);
    else
      fputs("No calibrated coding plan for this Mac.\n", stderr);
  }
  json_decref(stale_now);
  json_decref(profiles);
  if (!score)
    return -1;
  const char *args[24];
  command(&m, &best, port, args);
  fprintf(recommend ? stdout : stderr,
          "%s at %s positions, BF16 KV, %s drafts, %s reasoning, %.2f GiB planned.\n"
          "8/8 repairs, %.3f s/success, %lld output tokens, %.2f GiB peak.\n",
          best.model, best.capacity, best.memory.drafts, best.automatic ? "auto" : "native",
          (double)best.memory.total / (1ull << 30), score, (long long)tokens, (double)peak / (1ull << 30));
  cli_print_memory(recommend ? stdout : stderr, &best.memory, &m.available);
  if (!serve) {
    cli_print_command(stdout, args);
    return 0;
  }
  execv(m.server, (char *const *)(uintptr_t)args);
  fprintf(stderr, "cannot start %s: %s\n", m.server, strerror(errno));
  return 1;
}
