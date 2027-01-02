// Opt-in wall times for greedy block drafts. The engine only reads these.
// The standalone benches write one private JSON file per measured setup.
#ifndef QUENCH_DRAFT_COSTS_H
#define QUENCH_DRAFT_COSTS_H

#include "engine.h"
#include "park_store.h"
#include "stage_device.h"
#include "verify_width.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  const char *family, *target, *draft, *metallib;
  uint32_t cap, settings;
} qd_cost_model;

enum { QD_COST_KEY = 192 };

// stage_live_tile_identity covers GPU, OS, library contents and actual routes.
// Pin the target and assistant just like a local disk prefix. Keep position
// as provenance: this is one measured curve, not a context-length model.
static inline int qd_cost_key(qd_cost_model model, char key[QD_COST_KEY]) {
  char tiles[96];
  uint8_t ns[32];
  if (model.cap < 2 || model.cap > QD_COST_ROWS || !model.metallib || !model.draft ||
      stage_live_tile_identity(model.metallib, tiles, sizeof tiles) ||
      qp_model_namespace_hash(model.family, "bf16", 1, model.target, model.draft, model.metallib,
                              model.cap, model.settings, ns))
    return -1;
  for (size_t i = 0; i < sizeof ns; ++i)
    snprintf(key + 2 * i, 3, "%02x", ns[i]);
  snprintf(key + 64, QD_COST_KEY - 64, "-%s", tiles);
  return 0;
}

static inline int qd_cost_parse(const char *data, size_t size, const char *key, uint32_t cap,
                                qd_draft_costs *out) {
  json_t *root = json_loadb(data, size, JSON_REJECT_DUPLICATES, NULL), *ms;
  const char *identity;
  json_int_t version, rows, position;
  int ok = root && !json_unpack(root, "{s:I,s:s,s:I,s:I,s:o,!}", "version", &version,
                                "key", &identity, "cap", &rows, "position", &position, "ms", &ms) &&
           version == 1 && !strcmp(key, identity) && rows == cap && cap >= 2 && cap <= QD_COST_ROWS &&
           position >= 0 && position <= QD_ENGINE_MAX_CAPACITY - cap &&
           json_array_size(ms) == cap + 1u;
  qd_draft_costs costs = {.cap = cap};
  for (uint32_t i = 0; ok && i <= cap; ++i)
    costs.ms[i] = json_number_value(json_array_get(ms, i));
  json_decref(root);
  if (!ok || !qd_cost_valid(&costs))
    return -1;
  *out = costs;
  return 0;
}

static inline int qd_load_draft_costs(qd_cost_model model, qd_draft_costs *out) {
  const char *path = getenv("QUENCH_DRAFT_COSTS");
  if (!path || !*path)
    return 0;
  char data[4096], key[QD_COST_KEY];
  if (qd_cost_key(model, key))
    return -1;
  int fd = open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0)
    return -1;
  struct stat st;
  int ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
           st.st_size < (off_t)sizeof data && read(fd, data, sizeof data) == st.st_size;
  close(fd);
  return ok ? qd_cost_parse(data, (size_t)st.st_size, key, model.cap, out) : -1;
}

static inline int qd_tuning_cache_dir(char *dir, size_t size, int create) {
  const char *home = getenv("HOME");
  const char *disabled = getenv("QUENCH_NO_PIPELINE_CACHE");
  if (!home || home[0] != '/' || (disabled && *disabled && strcmp(disabled, "0")))
    return -1;
  char base[1024];
  int n = snprintf(base, sizeof base, "%s/.quench", home);
  if (n <= 0 || (size_t)n >= sizeof base)
    return -1;
  n = snprintf(dir, size, "%s/tuning", base);
  if (n <= 0 || (size_t)n >= size)
    return -1;
  if (create) {
    if (mkdir(base, 0700) && errno != EEXIST)
      return -1;
    if (mkdir(dir, 0700) && errno != EEXIST)
      return -1;
  }
  return 0;
}

static inline int qd_draft_costs_cache_path(qd_cost_model model, uint32_t gpu_cores, int create,
                                            char *path, size_t size, char key[QD_COST_KEY]) {
  char dir[1024];
  if (qd_tuning_cache_dir(dir, sizeof dir, create) || qd_cost_key(model, key))
    return -1;
  int n = snprintf(path, size, "%s/draft-costs-v1-%s-%s-c%u.json", dir, model.family, key,
                   gpu_cores);
  return n > 0 && (size_t)n < size ? 0 : -1;
}

// Returns 1 on valid cache hit, 0 on cache miss or invalid cache.
static inline int qd_read_cached_draft_costs(qd_cost_model model, uint32_t gpu_cores,
                                             qd_draft_costs *out) {
  char path[1536], data[4096], key[QD_COST_KEY];
  if (qd_draft_costs_cache_path(model, gpu_cores, 0, path, sizeof path, key))
    return 0;
  int fd = open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0)
    return 0;
  struct stat st;
  int ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
           st.st_size < (off_t)sizeof data && read(fd, data, sizeof data) == st.st_size;
  close(fd);
  return ok && !qd_cost_parse(data, (size_t)st.st_size, key, model.cap, out);
}

static inline int qd_write_draft_costs_file(const char *path, const char *key, qd_cost_model model,
                                            uint32_t position, const qd_draft_costs *costs,
                                            int replace) {
  char tmp[2048];
  int n = snprintf(tmp, sizeof tmp, "%s.XXXXXX", path);
  if (n <= 0 || (size_t)n >= sizeof tmp || model.cap != costs->cap || !qd_cost_valid(costs))
    return -1;
  json_t *ms = json_array();
  for (uint32_t i = 0; i <= costs->cap; ++i)
    if (json_array_append_new(ms, json_real(costs->ms[i]))) {
      json_decref(ms);
      return -1;
    }
  json_t *record = json_pack("{s:i,s:s,s:i,s:i,s:o}", "version", 1, "key", key, "cap",
                             (int)model.cap, "position", (int)position, "ms", ms);
  if (!record)
    return -1;
  int fd = mkstemp(tmp);
  int ok = fd >= 0 && !json_dumpfd(record, fd, JSON_COMPACT) && !fsync(fd);
  json_decref(record);
  if (fd < 0)
    return -1;
  if (close(fd) || !ok || (replace ? rename(tmp, path) : link(tmp, path)))
    ok = 0;
  if (!replace || !ok)
    unlink(tmp);
  return ok ? 0 : -1;
}

static inline int qd_write_cached_draft_costs(qd_cost_model model, uint32_t gpu_cores,
                                              uint32_t position, const qd_draft_costs *costs) {
  char path[1536], key[QD_COST_KEY];
  if (qd_draft_costs_cache_path(model, gpu_cores, 1, path, sizeof path, key))
    return -1;
  return qd_write_draft_costs_file(path, key, model, position, costs, 1);
}

#if defined(Q35_DRAFT_BENCH) || defined(LFM3_CALIBRATE)
// Both benchmarks accept POSITION --save-costs FILE [CAP]. Record only on
// fresh timings. Never remeasure or overwrite a file selected for inference.
static inline int qd_cost_args(int argc, char **argv, uint32_t *position, uint32_t *cap) {
  const char *path = getenv("QUENCH_DRAFT_COSTS");
  if ((argc != 7 && argc != 8) || !*argv[6] || (path && *path) ||
      !*argv[4] || strspn(argv[4], "0123456789") != strlen(argv[4]))
    return -1;
  unsigned long at = strtoul(argv[4], NULL, 10);
  if (at > QD_ENGINE_MAX_CAPACITY - 64u)
    return -1;
  *position = (uint32_t)at;
  if (argc == 8) {
    unsigned long rows = strtoul(argv[7], NULL, 10);
    if (strspn(argv[7], "0123456789") != strlen(argv[7]) || rows < 2 || rows > *cap)
      return -1;
    *cap = (uint32_t)rows;
  }
  return 0;
}

static inline int qd_save_draft_costs(const char *path, qd_cost_model model, uint32_t position,
                                     const qd_draft_costs *costs) {
  char key[QD_COST_KEY];
  if (qd_cost_key(model, key))
    return -1;
  return qd_write_draft_costs_file(path, key, model, position, costs, 0);
}
#endif
#endif
