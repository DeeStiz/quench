// A new engine has different buffers. Verify all rings, admission and
// invalidation using synthetic prompt IDs in a fresh private directory.
#include "../src/muse_glimmer_draft.h"
#include "../src/muse_glimmer_park.h"

#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { CAP = 600, N = 512, RING = 63, D = RING + MGDF_BLOCK, COUNT = 14 };
static uint16_t kv[COUNT][D * MGDF_KV];
static uint32_t history[CAP], ids[CAP];
static mg15_graph g;
static mg15_draft draft;

static void *data(unsigned h) {
  assert(h < COUNT);
  return kv[h];
}

static int copy(unsigned h, void *host, size_t bytes, int to_buffer) {
  memcpy(to_buffer ? data(h) : host, to_buffer ? host : data(h), bytes);
  return 0;
}

static void contents(int write) {
  for (unsigned h = 0; h < COUNT; h++) {
    unsigned len = h < 2 ? N : h < 4 ? RING : D * MGDF_KV;
    for (unsigned j = 0; j < len; j++) {
      uint16_t val = (uint16_t)(41u * h + j);
      if (write)
        kv[h][j] = val;
      else
        assert(kv[h][j] == val);
    }
  }
}

static void append(const char *path) {
  FILE *f = fopen(path, "ab");
  assert(f && fputs("test", f) >= 0 && !fclose(f));
}

static void change_file(const char *path, const char *model, const char *library,
                        const uint8_t key[32]) {
  uint8_t changed[32];
  append(path);
  assert(!mg15_prefix_key(model, NULL, library, 0, CAP, 256, changed));
  assert(memcmp(key, changed, 32));
  assert(!unlink(path));
}

// A saved conversation must not meet an engine that would have read it otherwise.
static void chat_keys(const char *model, const char *library) {
  const struct {
    const char *assistant;
    int int8_prefill;
    uint32_t slots, chunk;
  } engine[] = {{NULL, 0, RING, 256}, {model, 0, RING, 256}, {NULL, 1, RING, 256},
                {NULL, 0, RING + 1, 256}, {NULL, 0, RING, 128}};
  enum { KEYS = sizeof engine / sizeof *engine };
  uint8_t key[KEYS + 1][32], again[32];
  // Nor may it meet a prompt prefix, even when the numbers are the same.
  assert(!mg15_prefix_key(model, NULL, library, 0, RING, 256, key[KEYS]));
  for (unsigned i = 0; i < KEYS; i++)
    assert(!mg15_chat_key(model, engine[i].assistant, library, engine[i].int8_prefill,
                          engine[i].slots, engine[i].chunk, key[i]));
  for (unsigned i = 0; i <= KEYS; i++)
    for (unsigned j = 0; j < i; j++)
      assert(memcmp(key[i], key[j], 32));
  assert(!mg15_chat_key(model, NULL, library, 0, RING, 256, again));
  assert(!memcmp(again, key[0], 32));
  append(library); // another build
  assert(!mg15_chat_key(model, NULL, library, 0, RING, 256, again));
  assert(memcmp(again, key[0], 32));
}

int main(void) {
  char dir[] = "build/glimmer-cache-XXXXXX";
  assert(mkdtemp(dir));
  char root[4096], path[4096], file[4096], error[256];
  assert(realpath(dir, root));
  assert(snprintf(path, sizeof path, "%s/glimmer-v1", root) < (int)sizeof path);
  mg15_prefix d = {0}, other = {0};
  assert(mg15_prefix_open(&d, dir, 1u << 24, error, sizeof error));
  assert(!chmod(root, 0755));
  assert(mg15_prefix_open(&d, root, 1u << 24, error, sizeof error));
  assert(!chmod(root, 0700));
  assert(!symlink(".", path));
  assert(mg15_prefix_open(&d, root, 1u << 24, error, sizeof error));
  assert(!unlink(path));

  // The cache key includes the assistant, shader library, chunk, capacity
  // and every model file, independently of directory listing order.
  char model[256], library[256];
  snprintf(model, sizeof model, "%s/model", dir);
  snprintf(library, sizeof library, "%s/stages", dir);
  assert(!mkdir(model, 0700));
  append(library);
  snprintf(file, sizeof file, "%s/config.json", model);
  append(file);
  assert(!mg15_prefix_key(model, NULL, library, 0, CAP, 256, d.key));
  uint8_t tmp[32];
  assert(!mg15_prefix_key(model, NULL, library, 0, CAP, 256, tmp));
  assert(!memcmp(tmp, d.key, 32));
  assert(!mg15_prefix_key(model, model, library, 0, CAP, 256, tmp));
  assert(memcmp(tmp, d.key, 32));
  assert(!mg15_prefix_key(model, NULL, library, 1, CAP, 256, tmp));
  assert(memcmp(tmp, d.key, 32));
  assert(!mg15_prefix_key(model, NULL, library, 0, CAP, 128, tmp));
  assert(memcmp(tmp, d.key, 32));
  assert(!mg15_prefix_key(model, NULL, library, 0, CAP + 1, 256, tmp));
  assert(memcmp(tmp, d.key, 32));
  snprintf(file, sizeof file, "%s/shard", model);
  change_file(file, model, library, d.key);
  append(library);
  assert(!mg15_prefix_key(model, NULL, library, 0, CAP, 256, tmp));
  assert(memcmp(tmp, d.key, 32));
  chat_keys(model, library);
  snprintf(file, sizeof file, "%s/config.json", model);
  assert(!unlink(file) && !rmdir(model) && !unlink(library));

  g.capacity = CAP;
  g.cfg.layers = 2;
  g.cfg.head_dim = g.cfg.kv_heads = 1;
  g.cfg.sliding_window = 32;
  g.cfg.is_sliding[1] = 1;
  g.layers[0] = (mg15_layer_handles){.kc = 0, .vc = 1, .slots = CAP};
  g.layers[1] = (mg15_layer_handles){.kc = 2, .vc = 3, .slots = RING};
  g.draft = &draft;
  draft.slots = D;
  for (unsigned i = 0; i < MGDF_LAYERS; ++i)
    draft.layer[i] = (mgdf_layer){.kc = 4 + 2 * i, .vc = 5 + 2 * i};
  for (unsigned i = 0; i < CAP; i++)
    ids[i] = history[i] = i + 1;
  contents(1);
  mg15_state s = {.history = history, .valid = N, .written = N};
  const unsigned budget = 1u << 24;
  assert(!mg15_prefix_open(&d, root, budget, error, sizeof error));
  assert(mg15_prefix_open(&other, root, budget, error, sizeof error));
  mg15_park *p = mg15_park_open(&g, copy, 3, budget);
  assert(p);
  mg15_park_mark(p, &s, 0, &d);
  qp_stats stats;
  qp_store_stats(d.store, &stats);
  assert(stats.entries == 1 && stats.bytes <= budget);
  mg15_park_close(p);
  mg15_prefix_close(&d);
  memset(history, 0, sizeof history);
  memset(kv, 0, sizeof kv);
  s = (mg15_state){.history = history};
  assert(!mg15_prefix_open(&d, root, budget, error, sizeof error));

  p = mg15_park_open(&g, copy, 3, 1024);
  assert(p && !mg15_park_resume(p, &d, &s, ids, N, 256));
  mg15_park_close(p);
  p = mg15_park_open(&g, copy, 3, budget);
  assert(p && !mg15_park_resume(p, &d, &s, ids, N, 384));
  assert(!mg15_park_resume(p, &d, &s, ids, N - 1, 256));
  d.key[0] ^= 1;
  assert(!mg15_park_resume(p, &d, &s, ids, N, 256));
  d.key[0] ^= 1;
  ids[N - 1]++;
  assert(!mg15_park_resume(p, &d, &s, ids, N, 256));
  ids[N - 1]--;
  mg15_park_pressure(p, 1);
  assert(!mg15_park_resume(p, &d, &s, ids, N, 256));
  mg15_park_pressure(p, 0);
  assert(!s.valid && !kv[3][34] && !history[0]);
  assert(mg15_park_resume(p, &d, &s, ids, N, 256) == N);
  assert(s.valid == N && s.written == N && !s.saved_count);
  assert(mg15_park_count(p) == 1 && mg15_park_bytes(p) < budget);
  assert(!memcmp(ids, s.history, N * sizeof(uint32_t)));
  contents(0);
  // The disk load also reestablishes a rewindable host checkpoint.
  s.valid = s.written = 0;
  ids[N - 8]++;
  mg15_match branch = mg15_park_select(p, &g, &s, ids, CAP);
  assert(branch.parked && branch.reused == N - 8);
  ids[N - 8]--;
  contents(0);

  // Corrupt the disposable record. A failed read must leave live state alone.
  DIR *files = opendir(path);
  assert(files);
  int found = 0;
  struct dirent *entry;
  while ((entry = readdir(files))) {
    if (!strstr(entry->d_name, ".qpk"))
      continue;
    assert(++found == 1);
    int fd = openat(dirfd(files), entry->d_name, O_WRONLY);
    assert(fd >= 0 && lseek(fd, -1, SEEK_END) >= 0);
    unsigned char last = ((unsigned char *)kv[COUNT - 1])[sizeof kv[0] - 1] ^ 1u;
    assert(write(fd, &last, 1) == 1 && !close(fd));
  }
  assert(found && !closedir(files));
  s.valid = 4;
  kv[6][6] = 1111;
  assert(!mg15_park_resume(p, &d, &s, ids, N, 256));
  assert(s.valid == 4 && kv[6][6] == 1111);
  mg15_park_close(p);
  mg15_prefix_close(&d);
  assert(!rmdir(path) && !rmdir(root));
  puts("Glimmer private prefix, restart, ring and invalidation checks passed");
}
