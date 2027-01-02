// Pure CPU unit test for modular Gemma 4 host-RAM conversation parking.
#include "../src/gemma4_park.h"
#include "../src/park_shed.h"

#include <assert.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void rm_store(const char *root, const char *sub) {
  char path[512];
  snprintf(path, sizeof path, "%s/%s", root, sub);
  DIR *d = opendir(path);
  if (d) {
    struct dirent *e;
    while ((e = readdir(d))) {
      if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
        continue;
      char fp[768];
      snprintf(fp, sizeof fp, "%s/%s", path, e->d_name);
      unlink(fp);
    }
    closedir(d);
    rmdir(path);
  }
  rmdir(root);
}

static uint8_t *mock_bufs[16];
static void *mock_data(unsigned h) { return mock_bufs[h]; }

// shared: add two layers that read the caches of the first two, as the last
// layers of E2B and E4B do. Parking then holds the same bytes.
static void check(uint32_t shared) {
  // Small synthetic Gemma 4 config: 2 layers (1 sliding window=16, 1 global)
  gemma4_config cfg = {
      .layers = 2 + shared,
      .shared = shared,
      .vocab = 32,
      .window = 16,
      .kv_heads = 2,
      .head_dim = 4,
      .global_kv_heads = 1,
      .global_head_dim = 8,
      .layer_is_full = {0, 1, 0, 1},
  };
  // Sliding ring slots = 16 + 16 - 1 = 31, global cap = 128
  gemma4_roles roles = {0};
  roles.layers[0].slots = 31;
  roles.layers[0].kc = 0;
  roles.layers[0].vc = 1;
  roles.layers[1].slots = 128;
  roles.layers[1].kc = 2;
  roles.layers[1].vc = 3;
  for (uint32_t i = 2; i < cfg.layers; ++i)
    roles.layers[i] = roles.layers[i - 2];
  // 45 positions: 45 full rows and the last 16 sliding ones, keys and values.
  assert(gemma4_park_turn_bytes(&cfg, 45, 29) == 2 * 16 * (45 + 16));

  size_t loc_row = 2 * 4 * 2; // 16 bytes
  size_t glb_row = 1 * 8 * 2; // 16 bytes
  mock_bufs[0] = calloc(31, loc_row);
  mock_bufs[1] = calloc(31, loc_row);
  mock_bufs[2] = calloc(128, glb_row);
  mock_bufs[3] = calloc(128, glb_row);

  // Fill conversation A (length 45, prompt_end=38, 7 generated thought+reply,
  // ring wraps past 31!)
  uint32_t hist_a[128], hist_b[128], hist_cur[128];
  uint16_t logits_a[32], logits_cur[32];
  for (uint32_t t = 0; t < 45; ++t) {
    hist_a[t] = 100 + t;
    memset(mock_bufs[0] + (t % 31) * loc_row, (int)(t + 1), loc_row);
    memset(mock_bufs[1] + (t % 31) * loc_row, (int)(t + 61), loc_row);
    memset(mock_bufs[2] + t * glb_row, (int)(t + 101), glb_row);
    memset(mock_bufs[3] + t * glb_row, (int)(t + 161), glb_row);
  }
  for (uint32_t j = 0; j < 32; ++j)
    logits_a[j] = (uint16_t)(0x3f80 + j);

  gemma4_park *park = gemma4_park_open(2, 1 << 20);
  assert(park);
  // Save conversation A (prompt anchor at 38, valid=45, written=47)
  assert(gemma4_park_save(park, &cfg, &roles, mock_data, hist_a, 45, 47, 38, 77,
                          logits_a, 10) == 1);
  assert(gemma4_park_count(park) == 1 && gemma4_park_bytes(park) > 0);

  // Overwrite GPU buffers with conversation B (length 40)
  for (uint32_t t = 0; t < 40; ++t) {
    hist_b[t] = 500 + t;
    memset(mock_bufs[0] + (t % 31) * loc_row, 0xaa, loc_row);
    memset(mock_bufs[1] + (t % 31) * loc_row, 0xbb, loc_row);
    memset(mock_bufs[2] + t * glb_row, 0xcc, glb_row);
    memset(mock_bufs[3] + t * glb_row, 0xdd, glb_row);
  }

  // Test 1: Match A after thought stripping (prompt diverges at 38, new tokens after)
  uint32_t req_a[50];
  memcpy(req_a, hist_a, 38 * 4);
  for (uint32_t t = 38; t < 50; ++t)
    req_a[t] = 900 + t;
  uint32_t idx = 99;
  int exact = 1;
  uint32_t reuse = gemma4_park_match(park, &cfg, req_a, 50, &idx, &exact);
  assert(reuse == 38 && idx == 0 && exact == 0);

  // Test 2: Exact retry of A's prompt (length 38)
  reuse = gemma4_park_match(park, &cfg, hist_a, 38, &idx, &exact);
  assert(reuse == 38 && idx == 0 && exact == 1);

  // Test 3: Fork too far behind sliding anchor (only 10 tokens shared < slide_start=22)
  uint32_t req_old[30];
  memcpy(req_old, hist_a, 10 * 4);
  for (uint32_t t = 10; t < 30; ++t)
    req_old[t] = 800 + t;
  // Earliest for n=10 is 0 < slide_start (22), so match must return 0!
  assert(gemma4_park_match(park, &cfg, req_old, 30, &idx, &exact) == 0);

  // Test 4: Park B, restore A, verify every sliding ring slot & global row!
  assert(gemma4_park_save(park, &cfg, &roles, mock_data, hist_b, 40, 40, 0, 0,
                          NULL, 10) == 1);
  assert(gemma4_park_count(park) == 2);
  uint32_t sc = 0, st = 0;
  uint32_t restored = gemma4_park_restore(park, &cfg, &roles, mock_data, 0,
                                          hist_cur, &sc, &st, logits_cur);
  assert(restored == 45 && sc == 38 && st == 77);
  assert(memcmp(hist_cur, hist_a, 45 * 4) == 0);
  assert(memcmp(logits_cur, logits_a, sizeof logits_a) == 0);
  // Check sliding rows 22..44 mapped to their exact `% 31` ring slots
  for (uint32_t t = 22; t < 45; ++t) {
    assert(mock_bufs[0][(t % 31) * loc_row] == (uint8_t)(t + 1));
    assert(mock_bufs[1][(t % 31) * loc_row] == (uint8_t)(t + 61));
  }
  // Check all global rows 0..44
  for (uint32_t t = 0; t < 45; ++t) {
    assert(mock_bufs[2][t * glb_row] == (uint8_t)(t + 101));
    assert(mock_bufs[3][t * glb_row] == (uint8_t)(t + 161));
  }
  assert(gemma4_park_count(park) == 1);

  // Test 5: LRU eviction when max_slots=2 exceeded
  assert(gemma4_park_save(park, &cfg, &roles, mock_data, hist_a, 45, 45, 38, 77,
                          logits_a, 10) == 1);
  uint32_t hist_c[40];
  for (uint32_t t = 0; t < 40; ++t)
    hist_c[t] = 700 + t;
  assert(gemma4_park_save(park, &cfg, &roles, mock_data, hist_c, 40, 40, 0, 0,
                          NULL, 10) == 1);
  assert(gemma4_park_count(park) == 2);
  // B was oldest -> evicted, A and C remain
  assert(gemma4_park_match(park, &cfg, hist_b, 40, &idx, &exact) == 0);
  assert(gemma4_park_match(park, &cfg, hist_a, 45, &idx, &exact) == 44);
  assert(gemma4_park_match(park, &cfg, hist_c, 40, &idx, &exact) == 39);

  // Test 6: Atomic swap with max_slots == 1 (never self-evicts)
  gemma4_park *one = gemma4_park_open(1, 1 << 20);
  assert(one);
  assert(gemma4_park_save(one, &cfg, &roles, mock_data, hist_a, 45, 45, 38, 77,
                          logits_a, 10) == 1);
  memcpy(hist_cur, hist_b, 40 * 4);
  sc = 0;
  st = 0;
  uint32_t slide0 = 0;
  assert(gemma4_park_swap(one, &cfg, &roles, mock_data, 0, hist_cur, 40, 40,
                          &sc, &st, logits_cur, 10, &slide0) == 45);
  assert(slide0 == 22 && sc == 38 && st == 77 &&
         memcmp(hist_cur, hist_a, 45 * 4) == 0);
  assert(gemma4_park_count(one) == 1);
  assert(gemma4_park_match(one, &cfg, hist_b, 40, &idx, &exact) == 39);
  gemma4_park_close(one);

  // Test 7: memory pressure (park_shed.h). A warning drops the least
  // recent (A) until at most half the bytes remain; critical drops the rest.
  uint64_t before = gemma4_park_bytes(park), freed = 0;
  assert(gemma4_park_shed(park, QD_SHED_WARN, &freed) == 1 && gemma4_park_count(park) == 1);
  assert(freed && freed == before - gemma4_park_bytes(park));
  assert(gemma4_park_match(park, &cfg, hist_a, 45, &idx, &exact) == 0);
  assert(gemma4_park_match(park, &cfg, hist_c, 40, &idx, &exact) == 39);
  assert(gemma4_park_shed(park, QD_SHED_CRITICAL, &freed) == 1 && !gemma4_park_count(park) &&
         !gemma4_park_bytes(park));
  assert(gemma4_park_shed(park, QD_SHED_CRITICAL, &freed) == 0 && !freed);
  assert(gemma4_park_shed(NULL, QD_SHED_CRITICAL, &freed) == 0 && !freed);

  gemma4_park_close(park);

  // Disk persistence: aligned cold prompt prefix round-trip across stores,
  // preserving sliding ring offsets and global KV without logits/token state.
  char tmpl[] = "/tmp/quench_g4_disk_XXXXXX";
  assert(mkdtemp(tmpl) != NULL);
  assert(chmod(tmpl, 0700) == 0);
  uint8_t key[32];
  qp_namespace_hash("gemma4", "test", "bf16", 1, key);
  char derr[160] = "";
  uint32_t dp[24];
  for (uint32_t t = 0; t < 24; ++t) {
    dp[t] = 300 + t;
    memset(mock_bufs[0] + (t % 31) * loc_row, (int)(t + 10), loc_row);
    memset(mock_bufs[1] + (t % 31) * loc_row, (int)(t + 70), loc_row);
    memset(mock_bufs[2] + t * glb_row, (int)(t + 110), glb_row);
    memset(mock_bufs[3] + t * glb_row, (int)(t + 170), glb_row);
  }
  gemma4_park *disk_a = gemma4_park_open(2, 1 << 20);
  assert(disk_a && gemma4_park_disk_open(disk_a, tmpl, 1 << 20, key, derr, sizeof derr) == 0);
  assert(gemma4_park_disk_enabled(disk_a));
  gemma4_park_disk_save(disk_a, &cfg, &roles, mock_data, dp, 18, 20);
  gemma4_park_disk_save(disk_a, &cfg, &roles, mock_data, dp, 20, 20);
  gemma4_park_close(disk_a);

  for (int i = 0; i < 4; ++i)
    memset(mock_bufs[i], 0, (i < 2 ? 31 : 128) * loc_row);
  gemma4_park *disk_b = gemma4_park_open(2, 1 << 20);
  assert(disk_b && gemma4_park_disk_open(disk_b, tmpl, 1 << 20, key, derr, sizeof derr) == 0);
  uint32_t slide_start = 99;
  assert(gemma4_park_disk_resume(disk_b, &cfg, &roles, mock_data, dp, 19, 20, &slide_start) == 0);
  assert(gemma4_park_disk_resume(disk_b, &cfg, &roles, mock_data, dp, 23, 20, &slide_start) == 20);
  assert(slide_start == 4);
  for (uint32_t t = 4; t < 20; ++t) {
    assert(mock_bufs[0][(t % 31) * loc_row] == (uint8_t)(t + 10));
    assert(mock_bufs[1][(t % 31) * loc_row] == (uint8_t)(t + 70));
  }
  for (uint32_t t = 0; t < 20; ++t) {
    assert(mock_bufs[2][t * glb_row] == (uint8_t)(t + 110));
    assert(mock_bufs[3][t * glb_row] == (uint8_t)(t + 170));
  }
  gemma4_park_close(disk_b);
  rm_store(tmpl, "gemma4-v1");

  // INT8 prefill changes the disk cache namespace key.
  char mtmpl[] = "/tmp/quench_g4_model_XXXXXX";
  assert(mkdtemp(mtmpl) != NULL);
  char shard[512], lib[512];
  snprintf(shard, sizeof shard, "%s/model.safetensors", mtmpl);
  snprintf(lib, sizeof lib, "%s/stages.metallib", mtmpl);
  FILE *fp = fopen(shard, "wb");
  assert(fp && fputs("g4", fp) >= 0 && fclose(fp) == 0);
  fp = fopen(lib, "wb");
  assert(fp && fputs("lib", fp) >= 0 && fclose(fp) == 0);
  uint8_t k_bf16[32], k_bf16_compat[32], k_int8[32];
  assert(!gemma4_park_disk_key(mtmpl, lib, 4096, 512, k_bf16_compat));
  assert(!gemma4_park_disk_key_mode(mtmpl, lib, 0, 4096, 512, k_bf16));
  assert(!gemma4_park_disk_key_mode(mtmpl, lib, 1, 4096, 512, k_int8));
  assert(!memcmp(k_bf16, k_bf16_compat, 32) && memcmp(k_bf16, k_int8, 32) != 0);
  assert(!unlink(shard) && !unlink(lib) && !rmdir(mtmpl));

  for (int i = 0; i < 4; ++i)
    free(mock_bufs[i]);
}

int main(void) {
  check(0);
  check(2);
  printf("gemma4_park_test: all checks passed\n");
  return 0;
}
