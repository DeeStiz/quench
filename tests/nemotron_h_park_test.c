// Pure-CPU unit tests for src/nemotron_h_park.c (snapshots + bounded parking).
#include "../src/nemotron_h_park.h"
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

static void *g_bufs[64];
static void *mock_data(unsigned idx) { return g_bufs[idx]; }

int main(void) {
  // Tiny 2-layer synthetic layout: layer 0 Mamba ('M'), layer 1 Attention ('*').
  nh_config cfg = {
      .layers = 2, .vocab = 16, .n_kv = 2, .head_dim = 4,
      .conv_kernel = 4, .m_heads = 2, .m_head_dim = 4, .m_state = 2, .m_groups = 1,
      .kind = {'M', '*'},
  };
  uint32_t cap = 16, rb = 8;
  size_t conv_sz = (size_t)(cfg.conv_kernel - 1) * nh_conv_dim(&cfg) * 2u;
  size_t ssm_sz = (size_t)cfg.m_heads * cfg.m_head_dim * cfg.m_state * 4u;
  size_t kv_sz = (size_t)cfg.n_kv * cap * rb;

  nh_park_handles ph = {0};
  unsigned id = 1;
  ph.logits = id; g_bufs[id++] = calloc(1, (size_t)cfg.vocab * 2u);
  ph.token = id; g_bufs[id++] = calloc(1, 64);
  ph.layers[0].conv_state = id; g_bufs[id++] = calloc(1, conv_sz);
  ph.layers[0].ssm_state = id; g_bufs[id++] = calloc(1, ssm_sz);
  ph.layers[1].k_cache = id; g_bufs[id++] = calloc(1, kv_sz);
  ph.layers[1].v_cache = id; g_bufs[id++] = calloc(1, kv_sz);

  nh_park_store st;
  // 1-slot park budget to test atomic swap!
  nh_park_init(&st, &cfg, &ph, cap, rb, 1, 1ull << 20);

  uint32_t a1[4] = {1, 2, 3, 4};
  qd_engine_result r = {0};
  assert(nh_park_resume(&st, mock_data, a1, 4, &r) == 0);
  assert(r.reused == 0);
  memset(g_bufs[ph.layers[0].conv_state], 0x11, conv_sz);
  memset(g_bufs[ph.layers[0].ssm_state], 0x12, ssm_sz);
  memset(g_bufs[ph.layers[1].k_cache], 0x13, kv_sz);
  *(uint32_t *)g_bufs[ph.token] = 5;
  nh_park_save_prompt(&st, mock_data, a1, 4, 0);
  nh_park_push_live(&st, 5);
  // Modify rolling state to simulate decode step after prompt.
  memset(g_bufs[ph.layers[0].conv_state], 0x21, conv_sz);

  // Exact replay of prompt a1 rolls back to prompt snapshot (0x11).
  memset(&r, 0, sizeof r);
  assert(nh_park_resume(&st, mock_data, a1, 4, &r) == 0);
  assert(r.reuse_source == QD_REUSE_EXACT && r.reused == 4);
  assert(((uint8_t *)g_bufs[ph.layers[0].conv_state])[0] == 0x11);
  // Restore live decode state before switching to B.
  memset(g_bufs[ph.layers[0].conv_state], 0x21, conv_sz);

  // Switch to Conv B [7, 8, 9, 10] -> parks Conv A!
  uint32_t b1[4] = {7, 8, 9, 10};
  memset(&r, 0, sizeof r);
  assert(nh_park_resume(&st, mock_data, b1, 4, &r) == 0);
  assert(r.reused == 0 && r.parked == 1);
  nh_park_reset_state(&st, mock_data);
  assert(((uint8_t *)g_bufs[ph.layers[0].conv_state])[0] == 0);
  memset(g_bufs[ph.layers[0].conv_state], 0x31, conv_sz);
  memset(g_bufs[ph.layers[1].k_cache], 0x33, kv_sz);
  nh_park_save_prompt(&st, mock_data, b1, 4, 0);
  nh_park_push_live(&st, 11);

  // Return to Conv A extension [1, 2, 3, 4, 5, 6] -> swaps B into park and restores A!
  uint32_t a2[6] = {1, 2, 3, 4, 5, 6};
  memset(&r, 0, sizeof r);
  assert(nh_park_resume(&st, mock_data, a2, 6, &r) == 0);
  assert(r.reuse_source == QD_REUSE_PARKED && r.reused == 5 && r.parked == 1);
  assert(((uint8_t *)g_bufs[ph.layers[0].conv_state])[0] == 0x21);
  assert(((uint8_t *)g_bufs[ph.layers[1].k_cache])[0] == 0x13);

  // Return to Conv B extension [7, 8, 9, 10, 11, 12] -> restores B from single slot!
  uint32_t b2[6] = {7, 8, 9, 10, 11, 12};
  memset(&r, 0, sizeof r);
  assert(nh_park_resume(&st, mock_data, b2, 6, &r) == 0);
  assert(r.reuse_source == QD_REUSE_PARKED && r.reused == 5 && r.parked == 1);
  assert(((uint8_t *)g_bufs[ph.layers[0].conv_state])[0] == 0x31);
  assert(((uint8_t *)g_bufs[ph.layers[1].k_cache])[0] == 0x33);

  // Memory pressure drops the parked conversation (A), never the live one.
  uint64_t freed = 0;
  assert(nh_park_shed(&st, QD_SHED_WARN, &freed) == 1 && freed && !st.parked_count &&
         !st.parked_bytes);
  assert(st.live.ids && st.live.length == 5 && st.live.ids[0] == 7);
  assert(((uint8_t *)g_bufs[ph.layers[0].conv_state])[0] == 0x31);
  assert(nh_park_shed(&st, QD_SHED_CRITICAL, &freed) == 0 && !freed);

  nh_park_free(&st);

  // A resumed turn is tracked again without its prompt's mark, and the next
  // turn extends it live or parked.
  nh_park_init(&st, &cfg, &ph, cap, rb, 1, 1ull << 20);
  uint32_t t[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  nh_park_push_live(&st, 99); // nothing is live
  nh_park_adopt(&st, t, 6);
  nh_park_push_live(&st, 7);
  memset(g_bufs[ph.layers[0].conv_state], 0x41, conv_sz);
  memset(g_bufs[ph.layers[1].k_cache], 0x43, kv_sz);
  memset(&r, 0, sizeof r);
  assert(nh_park_resume(&st, mock_data, t, 8, &r) == 0);
  assert(r.reuse_source == QD_REUSE_LIVE && r.reused == 7);
  uint32_t leaves[5] = {1, 2, 3, 4, 77}; // no mark to go back to
  memset(&r, 0, sizeof r);
  assert(nh_park_resume(&st, mock_data, leaves, 5, &r) == 0);
  assert(!r.reused && r.shared == 4 && r.parked == 1);
  memset(g_bufs[ph.layers[0].conv_state], 0, conv_sz);
  memset(&r, 0, sizeof r);
  assert(nh_park_resume(&st, mock_data, t, 8, &r) == 0);
  assert(r.reuse_source == QD_REUSE_PARKED && r.reused == 7);
  assert(((uint8_t *)g_bufs[ph.layers[0].conv_state])[0] == 0x41);
  assert(((uint8_t *)g_bufs[ph.layers[1].k_cache])[0] == 0x43);
  nh_park_adopt(&st, t, cap + 1);
  assert(!st.live.length);
  nh_park_free(&st);

  // Disk persistence: aligned cold prompt prefix round-trip across stores,
  // excluding logits/token bytes and validating chunk alignment + namespace.
  char tmpl[] = "/tmp/quench_nh_disk_XXXXXX";
  assert(mkdtemp(tmpl) != NULL);
  assert(chmod(tmpl, 0700) == 0);
  uint8_t key[32];
  qp_namespace_hash("nemotron_h", "test", "bf16", 1, key);
  char derr[160] = "";
  nh_park_init(&st, &cfg, &ph, cap, rb, 1, 1ull << 20);
  assert(nh_park_disk_open(&st, tmpl, 1ull << 20, key, derr, sizeof derr) == 0);
  memset(g_bufs[ph.layers[0].conv_state], 0x55, conv_sz);
  memset(g_bufs[ph.layers[0].ssm_state], 0x66, ssm_sz);
  memset(g_bufs[ph.layers[1].k_cache], 0x77, kv_sz);
  memset(g_bufs[ph.layers[1].v_cache], 0x88, kv_sz);
  memset(g_bufs[ph.logits], 0xee, (size_t)cfg.vocab * 2u);
  *(uint32_t *)g_bufs[ph.token] = 99;
  uint32_t dp[8] = {10, 11, 12, 13, 14, 15, 16, 17};
  // Misaligned length (3 for chunk 4) is ignored.
  nh_park_disk_save(&st, mock_data, dp, 3, 4);
  nh_park_disk_save(&st, mock_data, dp, 4, 4);
  nh_park_free(&st);

  memset(g_bufs[ph.layers[0].conv_state], 0, conv_sz);
  memset(g_bufs[ph.layers[0].ssm_state], 0, ssm_sz);
  memset(g_bufs[ph.layers[1].k_cache], 0, kv_sz);
  memset(g_bufs[ph.layers[1].v_cache], 0, kv_sz);
  memset(g_bufs[ph.logits], 0xaa, (size_t)cfg.vocab * 2u);
  *(uint32_t *)g_bufs[ph.token] = 42;
  nh_park_init(&st, &cfg, &ph, cap, rb, 1, 1ull << 20);
  assert(nh_park_disk_open(&st, tmpl, 1ull << 20, key, derr, sizeof derr) == 0);
  assert(nh_park_disk_resume(&st, mock_data, dp, 3, 4) == 0);
  assert(nh_park_disk_resume(&st, mock_data, dp, 7, 4) == 4);
  assert(((uint8_t *)g_bufs[ph.layers[0].conv_state])[0] == 0x55);
  assert(((uint8_t *)g_bufs[ph.layers[0].ssm_state])[0] == 0x66);
  assert(((uint8_t *)g_bufs[ph.layers[1].k_cache])[0] == 0x77);
  assert(((uint8_t *)g_bufs[ph.layers[1].v_cache])[0] == 0x88);
  assert(((uint8_t *)g_bufs[ph.logits])[0] == 0xaa);
  assert(*(uint32_t *)g_bufs[ph.token] == 42);
  // Different namespace misses cleanly.
  uint8_t bad_key[32];
  qp_namespace_hash("nemotron_h", "test", "nvfp4", 1, bad_key);
  memcpy(st.disk_key, bad_key, sizeof bad_key);
  assert(nh_park_disk_resume(&st, mock_data, dp, 7, 4) == 0);
  nh_park_free(&st);

  rm_store(tmpl, "nemotron_h-v1");

  for (unsigned i = 1; i < id; ++i) free(g_bufs[i]);
  puts("nemotron_h_park_test: all checks passed");
  return 0;
}
