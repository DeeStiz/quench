// Pure-CPU unit tests for src/inkling2_park.c (snapshots + bounded LRU parking).
#include "../src/inkling2_park.h"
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

static void *g_bufs[128];
static void *mock_data(unsigned idx) { return g_bufs[idx]; }

typedef struct {
  uint8_t local[32];
  uint8_t global[128];
  int resets;
} mock_ds;

static uint64_t ds_gb(void *ctx, uint32_t len) { (void)ctx; return (uint64_t)len * 4u; }
static void ds_cl(void *ctx, uint8_t *buf, int save) {
  mock_ds *d = ctx;
  if (save) memcpy(buf, d->local, sizeof d->local);
  else memcpy(d->local, buf, sizeof d->local);
}
static void ds_cg(void *ctx, uint8_t *buf, uint32_t len, int save) {
  mock_ds *d = ctx;
  if (save) memcpy(buf, d->global, (size_t)len * 4u);
  else memcpy(d->global, buf, (size_t)len * 4u);
}
static void ds_rs(void *ctx) { ((mock_ds *)ctx)->resets++; }

int main(void) {
  // Tiny 2-visit synthetic layout: visit 0 sliding, visit 1 global.
  ink_config cfg = {
      .hidden = 4, .layers = 2, .vocab_size = 16, .unpadded_vocab = 16,
      .n_heads = 2, .n_kv = 2, .head_dim = 4, .window = 8, .ring_cap = 16,
      .num_visits = 2, .visit_phys = {0, 1}, .visit_pass = {0, 0},
      .layer_is_sliding = {1, 0},
  };
  uint32_t cap = 32, rb = 8;
  size_t kv_conv_sz = 3u * cfg.n_kv * cfg.head_dim * 4u;
  size_t h_conv_sz = 3u * cfg.hidden * 4u;
  size_t slide_sz = (size_t)cfg.n_kv * cfg.ring_cap * rb;
  size_t glob_sz = (size_t)cfg.n_kv * cap * rb;

  ink_visit_state vs[2];
  unsigned next_id = 1;
  for (int v = 0; v < 2; ++v) {
    size_t kv_sz = v == 0 ? slide_sz : glob_sz;
    vs[v].k_cache = next_id; g_bufs[next_id++] = calloc(1, kv_sz);
    vs[v].v_cache = next_id; g_bufs[next_id++] = calloc(1, kv_sz);
    vs[v].conv_k = next_id; g_bufs[next_id++] = calloc(1, kv_conv_sz);
    vs[v].conv_v = next_id; g_bufs[next_id++] = calloc(1, kv_conv_sz);
    vs[v].conv_attn = next_id; g_bufs[next_id++] = calloc(1, h_conv_sz);
    vs[v].conv_mlp = next_id; g_bufs[next_id++] = calloc(1, h_conv_sz);
  }

  mock_ds ds = {0};
  ink_dspark_hooks dsh = {&ds, sizeof ds.local, ds_gb, ds_cl, ds_cg, ds_rs};

  ink_park_store st;
  // 1-slot park budget to test atomic swap without self-eviction!
  assert(ink_park_init(&st, &cfg, cap, rb, 1, 1ull << 20, 4) == 0);

  // Conv A: [10, 11, 12, 13, 14] + gen [15, 16] -> live_len = 6 ([10..15])
  uint32_t a1[5] = {10, 11, 12, 13, 14};
  uint32_t a_gen[2] = {15, 16};
  uint16_t a_logits[16];
  for (int i = 0; i < 16; ++i) a_logits[i] = (uint16_t)(100 + i);
  memset(g_bufs[vs[0].conv_k], 0xAA, kv_conv_sz);
  memset(g_bufs[vs[0].k_cache], 0xAB, slide_sz);
  memset(g_bufs[vs[1].k_cache], 0xAC, glob_sz);
  memset(ds.local, 0xAD, sizeof ds.local);
  memset(ds.global, 0xAE, sizeof ds.global);

  ink_park_take_snapshot(&st, vs, mock_data, &dsh, a1, 5, 15, a_logits);
  ink_park_record_live(&st, a1, 5, a_gen, 2, 6);
  assert(st.live_len == 6);

  // Exact replay of a1 hits snapshot with logits.
  ink_resume_info ri;
  memset(g_bufs[vs[0].conv_k], 0, kv_conv_sz);
  ink_park_resume(&st, vs, mock_data, &dsh, a1, 5, &ri);
  assert(ri.reuse_source == QD_REUSE_EXACT && ri.from == 5 && ri.have_first &&
         ri.first == 15 && ri.exact_logits && ri.exact_logits[7] == 107);
  assert(((uint8_t *)g_bufs[vs[0].conv_k])[0] == 0xAA);

  // Switch to Conv B: [20, 21, 22, 23, 24] -> parks Conv A!
  uint32_t b1[5] = {20, 21, 22, 23, 24};
  uint32_t b_gen[2] = {25, 26};
  ink_park_resume(&st, vs, mock_data, &dsh, b1, 5, &ri);
  assert(ri.reuse_source == QD_REUSE_NONE && ri.from == 0);
  uint32_t pcnt = 0;
  assert(ink_park_total(&st, &pcnt) > 0 && pcnt == 1);

  // Write Conv B state and record live.
  ink_park_reset_conv(&st, vs, mock_data, &dsh);
  assert(ds.resets == 1);
  memset(g_bufs[vs[0].conv_k], 0xBB, kv_conv_sz);
  memset(g_bufs[vs[0].k_cache], 0xBC, slide_sz);
  memset(g_bufs[vs[1].k_cache], 0xBD, glob_sz);
  memset(ds.local, 0xBE, sizeof ds.local);
  memset(ds.global, 0xBF, sizeof ds.global);
  ink_park_record_live(&st, b1, 5, b_gen, 2, 6);

  // Return to Conv A extension [10..15, 99] -> atomic 1-slot swap restores A and parks B!
  uint32_t a2[7] = {10, 11, 12, 13, 14, 15, 99};
  ink_park_resume(&st, vs, mock_data, &dsh, a2, 7, &ri);
  assert(ri.reuse_source == QD_REUSE_PARKED && ri.from == 6);
  assert(((uint8_t *)g_bufs[vs[0].conv_k])[0] == 0xAA);
  assert(((uint8_t *)g_bufs[vs[0].k_cache])[0] == 0xAB);
  assert(((uint8_t *)g_bufs[vs[1].k_cache])[0] == 0xAC);
  assert(ds.local[0] == 0xAD && ds.global[0] == 0xAE);
  assert(ink_park_total(&st, &pcnt) > 0 && pcnt == 1);

  // Return to Conv B extension [20..25, 88] -> restores B from the single slot!
  uint32_t b2[7] = {20, 21, 22, 23, 24, 25, 88};
  ink_park_resume(&st, vs, mock_data, &dsh, b2, 7, &ri);
  assert(ri.reuse_source == QD_REUSE_PARKED && ri.from == 6);
  assert(((uint8_t *)g_bufs[vs[0].conv_k])[0] == 0xBB);
  assert(((uint8_t *)g_bufs[vs[0].k_cache])[0] == 0xBC);
  assert(((uint8_t *)g_bufs[vs[1].k_cache])[0] == 0xBD);
  assert(ds.local[0] == 0xBE && ds.global[0] == 0xBF);

  // An image request keeps nothing itself, but the conversation it replaces is parked.
  ink_park_record_live(&st, b1, 5, b_gen, 2, 6);
  ink_park_store_live(&st, vs, mock_data, &dsh);
  assert(!st.live_len && ink_park_total(&st, &pcnt) > 0 && pcnt == 1);
  memset(g_bufs[vs[0].conv_k], 0xEE, kv_conv_sz);
  memset(g_bufs[vs[1].k_cache], 0xEE, glob_sz);
  ink_park_resume(&st, vs, mock_data, &dsh, b2, 7, &ri);
  assert(ri.reuse_source == QD_REUSE_PARKED && ri.from == 6);
  assert(((uint8_t *)g_bufs[vs[0].conv_k])[0] == 0xBB);
  assert(((uint8_t *)g_bufs[vs[1].k_cache])[0] == 0xBD);

  // Memory pressure drops the parked conversation (B, parked by an unrelated
  // prompt), not the live state.
  uint32_t b_more[2] = {88, 89}, c1[5] = {90, 91, 92, 93, 94};
  ink_park_record_live(&st, b2, 7, b_more, 2, 8);
  ink_park_resume(&st, vs, mock_data, &dsh, c1, 5, &ri);
  uint64_t parked = ink_park_total(&st, &pcnt), freed = 0;
  assert(pcnt == 1 && parked);
  assert(ink_park_shed(&st, QD_SHED_WARN, &freed) == 1 && freed == parked);
  assert(!ink_park_total(&st, &pcnt) && !pcnt);
  assert(((uint8_t *)g_bufs[vs[0].conv_k])[0] == 0xBB);
  assert(ink_park_shed(&st, QD_SHED_CRITICAL, &freed) == 0 && !freed);

  ink_park_free(&st);

  // Parked prompt snapshots: a parked conversation keeps the snapshot taken
  // at the end of its prompt, so a repeated prompt or a reply re-rendered
  // differently (HTTP history) resumes at the prompt boundary.
  assert(ink_park_init(&st, &cfg, cap, rb, 2, 1ull << 20, 4) == 0);
  uint8_t *conv = g_bufs[vs[0].conv_k], *glob = g_bufs[vs[1].k_cache];
  memset(conv, 0xA1, kv_conv_sz);
  memset(glob, 0xA3, glob_sz);
  ink_park_take_snapshot(&st, vs, mock_data, &dsh, a1, 5, 15, a_logits);
  memset(conv, 0xA2, kv_conv_sz); // decode moves the state past the prompt
  ink_park_record_live(&st, a1, 5, a_gen, 2, 6);
  ink_park_resume(&st, vs, mock_data, &dsh, b1, 5, &ri);
  assert(ri.reuse_source == QD_REUSE_NONE && !ri.from);
  assert(ink_park_total(&st, &pcnt) && pcnt == 1);
  int marked = 0;
  for (uint32_t i = 0; i < INK_MAX_PARKED; ++i)
    marked += st.parks[i].valid && st.parks[i].mark.valid && st.parks[i].mark.len == 5;
  assert(marked == 1);
  memset(conv, 0xB1, kv_conv_sz);
  memset(glob, 0xB3, glob_sz);
  uint16_t b_logits[16];
  for (int i = 0; i < 16; ++i) b_logits[i] = (uint16_t)(200 + i);
  ink_park_take_snapshot(&st, vs, mock_data, &dsh, b1, 5, 25, b_logits);
  memset(conv, 0xB2, kv_conv_sz);
  ink_park_record_live(&st, b1, 5, b_gen, 2, 6);

  // The same prompt again: exact from A's parked prompt snapshot.
  ink_park_resume(&st, vs, mock_data, &dsh, a1, 5, &ri);
  assert(ri.reuse_source == QD_REUSE_PARKED && ri.from == 5 && ri.have_first &&
         ri.first == 15 && ri.exact_logits && ri.exact_logits[7] == 107);
  assert(conv[0] == 0xA1 && glob[0] == 0xA3);
  assert(ink_park_total(&st, &pcnt) && pcnt == 1); // B parked, A live
  ink_park_record_live(&st, a1, 5, a_gen, 2, 6);
  memset(conv, 0xA2, kv_conv_sz);

  // A branch inside A's reply reuses the reinstalled prompt snapshot.
  uint32_t a_branch[7] = {10, 11, 12, 13, 14, 77, 78};
  ink_park_resume(&st, vs, mock_data, &dsh, a_branch, 7, &ri);
  assert(ri.reuse_source == QD_REUSE_SNAPSHOT && ri.from == 5 && !ri.have_first);
  assert(conv[0] == 0xA1);
  ink_park_record_live(&st, a_branch, 7, b_more, 2, 8);

  // A history that leaves B inside its reply: B's prompt snapshot, not its
  // decoded state, with B's KV rows.
  uint32_t b_branch[6] = {20, 21, 22, 23, 24, 55};
  ink_park_resume(&st, vs, mock_data, &dsh, b_branch, 6, &ri);
  assert(ri.reuse_source == QD_REUSE_PARKED && ri.from == 5 && !ri.have_first);
  assert(conv[0] == 0xB1 && glob[0] == 0xB3);
  // A (now parked by the switch) still restores whole as a strict prefix.
  uint32_t a3[9] = {10, 11, 12, 13, 14, 77, 78, 88, 5};
  ink_park_resume(&st, vs, mock_data, &dsh, a3, 9, &ri);
  assert(ri.reuse_source == QD_REUSE_PARKED && ri.from == 8);
  ink_park_free(&st);

  // Disk persistence: aligned cold prompt prefix round-trip including DSpark
  // local+global state, validating alignment and namespace isolation.
  char tmpl[] = "/tmp/quench_ink_disk_XXXXXX";
  assert(mkdtemp(tmpl) != NULL);
  assert(chmod(tmpl, 0700) == 0);
  uint8_t key[32];
  qp_namespace_hash("inkling2_loop", "test", "bf16-ds1", 1, key);
  char derr[160] = "";
  assert(ink_park_init(&st, &cfg, cap, rb, 1, 1ull << 20, 4) == 0);
  assert(ink_park_disk_open(&st, tmpl, 1ull << 20, key, derr, sizeof derr) == 0);
  memset(g_bufs[vs[0].conv_k], 0x51, kv_conv_sz);
  memset(g_bufs[vs[0].k_cache], 0x52, slide_sz);
  memset(g_bufs[vs[1].k_cache], 0x53, glob_sz);
  memset(ds.local, 0x54, sizeof ds.local);
  memset(ds.global, 0x55, sizeof ds.global);
  uint32_t dp[8] = {10, 11, 12, 13, 14, 15, 16, 17};
  ink_park_disk_save(&st, vs, mock_data, &dsh, dp, 3, 4);
  ink_park_disk_save(&st, vs, mock_data, &dsh, dp, 4, 4);
  ink_park_free(&st);

  memset(g_bufs[vs[0].conv_k], 0, kv_conv_sz);
  memset(g_bufs[vs[0].k_cache], 0, slide_sz);
  memset(g_bufs[vs[1].k_cache], 0, glob_sz);
  memset(ds.local, 0, sizeof ds.local);
  memset(ds.global, 0, sizeof ds.global);
  assert(ink_park_init(&st, &cfg, cap, rb, 1, 1ull << 20, 4) == 0);
  assert(ink_park_disk_open(&st, tmpl, 1ull << 20, key, derr, sizeof derr) == 0);
  assert(ink_park_disk_resume(&st, vs, mock_data, &dsh, dp, 3, 4) == 0);
  assert(ink_park_disk_resume(&st, vs, mock_data, &dsh, dp, 7, 4) == 4);
  assert(((uint8_t *)g_bufs[vs[0].conv_k])[0] == 0x51);
  assert(((uint8_t *)g_bufs[vs[0].k_cache])[0] == 0x52);
  assert(((uint8_t *)g_bufs[vs[1].k_cache])[0] == 0x53);
  assert(ds.local[0] == 0x54 && ds.global[0] == 0x55);
  uint8_t bad_key[32];
  qp_namespace_hash("inkling2_loop", "test", "bf16-ds0", 1, bad_key);
  memcpy(st.disk_key, bad_key, sizeof bad_key);
  assert(ink_park_disk_resume(&st, vs, mock_data, &dsh, dp, 7, 4) == 0);
  ink_park_free(&st);
  rm_store(tmpl, "inkling2-v1");

  for (unsigned i = 1; i < next_id; ++i) free(g_bufs[i]);
  puts("inkling2_park_test: all checks passed");
  return 0;
}
