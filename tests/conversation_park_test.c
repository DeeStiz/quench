// Pure-CPU unit tests for src/conversation_park.c: live reuse, prompt marks,
// bounded parking with marks, and memory-pressure shedding.
#include "../src/conversation_park.h"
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

static void *g_bufs[32];
static void *mock_data(unsigned idx) { return g_bufs[idx]; }

enum { CAP = 16, VOCAB = 16, KV_HEADS = 2, ROW = 8, CONV = 24, REC = 32 };
static qd_park_layout L;

static void fill_rolling(uint8_t v) {
  for (uint32_t i = 0; i < L.visits; ++i)
    if (L.state[i].kind == 'L') {
      memset(g_bufs[L.state[i].a], v, CONV);
      memset(g_bufs[L.state[i].b], v + 1, REC);
    } else if (L.state[i].kind == 'R') {
      memset(g_bufs[L.state[i].a], v ^ 0x55, L.state[i].a_bytes);
      if (L.state[i].b_bytes)
        memset(g_bufs[L.state[i].b], v ^ 0xaa, L.state[i].b_bytes);
    }
  memset(g_bufs[L.logits], v + 2, VOCAB * 2);
  *(uint32_t *)g_bufs[L.token] = v;
}

static int rolling_is(uint8_t v) {
  for (uint32_t i = 0; i < L.visits; ++i)
    if (L.state[i].kind == 'L') {
      const uint8_t *c = g_bufs[L.state[i].a], *r = g_bufs[L.state[i].b];
      for (int j = 0; j < CONV; ++j)
        if (c[j] != v)
          return 0;
      for (int j = 0; j < REC; ++j)
        if (r[j] != (uint8_t)(v + 1))
          return 0;
    } else if (L.state[i].kind == 'R') {
      const uint8_t *a = g_bufs[L.state[i].a], *b = g_bufs[L.state[i].b];
      for (uint64_t j = 0; j < L.state[i].a_bytes; ++j)
        if (a[j] != (uint8_t)(v ^ 0x55))
          return 0;
      for (uint64_t j = 0; j < L.state[i].b_bytes; ++j)
        if (b[j] != (uint8_t)(v ^ 0xaa))
          return 0;
    }
  return ((const uint8_t *)g_bufs[L.logits])[VOCAB * 2 - 1] == (uint8_t)(v + 2) &&
         *(const uint32_t *)g_bufs[L.token] == v;
}

// Attention rows [from, to) of every head take v.
static void fill_rows(uint32_t from, uint32_t to, uint8_t v) {
  for (uint32_t i = 0; i < L.visits; ++i)
    if (L.state[i].kind == 'A' || L.state[i].kind == 'C')
      for (uint32_t h = 0; h < KV_HEADS; ++h) {
        memset((uint8_t *)g_bufs[L.state[i].a] + (h * CAP + from) * ROW, v, (to - from) * ROW);
        if (L.state[i].kind == 'C')
          continue;
        memset((uint8_t *)g_bufs[L.state[i].b] + (h * CAP + from) * ROW, v ^ 0xff,
               (to - from) * ROW);
      }
}

static int rows_are(uint32_t from, uint32_t to, uint8_t v) {
  for (uint32_t i = 0; i < L.visits; ++i)
    if (L.state[i].kind == 'A' || L.state[i].kind == 'C')
      for (uint32_t h = 0; h < KV_HEADS; ++h)
        for (uint32_t b = (h * CAP + from) * ROW; b < (h * CAP + to) * ROW; ++b)
          if (((uint8_t *)g_bufs[L.state[i].a])[b] != v ||
              (L.state[i].kind == 'A' &&
               ((uint8_t *)g_bufs[L.state[i].b])[b] != (uint8_t)(v ^ 0xff)))
            return 0;
  return 1;
}

static qd_engine_result resume(qd_park_store *st, const uint32_t *ids, uint32_t n) {
  qd_engine_result r = {0};
  assert(qd_park_resume(st, mock_data, ids, n, &r) == 0);
  return r;
}

int main(void) {
  // Three logical layers as a loop may visit them: recurrent, attention,
  // recurrent. Then two rings of their own sizes, one with a single buffer, and one
  // cache without values, as latent attention has.
  unsigned id = 1;
  L = (qd_park_layout){.visits = 6, .vocab = VOCAB, .kv_heads = KV_HEADS,
                       .kv_row_bytes = ROW, .capacity = CAP, .conv_bytes = CONV,
                       .rec_bytes = REC};
  L.logits = id, g_bufs[id++] = calloc(1, VOCAB * 2);
  L.token = id, g_bufs[id++] = calloc(1, 64);
  const char kinds[3] = {'L', 'A', 'L'};
  for (int v = 0; v < 3; ++v) {
    size_t a = kinds[v] == 'L' ? CONV : (size_t)KV_HEADS * CAP * ROW;
    size_t b = kinds[v] == 'L' ? REC : (size_t)KV_HEADS * CAP * ROW;
    L.state[v] = (qd_park_state){.kind = kinds[v], .a = id, .b = id + 1};
    g_bufs[id++] = calloc(1, a);
    g_bufs[id++] = calloc(1, b);
  }
  L.state[3] = (qd_park_state){.kind = 'R', .a = id, .b = id + 1, .a_bytes = 48, .b_bytes = 80};
  g_bufs[id++] = calloc(1, 48);
  g_bufs[id++] = calloc(1, 80);
  L.state[4] = (qd_park_state){.kind = 'R', .a = id, .a_bytes = 24};
  g_bufs[id++] = calloc(1, 24);
  L.state[5] = (qd_park_state){.kind = 'C', .a = id};
  g_bufs[id++] = calloc(1, (size_t)KV_HEADS * CAP * ROW);

  qd_park_store st;
  qd_park_init(&st, &L, 1, 1u << 20); // one slot: restores swap atomically
  assert(st.rolling_bytes == 2 * (CONV + REC) + 48 + 80 + 24 + VOCAB * 2 + 4);
  assert(st.kv_bytes_per_row == 3 * KV_HEADS * ROW);

  // A fresh prompt: nothing to reuse; prefill writes rows 0..3.
  uint32_t a[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  qd_engine_result r = resume(&st, a, 4);
  assert(!r.reused && r.reuse_source == QD_REUSE_NONE && !r.parked);
  fill_rolling(0x10);
  fill_rows(0, 4, 0x13);
  qd_park_save_prompt(&st, mock_data, a, 4, 0);
  qd_park_push_live(&st, 5); // decoding feeds 5 and 6 back
  qd_park_push_live(&st, 6);
  fill_rolling(0x20);
  fill_rows(4, 6, 0x23);

  // The next turn extends everything fed back: live, nothing copied.
  r = resume(&st, a, 7);
  assert(r.reused == 6 && r.reuse_source == QD_REUSE_LIVE && r.shared == 6);
  assert(rolling_is(0x20));
  fill_rolling(0x30);
  fill_rows(6, 7, 0x33);
  qd_park_save_prompt(&st, mock_data, a, 7, 6);
  qd_park_push_live(&st, 8);
  fill_rolling(0x40);
  fill_rows(7, 8, 0x43);

  // The same prompt again: exact, from the mark.
  r = resume(&st, a, 7);
  assert(r.reused == 7 && r.reuse_source == QD_REUSE_EXACT && rolling_is(0x30));
  qd_park_save_prompt(&st, mock_data, a, 7, 7);
  assert(st.live.length == 7 && st.live.prompt == 7);
  qd_park_push_live(&st, 8);
  fill_rolling(0x40);

  // A history that leaves the reply: the mark, then prefill the rest.
  uint32_t fork[8] = {1, 2, 3, 4, 5, 6, 7, 99};
  r = resume(&st, fork, 8);
  assert(r.reused == 7 && r.reuse_source == QD_REUSE_SNAPSHOT && rolling_is(0x30));
  fill_rolling(0x50);
  fill_rows(7, 8, 0x53);
  qd_park_save_prompt(&st, mock_data, fork, 8, 7);
  qd_park_push_live(&st, 9);
  fill_rolling(0x60);
  fill_rows(8, 9, 0x63);

  // Another conversation parks this one (prompt fork, 9 IDs fed).
  uint32_t b[6] = {20, 21, 22, 23, 24, 25};
  r = resume(&st, b, 4);
  assert(!r.reused && r.reuse_source == QD_REUSE_NONE && r.parked == 1 && r.parked_bytes);
  assert(st.parked[0].length == 9 && st.parked[0].prompt == 8 && st.parked[0].mark);
  fill_rolling(0x70);
  fill_rows(0, 4, 0x73);
  qd_park_save_prompt(&st, mock_data, b, 4, 0);
  qd_park_push_live(&st, 24);
  fill_rolling(0x80);
  fill_rows(4, 5, 0x83);

  // Back to the first conversation's whole history: parked, every row back.
  uint32_t a2[10] = {1, 2, 3, 4, 5, 6, 7, 99, 9, 11};
  r = resume(&st, a2, 10);
  assert(r.reused == 9 && r.reuse_source == QD_REUSE_PARKED && r.parked == 1);
  assert(rolling_is(0x60) && rows_are(0, 4, 0x13) && rows_are(4, 6, 0x23) &&
         rows_are(6, 7, 0x33) && rows_are(7, 8, 0x53) && rows_are(8, 9, 0x63));
  fill_rolling(0x90);
  qd_park_save_prompt(&st, mock_data, a2, 10, 9);
  qd_park_push_live(&st, 12);

  // B's prompt again: B's parked mark, with B's rows.
  r = resume(&st, b, 4);
  assert(r.reused == 4 && r.reuse_source == QD_REUSE_PARKED && rolling_is(0x70) &&
         rows_are(0, 4, 0x73));
  qd_park_save_prompt(&st, mock_data, b, 4, 4);
  qd_park_push_live(&st, 24);

  // A branch inside the parked conversation's prompt: cold start.
  uint32_t cold[6] = {1, 2, 3, 4, 5, 77};
  r = resume(&st, cold, 6);
  assert(!r.reused && r.reuse_source == QD_REUSE_NONE && r.shared == 5);
  qd_park_free(&st);

  // Turn marks: a request that re-renders the final assistant turn (history
  // drops the generation prompt's thinking block) resumes at its header.
  qd_park_init(&st, &L, 2, 1u << 20);
  uint32_t t1[8] = {1, 2, 3, 4, 50, 51, 52, 53}; // header at 4, then 51..53
  resume(&st, t1, 8);
  fill_rolling(0x11);
  qd_park_save_turn(&st, mock_data, 4); // prefill split at the header
  fill_rolling(0x12);
  qd_park_save_prompt(&st, mock_data, t1, 8, 0);
  qd_park_push_live(&st, 60);
  fill_rolling(0x13);
  uint32_t t2[9] = {1, 2, 3, 4, 50, 61, 62, 63, 64}; // re-rendered turn
  r = resume(&st, t2, 9);
  assert(r.reused == 4 && r.reuse_source == QD_REUSE_SNAPSHOT && rolling_is(0x11));
  assert(!st.live.prompt && st.live.turn == 4 && st.live.length == 4);
  qd_park_save_turn(&st, mock_data, 7);
  qd_park_save_prompt(&st, mock_data, t2, 9, 4);
  // Parked with both marks; the turn mark comes back with it.
  uint32_t other[3] = {90, 91, 92};
  r = resume(&st, other, 3);
  assert(r.parked == 1 && st.parked[0].turn == 7 && st.parked[0].turn_mark);
  uint32_t t3[10] = {1, 2, 3, 4, 50, 61, 62, 70, 71, 72};
  r = resume(&st, t3, 10);
  assert(r.reused == 7 && r.reuse_source == QD_REUSE_PARKED);
  qd_park_free(&st);

  // A paused turn leaves nothing live. Its resumed reply is tracked again: the
  // next turn extends it, live or parked, without the marks it had before.
  qd_park_init(&st, &L, 1, 1u << 20);
  resume(&st, a, 4);
  qd_park_save_prompt(&st, mock_data, a, 4, 0);
  qd_park_push_live(&st, 5);
  unsigned char *paused = malloc(qd_park_turn_bytes(&st, 5));
  assert(paused);
  qd_park_turn_transfer(&st, mock_data, paused, 5, 0);
  qd_park_clear_live(&st); // paused with 6 pending
  qd_park_push_live(&st, 99);
  assert(!st.live.length);
  resume(&st, b, 4);
  fill_rolling(0x41);
  fill_rows(0, 4, 0x42);
  qd_park_save_prompt(&st, mock_data, b, 4, 0);
  qd_park_turn_transfer(&st, mock_data, paused, 5, 1);
  free(paused);
  assert(!st.live.length && st.parked_count == 1);
  qd_park_adopt(&st, a, 6);
  qd_park_push_live(&st, 7);
  fill_rolling(0x21);
  fill_rows(0, 7, 0x22);
  r = resume(&st, a, 8);
  assert(r.reused == 7 && r.reuse_source == QD_REUSE_LIVE && rolling_is(0x21));
  r = resume(&st, b, 6);
  assert(r.reused == 4 && r.reuse_source == QD_REUSE_PARKED && rolling_is(0x41) &&
         rows_are(0, 4, 0x42));
  r = resume(&st, a, 8);
  assert(r.reused == 7 && r.reuse_source == QD_REUSE_PARKED);
  uint32_t leaves[6] = {1, 2, 3, 4, 5, 77}; // no mark to go back to
  r = resume(&st, leaves, 6);
  assert(!r.reused && r.shared == 5 && r.parked == 1 && !st.live.length);
  fill_rolling(0x31);
  fill_rows(0, 7, 0x32);
  r = resume(&st, a, 8);
  assert(r.reused == 7 && r.reuse_source == QD_REUSE_PARKED && rolling_is(0x21) &&
         rows_are(0, 7, 0x22));
  // Without a buffer from an earlier request, and one that cannot fit.
  qd_park_free(&st);
  qd_park_init(&st, &L, 1, 1u << 20);
  qd_park_adopt(&st, a, 6);
  assert(st.live.length == 6);
  qd_park_adopt(&st, a, CAP + 1);
  assert(!st.live.length);
  qd_park_free(&st);

  // Pause twice around another client's prefill. A rewind must restore
  // the prompt or the assistant header, never the intervening client's mark.
  qd_park_init(&st, &L, 0, 0);
  resume(&st, a, 4);
  fill_rolling(0x11);
  qd_park_save_turn(&st, mock_data, 2);
  fill_rolling(0x22);
  qd_park_save_prompt(&st, mock_data, a, 4, 0);
  qd_park_push_live(&st, 5);
  for (uint32_t i = 0; i < 2; ++i) {
    qd_turn_state *ts = qd_turn_state_new();
    assert(ts && !qd_turn_state_set_ids(ts, a, 4, a + 4, 2 + i));
    ts->reuse = 1;
    qd_park_pause_marks(&st, ts, 0);
    assert(!st.live.length && ts->prompt.length == 4 && ts->header.length == 2);
    resume(&st, b, 4);
    fill_rolling(0x33);
    qd_park_save_turn(&st, mock_data, 3);
    qd_park_save_prompt(&st, mock_data, b, 4, 0);
    fill_rolling(0x44);
    qd_park_resume_marks(&st, ts);
    qd_turn_state_free(ts);
    assert(st.live.length == 6 + i && rolling_is(0x44)); // no premature rewind
  }
  r = resume(&st, leaves, 6);
  assert(r.reused == 4 && r.reuse_source == QD_REUSE_SNAPSHOT && rolling_is(0x22));
  uint32_t header[] = {1, 2, 55};
  r = resume(&st, header, 3);
  assert(r.reused == 2 && r.reuse_source == QD_REUSE_SNAPSHOT && rolling_is(0x11));
  qd_park_free(&st);

  // Budgets: a conversation larger than park_bytes is dropped, not parked;
  // park_count bounds the list, oldest first out.
  qd_park_init(&st, &L, 4, 64);
  resume(&st, a, 4);
  qd_park_save_prompt(&st, mock_data, a, 4, 0);
  r = resume(&st, b, 4);
  assert(!r.parked && !r.parked_bytes);
  qd_park_free(&st);
  qd_park_init(&st, &L, 2, 1u << 20);
  uint32_t c[3][4] = {{30, 31, 32, 33}, {40, 41, 42, 43}, {50, 51, 52, 53}};
  for (int i = 0; i < 3; ++i) {
    resume(&st, c[i], 4);
    fill_rolling((uint8_t)(0xa0 + 0x10 * i));
    qd_park_save_prompt(&st, mock_data, c[i], 4, 0);
  }
  r = resume(&st, b, 4);
  assert(r.parked == 2 && st.parked[0].ids[0] == 40 && st.parked[1].ids[0] == 50);
  qd_park_save_prompt(&st, mock_data, b, 4, 0);
  r = resume(&st, c[1], 4); // restores 40, parks b
  assert(r.reuse_source == QD_REUSE_PARKED && r.reused == 4 && rolling_is(0xb0));

  // Memory pressure drops parked conversations, never the live one.
  uint64_t total = st.parked_bytes, freed = 0;
  assert(st.parked_count == 2);
  assert(qd_park_shed(&st, QD_SHED_WARN, &freed) == 1 && freed && freed < total);
  assert(st.parked_count == 1 && st.parked_bytes == total - freed);
  assert(qd_park_shed(&st, QD_SHED_CRITICAL, &freed) == 1 && !st.parked_count &&
         !st.parked_bytes);
  assert(qd_park_shed(&st, QD_SHED_CRITICAL, &freed) == 0 && !freed);
  assert(st.live.length == 4 && rolling_is(0xb0));
  r = resume(&st, c[1], 4); // still live
  assert(r.reuse_source == QD_REUSE_EXACT && r.reused == 4);

  // A cancelled prefill drops the live conversation.
  qd_park_clear_live(&st);
  qd_park_push_live(&st, 7); // ignored without a prompt
  r = resume(&st, c[1], 4);
  assert(!r.reused && st.live.length == 0);
  qd_park_free(&st);

  // Disk persistence: aligned cold prompt prefix round-trip across stores,
  // excluding logits/token bytes and validating chunk alignment + namespace.
  char tmpl[] = "/tmp/quench_q35_disk_XXXXXX";
  assert(mkdtemp(tmpl) != NULL);
  assert(chmod(tmpl, 0700) == 0);
  uint8_t key[32];
  qp_namespace_hash("qwen3_5", "test", "bf16-d0-l0-n0", 1, key);
  char derr[160] = "";
  qd_park_init(&st, &L, 1, 1u << 20);
  assert(qd_park_disk_open(&st, tmpl, 1u << 20, key, derr, sizeof derr) == 0);
  fill_rolling(0x55);
  memset(g_bufs[L.logits], 0xee, VOCAB * 2);
  *(uint32_t *)g_bufs[L.token] = 99;
  fill_rows(0, 4, 0x66);
  uint32_t dp[8] = {10, 11, 12, 13, 14, 15, 16, 17};
  qd_park_disk_save(&st, mock_data, dp, 3, 4);
  qd_park_disk_save(&st, mock_data, dp, 4, 4);
  qd_park_free(&st);

  fill_rolling(0);
  memset(g_bufs[L.logits], 0xaa, VOCAB * 2);
  *(uint32_t *)g_bufs[L.token] = 42;
  fill_rows(0, 4, 0);
  qd_park_init(&st, &L, 1, 1u << 20);
  assert(qd_park_disk_open(&st, tmpl, 1u << 20, key, derr, sizeof derr) == 0);
  assert(qd_park_disk_resume(&st, mock_data, dp, 3, 4) == 0);
  assert(qd_park_disk_resume(&st, mock_data, dp, 7, 4) == 4);
  for (uint32_t v = 0; v < L.visits; ++v)
    if (L.state[v].kind == 'L') {
      assert(((uint8_t *)g_bufs[L.state[v].a])[0] == 0x55);
      assert(((uint8_t *)g_bufs[L.state[v].b])[0] == 0x56);
    }
  assert(rows_are(0, 4, 0x66));
  assert(((uint8_t *)g_bufs[L.logits])[0] == 0xaa);
  assert(*(uint32_t *)g_bufs[L.token] == 42);
  uint8_t bad_key[32];
  qp_namespace_hash("qwen3_5", "test", "nvfp4-d0-l0-n0", 1, bad_key);
  memcpy(st.disk_key, bad_key, sizeof bad_key);
  assert(qd_park_disk_resume(&st, mock_data, dp, 7, 4) == 0);
  qd_park_free(&st);
  rm_store(tmpl, "qwen35-v1");

  // Sidecar directory changes must invalidate qd_park_disk_key.
  char mtmpl[] = "/tmp/quench_q35_model_XXXXXX";
  assert(mkdtemp(mtmpl) != NULL);
  char side[512], shard[512], lib[512];
  snprintf(side, sizeof side, "%s/loopres_adapter", mtmpl);
  assert(mkdir(side, 0700) == 0);
  snprintf(shard, sizeof shard, "%s/model.safetensors", mtmpl);
  snprintf(lib, sizeof lib, "%s/stages.metallib", mtmpl);
  FILE *fp = fopen(shard, "wb");
  assert(fp && fputs("base", fp) >= 0 && fclose(fp) == 0);
  fp = fopen(lib, "wb");
  assert(fp && fputs("lib", fp) >= 0 && fclose(fp) == 0);
  char adapter[512];
  snprintf(adapter, sizeof adapter, "%s/adapter.safetensors", side);
  fp = fopen(adapter, "wb");
  assert(fp && fputs("v1", fp) >= 0 && fclose(fp) == 0);
  uint8_t k_none[32], k_v1[32], k_v2[32], k_flag[32];
  assert(!qd_park_disk_key(mtmpl, NULL, lib, 0, 0, 0, 0, 0, 0, 4096, 512, k_none));
  assert(!qd_park_disk_key(mtmpl, side, lib, 0, 0, 1, 1, 0, 0, 4096, 512, k_v1));
  assert(!qd_park_disk_key(mtmpl, side, lib, 0, 0, 1, 0, 0, 0, 4096, 512, k_flag));
  assert(memcmp(k_none, k_v1, 32) != 0);
  assert(memcmp(k_v1, k_flag, 32) != 0);
  fp = fopen(adapter, "wb");
  assert(fp && fputs("v2-longer", fp) >= 0 && fclose(fp) == 0);
  // So must the prefill route and INT8 prefill mode: their states round differently.
  uint8_t k_route[32], k_i8_row[32], k_i8_mx[32];
  assert(!qd_park_disk_key(mtmpl, side, lib, 0, 0, 1, 1, 0, 1, 4096, 512, k_route));
  assert(memcmp(k_route, k_v1, 32));
  assert(!qd_park_disk_key(mtmpl, side, lib, 0, 0, 1, 1, 0, 2, 4096, 512, k_i8_row));
  assert(!qd_park_disk_key(mtmpl, side, lib, 0, 0, 1, 1, 0, 3, 4096, 512, k_i8_mx));
  assert(memcmp(k_i8_row, k_v1, 32) && memcmp(k_i8_mx, k_route, 32) &&
         memcmp(k_i8_row, k_i8_mx, 32));
  assert(!qd_park_disk_key(mtmpl, side, lib, 0, 0, 1, 1, 0, 0, 4096, 512, k_v2));
  assert(memcmp(k_v1, k_v2, 32) != 0);
  assert(!unlink(adapter) && !rmdir(side) && !unlink(shard) && !unlink(lib) &&
         !rmdir(mtmpl));

  for (unsigned i = 1; i < id; ++i)
    free(g_bufs[i]);
  puts("conversation_park_test: all checks passed");
  return 0;
}
