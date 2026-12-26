// Exercise the production selector with tiny synthetic codebooks.
#include "../src/dflash.c"
#include "../src/draft_costs.h"
#include <assert.h>

static void measured_width(void) {
  const char json[] = "{\"version\":1,\"key\":\"mac\",\"cap\":4,\"position\":512,"
                      "\"ms\":[1,2,3,20,6]}";
  qd_draft_costs c = {0};
  assert(!qd_cost_parse(json, strlen(json), "mac", 4, &c));
  const float high[] = {1, 1, 1}, low[] = {0, 0, 0};
  assert(qd_measured_rows(&c, low, 4) == 1); // use the plain step
  assert(qd_measured_rows(&c, high, 1) == 1);
  assert(qd_measured_rows(&c, high, 3) == 2); // never exceed room
  assert(qd_measured_rows(&c, high, 16) == 4); // recover past an expensive width
  c.ms[0] = 0.01; // cheaper proposal shifts the best rate towards the short pass
  assert(qd_measured_rows(&c, high, 4) == 2);
  c.ms[2] = c.ms[1];
  assert(qd_measured_rows(&c, low, 4) == 1); // a tie
  assert(qd_cost_parse(json, strlen(json), "other", 4, &c));
  assert(qd_cost_parse(json, strlen(json), "mac", 3, &c));
  assert(qd_cost_parse(json, sizeof json - 2, "mac", 4, &c));
  assert(c.ms[0] == 0.01); // failure leaves the existing curve untouched
  const char *bad[] = {"[1,2,3]", "[1,2,3,4,5,6]", "[0,2,3,4,5]", "[1,-2,3,4,5]",
                       "[1,2,3,4,null]", "[1,2,3,true,5]", "[1,2,3,4,1e999]"};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    char text[160];
    snprintf(text, sizeof text, "{\"version\":1,\"key\":\"mac\",\"cap\":4,\"position\":0,"
                                "\"ms\":%s}", bad[i]);
    assert(qd_cost_parse(text, strlen(text), "mac", 4, &c));
  }
  c.ms[4] = INFINITY;
  assert(!qd_cost_valid(&c));
  c.ms[4] = NAN;
  assert(!qd_cost_valid(&c));
  c.cap = QD_COST_ROWS + 1;
  assert(!qd_cost_valid(&c));
}

int main(void) {
  measured_width();
  for (uint32_t cap = 1; cap <= 256; ++cap)
    for (uint32_t chunk = 1; chunk <= 2048; chunk *= 2)
      for (uint32_t verify = 1; verify <= 128; verify *= 2) {
        uint32_t rows = qd_work_rows(chunk, verify, cap);
        assert(rows <= cap);
        assert(rows >= chunk || rows == cap);
        assert(rows >= verify || rows == cap);
        assert(rows <= chunk || rows <= verify);
        uint32_t key = qd_prefix_rows_key(chunk, rows);
        assert((key & 65535u) == chunk);
        assert((key >> 16) == (rows > chunk ? rows : 0));
      }
  // Steps cover the prompt. Only a rest below the limit goes in fours.
  for (uint32_t left = 1; left <= 3000; ++left) {
    assert(qd_prompt_rows(2048, 0, left) == (left < 2048 ? left : 2048));
    assert(qd_prompt_rows(2048, 512, left) ==
           (left < 4 ? left : left < 512 ? 4 : left < 2048 ? left : 2048));
    assert(qd_prompt_rows(1024, 1024, left) == (left < 4 ? left : left < 1024 ? 4 : 1024));
    assert(qd_prompt_rows(3, 512, left) == (left < 3 ? left : 3)); // never wider than asked
  }
  // Position counts committed keys. The pending ID uses the first row.
  const uint32_t ends[] = {1023, 1024, 2051, 8192, 32768, 65536};
  for (uint32_t pos = 0; pos <= 65537; ++pos)
    for (uint32_t left = 1; left <= 8; ++left) {
      uint32_t rows = qd_verify_span(pos, left);
      assert(rows && rows <= left);
      int cut = 0;
      for (unsigned i = 0; i < sizeof ends / sizeof ends[0]; ++i) {
        assert(pos >= ends[i] || pos + rows <= ends[i]);
        cut |= pos + rows == ends[i];
      }
      assert(rows == left || cut);
    }
  assert(qd_verify_span(1022, 4096) == 1);
  assert(qd_verify_span(1023, 4096) == 1);
  assert(qd_verify_span(2048, 4096) == 3);
  assert(qd_verify_span(2051, 4096) == 4096);
  assert(qd_verify_span(1024, 0) == 0);

  qd_dspark_feedback narrow = {0}, wide = {0}, misses = {0};
  for (uint32_t i = 0; i < 12; ++i) {
    assert(!wide.resume && !misses.resume);
    qd_dspark_observe(&narrow, 2, 1, 2 * i + 2);
    qd_dspark_observe(&wide, 7, 1, 2 * i + 2);
    qd_dspark_observe(&misses, 1, 0, i + 1);
  }
  assert(!narrow.resume && wide.resume == 56 && misses.resume == 44);
  assert(!wide.offered && !wide.hits && !wide.blocks);
  for (uint32_t i = 0; i < 12; ++i)
    qd_dspark_observe(&wide, 7, 5, 56 + 6 * (i + 1));
  assert(wide.resume == 56); // a productive window does not extend the pause

  static const uint16_t zero[2 * QD_DFLASH_RANK];
  const qd_dflash df = {.vocab_size = 2, .pred_cb = zero, .succ_cb = zero};
  uint16_t h[7 * QD_DFLASH_RANK] = {0};
  uint32_t candidates[7 * 16] = {0}, drafts[7];
  float scores[7 * 16], conf[7], uniforms[7] = {0}, q[7 * 16];
  for (int i = 0; i < 7; ++i) {
    for (int k = 0; k < 16; ++k)
      scores[i * 16 + k] = -INFINITY;
    candidates[i * 16 + 1] = 1;
    scores[i * 16] = i == 2 ? logf(9) : logf(1.5f);
    scores[i * 16 + 1] = 0;
  }
  // p == q: the third output must have probability .90, even when
  // inclusion is borderline. Vary the third draw over a uniform grid.
  unsigned common = 0, width = 0;
  for (unsigned i = 0; i < 10000; ++i) {
    uniforms[2] = ((float)i + .5f) / 10000;
    qd_dflash_select(&df, 0, candidates, scores, 16, h, 0, 1, uniforms, drafts, q, conf);
    unsigned rows = qd_dflash_choose_rows(conf, 4, 3, 1);
    if (!i)
      width = rows;
    assert(width == rows && fabsf(conf[2] - .82f) < 1e-5f);
    assert(rows == 4);
    common += drafts[2] == 0;
  }
  assert(common == 9000);
  // Never revisit a rejected slot using later, conditional predictions.
  float tail[7] = {.6f, .6f, .4f, 1, 1, 1, 1};
  for (unsigned n = 4; n <= 8; ++n)
    assert(qd_dflash_choose_rows(tail, n, 3, 1) == 3);
  // The shortlist: one ID outside it in the last 64 selects the whole head.
  uint32_t ids[100] = {0};
  assert(qd_dflash_use_shortlist(ids, 0) && qd_dflash_use_shortlist(ids, 100));
  ids[36] = QD_DFLASH_SHORT;
  assert(!qd_dflash_use_shortlist(ids, 100) && !qd_dflash_use_shortlist(ids, 37));
  assert(qd_dflash_use_shortlist(ids, 36));
  ids[36] = 0, ids[35] = QD_DFLASH_SHORT;
  assert(qd_dflash_use_shortlist(ids, 100));
  ids[99] = Q4_VOCAB_IDS - QD_DFLASH_TAIL;
  assert(qd_dflash_use_shortlist(ids, 100));
  ids[99] -= 1;
  assert(!qd_dflash_use_shortlist(ids, 100));
  assert(qd_dflash_shortlist_id(QD_DFLASH_SHORT - 1) == QD_DFLASH_SHORT - 1);
  assert(qd_dflash_shortlist_id(QD_DFLASH_SHORT) == Q4_VOCAB_IDS - QD_DFLASH_TAIL);
  assert(qd_dflash_shortlist_id(QD_DFLASH_SHORT + QD_DFLASH_TAIL - 1) == Q4_VOCAB_IDS - 1);
  puts("sampled width: 9000/10000, independent of draw and suffix");
}
