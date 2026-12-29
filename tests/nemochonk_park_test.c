// NemoChonk host-RAM parking without Metal: parking on a switch, restores at
// the prompt snapshot (never the decoded rows), selection by the prompt each
// conversation can resume, budgets and memory-pressure shedding.
#include "../src/nemochonk_park.h"
#include "../src/park_shed.h"
#include "../src/stage_device.h"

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

enum { CAP = 8, BUFS = 16 };
static nk_forward f;
static unsigned char *buffers[BUFS];
static size_t sizes[BUFS];
// Buffer handles: GDP block 0 (1, 2), attention block 1 (3 k, 4 v, 5 ik,
// 6 iks), GDP block 2 (7, 8), logits 9, token 10. With an MTP head also the
// last row it reads (11) and its attention cache (12 k, 13 v, 14 ik, 15 iks).
static unsigned buffers_used(void) { return f.tail ? 16 : 11; }
static int in_rows(unsigned i) { return (i >= 3 && i <= 6) || i >= 12; }

static void *data(unsigned index) {
  assert(index > 0 && index < buffers_used());
  assert(!in_rows(index));
  return buffers[index];
}

// K, V and index keys have two spans separated by a gap after row 2.
// Index scales remain contiguous. Simulate a missing second index span.
static int unmapped;
static unsigned char *row_at(unsigned index, uint32_t row) {
  return buffers[index] + (row + (index != 6 && index != 15 && row >= 2)) * (sizes[index] / CAP);
}

void *stage_span(unsigned index, size_t offset, size_t *bytes) {
  assert(in_rows(index) && index < buffers_used());
  size_t stride = sizes[index] / CAP;
  assert(offset % stride == 0);
  if (offset >= sizes[index] || (unmapped && index == 5 && offset >= 2 * stride))
    return NULL;
  size_t end = index != 6 && index != 15 && offset < 2 * stride ? 2 * stride : sizes[index];
  *bytes = end - offset;
  return row_at(index, (uint32_t)(offset / stride));
}

// Rolling state (GDP, logits, token) takes tag + handle.
static void paint_rolling(unsigned tag) {
  for (unsigned i = 1; i < buffers_used(); ++i)
    if (!in_rows(i))
      memset(buffers[i], (int)(tag + i), sizes[i]);
}

static int rolling_is(unsigned tag) {
  for (unsigned i = 1; i < buffers_used(); ++i)
    if (!in_rows(i))
      for (size_t j = 0; j < sizes[i]; ++j)
        if (buffers[i][j] != (unsigned char)(tag + i))
          return 0;
  return 1;
}

// Attention rows [from, to) take v in all four caches.
static void paint_rows(uint32_t from, uint32_t to, unsigned char v) {
  for (unsigned i = 3; i < buffers_used(); ++i)
    if (in_rows(i))
    for (uint32_t row = from; row < to; ++row)
      memset(row_at(i, row), v + i, sizes[i] / CAP);
}

static int rows_are(uint32_t from, uint32_t to, unsigned char v) {
  for (unsigned i = 3; i < buffers_used(); ++i)
    if (in_rows(i))
    for (uint32_t row = from; row < to; ++row)
      for (size_t j = 0; j < sizes[i] / CAP; ++j)
        if (row_at(i, row)[j] != (unsigned char)(v + i))
          return 0;
  return 1;
}

static nk_park_store park;
static nk_prefix live;

// What nemochonk.c does for a reused request.
static qd_engine_result resume(const uint32_t *ids, uint32_t n) {
  qd_engine_result r = {0};
  int parked = nk_park_select(&park, &live, &f, data, ids, n, &r);
  assert(parked >= 0);
  uint32_t shared = r.shared;
  nk_prefix_resume(&live, &f, data, ids, n, &r);
  if (r.shared < shared)
    r.shared = shared;
  if (parked)
    r.reuse_source = QD_REUSE_PARKED;
  return r;
}

static void check_turn(void) {
  paint_rolling(10);
  paint_rows(0, 2, 20);
  paint_rows(2, 5, 30);
  size_t bytes = nk_park_turn_bytes(&f, 5);
  unsigned char *buf = malloc(bytes);
  assert(buf && !nk_park_turn_transfer(&f, data, buf, 5, 0));
  // Original packed format: both GDP layers, then K, V, index keys and scales.
  size_t at = 0;
  // An MTP head adds its last row to the state and its cache to the rows.
  const unsigned order[] = {1, 2, 7, 8, 11, 3, 4, 5, 6, 12, 13, 14, 15};
  for (size_t j = 0; j < sizeof order / sizeof *order; ++j) {
    unsigned h = order[j];
    if (h >= buffers_used())
      continue;
    if (!in_rows(h)) {
      assert(!memcmp(buf + at, buffers[h], sizes[h]));
      at += sizes[h];
    } else {
      size_t stride = sizes[h] / CAP;
      for (size_t k = 0; k < 5 * stride; ++k)
        assert(buf[at++] == (k < 2 * stride ? 20 : 30) + h);
    }
  }
  assert(at == bytes);
  paint_rolling(0);
  paint_rows(0, CAP, 0);
  unmapped = 1;
  assert(nk_park_turn_transfer(&f, data, buf, 5, 1) < 0);
  assert(rolling_is(0) && rows_are(0, CAP, 0));
  unmapped = 0;
  assert(!nk_park_turn_transfer(&f, data, buf, 5, 1));
  assert(rows_are(0, 2, 20) && rows_are(2, 5, 30) && rows_are(5, CAP, 0));
  assert(buffers[1][0] == 11 && buffers[8][0] == 18 && buffers[9][0] == 9);
  free(buf);
}

static void run(int mtp) {
  f = (nk_forward){0};
  if (mtp) {
    f.tail = 11;
    f.draft = (nca_cache){.k = 12, .v = 13, .ik = 14, .iks = 15, .cap = CAP};
  }
  f.d.res.dim = 64;
  f.capacity = CAP;
  f.blocks = 3;
  f.vocab = 63;
  f.logits = 9;
  f.token = 10;
  f.d.gdp = (ncg_dims){.heads = 1, .key_dim = 128, .value_dim = 16,
                        .householder = 1, .conv = 4, .dim = 64};
  f.d.attn = (nca_dims){.heads = 2, .head_dim = 16, .kv_heads = 1, .index_dim = 128};
  f.block[0].mixer = f.block[2].mixer = NCR_MIX_GDP;
  f.block[0].gdp_cache = (ncg_cache){.state = 1, .conv = 2};
  f.block[1].mixer = NCR_MIX_ATTN;
  f.block[1].attn_cache = (nca_cache){.k = 3, .v = 4, .ik = 5, .iks = 6, .cap = CAP};
  f.block[2].gdp_cache = (ncg_cache){.state = 7, .conv = 8};
  sizes[1] = sizes[7] = ncg_state_bytes(&f.d.gdp);
  sizes[2] = sizes[8] = ncg_conv_bytes(&f.d.gdp);
  sizes[3] = sizes[4] = (size_t)CAP * f.d.attn.head_dim * 2;
  sizes[5] = (size_t)CAP * f.d.attn.index_dim;
  sizes[6] = (size_t)CAP * 4;
  sizes[9] = f.vocab * 2;
  sizes[10] = 4;
  sizes[11] = f.d.res.dim * 2;
  memcpy(sizes + 12, sizes + 3, 4 * sizeof *sizes);
  for (unsigned i = 1; i < buffers_used(); ++i) {
    size_t gap = in_rows(i) && i != 6 && i != 15 ? sizes[i] / CAP : 0;
    assert((buffers[i] = calloc(1, sizes[i] + gap)));
  }
  assert(nk_park_state_bytes(&f, 0) == sizes[1] + sizes[2] + sizes[7] + sizes[8] + sizes[9] + 4 +
                                         (mtp ? sizes[11] : 0));
  assert(nk_park_state_bytes(&f, 2) ==
         nk_park_state_bytes(&f, 0) + (mtp ? 4 : 2) * (sizes[3] + sizes[4] + sizes[5] + sizes[6]) / CAP);

  check_turn();
  nk_park_init(&park, 1, 1u << 20); // one slot: restores swap atomically
  const uint32_t a[] = {1, 2, 3, 4, 5, 6, 7, 8};
  qd_engine_result r = resume(a, 3);
  assert(!r.reused && r.reuse_source == QD_REUSE_NONE && !r.parked);
  paint_rolling(10);
  paint_rows(0, 3, 0x10);
  nk_prefix_save(&live, &f, data, a, 3, 0);
  paint_rolling(20); // decode feeds 4 back
  paint_rows(3, 4, 0x20);
  nk_prefix_push(&live, 4);

  // Another conversation parks A (prompt 3, four IDs fed): its IDs, prompt
  // snapshot and the three rows below the prompt, not the decoded row.
  const uint32_t b[] = {9, 10, 11, 12, 13};
  r = resume(b, 4);
  assert(!r.reused && r.reuse_source == QD_REUSE_NONE && r.parked == 1);
  assert(r.parked_bytes == nk_park_state_bytes(&f, 3) + 4 * sizeof(uint32_t));
  assert(!live.length && park.list[0].p.length == 4 && park.list[0].p.prompt == 3);
  paint_rolling(30);
  paint_rows(0, 4, 0x30);
  nk_prefix_save(&live, &f, data, b, 4, 0);
  paint_rolling(40);
  paint_rows(4, 5, 0x40);
  nk_prefix_push(&live, 13);

  // A comes back at the end of its prompt: the prompt's rows and snapshot,
  // and the request replays 4 and 77 as prefill. B is parked.
  const uint32_t a2[] = {1, 2, 3, 4, 77};
  r = resume(a2, 5);
  assert(r.reused == 3 && r.reuse_source == QD_REUSE_PARKED && r.parked == 1 && r.shared == 4);
  assert(rolling_is(10) && rows_are(0, 3, 0x10) && rows_are(3, 4, 0x30) &&
         rows_are(4, 5, 0x40));
  assert(live.capacity == CAP && live.length == 3 && live.prompt == 3);
  paint_rolling(50);
  nk_prefix_save(&live, &f, data, a2, 5, 3);
  nk_prefix_push(&live, 6);

  // B's prompt again: parked, at its prompt snapshot (B fed 13 after it).
  r = resume(b, 4);
  assert(r.reused == 4 && r.reuse_source == QD_REUSE_PARKED && rolling_is(30) &&
         rows_are(0, 4, 0x30));
  nk_prefix_save(&live, &f, data, b, 4, 4);

  // Leaving the parked prompt: cold, and the live conversation is parked.
  const uint32_t c[] = {1, 2, 99};
  r = resume(c, 3);
  assert(!r.reused && r.reuse_source == QD_REUSE_NONE && r.shared == 2 && r.parked == 1);
  nk_park_free(&park);
  nk_prefix_clear(&live);

  // Failed copies cannot publish a partial snapshot or leave a prefix live.
  nk_park_init(&park, 1, 1u << 20);
  nk_prefix_save(&live, &f, data, a, 4, 0);
  unmapped = 1;
  r = (qd_engine_result){0};
  assert(nk_park_select(&park, &live, &f, data, b, 4, &r) < 0);
  assert(!live.length && !park.count && !park.bytes);
  unmapped = 0;
  nk_prefix_save(&live, &f, data, a, 4, 0);
  resume(b, 4);
  assert(park.count == 1);
  unmapped = 1;
  assert(nk_park_select(&park, &live, &f, data, a, 4, &r) < 0);
  assert(!live.length && !park.count && !park.bytes);
  unmapped = 0;
  nk_park_free(&park);

  // Selection compares what each conversation can resume, at most its
  // prompt: a parked 4-ID prompt beats a live 2-ID prompt whose reply
  // matches 6 IDs of the request.
  nk_park_init(&park, 2, 1u << 20);
  const uint32_t p1[] = {1, 2, 3, 4}, x[] = {1, 2}, q[] = {1, 2, 3, 4, 5, 6, 7};
  resume(p1, 4);
  paint_rolling(60);
  paint_rows(0, 4, 0x50);
  nk_prefix_save(&live, &f, data, p1, 4, 0);
  nk_prefix_push(&live, 50);
  r = resume(x, 2); // ends inside p1's prompt: cold, parks p1
  assert(!r.reused && r.parked == 1 && r.shared == 2);
  paint_rolling(70);
  paint_rows(0, 2, 0x60);
  nk_prefix_save(&live, &f, data, x, 2, 0);
  for (uint32_t id = 3; id <= 6; ++id)
    nk_prefix_push(&live, id);
  {
    uint32_t shared = 0;
    assert(nk_prefix_match(&live, q, 7, &shared) == 2 && shared == 6);
  }
  r = resume(q, 7);
  assert(r.reused == 4 && r.reuse_source == QD_REUSE_PARKED && r.shared == 6 && r.parked == 1);
  assert(rolling_is(60) && rows_are(0, 4, 0x50));
  // The live one was parked with its 2-ID prompt and comes back for it.
  assert(park.list[0].p.prompt == 2 && park.list[0].p.length == 6);
  nk_prefix_save(&live, &f, data, q, 7, 4);
  r = resume(x, 2);
  assert(r.reused == 2 && r.reuse_source == QD_REUSE_PARKED && rolling_is(70) &&
         rows_are(0, 2, 0x60));
  nk_park_free(&park);
  nk_prefix_clear(&live);

  // Too large for park_bytes: not parked, stays live and is overwritten.
  nk_park_init(&park, 2, 64);
  resume(a, 3);
  nk_prefix_save(&live, &f, data, a, 3, 0);
  r = resume(b, 4);
  assert(!r.parked && !r.parked_bytes && live.length == 3);
  nk_park_free(&park);
  nk_prefix_clear(&live);

  // park_count bounds the list (oldest out); shedding never drops live.
  nk_park_init(&park, 2, 1u << 20);
  const uint32_t d[3][2] = {{20, 21}, {30, 31}, {40, 41}};
  for (int i = 0; i < 3; ++i) {
    resume(d[i], 2);
    paint_rolling(60 + 10 * i);
    nk_prefix_save(&live, &f, data, d[i], 2, 0);
  }
  r = resume(b, 4);
  assert(r.parked == 2 && park.list[0].p.ids[0] == 30 && park.list[1].p.ids[0] == 40);
  nk_prefix_save(&live, &f, data, b, 4, 0);
  r = resume(d[1], 2);
  assert(r.reuse_source == QD_REUSE_PARKED && r.reused == 2 && rolling_is(70));
  uint64_t total = park.bytes, freed = 0;
  assert(park.count == 2);
  // A warning drops the least recent (the smaller d[2]) until at most half
  // remains: here both.
  uint32_t first = nk_park_shed(&park, QD_SHED_WARN, &freed);
  assert(first >= 1 && freed && freed <= total);
  assert(park.count == 2 - first && park.bytes == total - freed);
  assert(nk_park_shed(&park, QD_SHED_CRITICAL, &freed) == 2 - first && !park.count &&
         !park.bytes);
  assert(nk_park_shed(&park, QD_SHED_CRITICAL, &freed) == 0 && !freed);
  r = resume(d[1], 2);
  assert(r.reuse_source == QD_REUSE_EXACT && r.reused == 2);
  nk_park_free(&park);
  nk_prefix_clear(&live);

  // Without park_count nothing is copied: the old single-stream behaviour.
  nk_park_init(&park, 0, 1u << 20);
  resume(a, 3);
  nk_prefix_save(&live, &f, data, a, 3, 0);
  r = resume(b, 4);
  assert(!r.reused && !r.parked && !r.park_s);
  nk_park_free(&park);
  nk_prefix_clear(&live);

  // Disk persistence: aligned cold prompt prefix round-trip across stores,
  // excluding logits/token bytes and validating chunk alignment + namespace.
  char tmpl[] = "/tmp/quench_nk_disk_XXXXXX";
  assert(mkdtemp(tmpl) != NULL);
  assert(chmod(tmpl, 0700) == 0);
  uint8_t key[32];
  qp_namespace_hash("mistral5", "test", "bf16", 1, key);
  char derr[160] = "";
  nk_park_init(&park, 1, 1u << 20);
  assert(nk_park_disk_open(&park, tmpl, 1u << 20, key, derr, sizeof derr) == 0);
  paint_rolling(0x50);
  memset(buffers[9], 0xee, sizes[9]);
  *(uint32_t *)buffers[10] = 99;
  paint_rows(0, 4, 0x60);
  nk_park_disk_save(&park, &f, data, a, 3, 4);
  unmapped = 1;
  nk_park_disk_save(&park, &f, data, a, 4, 4);
  unmapped = 0;
  assert(!nk_park_disk_resume(&park, &f, data, a, 4, 4));
  nk_park_disk_save(&park, &f, data, a, 4, 4);
  nk_park_free(&park);

  paint_rolling(0);
  memset(buffers[9], 0xaa, sizes[9]);
  *(uint32_t *)buffers[10] = 42;
  paint_rows(0, 4, 0);
  nk_park_init(&park, 1, 1u << 20);
  assert(nk_park_disk_open(&park, tmpl, 1u << 20, key, derr, sizeof derr) == 0);
  assert(nk_park_disk_resume(&park, &f, data, a, 3, 4) == 0);
  unmapped = 1;
  assert(!nk_park_disk_resume(&park, &f, data, a, 7, 4));
  assert(rows_are(0, 4, 0) && buffers[1][0] == 1);
  unmapped = 0;
  assert(nk_park_disk_resume(&park, &f, data, a, 7, 4) == 4);
  for (unsigned i = 1; i < buffers_used(); ++i)
    if (!in_rows(i) && i != 9 && i != 10)
      assert(buffers[i][0] == (unsigned char)(0x50 + i));
  assert(rows_are(0, 4, 0x60));
  assert(buffers[9][0] == 0xaa && *(uint32_t *)buffers[10] == 42);
  uint8_t bad_key[32];
  qp_namespace_hash("mistral5", "test", "other", 1, bad_key);
  memcpy(park.disk_key, bad_key, sizeof bad_key);
  assert(nk_park_disk_resume(&park, &f, data, a, 7, 4) == 0);
  nk_park_free(&park);
  rm_store(tmpl, "nemochonk-v1");

  for (unsigned i = 1; i < buffers_used(); ++i)
    free(buffers[i]);
}

static void write_file(const char *path, const char *text) {
  FILE *f = fopen(path, "w");
  assert(f && fputs(text, f) >= 0 && !fclose(f));
}

// Another MTP companion must not read the rows of the one before.
static void test_disk_key(void) {
  char dir[] = "/tmp/quench_nk_key_XXXXXX", model[64], heads[64], head[80];
  assert(mkdtemp(dir));
  snprintf(model, sizeof model, "%s/model.gguf", dir);
  snprintf(heads, sizeof heads, "%s/companions", dir);
  snprintf(head, sizeof head, "%s/mtp.gguf", heads);
  assert(!mkdir(heads, 0700));
  write_file(model, "model");
  write_file(head, "head");
  uint8_t plain[32], mtp[32], same[32], other[32];
  assert(!nk_park_disk_key(dir, NULL, model, 64, 4, plain));
  assert(!nk_park_disk_key(dir, heads, model, 64, 4, mtp));
  assert(!nk_park_disk_key(dir, heads, model, 64, 4, same));
  write_file(head, "another head");
  assert(!nk_park_disk_key(dir, heads, model, 64, 4, other));
  assert(memcmp(plain, mtp, 32) && !memcmp(mtp, same, 32) && memcmp(mtp, other, 32));
  assert(!unlink(head) && !rmdir(heads) && !unlink(model) && !rmdir(dir));
}

int main(void) {
  test_disk_key();
  run(0);
  run(1);
  puts("nemochonk_park_test: all checks passed");
  return 0;
}
