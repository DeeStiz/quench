// Pure-C23 tests for src/park_store.c (no model, no GPU).
#include "../src/park_store.h"
#include "file_cache.h"

#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void flip_last_byte_of_smallest(const char *dir) {
  DIR *d = opendir(dir);
  assert(d);
  char target[512] = "";
  off_t best = -1;
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    size_t len = strlen(ent->d_name);
    if (len != 68 || strcmp(ent->d_name + 64, ".qpk") != 0)
      continue;
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, ent->d_name);
    struct stat st;
    if (!stat(path, &st) && (best < 0 || st.st_size < best)) {
      best = st.st_size;
      snprintf(target, sizeof target, "%s", path);
    }
  }
  closedir(d);
  assert(target[0] && best > 0);
  int fd = open(target, O_RDWR);
  assert(fd >= 0);
  unsigned char byte = 0;
  assert(pread(fd, &byte, 1, best - 1) == 1);
  byte ^= 1;
  assert(pwrite(fd, &byte, 1, best - 1) == 1);
  close(fd);
}

static void rm_tree(const char *dir) {
  DIR *d = opendir(dir);
  if (!d)
    return;
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    if (!strcmp(ent->d_name, ".") || !strcmp(ent->d_name, ".."))
      continue;
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, ent->d_name);
    (void)unlink(path);
  }
  closedir(d);
  (void)rmdir(dir);
}

static void hex(const uint8_t d[32], char out[65]) {
  static const char *h = "0123456789abcdef";
  for (int i = 0; i < 32; ++i) {
    out[i * 2] = h[d[i] >> 4];
    out[i * 2 + 1] = h[d[i] & 15];
  }
  out[64] = 0;
}

static void test_sha256(void) {
  uint8_t d[32];
  char s[65];
  qp_sha256("", 0, d);
  hex(d, s);
  assert(!strcmp(s, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

  static char a[1000000];
  memset(a, 'a', sizeof a);
  qp_sha256(a, sizeof a, d);
  hex(d, s);
  assert(!strcmp(s, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));

  qp_sha256("abc", 3, d);
  hex(d, s);
  assert(!strcmp(s, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
}

static void test_store_lifecycle(void) {
  char tmpl[] = "/tmp/quench_park_store_XXXXXX";
  char *dir = mkdtemp(tmpl);
  assert(dir);

  // Disabled store returns NULL.
  char err[256] = "";
  assert(!qp_store_open(dir, 0, err, sizeof err));

  // Leave a stale temp file; open() must remove it.
  char stale[512];
  snprintf(stale, sizeof stale, "%s/.tmp.9999.1", dir);
  int sfd = open(stale, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  assert(sfd >= 0);
  close(sfd);

  qp_store *s = qp_store_open(dir, 1024, err, sizeof err);
  assert(s);
  assert(access(stale, F_OK) != 0);

  uint8_t ns1[32], ns2[32];
  qp_namespace_hash("qwen4", "digest-a", "bf16", 1, ns1);
  qp_namespace_hash("qwen4", "digest-a", "nvfp4", 1, ns2);
  assert(memcmp(ns1, ns2, 32) != 0);

  uint32_t ids1[] = {10, 20, 30, 40};
  uint32_t ids2[] = {10, 20, 30, 40, 50, 60};
  char p1[128], p2[128], buf[256];
  memset(p1, 'A', sizeof p1);
  memset(p2, 'B', sizeof p2);

  assert(qp_store_put(s, ns1, ids1, 4, p1, sizeof p1, err, sizeof err) == 1);
  assert(qp_store_put(s, ns1, ids2, 6, p2, sizeof p2, err, sizeof err) == 1);

  // Oversized single entry is skipped cleanly (returns 0).
  char huge[2048] = {0};
  assert(qp_store_put(s, ns1, ids1, 1, huge, sizeof huge, err, sizeof err) == 0);

  // Buffer-too-small returns 0 with required size.
  size_t need = 0;
  assert(qp_store_get(s, ns1, ids1, 4, buf, 16, &need) == 0);
  assert(need == sizeof p1);

  // Exact hit & namespace isolation.
  assert(qp_store_get(s, ns1, ids1, 4, buf, sizeof buf, &need) == 1);
  assert(need == sizeof p1 && !memcmp(buf, p1, sizeof p1));
  assert(qp_store_get(s, ns2, ids1, 4, buf, sizeof buf, &need) == 0);

  // Longest prefix lookup.
  uint32_t query[] = {10, 20, 30, 40, 50, 60, 70};
  uint32_t pref = 0;
  assert(qp_store_find_prefix(s, ns1, query, 7, &pref) == 1 && pref == 6);
  assert(qp_store_find_prefix(s, ns1, query, 5, &pref) == 1 && pref == 4);
  assert(qp_store_find_prefix(s, ns1, query, 3, &pref) == 0 && pref == 0);
  assert(qp_store_find_prefix(s, ns2, query, 7, &pref) == 0 && pref == 0);

  // Restart persistence: close and reopen.
  qp_store_close(s);
  s = qp_store_open(dir, 1024, err, sizeof err);
  assert(s);
  qp_stats st;
  qp_store_stats(s, &st);
  assert(st.entries == 2);
  assert(qp_store_get(s, ns1, ids2, 6, buf, sizeof buf, &need) == 1);
  assert(need == sizeof p2 && !memcmp(buf, p2, sizeof p2));

  // LRU eviction under tight budget: touch ids1 so ids2 becomes oldest.
  assert(qp_store_get(s, ns1, ids1, 4, buf, sizeof buf, &need) == 1);
  char p3[400];
  memset(p3, 'C', sizeof p3);
  uint32_t ids3[] = {1, 2};
  assert(qp_store_put(s, ns1, ids3, 2, p3, sizeof p3, err, sizeof err) == 1);
  char p4[400];
  memset(p4, 'D', sizeof p4);
  uint32_t ids4[] = {3, 4};
  assert(qp_store_put(s, ns1, ids4, 2, p4, sizeof p4, err, sizeof err) == 1);
  qp_store_stats(s, &st);
  assert(st.bytes <= 1024 && st.evictions >= 1);
  assert(qp_store_get(s, ns1, ids2, 6, buf, sizeof buf, &need) == 0);

  // Corrupt one stored file's payload byte; get must reject and unlink it.
  // Write a fresh small entry and flip a byte in its file.
  char p5[64];
  memset(p5, 'E', sizeof p5);
  uint32_t ids5[] = {99};
  assert(qp_store_put(s, ns1, ids5, 1, p5, sizeof p5, err, sizeof err) == 1);
  qp_store_close(s);

  flip_last_byte_of_smallest(dir);

  s = qp_store_open(dir, 1024, err, sizeof err);
  assert(s);
  assert(qp_store_get(s, ns1, ids5, 1, buf, sizeof buf, &need) == 0);
  qp_store_stats(s, &st);
  assert(st.corruptions >= 1);
  qp_store_close(s);

  rm_tree(dir);
}

// Set the modification time of the stored entry of about `size` bytes.
static void set_mtime(const char *dir, off_t size, time_t sec, long nsec) {
  DIR *d = opendir(dir);
  assert(d);
  struct dirent *ent;
  int found = 0;
  while ((ent = readdir(d)) != NULL) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, ent->d_name);
    struct stat st;
    if (stat(path, &st) || !S_ISREG(st.st_mode) || st.st_size / 1000 != size / 1000)
      continue;
    struct timespec t[2] = {{.tv_sec = sec, .tv_nsec = nsec}, {.tv_sec = sec, .tv_nsec = nsec}};
    assert(!utimensat(AT_FDCWD, path, t, 0));
    ++found;
  }
  closedir(d);
  assert(found == 1);
}

// Eviction order survives a restart: a hit or a repeated put counts as use,
// and entries written within one second keep their order.
static void test_recency_after_restart(void) {
  static char p[2000], out[2000];
  uint8_t ns[32];
  qp_namespace_hash("qwen4", "digest-a", "bf16", 1, ns);
  const uint32_t a[] = {1}, b[] = {2}, c[] = {3};
  for (int use = 0; use < 4; ++use) {
    char dir[] = "/tmp/quench_park_store_XXXXXX", err[256] = "";
    assert(mkdtemp(dir));
    size_t n;
    qp_store *s = qp_store_open(dir, 4500, err, sizeof err);
    assert(s);
    assert(qp_store_put(s, ns, a, 1, p, 1000, err, sizeof err) == 1);
    assert(qp_store_put(s, ns, b, 1, p, 2000, err, sizeof err) == 1);
    // a is the older one, except in the last round.
    set_mtime(dir, 1000, 1000000000, use == 3 ? 900 : 100);
    set_mtime(dir, 2000, 1000000000, 500);
    if (use == 0)
      assert(qp_store_get(s, ns, a, 1, out, sizeof out, &n) == 1);
    else if (use == 1)
      assert(qp_store_put(s, ns, a, 1, p, 1000, err, sizeof err) == 1);
    qp_store_close(s);
    assert((s = qp_store_open(dir, 4500, err, sizeof err)));
    assert(qp_store_put(s, ns, c, 1, p, 2000, err, sizeof err) == 1);
    int kept = use != 2;
    assert(qp_store_get(s, ns, a, 1, out, sizeof out, &n) == kept);
    assert(qp_store_get(s, ns, b, 1, out, sizeof out, &n) == !kept);
    qp_store_close(s);
    rm_tree(dir);
  }
}

static int open_only_record(const char *dir) {
  DIR *d = opendir(dir);
  assert(d);
  struct dirent *ent;
  int fd = -1;
  while ((ent = readdir(d)) != NULL)
    if (strlen(ent->d_name) == 68) {
      assert(fd < 0);
      fd = openat(dirfd(d), ent->d_name, O_RDWR);
    }
  closedir(d);
  assert(fd >= 0);
  return fd;
}

// Set the only record's tag to 0, as earlier versions wrote it.
static void clear_tag(const char *dir) {
  int fd = open_only_record(dir);
  const uint8_t none[4] = {0};
  uint8_t tag[4];
  assert(pread(fd, tag, 4, 44) == 4 && tag[0] == 77);
  assert(pwrite(fd, none, 4, 44) == 4 && !close(fd));
}

// Payloads in pieces, tags, the walk over a namespace, holding and dropping.
static void test_records(void) {
  char dir[] = "/tmp/quench_park_store_XXXXXX", err[256] = "";
  assert(mkdtemp(dir));
  uint8_t ns[32], other[32];
  qp_namespace_hash("muse_glimmer_chat", "digest-a", "bf16", 1, ns);
  qp_namespace_hash("muse_glimmer_chat", "digest-b", "bf16", 1, other);
  const uint32_t a[] = {1, 2, 3}, b[] = {1, 2, 3, 4}, c[] = {9};
  static char x[300], y[500], out[1000];
  for (size_t i = 0; i < sizeof y; ++i)
    y[i] = (char)(7 * i), x[i % sizeof x] = (char)i;
  enum { SIZE = QPK_HEADER_BYTES + 3 * 4 + 800 };
  qp_store *s = qp_store_open(dir, 2 * SIZE + 100, err, sizeof err);
  assert(s);

  // Written in pieces, read whole. Read in other pieces.
  qp_span put[] = {{x, sizeof x}, {NULL, 0}, {y, sizeof y}};
  size_t n;
  assert(qp_store_put_spans(s, ns, a, 3, 77, put, 3, err, sizeof err) == 1);
  assert(qp_store_get(s, ns, a, 3, out, sizeof out, &n) == 1 && n == 800);
  assert(!memcmp(out, x, sizeof x) && !memcmp(out + sizeof x, y, sizeof y));
  memset(out, 0, sizeof out);
  qp_span get[] = {{out, 1}, {out + 1, 699}, {out + 700, 100}};
  assert(qp_store_get_spans(s, ns, a, 3, get, 3) == 1);
  assert(!memcmp(out, x, sizeof x) && !memcmp(out + sizeof x, y, sizeof y));
  // Pieces of another total size: refused, and the record stays.
  assert(qp_store_get_spans(s, ns, a, 3, get, 2) == 0);
  assert(qp_store_get_spans(s, ns, a, 3, get, 3) == 1);
  assert(qp_store_put_spans(s, ns, b, 4, 0, (qp_span[]){{NULL, 5}}, 1, err, sizeof err) == -1);

  // The walk sees one namespace, with the tags, also after a restart.
  assert(qp_store_put_spans(s, other, c, 1, 5, put, 3, err, sizeof err) == 1);
  for (int restart = 0; restart < 2; ++restart) {
    qp_record r;
    uint32_t at = 0;
    assert(qp_store_next(s, ns, &at, &r) && r.tag == 77);
    assert(r.id_count == 3 && !memcmp(r.ids, a, sizeof a));
    assert(!qp_store_next(s, ns, &at, &r));
    at = 0;
    assert(qp_store_next(s, other, &at, &r) && r.tag == 5 && r.id_count == 1 && r.ids[0] == 9);
    assert(!qp_store_next(s, other, &at, &r));
    qp_store_close(s);
    assert((s = qp_store_open(dir, 2 * SIZE + 100, err, sizeof err)));
  }
  assert(!qp_store_next(NULL, ns, &(uint32_t){0}, &(qp_record){0}));

  // a is the older one. Held, it stays, and b takes the other's place.
  qp_stats st;
  qp_store_hold(s, ns, a, 3);
  assert(!qp_store_drop(s, ns, a, 3));
  assert(qp_store_put(s, ns, b, 4, out, 800, err, sizeof err) == 1);
  assert(qp_store_get(s, other, c, 1, out, sizeof out, &n) == 0);
  // What fits only in its place is skipped, and drops nothing else.
  static char big[1000];
  assert(qp_store_put(s, ns, c, 1, big, sizeof big, err, sizeof err) == 0);
  qp_store_stats(s, &st);
  assert(st.entries == 2);
  // Letting go counts as a use: now b is the older one.
  qp_store_hold(s, NULL, NULL, 0);
  assert(qp_store_put(s, other, c, 1, out, 800, err, sizeof err) == 1);
  assert(qp_store_get(s, ns, b, 4, out, sizeof out, &n) == 0);
  assert(qp_store_get(s, ns, a, 3, out, sizeof out, &n) == 1);
  // Every use counts up. An expired entry goes first, however recent its use.
  qp_record first, second;
  uint32_t place = 0;
  uint64_t clock = qp_store_clock(s);
  assert(qp_store_next(s, ns, &place, &first) && first.id_count == 3 && first.used == clock);
  assert(qp_store_put(s, ns, b, 4, out, 800, err, sizeof err) == 1); // takes the place of c
  assert(qp_store_next(s, ns, &place, &second) && second.id_count == 4 && second.used > clock);
  qp_store_expire(s, ns, b, 4);
  assert(qp_store_put(s, other, c, 1, out, 800, err, sizeof err) == 1);
  assert(qp_store_get(s, ns, b, 4, out, sizeof out, &n) == 0);
  assert(qp_store_get(s, ns, a, 3, out, sizeof out, &n) == 1);
  // Holding what isn't there holds nothing.
  qp_store_hold(s, ns, b, 4);
  assert(qp_store_drop(s, ns, a, 3) && !qp_store_drop(s, ns, a, 3));
  assert(qp_store_drop(s, other, c, 1));
  qp_store_stats(s, &st);
  assert(!st.entries && !st.bytes);

  // Files of earlier versions have no tag.
  assert(qp_store_put_spans(s, ns, a, 3, 77, put, 3, err, sizeof err) == 1);
  qp_store_close(s);
  clear_tag(dir);
  assert((s = qp_store_open(dir, 2 * SIZE, err, sizeof err)));
  qp_record r;
  assert(qp_store_next(s, ns, &(uint32_t){0}, &r) && !r.tag && r.id_count == 3);
  assert(qp_store_get(s, ns, a, 3, out, sizeof out, &n) == 1 && n == 800);
  qp_store_close(s);
  rm_tree(dir);
}

// Longer than the 8 MiB that are read at once. On macOS nothing of it may stay in
// the file cache, or a long conversation takes its memory twice.
static void test_large_record(void) {
  char dir[] = "/tmp/quench_park_store_XXXXXX", err[256] = "";
  assert(mkdtemp(dir));
  uint8_t ns[32];
  qp_namespace_hash("muse_glimmer_chat", "digest-a", "bf16", 1, ns);
  const uint32_t ids[] = {1, 2, 3};
  enum { WINDOW = 8 << 20, SIZE = 20 * (1 << 20) + 12345, FIRST = WINDOW - QPK_HEADER_BYTES - 3 * 4 };
  char *in = malloc(SIZE), *out = calloc(1, SIZE);
  assert(in && out);
  for (size_t i = 0; i < SIZE; ++i)
    in[i] = (char)((i * 2654435761u) >> 13 ^ i >> 20);
  qp_store *s = qp_store_open(dir, SIZE + 4096, err, sizeof err);
  assert(s && qp_store_put_spans(s, ns, ids, 3, 0, &(qp_span){in, SIZE}, 1, err, sizeof err) == 1);
  // One piece ends with the first 8 MiB, the next one byte past the second.
  qp_span get[] = {{out, FIRST}, {out + FIRST, WINDOW + 1},
                   {out + FIRST + WINDOW + 1, SIZE - FIRST - WINDOW - 1}};
  assert(qp_store_get_spans(s, ns, ids, 3, get, 3) == 1 && !memcmp(in, out, SIZE));
  int fd = open_only_record(dir);
  const off_t file = QPK_HEADER_BYTES + 3 * 4 + SIZE;
#ifdef __APPLE__
  assert(!cached(fd, (uint64_t)file));
#endif
  // Cut short behind the store's back.
  assert(!ftruncate(fd, file - 5) && !close(fd));
  assert(qp_store_get_spans(s, ns, ids, 3, get, 3) == 0);
  qp_stats st;
  qp_store_stats(s, &st);
  assert(st.corruptions == 1 && !st.entries);
  qp_store_close(s);
  rm_tree(dir);
  free(in);
  free(out);
}

static void test_private_and_namespace(void) {
  char root[256], mdir[256], lib[256], err[256];
  snprintf(root, sizeof root, "/tmp/quench_ppriv_%ld", (long)getpid());
  snprintf(mdir, sizeof mdir, "/tmp/quench_pmodel_%ld", (long)getpid());
  snprintf(lib, sizeof lib, "%s/stages.metallib", mdir);
  rm_tree(root);
  char sub[320];
  snprintf(sub, sizeof sub, "%s/qwen35-v1", root);
  rm_tree(sub);
  rm_tree(mdir);
  assert(mkdir(mdir, 0700) == 0);
  FILE *f = fopen(lib, "wb");
  assert(f && fwrite("META", 1, 4, f) == 4 && fclose(f) == 0);

  // Closing a zero-initialized private store (lock_fd == 0, store == NULL)
  // must not close fd 0 (stdin).
  int fd0_open = fcntl(0, F_GETFD) != -1;
  qp_private_store zero = {0};
  qp_private_close(&zero);
  if (fd0_open)
    assert(fcntl(0, F_GETFD) != -1);

  qp_private_store ps = {0};
  assert(qp_private_open(&ps, root, "qwen35-v1", 4096, err, sizeof err) == 0);
  assert(ps.store && ps.lock_fd >= 0);
  // Second exclusive open on same dir must fail while locked.
  qp_private_store ps2 = {0};
  assert(qp_private_open(&ps2, root, "qwen35-v1", 4096, err, sizeof err) != 0);
  assert(!ps2.store && ps2.lock_fd == -1);
  qp_private_close(&ps);

  // Relative root or subdir containing slash is rejected.
  assert(qp_private_open(&ps, "relative/dir", "v1", 4096, err, sizeof err) != 0);
  assert(qp_private_open(&ps, root, "a/b", 4096, err, sizeof err) != 0);

  uint8_t h1[32], h2[32], h3[32];
  assert(qp_model_namespace_hash("qwen3_5", "bf16", 1, mdir, NULL, lib, 65536, 2048, h1) == 0);
  assert(qp_model_namespace_hash("qwen3_5", "bf16", 1, mdir, NULL, lib, 65536, 2048, h2) == 0);
  assert(memcmp(h1, h2, 32) == 0);
  assert(qp_model_namespace_hash("qwen3_5", "nvfp4", 1, mdir, NULL, lib, 65536, 2048, h3) == 0);
  assert(memcmp(h1, h3, 32) != 0);

  rm_tree(sub);
  rm_tree(root);
  rm_tree(mdir);
}

int main(void) {
  test_sha256();
  test_store_lifecycle();
  test_recency_after_restart();
  test_records();
  test_large_record();
  test_private_and_namespace();
  puts("park_store_test: ok");
  return 0;
}
