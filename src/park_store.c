// Pure-C23 F_NOCACHE content-addressed persistent SSD parking/prefix store.
#include "park_store.h"

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#endif
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/utsname.h>
#include <unistd.h>

// ---- Minimal self-contained SHA-256 (FIPS 180-4) --------------------------

typedef struct {
  uint32_t state[8];
  uint64_t bits;
  uint8_t buf[64];
  size_t buflen;
} qp_sha_ctx;

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32 - n));
}

static void sha_block(qp_sha_ctx *c, const uint8_t blk[64]) {
  static const uint32_t K[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  uint32_t w[64];
  for (int i = 0; i < 16; ++i)
    w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
           ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = c->state[0], b = c->state[1], cv = c->state[2], d = c->state[3];
  uint32_t e = c->state[4], f = c->state[5], g = c->state[6], h = c->state[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + K[i] + w[i];
    uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    uint32_t maj = (a & b) ^ (a & cv) ^ (b & cv);
    uint32_t t2 = S0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = cv;
    cv = b;
    b = a;
    a = t1 + t2;
  }
  c->state[0] += a;
  c->state[1] += b;
  c->state[2] += cv;
  c->state[3] += d;
  c->state[4] += e;
  c->state[5] += f;
  c->state[6] += g;
  c->state[7] += h;
}

static void sha_init(qp_sha_ctx *c) {
  static const uint32_t H0[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                 0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                 0x1f83d9abu, 0x5be0cd19u};
  memcpy(c->state, H0, sizeof H0);
  c->bits = 0;
  c->buflen = 0;
}

static void sha_update(qp_sha_ctx *c, const void *data, size_t len) {
  const uint8_t *p = data;
  c->bits += (uint64_t)len * 8;
  while (len) {
    size_t take = 64 - c->buflen;
    if (take > len)
      take = len;
    memcpy(c->buf + c->buflen, p, take);
    c->buflen += take;
    p += take;
    len -= take;
    if (c->buflen == 64) {
      sha_block(c, c->buf);
      c->buflen = 0;
    }
  }
}

static void sha_final(qp_sha_ctx *c, uint8_t out[32]) {
  c->buf[c->buflen++] = 0x80;
  if (c->buflen > 56) {
    memset(c->buf + c->buflen, 0, 64 - c->buflen);
    sha_block(c, c->buf);
    c->buflen = 0;
  }
  memset(c->buf + c->buflen, 0, 56 - c->buflen);
  for (int i = 0; i < 8; ++i)
    c->buf[56 + i] = (uint8_t)(c->bits >> (56 - 8 * i));
  sha_block(c, c->buf);
  for (int i = 0; i < 8; ++i) {
    out[i * 4] = (uint8_t)(c->state[i] >> 24);
    out[i * 4 + 1] = (uint8_t)(c->state[i] >> 16);
    out[i * 4 + 2] = (uint8_t)(c->state[i] >> 8);
    out[i * 4 + 3] = (uint8_t)c->state[i];
  }
}

// Payloads can be gigabytes, so they take the system's SHA-256 where there is
// one. It counts bytes in 32 bits, and macOS refuses a single read or write
// of 2 GiB or more: both go piece by piece.
enum { QPK_PIECE = 64 << 20 };

#ifdef __APPLE__
typedef CC_SHA256_CTX qp_digest;
static void digest_init(qp_digest *c) { CC_SHA256_Init(c); }
static void digest_piece(qp_digest *c, const void *p, size_t n) { CC_SHA256_Update(c, p, (CC_LONG)n); }
static void digest_final(qp_digest *c, uint8_t out[32]) { CC_SHA256_Final(out, c); }
#else
typedef qp_sha_ctx qp_digest;
static void digest_init(qp_digest *c) { sha_init(c); }
static void digest_piece(qp_digest *c, const void *p, size_t n) { sha_update(c, p, n); }
static void digest_final(qp_digest *c, uint8_t out[32]) { sha_final(c, out); }
#endif

static size_t piece_at(size_t at, size_t len) {
  return len - at < QPK_PIECE ? len - at : QPK_PIECE;
}

void qp_sha256(const void *data, size_t len, uint8_t out[32]) {
  qp_digest c;
  digest_init(&c);
  for (size_t at = 0, n; at < len; at += n)
    digest_piece(&c, (const char *)data + at, n = piece_at(at, len));
  digest_final(&c, out);
}

static void put_le32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
  p[2] = (uint8_t)(v >> 16);
  p[3] = (uint8_t)(v >> 24);
}

static void put_le64(uint8_t *p, uint64_t v) {
  for (int i = 0; i < 8; ++i)
    p[i] = (uint8_t)(v >> (8 * i));
}

static uint32_t get_le32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

static uint64_t get_le64(const uint8_t *p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= (uint64_t)p[i] << (8 * i);
  return v;
}

void qp_namespace_hash(const char *arch, const char *model_digest,
                       const char *kv_format, uint32_t layout_version,
                       uint8_t out[32]) {
  qp_sha_ctx c;
  sha_init(&c);
  static const char sep[1] = {0};
  const char *parts[3] = {arch ? arch : "", model_digest ? model_digest : "",
                          kv_format ? kv_format : ""};
  for (int i = 0; i < 3; ++i) {
    sha_update(&c, parts[i], strlen(parts[i]));
    sha_update(&c, sep, 1);
  }
  uint8_t ver[4];
  put_le32(ver, layout_version);
  sha_update(&c, ver, 4);
  sha_final(&c, out);
}

// ---- Record format --------------------------------------------------------
// On-disk layout (little-endian):
//   [0..3]   magic "QPK1"
//   [4..7]   version = 1
//   [8..39]  ns_hash (32 B)
//   [40..43] id_count (uint32)
//   [44..47] tag (uint32), the caller's own number. 0 in files of earlier versions
//   [48..55] payload_len (uint64)
//   [56..87] payload_sha256 (32 B)
//   [88..]   ids[id_count] (uint32 LE each) + payload[payload_len]

enum {
  QPK_VERSION = 1,
  QPK_MAX_IDS = 1048576u, // past every family's positions
};

static const uint8_t QPK_MAGIC[4] = {'Q', 'P', 'K', '1'};

typedef struct {
  uint8_t key[32];
  uint8_t ns_hash[32];
  uint32_t *ids;
  uint32_t id_count, tag;
  uint64_t file_bytes;
  uint64_t payload_len;
  uint64_t tick;
} qp_entry;

struct qp_store {
  char dir[4096];
  uint64_t max_bytes;
  uint64_t bytes;
  uint64_t tick;
  uint64_t seq;
  qp_entry *entries;
  uint32_t count;
  uint32_t cap;
  uint64_t hits, misses, evictions, corruptions;
  uint8_t held[32]; // the key of an entry that must stay (qp_store_hold)
  uint64_t held_bytes; // its file size, 0 for none
};

static void key_hash(const uint8_t ns_hash[32], const uint32_t *ids,
                     uint32_t id_count, uint8_t out[32]) {
  qp_sha_ctx c;
  sha_init(&c);
  sha_update(&c, ns_hash, 32);
  uint8_t hdr[4];
  put_le32(hdr, id_count);
  sha_update(&c, hdr, 4);
  for (uint32_t i = 0; i < id_count; ++i) {
    uint8_t b[4];
    put_le32(b, ids[i]);
    sha_update(&c, b, 4);
  }
  sha_final(&c, out);
}

static void hex32(const uint8_t h[32], char out[65]) {
  static const char digits[] = "0123456789abcdef";
  for (int i = 0; i < 32; ++i) {
    out[i * 2] = digits[h[i] >> 4];
    out[i * 2 + 1] = digits[h[i] & 15];
  }
  out[64] = 0;
}

static int entry_path(const qp_store *s, const uint8_t key[32], char *out,
                      size_t size) {
  char hex[65];
  hex32(key, hex);
  int n = snprintf(out, size, "%s/%s.qpk", s->dir, hex);
  return n > 0 && (size_t)n < size ? 0 : -1;
}

static void set_nocache(int fd) {
#ifdef __APPLE__
  (void)fcntl(fd, F_NOCACHE, 1);
#else
  (void)fd;
#endif
}

static int write_all_fd(int fd, const void *buf, size_t len) {
  const uint8_t *p = buf;
  while (len) {
    ssize_t n = write(fd, p, len);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    p += n;
    len -= (size_t)n;
  }
  return 0;
}

static int read_all_fd(int fd, void *buf, size_t len) {
  uint8_t *p = buf;
  while (len) {
    ssize_t n = read(fd, p, len);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    p += n;
    len -= (size_t)n;
  }
  return 0;
}

// Reads a file from its start, past the file cache. That takes whole pages: any
// other read leaves most of the file in the cache despite F_NOCACHE, and a long
// conversation would take its gigabyte twice.
enum { QPK_WINDOW = 8 << 20 };

typedef struct {
  int fd;
  void *window;    // page aligned
  size_t at, held; // the next byte in it, and where its bytes end
} qp_reader;

static int fill_window(qp_reader *r) {
  r->at = r->held = 0;
  while (r->held < QPK_WINDOW) {
    ssize_t n = read(r->fd, (char *)r->window + r->held, QPK_WINDOW - r->held);
    if (n < 0 && errno == EINTR)
      continue;
    if (n < 0)
      return -1;
    if (!n)
      break;
    r->held += (size_t)n;
  }
  return r->held ? 0 : -1;
}

static int take(qp_reader *r, void *out, size_t len) {
  for (char *p = out; len;) {
    if (r->at == r->held && fill_window(r))
      return -1;
    size_t n = r->held - r->at < len ? r->held - r->at : len;
    memcpy(p, (const char *)r->window + r->at, n);
    r->at += n;
    p += n;
    len -= n;
  }
  return 0;
}

static int find_entry(const qp_store *s, const uint8_t key[32]) {
  for (uint32_t i = 0; i < s->count; ++i)
    if (!memcmp(s->entries[i].key, key, 32))
      return (int)i;
  return -1;
}

static void drop_entry_at(qp_store *s, uint32_t idx, int unlink_file) {
  qp_entry *e = &s->entries[idx];
  if (unlink_file) {
    char path[4200];
    if (!entry_path(s, e->key, path, sizeof path))
      (void)unlink(path);
  }
  if (s->bytes >= e->file_bytes)
    s->bytes -= e->file_bytes;
  else
    s->bytes = 0;
  free(e->ids);
  s->entries[idx] = s->entries[--s->count];
}

static int push_entry(qp_store *s, const qp_entry *e) {
  if (s->count == s->cap) {
    uint32_t ncap = s->cap ? s->cap * 2 : 16;
    qp_entry *grown = realloc(s->entries, (size_t)ncap * sizeof *grown);
    if (!grown)
      return -1;
    s->entries = grown;
    s->cap = ncap;
  }
  s->entries[s->count++] = *e;
  s->bytes += e->file_bytes;
  return 0;
}

static int ensure_dir(const char *dir, char *err, size_t err_size) {
  struct stat st;
  if (!stat(dir, &st)) {
    if (S_ISDIR(st.st_mode))
      return 0;
    if (err_size)
      snprintf(err, err_size, "%s exists and is not a directory", dir);
    return -1;
  }
  if (mkdir(dir, 0700) && errno != EEXIST) {
    if (err_size)
      snprintf(err, err_size, "cannot create %s: %s", dir, strerror(errno));
    return -1;
  }
  return 0;
}

// Recency is kept in the files' modification times, so it survives a restart.
static uint64_t mtime_tick(const struct stat *st) {
#ifdef __APPLE__
  struct timespec t = st->st_mtimespec;
#else
  struct timespec t = st->st_mtim;
#endif
  return t.tv_sec < 0 ? 0 : (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

// Best effort: a time that cannot be set only makes the entry look older.
static void mark_used(qp_store *s, qp_entry *e) {
  char path[4200];
  e->tick = ++s->tick;
  if (!entry_path(s, e->key, path, sizeof path))
    (void)utimensat(AT_FDCWD, path, NULL, 0);
}

static void load_existing(qp_store *s) {
  DIR *d = opendir(s->dir);
  if (!d)
    return;
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    const char *name = ent->d_name;
    size_t nlen = strlen(name);
    char path[4200];
    if (snprintf(path, sizeof path, "%s/%s", s->dir, name) >= (int)sizeof path)
      continue;
    if (strncmp(name, ".tmp.", 5) == 0) {
      (void)unlink(path);
      continue;
    }
    if (nlen != 68 || strcmp(name + 64, ".qpk") != 0)
      continue;
    int fd = open(path, O_RDONLY);
    if (fd < 0)
      continue;
    set_nocache(fd);
    struct stat st;
    uint8_t hdr[QPK_HEADER_BYTES];
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < QPK_HEADER_BYTES ||
        read_all_fd(fd, hdr, sizeof hdr)) {
      close(fd);
      (void)unlink(path);
      s->corruptions++;
      continue;
    }
    uint32_t ver = get_le32(hdr + 4);
    uint32_t id_count = get_le32(hdr + 40);
    uint64_t payload_len = get_le64(hdr + 48);
    uint64_t id_bytes = 0, expect = 0;
    if (memcmp(hdr, QPK_MAGIC, 4) != 0 || ver != QPK_VERSION ||
        id_count > QPK_MAX_IDS ||
        ckd_mul(&id_bytes, (uint64_t)id_count, 4u) ||
        ckd_add(&expect, (uint64_t)QPK_HEADER_BYTES, id_bytes) ||
        ckd_add(&expect, expect, payload_len) ||
        (uint64_t)st.st_size != expect) {
      close(fd);
      (void)unlink(path);
      s->corruptions++;
      continue;
    }
    uint32_t *ids = id_count ? malloc((size_t)id_bytes) : NULL;
    uint8_t *raw_ids = id_count ? malloc((size_t)id_bytes) : NULL;
    if (id_count && (!ids || !raw_ids || read_all_fd(fd, raw_ids, (size_t)id_bytes))) {
      free(ids);
      free(raw_ids);
      close(fd);
      (void)unlink(path);
      s->corruptions++;
      continue;
    }
    close(fd);
    for (uint32_t i = 0; i < id_count; ++i)
      ids[i] = get_le32(raw_ids + (size_t)i * 4);
    free(raw_ids);

    qp_entry e = {0};
    memcpy(e.ns_hash, hdr + 8, 32);
    key_hash(e.ns_hash, ids, id_count, e.key);
    char expected_hex[65];
    hex32(e.key, expected_hex);
    if (memcmp(name, expected_hex, 64) != 0 || find_entry(s, e.key) >= 0) {
      free(ids);
      (void)unlink(path);
      s->corruptions++;
      continue;
    }
    e.ids = ids;
    e.id_count = id_count;
    e.tag = get_le32(hdr + 44);
    e.file_bytes = expect;
    e.payload_len = payload_len;
    e.tick = mtime_tick(&st);
    if (e.tick > s->tick)
      s->tick = e.tick;
    if (push_entry(s, &e))
      free(ids);
  }
  closedir(d);
}

static int is_held(const qp_store *s, const qp_entry *e) {
  return s->held_bytes && !memcmp(e->key, s->held, 32);
}

static void evict_to_budget(qp_store *s, uint64_t reserve) {
  while (s->bytes > s->max_bytes || reserve > s->max_bytes - s->bytes) {
    uint32_t oldest = s->count;
    for (uint32_t i = 0; i < s->count; ++i)
      if (!is_held(s, &s->entries[i]) &&
          (oldest == s->count || s->entries[i].tick < s->entries[oldest].tick))
        oldest = i;
    if (oldest == s->count)
      return;
    drop_entry_at(s, oldest, 1);
    s->evictions++;
  }
}

// macOS needs free space to swap when memory runs low, which is when
// conversations get saved. Unknown counts as enough: the write then fails.
static int disk_has_room(const qp_store *s, uint64_t total) {
  struct statvfs v;
  return statvfs(s->dir, &v) || (uint64_t)v.f_bavail * v.f_frsize / 4u >= total;
}

qp_store *qp_store_open(const char *dir, uint64_t max_bytes, char *err,
                        size_t err_size) {
  if (!dir || !*dir || !max_bytes)
    return NULL;
  if (strlen(dir) >= sizeof(((qp_store *)0)->dir)) {
    if (err_size)
      snprintf(err, err_size, "park store path too long");
    return NULL;
  }
  if (ensure_dir(dir, err, err_size))
    return NULL;
  qp_store *s = calloc(1, sizeof *s);
  if (!s) {
    if (err_size)
      snprintf(err, err_size, "out of memory");
    return NULL;
  }
  snprintf(s->dir, sizeof s->dir, "%s", dir);
  s->max_bytes = max_bytes;
  load_existing(s);
  evict_to_budget(s, 0);
  return s;
}

void qp_store_close(qp_store *s) {
  if (!s)
    return;
  for (uint32_t i = 0; i < s->count; ++i)
    free(s->entries[i].ids);
  free(s->entries);
  free(s);
}

static int spans_bytes(const qp_span *spans, size_t count, uint64_t *total) {
  *total = 0;
  for (size_t i = 0; i < count; ++i)
    if ((spans[i].bytes && !spans[i].data) || ckd_add(total, *total, (uint64_t)spans[i].bytes))
      return -1;
  return 0;
}

// Write the payload to fd or, given a reader, read it, and digest it on the way.
static int transfer(int fd, qp_reader *from, const qp_span *spans, size_t count,
                    uint8_t digest[32]) {
  qp_digest c;
  digest_init(&c);
  for (size_t i = 0; i < count; ++i)
    for (size_t at = 0, n; at < spans[i].bytes; at += n) {
      char *p = (char *)spans[i].data + at;
      n = piece_at(at, spans[i].bytes);
      if (from ? take(from, p, n) : write_all_fd(fd, p, n))
        return -1;
      digest_piece(&c, p, n);
    }
  digest_final(&c, digest);
  return 0;
}

int qp_store_put_spans(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                       uint32_t id_count, uint32_t tag, const qp_span *spans,
                       size_t span_count, char *err, size_t err_size) {
  uint64_t payload_len = 0;
  if (!s || !ns_hash || (id_count && !ids) || (span_count && !spans) ||
      spans_bytes(spans, span_count, &payload_len))
    return -1;
  if (id_count > QPK_MAX_IDS) {
    if (err_size)
      snprintf(err, err_size, "too many token IDs (%u)", id_count);
    return -1;
  }
  uint64_t id_bytes = 0, total = 0;
  if (ckd_mul(&id_bytes, (uint64_t)id_count, 4u) ||
      ckd_add(&total, (uint64_t)QPK_HEADER_BYTES, id_bytes) ||
      ckd_add(&total, total, payload_len)) {
    if (err_size)
      snprintf(err, err_size, "park record size overflow");
    return -1;
  }
  if (total > s->max_bytes)
    return 0;

  uint8_t key[32];
  key_hash(ns_hash, ids, id_count, key);
  int existing = find_entry(s, key);
  if (existing >= 0) {
    mark_used(s, &s->entries[existing]);
    return 1;
  }
  if (total > s->max_bytes - s->held_bytes || !disk_has_room(s, total))
    return 0;

  uint8_t hdr[QPK_HEADER_BYTES];
  memset(hdr, 0, sizeof hdr);
  memcpy(hdr, QPK_MAGIC, 4);
  put_le32(hdr + 4, QPK_VERSION);
  memcpy(hdr + 8, ns_hash, 32);
  put_le32(hdr + 40, id_count);
  put_le32(hdr + 44, tag);
  put_le64(hdr + 48, payload_len);

  uint8_t *raw_ids = id_count ? malloc((size_t)id_bytes) : NULL;
  uint32_t *copy_ids = id_count ? malloc((size_t)id_bytes) : NULL;
  if (id_count && (!raw_ids || !copy_ids)) {
    free(raw_ids);
    free(copy_ids);
    if (err_size)
      snprintf(err, err_size, "out of memory");
    return -1;
  }
  for (uint32_t i = 0; i < id_count; ++i) {
    put_le32(raw_ids + (size_t)i * 4, ids[i]);
    copy_ids[i] = ids[i];
  }

  evict_to_budget(s, total);

  char tmp[4200], final_path[4200];
  if (snprintf(tmp, sizeof tmp, "%s/.tmp.%ld.%llu", s->dir, (long)getpid(),
               (unsigned long long)++s->seq) >= (int)sizeof tmp ||
      entry_path(s, key, final_path, sizeof final_path)) {
    free(raw_ids);
    free(copy_ids);
    return -1;
  }
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    free(raw_ids);
    free(copy_ids);
    if (err_size)
      snprintf(err, err_size, "cannot open temp %s: %s", tmp, strerror(errno));
    return -1;
  }
  set_nocache(fd);
  int rc = write_all_fd(fd, hdr, sizeof hdr);
  if (!rc && id_count)
    rc = write_all_fd(fd, raw_ids, (size_t)id_bytes);
  if (!rc)
    rc = transfer(fd, NULL, spans, span_count, hdr + 56);
  // The digest is known only now. Until the rename nobody reads the file.
  if (!rc)
    rc = pwrite(fd, hdr + 56, 32, 56) == 32 ? 0 : -1;
  if (!rc)
    rc = fsync(fd);
  close(fd);
  free(raw_ids);
  if (rc || rename(tmp, final_path)) {
    if (err_size)
      snprintf(err, err_size, "cannot commit %s: %s", final_path,
               strerror(errno));
    (void)unlink(tmp);
    free(copy_ids);
    return -1;
  }
  qp_entry e = {0};
  memcpy(e.key, key, 32);
  memcpy(e.ns_hash, ns_hash, 32);
  e.ids = copy_ids;
  e.id_count = id_count;
  e.tag = tag;
  e.file_bytes = total;
  e.payload_len = payload_len;
  e.tick = ++s->tick;
  if (push_entry(s, &e)) {
    free(copy_ids);
    (void)unlink(final_path);
    return -1;
  }
  return 1;
}

int qp_store_put(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                 uint32_t id_count, const void *payload, size_t payload_len,
                 char *err, size_t err_size) {
  qp_span all = {(void *)(uintptr_t)payload, payload_len};
  return qp_store_put_spans(s, ns_hash, ids, id_count, 0, &all, 1, err, err_size);
}

int qp_store_get_spans(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                       uint32_t id_count, const qp_span *spans, size_t span_count) {
  uint64_t bytes = 0;
  if (!s || !ns_hash || (id_count && !ids) || (span_count && !spans) ||
      spans_bytes(spans, span_count, &bytes))
    return -1;
  uint8_t key[32];
  key_hash(ns_hash, ids, id_count, key);
  int idx = find_entry(s, key);
  if (idx < 0) {
    s->misses++;
    return 0;
  }
  qp_entry *e = &s->entries[idx];
  if (e->payload_len != bytes)
    return 0;
  char path[4200];
  if (entry_path(s, e->key, path, sizeof path))
    return -1;
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    drop_entry_at(s, (uint32_t)idx, 0);
    s->misses++;
    return 0;
  }
  set_nocache(fd);
  qp_reader r = {.fd = fd};
  if (posix_memalign(&r.window, (size_t)getpagesize(), QPK_WINDOW)) {
    close(fd);
    return -1;
  }
  uint8_t hdr[QPK_HEADER_BYTES];
  uint64_t id_bytes = (uint64_t)id_count * 4u;
  int bad = take(&r, hdr, sizeof hdr) ||
            memcmp(hdr, QPK_MAGIC, 4) != 0 ||
            get_le32(hdr + 4) != QPK_VERSION ||
            memcmp(hdr + 8, ns_hash, 32) != 0 ||
            get_le32(hdr + 40) != id_count ||
            get_le32(hdr + 44) != e->tag ||
            get_le64(hdr + 48) != e->payload_len;
  if (!bad && id_count) {
    uint8_t *raw_ids = malloc((size_t)id_bytes);
    if (!raw_ids || take(&r, raw_ids, (size_t)id_bytes)) {
      bad = 1;
    } else {
      for (uint32_t i = 0; i < id_count; ++i)
        if (get_le32(raw_ids + (size_t)i * 4) != ids[i]) {
          bad = 1;
          break;
        }
    }
    free(raw_ids);
  }
  uint8_t digest[32];
  if (!bad)
    bad = transfer(fd, &r, spans, span_count, digest) || memcmp(digest, hdr + 56, 32) != 0;
  free(r.window);
  close(fd);
  if (bad) {
    drop_entry_at(s, (uint32_t)idx, 1);
    s->corruptions++;
    s->misses++;
    return 0;
  }
  mark_used(s, e);
  s->hits++;
  return 1;
}

int qp_store_get(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                 uint32_t id_count, void *out_buf, size_t out_cap,
                 size_t *out_len) {
  if (out_len)
    *out_len = 0;
  if (!s || !ns_hash || (id_count && !ids))
    return -1;
  uint8_t key[32];
  key_hash(ns_hash, ids, id_count, key);
  int idx = find_entry(s, key);
  size_t bytes = idx < 0 ? 0 : (size_t)s->entries[idx].payload_len;
  if (out_len)
    *out_len = bytes;
  if (bytes > out_cap)
    return 0;
  return qp_store_get_spans(s, ns_hash, ids, id_count, &(qp_span){out_buf, bytes}, 1);
}

int qp_store_next(const qp_store *s, const uint8_t ns_hash[32], uint32_t *at,
                  qp_record *out) {
  while (s && *at < s->count) {
    const qp_entry *e = &s->entries[(*at)++];
    if (memcmp(e->ns_hash, ns_hash, 32))
      continue;
    *out = (qp_record){e->ids, e->id_count, e->tag, e->tick};
    return 1;
  }
  return 0;
}

uint64_t qp_store_clock(const qp_store *s) { return s->tick; }

void qp_store_hold(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                   uint32_t id_count) {
  int idx = s->held_bytes ? find_entry(s, s->held) : -1;
  if (idx >= 0)
    mark_used(s, &s->entries[idx]);
  s->held_bytes = 0;
  if (!ids)
    return;
  key_hash(ns_hash, ids, id_count, s->held);
  idx = find_entry(s, s->held);
  if (idx >= 0)
    s->held_bytes = s->entries[idx].file_bytes;
}

void qp_store_expire(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                     uint32_t id_count) {
  uint8_t key[32];
  key_hash(ns_hash, ids, id_count, key);
  int idx = find_entry(s, key);
  if (idx >= 0)
    s->entries[idx].tick = 0;
}

int qp_store_drop(qp_store *s, const uint8_t ns_hash[32], const uint32_t *ids,
                  uint32_t id_count) {
  uint8_t key[32];
  key_hash(ns_hash, ids, id_count, key);
  int idx = find_entry(s, key);
  if (idx < 0 || is_held(s, &s->entries[idx]))
    return 0;
  drop_entry_at(s, (uint32_t)idx, 1);
  return 1;
}

int qp_store_find_prefix(qp_store *s, const uint8_t ns_hash[32],
                         const uint32_t *ids, uint32_t count,
                         uint32_t *out_prefix_len) {
  if (out_prefix_len)
    *out_prefix_len = 0;
  if (!s || !ns_hash || (count && !ids) || !out_prefix_len)
    return -1;
  uint32_t best = 0;
  for (uint32_t i = 0; i < s->count; ++i) {
    const qp_entry *e = &s->entries[i];
    if (e->id_count <= best || e->id_count > count)
      continue;
    if (memcmp(e->ns_hash, ns_hash, 32) != 0)
      continue;
    if (e->id_count &&
        memcmp(e->ids, ids, (size_t)e->id_count * sizeof(uint32_t)) != 0)
      continue;
    best = e->id_count;
  }
  *out_prefix_len = best;
  return best > 0 ? 1 : 0;
}

void qp_store_stats(const qp_store *s, qp_stats *out) {
  memset(out, 0, sizeof *out);
  if (!s)
    return;
  out->entries = s->count;
  out->bytes = s->bytes;
  out->max_bytes = s->max_bytes;
  out->hits = s->hits;
  out->misses = s->misses;
  out->evictions = s->evictions;
  out->corruptions = s->corruptions;
}

static int ensure_private_dir(const char *path) {
  struct stat st;
  if (mkdir(path, 0700) && errno != EEXIST)
    return -1;
  return lstat(path, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
                 (st.st_mode & 0077)
             ? -1
             : 0;
}

int qp_private_open(qp_private_store *d, const char *root, const char *subdir,
                    uint64_t budget, char *err, size_t err_size) {
  if (!d)
    return -1;
  d->store = NULL;
  d->lock_fd = -1;
  if (!root || !root[0] || !subdir || !subdir[0] || strchr(subdir, '/')) {
    if (err_size)
      snprintf(err, err_size, "invalid private park store path");
    return -1;
  }
  char path[4096];
  int n = snprintf(path, sizeof path, "%s/%s", root, subdir);
  if (!budget || root[0] != '/' || n < 0 || (size_t)n + 80 >= sizeof path ||
      ensure_private_dir(root) || ensure_private_dir(path)) {
    if (err_size)
      snprintf(err, err_size,
               "persistent park store requires a private absolute directory");
    return -1;
  }
  int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB)) {
    if (fd >= 0)
      close(fd);
    if (err_size)
      snprintf(err, err_size, "cannot lock persistent park store %s", path);
    return -1;
  }
  qp_store *s = qp_store_open(path, budget, err, err_size);
  if (!s) {
    close(fd);
    return -1;
  }
  d->store = s;
  d->lock_fd = fd;
  return 0;
}

void qp_private_close(qp_private_store *d) {
  if (!d)
    return;
  if (d->store) {
    qp_store_close(d->store);
    d->store = NULL;
    if (d->lock_fd >= 0) {
      close(d->lock_fd);
      d->lock_fd = -1;
    }
  }
}

static void feed_str(qp_sha_ctx *c, const char *s) {
  uint32_t len = s ? (uint32_t)strlen(s) : 0;
  uint8_t b[4];
  put_le32(b, len);
  sha_update(c, b, 4);
  if (len)
    sha_update(c, s, len);
}

static void feed_stat(qp_sha_ctx *c, const char *name, const struct stat *st) {
#ifdef __APPLE__
  struct timespec m = st->st_mtimespec, ct = st->st_ctimespec;
#else
  struct timespec m = st->st_mtim, ct = st->st_ctim;
#endif
  feed_str(c, name);
  uint8_t b[56];
  put_le64(b, (uint64_t)st->st_dev);
  put_le64(b + 8, (uint64_t)st->st_ino);
  put_le64(b + 16, (uint64_t)st->st_size);
  put_le64(b + 24, (uint64_t)m.tv_sec);
  put_le64(b + 32, (uint64_t)m.tv_nsec);
  put_le64(b + 40, (uint64_t)ct.tv_sec);
  put_le64(b + 48, (uint64_t)ct.tv_nsec);
  sha_update(c, b, sizeof b);
}

static int cmp_names(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int feed_dir(qp_sha_ctx *c, const char *role, const char *path) {
  DIR *dir = opendir(path);
  if (!dir)
    return -1;
  char **names = NULL;
  size_t count = 0, cap = 0;
  int ok = 0;
  for (;;) {
    errno = 0;
    struct dirent *e = readdir(dir);
    if (!e) {
      ok = !errno && count > 0;
      break;
    }
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
      continue;
    struct stat st;
    if (fstatat(dirfd(dir), e->d_name, &st, 0))
      break;
    if (!S_ISREG(st.st_mode))
      continue;
    if (count == cap) {
      size_t nc = cap ? cap * 2 : 32;
      char **nn = realloc(names, nc * sizeof *nn);
      if (!nn)
        break;
      names = nn;
      cap = nc;
    }
    names[count] = strdup(e->d_name);
    if (!names[count])
      break;
    ++count;
  }
  if (ok) {
    qsort(names, count, sizeof *names, cmp_names);
    feed_str(c, role);
    uint8_t nb[4];
    put_le32(nb, (uint32_t)count);
    sha_update(c, nb, 4);
    for (size_t i = 0; i < count; ++i) {
      struct stat st;
      if (fstatat(dirfd(dir), names[i], &st, 0)) {
        ok = 0;
        break;
      }
      feed_stat(c, names[i], &st);
    }
  }
  for (size_t i = 0; i < count; ++i)
    free(names[i]);
  free(names);
  closedir(dir);
  return ok ? 0 : -1;
}

int qp_model_namespace_hash(const char *arch, const char *kv_format,
                            uint32_t layout_version, const char *model_dir,
                            const char *aux_dir, const char *library_path,
                            uint32_t capacity, uint32_t chunk,
                            uint8_t out[32]) {
  struct utsname os;
  struct stat st;
  if (!arch || !kv_format || !model_dir || !library_path || !out ||
      uname(&os) || stat(library_path, &st) || !S_ISREG(st.st_mode))
    return -1;
  qp_sha_ctx c;
  sha_init(&c);
  feed_str(&c, "quench-model-ns-v1");
  feed_str(&c, arch);
  feed_str(&c, kv_format);
  uint8_t num[12];
  put_le32(num, layout_version);
  put_le32(num + 4, capacity);
  put_le32(num + 8, chunk);
  sha_update(&c, num, sizeof num);
  feed_str(&c, os.sysname);
  feed_str(&c, os.version);
  feed_str(&c, os.machine);
  feed_stat(&c, "kernels", &st);
  if (feed_dir(&c, "model", model_dir))
    return -1;
  if (aux_dir && aux_dir[0] && feed_dir(&c, "aux", aux_dir))
    return -1;
  sha_final(&c, out);
  return 0;
}
