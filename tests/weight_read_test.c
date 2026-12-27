// qd_weight_read: right bytes for any piece, and on macOS nothing left in the file
// cache. A plain read of the same file is the control: it has to show up there.
#include "../src/mapped_read.h"
#include "../src/weight_read.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { MIB = 1 << 20 };
static const uint64_t SIZE = 40ull * MIB + 12345;

static uint8_t byte_at(uint64_t i) { return (uint8_t)((i * 2654435761u) >> 13 ^ i >> 20); }

#ifdef __APPLE__
static uint64_t cached(int fd, uint64_t size) {
  size_t page = (size_t)getpagesize(), n = (size_t)((size + page - 1) / page), held = 0;
  void *map = mmap(NULL, (size_t)size, PROT_READ, MAP_SHARED, fd, 0);
  char *in = malloc(n);
  assert(map != MAP_FAILED && in && !mincore(map, (size_t)size, in));
  for (size_t i = 0; i < n; ++i)
    held += in[i] & 1;
  munmap(map, (size_t)size);
  free(in);
  return (uint64_t)held * page;
}

// A hint can be unavailable, rejected, or ignored. In all three cases the
// mapping and descriptor must still work, including for unaligned tensors.
static void mapped(int fd) {
  size_t begin = 8 * MIB + 123, length = 20 * MIB + 791;
  const uint8_t *base = mmap(NULL, SIZE, PROT_READ, MAP_SHARED, fd, 0);
  assert(base != MAP_FAILED);
  const uint8_t *data = base + begin;
  off_t before = lseek(fd, 0, SEEK_CUR);
  errno = EDOM;
  assert(!qd_prefetch_mapped(fd, data, begin, MIB));
  assert(!qd_prefetch_mapped(-1, data, begin, length) && errno == EDOM);
  assert(!cached(fd, SIZE));
  size_t sent = qd_prefetch_mapped(fd, data, begin, length);
  assert(!sent || sent == length);
  assert(lseek(fd, 0, SEEK_CUR) == before);
  assert(data[0] == byte_at(begin) && data[length - 1] == byte_at(begin + length - 1));
  assert(data[length / 2] == byte_at(begin + length / 2));
  assert(!qd_prefetch_mapped(fd, data, begin, length)); // middle is in cache
  assert(!munmap((void *)base, SIZE));
  puts(sent ? "mapped read: cold range advised, warm range skipped"
            : "mapped read: ordinary mapping fallback, no advisory reads issued");
}
#endif

// Reads count pieces of `bytes` from `offset`, `gap` apart, last one first.
static void check(int fd, uint64_t offset, uint64_t bytes, uint64_t gap, uint32_t count) {
  qd_weight_piece *p = calloc(count, sizeof *p);
  assert(p);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t k = count - 1u - i;
    p[i] = (qd_weight_piece){malloc(bytes + 1u), offset + k * (bytes + gap), bytes};
    assert(p[i].data);
    ((uint8_t *)p[i].data)[bytes] = 0xA5;
  }
  assert(!qd_weight_read(fd, p, count));
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t *got = p[i].data;
    for (uint64_t j = 0; j < bytes; ++j)
      assert(got[j] == byte_at(p[i].offset + j));
    assert(got[bytes] == 0xA5);
    free(p[i].data);
  }
  free(p);
}

int main(void) {
  char path[] = "build/weight_read_XXXXXX";
  int fd = mkstemp(path);
  uint8_t *all = malloc(SIZE), *again = malloc(SIZE);
  assert(fd >= 0 && all && again);
  for (uint64_t i = 0; i < SIZE; ++i)
    all[i] = byte_at(i);
  assert(write(fd, all, SIZE) == (ssize_t)SIZE && !fsync(fd));
  qd_file_cache_drop(path);
#ifdef __APPLE__
  assert(!cached(fd, SIZE));
#endif
  check(fd, 0, SIZE, 0, 1);              // the whole file, past its last full page
  check(fd, 1, SIZE - 1, 0, 1);          // from an odd byte
  check(fd, 3 * MIB + 7, 300001, 0, 90); // neighbours, some across two windows
  check(fd, 11, 5000, 2 * MIB, 19);      // gaps too wide to read
  check(fd, 4096, 16384, 100000, 200);   // gaps that are read
  check(fd, SIZE - 5, 5, 0, 1);
  check(fd, 8 * MIB, 8 * MIB, 0, 3);     // exactly whole windows
  assert(!qd_weight_read(fd, NULL, 0) && !qd_weight_read_one(fd, all, SIZE, 0));
  // Two pieces over the same bytes.
  qd_weight_piece twice[] = {{all, 100, 20 * MIB}, {again, 9 * MIB, 3 * MIB}};
  assert(!qd_weight_read(fd, twice, 2));
  assert(!memcmp(again, all + 9 * MIB - 100, 3 * MIB));
  errno = 0;
  assert(qd_weight_read_one(fd, all, SIZE - 5, 6) == -1 && errno == EIO);
  assert(qd_weight_read_one(-1, all, 0, 6) == -1 && errno == EBADF);
#ifdef __APPLE__
  uint64_t left = cached(fd, SIZE);
  if (left) {
    fprintf(stderr, "qd_weight_read left %llu bytes in the file cache\n", (unsigned long long)left);
    return 1;
  }
  for (uint64_t at = 0; at < SIZE;) {
    ssize_t n = pread(fd, all + at, SIZE - at, (off_t)at);
    assert(n > 0);
    at += (uint64_t)n;
  }
  assert(cached(fd, SIZE) > SIZE / 2); // else the check above can't see anything
  qd_file_cache_drop(path);
  assert(!cached(fd, SIZE));
  mapped(fd);
  puts("weight read: ok, nothing left in the file cache");
#else
  puts("weight read: ok (the file cache is only checked on macOS)");
#endif
  close(fd);
  unlink(path);
  free(all);
  free(again);
  return 0;
}
