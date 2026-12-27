// An optional read hint for an already validated, read-only checkpoint span.
// The GPU reads these bytes in place. Never include a gap between mappings
// (it may hold copied weights or a table read a row at a time).
#ifndef QUENCH_MAPPED_READ_H
#define QUENCH_MAPPED_READ_H

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

// Return the bytes advised, not a promise that the pages are in memory.
// The existing Metal residency commit is still required before dispatch.
static inline size_t qd_prefetch_mapped(int fd, const void *data, uint64_t offset,
                                        size_t bytes) {
#if defined(__APPLE__) && defined(F_RDADVISEV) && defined(READ_ADVISE_RANGES_MAX)
  if (!data || bytes < (16u << 20))
    return 0;
  int saved = errno;
  size_t page = (size_t)getpagesize(), advised = 0;
  const char *base = data;
  struct radvisory ranges[READ_ADVISE_RANGES_MAX];
  struct radvisoryv hint = {.rav_ranges = ranges};
  while (bytes) {
    size_t pending = 0;
    hint.rav_count = 0;
    while (bytes && hint.rav_count < READ_ADVISE_RANGES_MAX) {
      size_t n = bytes > (512u << 20) ? (512u << 20) : bytes;
      // Sample one page per range. A wrong guess only costs time.
      uintptr_t mid = (uintptr_t)(base + n / 2);
      char state;
      if (!mincore((const void *)(mid - mid % page), page, &state) &&
          !(state & MINCORE_INCORE)) {
        ranges[hint.rav_count++] = (struct radvisory){(off_t)offset, (int)n};
        pending += n;
      }
      offset += n;
      base += n;
      bytes -= n;
    }
    if (pending && fcntl(fd, F_RDADVISEV, &hint))
      break;
    advised += pending;
  }
  errno = saved;
  return advised;
#else
  (void)fd;
  (void)data;
  (void)offset;
  (void)bytes;
  return 0;
#endif
}

#endif
