// How much of an open file macOS holds in its file cache.
#ifndef QUENCH_TESTS_FILE_CACHE_H
#define QUENCH_TESTS_FILE_CACHE_H

#ifdef __APPLE__
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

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
#endif

#endif
