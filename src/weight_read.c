// See weight_read.h.
#include "weight_read.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Four windows of 8 MiB at once read an M5 Max's SSD at 12 GB/s, as eight do.
enum { WINDOW = 8 << 20, GAP = 1 << 20, THREADS = 4 };

// Whole pages of the file, and the first piece that has bytes in them.
typedef struct {
  uint64_t start, end;
  uint32_t first;
} window;

typedef struct {
  int fd;
  const qd_weight_piece *pieces;
  const window *windows;
  uint32_t count, window_count;
  uint64_t page;
  _Atomic uint32_t next;
  _Atomic int error;
} job;

static int by_offset(const void *a, const void *b) {
  const qd_weight_piece *p = a, *q = b;
  return (p->offset > q->offset) - (p->offset < q->offset);
}

static int read_window(const job *j, const window *w, uint8_t *bounce) {
  uint64_t size = (w->end - w->start + j->page - 1u) / j->page * j->page;
  for (uint64_t got = 0; got < w->end - w->start;) {
    ssize_t n = pread(j->fd, bounce + got, size - got, (off_t)(w->start + got));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return n ? errno : EIO;
    got += (uint64_t)n;
  }
  for (uint32_t i = w->first; i < j->count && j->pieces[i].offset < w->end; ++i) {
    const qd_weight_piece *p = &j->pieces[i];
    uint64_t from = p->offset > w->start ? p->offset : w->start;
    uint64_t to = p->offset + p->bytes < w->end ? p->offset + p->bytes : w->end;
    if (from < to)
      memcpy((uint8_t *)p->data + (from - p->offset), bounce + (from - w->start), to - from);
  }
  return 0;
}

static void *work(void *context) {
  job *j = context;
  void *bounce = NULL;
  int error = posix_memalign(&bounce, j->page, WINDOW);
  while (!error && !atomic_load(&j->error)) {
    uint32_t i = atomic_fetch_add(&j->next, 1u);
    if (i >= j->window_count)
      break;
    error = read_window(j, &j->windows[i], bounce);
  }
  if (error)
    atomic_store(&j->error, error);
  free(bounce);
  return NULL;
}

// Covers the sorted pieces with windows, and returns how many. NULL only counts.
static uint32_t cover(const qd_weight_piece *p, uint32_t count, uint64_t page, window *out) {
  uint32_t n = 0, i = 0;
  uint64_t done = 0; // of piece i
  while (i < count) {
    if (done == p[i].bytes) {
      ++i;
      done = 0;
      continue;
    }
    uint64_t at = p[i].offset + done, start = at / page * page, limit = start + WINDOW, end = at;
    uint32_t first = i;
    // Take pieces until the window is full or a gap isn't worth reading.
    while (i < count && p[i].offset < limit && p[i].offset <= end + GAP) {
      uint64_t stop = p[i].offset + p[i].bytes;
      if (stop > limit) {
        done = limit - p[i].offset;
        end = limit;
        break;
      }
      end = stop > end ? stop : end;
      ++i;
      done = 0;
    }
    if (out)
      out[n] = (window){start, end, first};
    ++n;
  }
  return n;
}

int qd_weight_read(int fd, const qd_weight_piece *pieces, uint32_t count) {
  if (!count)
    return 0;
  uint64_t page = (uint64_t)getpagesize();
  qd_weight_piece *sorted = malloc(count * sizeof *sorted);
  if (!sorted)
    return -1;
  memcpy(sorted, pieces, count * sizeof *sorted);
  qsort(sorted, count, sizeof *sorted, by_offset);
  uint32_t n = cover(sorted, count, page, NULL);
  window *windows = malloc((n ? n : 1u) * sizeof *windows);
  if (!windows) {
    free(sorted);
    return -1;
  }
  cover(sorted, count, page, windows);
  job j = {.fd = fd, .pieces = sorted, .windows = windows, .count = count, .window_count = n,
           .page = page};
#ifdef F_NOCACHE
  (void)fcntl(fd, F_NOCACHE, 1);
#endif
  pthread_t threads[THREADS - 1];
  uint32_t started = 0;
  while (started + 1u < THREADS && started + 1u < n &&
         !pthread_create(&threads[started], NULL, work, &j))
    ++started;
  work(&j);
  while (started)
    pthread_join(threads[--started], NULL);
#ifdef F_NOCACHE
  (void)fcntl(fd, F_NOCACHE, 0); // the caller may map the same descriptor
#endif
  free(windows);
  free(sorted);
  int error = atomic_load(&j.error);
  if (error)
    errno = error;
  return error ? -1 : 0;
}

int qd_weight_read_one(int fd, void *data, uint64_t offset, uint64_t bytes) {
  return qd_weight_read(fd, &(qd_weight_piece){data, offset, bytes}, 1);
}

void qd_file_cache_drop(const char *path) {
#ifdef __APPLE__
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  struct stat st;
  if (fd >= 0 && !fstat(fd, &st) && st.st_size > 0) {
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map != MAP_FAILED) {
      (void)msync(map, (size_t)st.st_size, MS_INVALIDATE);
      munmap(map, (size_t)st.st_size);
    }
  }
  if (fd >= 0)
    close(fd);
#else
  (void)path;
#endif
}
