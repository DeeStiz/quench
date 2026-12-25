// How fast each of Apple's ways to read a file fills a Metal buffer with
// experts: random ranges of a checkpoint shard that are not in memory yet.
// Read-only, and nothing runs on the GPU (docs/experiments.md).
//
//   build/ssd_read_bench FILE [KIB]      (KIB: the size of an expert, 2496)
//
// Prints one JSON line per way and batch size. A layer waits for its last
// missing expert, so the time of a batch matters more than the throughput.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { PAGE = 16384, BATCH = 16, PIECE = 512 << 10, SAMPLES = 4096 };
typedef struct {
  uint64_t offset;
  char *to;
  size_t at; // of to in the buffer
} expert;

static int fd, plain;
static const char *map;
static uint64_t file_bytes, seed = 0x9e3779b97f4a7c15ull;
static size_t size, slot;
static id<MTLBuffer> buffer;
static id<MTLIOCommandQueue> queue;
static id<MTLIOFileHandle> handle;
static dispatch_queue_t readers;
static dispatch_io_t channel;

static void die(const char *what) {
  fprintf(stderr, "ssd_read_bench: %s\n", what);
  exit(1);
}
static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static double in_memory(uint64_t offset, size_t bytes) {
  static char state[8192];
  uint64_t begin = offset / PAGE * PAGE, pages = (offset + bytes - begin + PAGE - 1) / PAGE, in = 0;
  if (pages > sizeof state || mincore((void *)(uintptr_t)(map + begin), pages * PAGE, state))
    die("mincore failed");
  for (uint64_t i = 0; i < pages; ++i)
    in += (state[i] & MINCORE_INCORE) != 0;
  return (double)in / (double)pages;
}
static void pick(expert *e, uint32_t i) {
  for (int tries = 0; tries < 100000; ++tries) {
    seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
    uint64_t offset = (seed >> 8) % (file_bytes - size - PAGE) / 16 * 16;
    if (in_memory(offset, size) > 0)
      continue;
    *e = (expert){offset, (char *)buffer.contents + i * slot, i * slot};
    return;
  }
  die("the file is in memory already");
}

// Whole pages around each expert, in pieces, past the file cache.
static void read_pages(const expert *e, uint32_t n) {
  size_t each = (size + 2 * PAGE) / PIECE + 1;
  dispatch_apply(n * each, readers, ^(size_t i) {
    const expert *x = e + i / each;
    uint64_t begin = x->offset / PAGE * PAGE, end = (x->offset + size + PAGE - 1) / PAGE * PAGE;
    uint64_t at = begin + i % each * PIECE;
    if (at >= end)
      return;
    size_t bytes = end - at < PIECE ? end - at : PIECE;
    if (pread(fd, x->to + (at - begin), bytes, (off_t)at) != (ssize_t)bytes)
      die("pread failed");
  });
}
static void read_metal(const expert *e, uint32_t n) {
  id<MTLIOCommandBuffer> c = [queue commandBufferWithUnretainedReferences];
  for (uint32_t i = 0; i < n; ++i)
    [c loadBuffer:buffer offset:e[i].at size:size sourceHandle:handle sourceHandleOffset:e[i].offset];
  [c commit];
  [c waitUntilCompleted];
  if (c.status != MTLIOStatusComplete)
    die("Metal I/O failed");
}
static void read_metal_pieces(const expert *e, uint32_t n) {
  id<MTLIOCommandBuffer> c = [queue commandBufferWithUnretainedReferences];
  for (uint32_t i = 0; i < n; ++i) {
    uint64_t begin = e[i].offset / PAGE * PAGE, end = (e[i].offset + size + PAGE - 1) / PAGE * PAGE;
    for (uint64_t at = begin; at < end; at += PIECE)
      [c loadBuffer:buffer offset:e[i].at + (at - begin) size:end - at < PIECE ? end - at : PIECE
          sourceHandle:handle sourceHandleOffset:at];
  }
  [c commit];
  [c waitUntilCompleted];
  if (c.status != MTLIOStatusComplete)
    die("Metal I/O failed");
}
static void read_dispatch(const expert *e, uint32_t n) {
  dispatch_group_t g = dispatch_group_create();
  for (uint32_t i = 0; i < n; ++i) {
    char *to = e[i].to;
    __block size_t done = 0;
    dispatch_group_enter(g);
    dispatch_io_read(channel, (off_t)e[i].offset, size, readers,
                     ^(bool last, dispatch_data_t data, int error) {
      if (error)
        die("dispatch_io failed");
      if (data)
        dispatch_data_apply(data, ^bool(dispatch_data_t r, size_t o, const void *p, size_t b) {
          (void)r, (void)o;
          memcpy(to + done, p, b);
          done += b;
          return true;
        });
      if (last)
        dispatch_group_leave(g);
    });
  }
  dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
}
static void read_mapped(const expert *e, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    struct radvisory ahead = {(off_t)(e[i].offset / PAGE * PAGE), (int)(size + PAGE)};
    (void)fcntl(plain, F_RDADVISE, &ahead);
  }
  size_t each = (size + PIECE - 1) / PIECE;
  dispatch_apply(n * each, readers, ^(size_t i) {
    size_t at = i % each * PIECE;
    memcpy(e[i / each].to + at, map + e[i / each].offset + at, size - at < PIECE ? size - at : PIECE);
  });
}

static int by_size(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2)
      die("usage: ssd_read_bench FILE [KIB]");
    size = (argc > 2 ? strtoul(argv[2], NULL, 10) : 2496) << 10;
    struct stat info;
    fd = open(argv[1], O_RDONLY);
    plain = open(argv[1], O_RDONLY);
    if (!size || size > 16 << 20 || fd < 0 || plain < 0 || fstat(fd, &info) ||
        (file_bytes = (uint64_t)info.st_size) < 64 * size || fcntl(fd, F_NOCACHE, 1))
      die("cannot open a file large enough");
    if (getenv("SSD_GLOBAL_NOCACHE") && fcntl(fd, F_GLOBAL_NOCACHE, 1) < 0)
      die("F_GLOBAL_NOCACHE failed");
    map = mmap(NULL, file_bytes, PROT_READ, MAP_SHARED, plain, 0);
    if (map == MAP_FAILED)
      die("cannot map the file");
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    slot = (size + 2 * PAGE + PAGE - 1) / PAGE * PAGE;
    buffer = [gpu newBufferWithLength:slot * BATCH options:MTLResourceStorageModeShared];
    memset(buffer.contents, 1, buffer.length);
    MTLIOCommandQueueDescriptor *q = [MTLIOCommandQueueDescriptor new];
    q.type = MTLIOCommandQueueTypeConcurrent;
    q.priority = MTLIOPriorityHigh;
    NSError *error = nil;
    queue = [gpu newIOCommandQueueWithDescriptor:q error:&error];
    handle = [gpu newIOFileHandleWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    readers = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    channel = dispatch_io_create(DISPATCH_IO_RANDOM, fd, readers, ^(int e) { (void)e; });
    if (!buffer || !queue || !handle || !channel)
      die(error.localizedDescription.UTF8String ?: "cannot set up the readers");
    struct {
      const char *name;
      void (*read)(const expert *, uint32_t);
    } way[] = {{"pread, uncached pages", read_pages}, {"Metal I/O", read_metal},
               {"Metal I/O, 512 KiB pages", read_metal_pieces}, {"Dispatch I/O", read_dispatch},
               {"mapped, F_RDADVISE", read_mapped}};
    const uint32_t batches[] = {1, 2, 4, 8, 16};
    for (uint32_t b = 0; b < sizeof batches / sizeof *batches; ++b)
      for (uint32_t w = 0; w < sizeof way / sizeof *way; ++w) {
        static double times[SAMPLES];
        uint32_t n = 0;
        double total = 0, left = 0;
        for (int warm = 6; n < SAMPLES && (total < 0.4 || n < 16);) {
          expert e[BATCH];
          for (uint32_t i = 0; i < batches[b]; ++i)
            pick(e + i, i);
          double start = now();
          way[w].read(e, batches[b]);
          double t = now() - start;
          for (uint32_t i = 0; i < batches[b]; ++i) {
            const char *got = e[i].to + (w == 0 || w == 2 ? e[i].offset % PAGE : 0);
            char want[64];
            if (n < 4 && (pread(plain, want, 64, (off_t)(e[i].offset + size - 64)) != 64 ||
                          memcmp(want, got + size - 64, 64)))
              die("the bytes differ");
          }
          if (warm-- > 0)
            continue;
          left += in_memory(e[0].offset, size - PAGE);
          times[n++] = t;
          total += t;
        }
        qsort(times, n, sizeof *times, by_size);
        printf("{\"way\": \"%s\", \"batch\": %u, \"p50_ms\": %.3f, \"p90_ms\": %.3f, "
               "\"p99_ms\": %.3f, \"gb_s\": %.2f, \"left_in_cache\": %.2f}\n",
               way[w].name, batches[b], times[n / 2] * 1e3, times[n * 9 / 10] * 1e3,
               times[n * 99 / 100] * 1e3, (double)(size * batches[b]) * n / total * 1e-9, left / n);
        fflush(stdout);
      }
    if (getenv("SSD_GLOBAL_NOCACHE"))
      (void)fcntl(fd, F_GLOBAL_NOCACHE, 0);
  }
  return 0;
}
