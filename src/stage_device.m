#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "hardware.h"
#include <errno.h>
#include <libproc.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// A single synchronous graph belongs to the benchmark process. Buffers, tables,
// pipelines and parameter blocks stay alive until the final dispatch completes.
@interface StageOp : NSObject
@property(strong) id<MTLComputePipelineState> pipeline;
@property(strong) id<MTL4ArgumentTable> table;
@property MTLSize groups;
@property NSUInteger width;
@property(copy) NSString *kernel;
@property uint32_t constant; // slot + 1 in the constant pool, or 0
@property uint32_t generation; // the stage_open that made the slot
@end
static void release_constant(uint32_t slot, uint32_t generation);
@implementation StageOp
- (void)dealloc {
  if (_constant)
    release_constant(_constant - 1, _generation);
}
@end

static id<MTLDevice> gpu;
// The capability verdict for gpu (src/hardware_common.c), kept for messages.
static qd_gpu_support support;
static id<MTL4CommandQueue> queue;
// Reused by every submission. Each one waits for completion before the next
// resets the allocator.
static id<MTL4CommandAllocator> allocator;
static id<MTL4CommandBuffer> command;
// Slot 1 of the split submissions below; slot 0 is the pair above.
static id<MTL4CommandAllocator> second_allocator;
static id<MTL4CommandBuffer> second_command;
static BOOL slotEncoded[2], slotPending[2];
static id<MTLBuffer> warmScratch;
static id<MTL4ArgumentTable> warmTable;
// Each op's eight parameter words live in a 32-byte slot of a shared slab,
// so the residency set holds a few slabs rather than one buffer per op (it
// aborts near 870,000 allocations). A slot is freed when its last op is
// released and reused only once no command buffer is encoded or pending.
enum { SLAB_SLOTS = 8192 };
static NSMutableArray<id<MTLBuffer>> *slabs;
static uint32_t *freeSlots, *retiring;
static size_t freeCount, retiringCount, retiringCap, slotsMade;
static uint32_t generation;

static id<MTLLibrary> library;
static id<MTL4Compiler> compiler;
static id<MTLResidencySet> residency;
static BOOL residencyDirty, residencyAttached;
static NSMutableArray<id<MTLBuffer>> *buffers;

static void ensure_residency(void) {
  if (residencyDirty) {
    [residency commit];
    residencyDirty = NO;
  }
  if (!residencyAttached && queue && residency) {
    [residency requestResidency];
    [queue addResidencySet:residency];
    residencyAttached = YES;
  }
}
// Only mapped handles have a logical byte range within their backing buffer.
static NSMutableDictionary<NSNumber *, NSValue *> *mappedRanges;
static NSMutableArray<StageOp *> *ops;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
// A recorded decode layer reuses the same immutable argument tables, including
// their parameter slots. Its model and scratch buffers belong to this device.
static NSMutableArray<NSArray<StageOp *> *> *savedOps;

static void release_constant(uint32_t slot, uint32_t made) {
  if (!slabs || made != generation)
    return; // the device was closed, or closed and reopened
  if (retiringCount == retiringCap) {
    size_t cap = retiringCap ? 2 * retiringCap : 4096;
    uint32_t *grown = realloc(retiring, cap * sizeof *grown);
    if (!grown)
      return; // the slot leaks
    retiring = grown;
    retiringCap = cap;
  }
  retiring[retiringCount++] = slot;
}

// A free slot's contents and GPU address, or -1.
static int take_constant(uint32_t *slot, uint32_t **contents,
                         uint64_t *address) {
  if (retiringCount && !slotEncoded[0] && !slotEncoded[1] &&
      !slotPending[0] && !slotPending[1]) {
    // freeSlots holds every made slot at most once, so it never overflows.
    memcpy(freeSlots + freeCount, retiring, retiringCount * sizeof *retiring);
    freeCount += retiringCount;
    retiringCount = 0;
  }
  if (!freeCount) {
    id<MTLBuffer> slab = [gpu newBufferWithLength:SLAB_SLOTS * 32
                                          options:MTLResourceStorageModeShared];
    uint32_t *grown =
        realloc(freeSlots, (slotsMade + SLAB_SLOTS) * sizeof *grown);
    if (!slab || !grown) {
      if (grown)
        freeSlots = grown;
      return -1;
    }
    freeSlots = grown;
    [slabs addObject:slab];
    [residency addAllocation:slab];
    residencyDirty = YES;
    ensure_residency();
    for (size_t i = 0; i < SLAB_SLOTS; ++i)
      freeSlots[freeCount++] = (uint32_t)(slotsMade + SLAB_SLOTS - 1 - i);
    slotsMade += SLAB_SLOTS;
  }
  *slot = freeSlots[--freeCount];
  NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> slab = slabs[*slot / SLAB_SLOTS];
  size_t offset = (size_t)(*slot % SLAB_SLOTS) * 32;
  *contents = (uint32_t *)((char *)slab.contents + offset);
  *address = slab.gpuAddress + offset;
  return 0;
}

// After Metal refuses the library, a kernel or a dispatch: say when the GPU
// is one the engine has never been run on.
static void unverified_hint(void) {
  if (support.status == QD_GPU_UNVERIFIED)
    fprintf(stderr, "quench: this GPU is unverified. %s\n", support.summary);
}

// Kernels size thread groups in whole SIMD groups of QD_KERNEL_SIMD_WIDTH
// threads, and a tensor operation is undefined when the number of SIMD
// groups dispatched differs from the number it was written for. Every
// kernel has run on the verified family, so only other GPUs are checked.
static BOOL pipeline_fits(NSString *name, id<MTLComputePipelineState> p) {
  if (support.status == QD_GPU_VERIFIED || p.threadExecutionWidth == QD_KERNEL_SIMD_WIDTH)
    return YES;
  fprintf(stderr, "%s: kernels are written for SIMD groups of %d threads; this GPU runs %lu\n",
          name.UTF8String, QD_KERNEL_SIMD_WIDTH, (unsigned long)p.threadExecutionWidth);
  return NO;
}

// Why the last stage_open failed, for the caller to report: the GPU verdict
// when the engine refuses this GPU, otherwise what Metal refused.
static char open_error[1024];
const char *stage_open_error(void) { return open_error; }

int stage_open(const char *path) {
  @autoreleasepool {
    NSError *error = nil;
    open_error[0] = 0;
    gpu = MTLCreateSystemDefaultDevice();
    // The same go/no-go quench check reports, from the device's capabilities.
    qd_hardware hardware;
    qd_hardware_probe_device(&hardware, (__bridge void *)gpu);
    qd_hardware_support(&hardware, &support);
    if (!gpu || support.status == QD_GPU_UNSUPPORTED) {
      snprintf(open_error, sizeof open_error, "%s", support.summary);
      return -1;
    }
    static BOOL warned;
    if (support.status != QD_GPU_VERIFIED && !warned) {
      warned = YES;
      fprintf(stderr, "quench: %s\n", support.summary);
    }
    library = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(path)]
                               error:&error];
    if (!library) {
      snprintf(open_error, sizeof open_error, "cannot open Metal library %s: %s", path,
               error.localizedDescription.UTF8String ?: "unknown error");
      unverified_hint();
      return -1;
    }
    compiler = [gpu newCompilerWithDescriptor:[MTL4CompilerDescriptor new]
                                        error:&error];
    queue = [gpu newMTL4CommandQueue];
    allocator = [gpu newCommandAllocator];
    command = [gpu newCommandBuffer];
    second_allocator = [gpu newCommandAllocator];
    second_command = [gpu newCommandBuffer];
    residency =
        [gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                     error:&error];
    if (!library || !compiler || !queue || !residency || !allocator ||
        !command || !second_allocator || !second_command) {
      snprintf(open_error, sizeof open_error, "Metal initialization failed: %s",
               error.localizedDescription.UTF8String ?: "a command queue, allocator or residency set could not be created");
      unverified_hint();
      return -1;
    }
    buffers = [NSMutableArray new];
    mappedRanges = nil;
    ops = [NSMutableArray new];
    pipelines = [NSMutableDictionary new];
    slabs = [NSMutableArray new];
    residencyDirty = NO;
    residencyAttached = NO;
    freeCount = retiringCount = slotsMade = 0;
    ++generation;
    return 0;
  }
}
// Fresh storage only. Model state relies on newBufferWithLength:options:
// returning zeroed bytes. A future pool must clear reused storage here.
int stage_buffer(size_t bytes) {
  @autoreleasepool {
    if (!bytes || bytes > gpu.maxBufferLength)
      return -1;
    id<MTLBuffer> b = [gpu newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
    if (!b)
      return -1;
    [residency addAllocation:b];
    residencyDirty = YES;
    [buffers addObject:b];
    return (int)buffers.count - 1;
  }
}
// MTLBuffer.contents returns an inner pointer. Give ARC a precise receiver
// lifetime so C hosts without a per-request autorelease pool do not retain
// the buffer past stage_close. The buffers array owns it for the session.
static void *buffer_contents(unsigned index) {
  NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> buffer = buffers[index];
  return buffer.contents;
}

void *stage_data(unsigned index) {
  if (mappedRanges && mappedRanges[@(index)])
    return NULL;
  return index < buffers.count ? buffer_contents(index) : NULL;
}
// Bytes a handle covers: its range for a mapping view, else the buffer.
size_t stage_length(unsigned index) {
  if (index >= buffers.count) return 0;
  NSValue *value = mappedRanges[@(index)];
  return value ? value.rangeValue.length : buffers[index].length;
}
const void *stage_mapped_data(unsigned index) {
  NSValue *value = mappedRanges[@(index)];
  if (!value) return NULL;
  return (const char *)buffer_contents(index) + value.rangeValue.location;
}

int stage_map_file(int fd, uint64_t offset, size_t bytes) {
  @autoreleasepool {
    struct stat info;
    if (fstat(fd, &info) < 0) return -1;
    size_t page = (size_t)getpagesize(), skip = offset % page;
    if (!S_ISREG(info.st_mode) || info.st_size < 0 || !bytes ||
        offset > (uint64_t)info.st_size || bytes > (uint64_t)info.st_size - offset ||
        bytes > SIZE_MAX - skip - (page - 1)) {
      errno = EINVAL;
      return -1;
    }
    size_t length = (skip + bytes + page - 1) / page * page;
    if (length > gpu.maxBufferLength) { errno = EFBIG; return -1; }
    void *ptr = mmap(NULL, length, PROT_READ, MAP_SHARED, fd, (off_t)(offset - skip));
    if (ptr == MAP_FAILED) return -1;
    id<MTLBuffer> b = [gpu newBufferWithBytesNoCopy:ptr length:length
                       options:MTLResourceStorageModeShared
                       deallocator:^(void *base, NSUInteger n) { munmap(base, n); }];
    if (!b) { munmap(ptr, length); errno = ENOMEM; return -1; }
    [residency addAllocation:b];
    residencyDirty = YES;
    unsigned index = (unsigned)buffers.count;
    [buffers addObject:b];
    if (!mappedRanges) mappedRanges = [NSMutableDictionary new];
    mappedRanges[@(index)] = [NSValue valueWithRange:NSMakeRange(skip, bytes)];
    return (int)index;
  }
}

int stage_mapped_slice(unsigned source, size_t skip, size_t size) {
  @autoreleasepool {
    NSValue *value = mappedRanges[@(source)];
    if (!value) { errno = EINVAL; return -1; }
    NSRange parent = value.rangeValue;
    if (!size || skip > parent.length || size > parent.length - skip) {
      errno = EINVAL;
      return -1;
    }
    if (skip == 0 && size == parent.length) return (int)source;
    unsigned index = (unsigned)buffers.count;
    [buffers addObject:buffers[source]];
    mappedRanges[@(index)] = [NSValue valueWithRange:NSMakeRange(parent.location + skip, size)];
    return (int)index;
  }
}
// An aligned copy of an unaligned file tensor has the same read-only binding
// contract as a file mapping. Preserve subrange and typed host-view support.
int stage_seal_buffer(unsigned index) {
  if (index >= buffers.count || mappedRanges[@(index)]) return -1;
  if (!mappedRanges) mappedRanges = [NSMutableDictionary new];
  mappedRanges[@(index)] = [NSValue valueWithRange:NSMakeRange(0, buffers[index].length)];
  return 0;
}
uint64_t stage_footprint(void) {
  struct rusage_info_v4 usage = {};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage))
    return 0;
  return usage.ri_phys_footprint;
}
// Read directly into the final shared allocation, with bounded read sizes.
int stage_read_file(uint32_t index, int fd, uint64_t offset, size_t size) {
  if (mappedRanges && mappedRanges[@(index)]) {
    errno = EACCES;
    return -1;
  }
  if (index >= buffers.count || size > buffers[index].length ||
      offset > INT64_MAX || size > INT64_MAX - offset) {
    errno = EINVAL;
    return -1;
  }
  char *dst = buffer_contents(index);
  while (size) {
    size_t request = MIN(size, 8u * 1024u * 1024u);
    ssize_t n = pread(fd, dst, request, (off_t)offset);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0) {
      if (!n)
        errno = EIO;
      return -1;
    }
    dst += n;
    size -= (size_t)n;
    offset += (uint64_t)n;
  }
  return 0;
}

// A read-only map of each file the gather reads, made on first use. PLE
// pieces are 8 to 64 bytes: a pread per piece costs a system call, a copy from
// the map costs none once the page is cached. A map is found by the file's
// device and inode, checked with fstat on each gather, because a descriptor
// number is reused once its file closes. NULL if the file cannot be mapped;
// the gather then reads it with pread.
enum { MAPPED_FILES = 64 };
static struct {
  dev_t device;
  ino_t inode;
  const char *base;
  uint64_t size;
} mapped[MAPPED_FILES];
static uint32_t mapped_count;

static const char *file_map(int32_t fd, uint64_t *size) {
  struct stat st;
  *size = 0;
  if (fstat(fd, &st) || st.st_size <= 0)
    return NULL;
  for (uint32_t i = 0; i < mapped_count; ++i)
    if (mapped[i].device == st.st_dev && mapped[i].inode == st.st_ino) {
      if (mapped[i].size == (uint64_t)st.st_size) {
        *size = mapped[i].size;
        return mapped[i].base;
      }
      // The file changed size: drop the old map and make a new one here.
      munmap((void *)mapped[i].base, (size_t)mapped[i].size);
      mapped[i] = mapped[--mapped_count];
      break;
    }
  if (mapped_count == MAPPED_FILES)
    return NULL;
  void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  if (m == MAP_FAILED)
    return NULL;
  mapped[mapped_count].device = st.st_dev;
  mapped[mapped_count].inode = st.st_ino;
  mapped[mapped_count].base = m;
  mapped[mapped_count].size = (uint64_t)st.st_size;
  *size = mapped[mapped_count++].size;
  return m;
}

// Reads count small file pieces concurrently into dst. PLE rows are scattered
// across an 11.9 GiB table, so serial reads of cold rows wait on the SSD one at
// a time. Each piece must fit in one pread call. Returns -1 with errno set if
// any piece fails or comes back short.
int stage_pread_gather(const int32_t *fds, const uint64_t *offsets,
                       const uint32_t *sizes, const uint64_t *targets,
                       uint32_t count, void *dst) {
  if (!count) return 0;
  if (!fds || !offsets || !sizes || !targets || !dst) {
    errno = EINVAL;
    return -1;
  }
  // Maps are made here, on the calling thread, before the concurrent copies.
  const char *bases[MAPPED_FILES];
  uint64_t limits[MAPPED_FILES];
  int32_t keys[MAPPED_FILES];
  uint32_t known = 0;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t k = 0;
    while (k < known && keys[k] != fds[i])
      ++k;
    if (k == known) {
      if (known == MAPPED_FILES) {
        errno = EMFILE;
        return -1;
      }
      keys[known] = fds[i];
      bases[known] = file_map(fds[i], &limits[known]);
      ++known;
    }
  }
  __block int failure = 0;
  char *base = dst;
  const char *const *map_bases = bases;
  const uint64_t *map_limits = limits;
  const int32_t *map_keys = keys;
  dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
    char *out = base + targets[i];
    size_t left = sizes[i];
    off_t at = (off_t)offsets[i];
    uint32_t k = 0;
    while (map_keys[k] != fds[i])
      ++k;
    if (map_bases[k] && (uint64_t)at + left <= map_limits[k]) {
      memcpy(out, map_bases[k] + at, left);
      return;
    }
    while (left) {
      ssize_t n = pread(fds[i], out, left, at);
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0) {
        __atomic_store_n(&failure, n ? errno : EIO, __ATOMIC_RELAXED);
        return;
      }
      out += n;
      left -= (size_t)n;
      at += n;
    }
  });
  if (failure) {
    errno = failure;
    return -1;
  }
  return 0;
}

// Map a read-only checkpoint shard once (cached by dev/ino) for zero-syscall
// PLE gathers. Returns NULL if the fd cannot be mapped.
const char *stage_map_ple_fd(int32_t fd, uint64_t *size) {
  return file_map(fd, size);
}

// Gather pre-mapped PLE pieces concurrently without per-step fstat() syscalls.
// Groups 3 pieces (weight, scale, bias of one row-head) per task when possible
// to cut GCD task fan-out by 3x while keeping cold SSD page faults parallel.
int stage_ple_gather_mapped(const char *const *srcs, const uint32_t *sizes,
                            const uint64_t *targets, uint32_t count, void *dst) {
  if (!count)
    return 0;
  char *base = dst;
  if (count % 3 == 0) {
    uint32_t groups = count / 3;
    dispatch_apply(groups, DISPATCH_APPLY_AUTO, ^(size_t g) {
      size_t i = g * 3;
      memcpy(base + targets[i], srcs[i], sizes[i]);
      memcpy(base + targets[i + 1], srcs[i + 1], sizes[i + 1]);
      memcpy(base + targets[i + 2], srcs[i + 2], sizes[i + 2]);
    });
  } else {
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
      memcpy(base + targets[i], srcs[i], sizes[i]);
    });
  }
  return 0;
}

uint64_t stage_bytes(void) { return gpu.currentAllocatedSize; }
// The GPU architecture name, such as applegpu_g17s (MLX's device_info
// "architecture"), or NULL before stage_open.
const char *stage_architecture(void) {
  static char name[64];
  if (!gpu)
    return NULL;
  @autoreleasepool {
    snprintf(name, sizeof name, "%s", gpu.architecture.name.UTF8String);
  }
  return name;
}
int stage_thermal(void) { return (int)NSProcessInfo.processInfo.thermalState; }

int stage_op_with_read_mask(const char *kernel, const uint32_t *ids, uint32_t count,
             const uint32_t *params, uint32_t gx, uint32_t gy, uint32_t gz,
             uint32_t width, uint32_t readMask) {
  @autoreleasepool {
    if (count > 15 || !width || !gx || !gy || !gz)
      return -1;
    NSError *error = nil;
    NSString *name = @(kernel);
    id<MTLComputePipelineState> p = pipelines[name];
    if (!p) {
      MTL4LibraryFunctionDescriptor *fn = [MTL4LibraryFunctionDescriptor new];
      fn.library = library;
      fn.name = name;
      MTL4ComputePipelineDescriptor *desc = [MTL4ComputePipelineDescriptor new];
      desc.computeFunctionDescriptor = fn;
      p = [compiler newComputePipelineStateWithDescriptor:desc
                                      compilerTaskOptions:nil
                                                    error:&error];
      if (!p) {
        fprintf(stderr, "%s: %s\n", kernel, error.description.UTF8String);
        unverified_hint();
        return -1;
      }
      if (!pipeline_fits(name, p)) {
        unverified_hint();
        return -1;
      }
      pipelines[name] = p;
    }
    if (width > p.maxTotalThreadsPerThreadgroup) {
      fprintf(stderr, "%s: needs thread groups of %u threads; this GPU allows %lu\n", kernel,
              width, (unsigned long)p.maxTotalThreadsPerThreadgroup);
      unverified_hint();
      return -1;
    }
    MTL4ArgumentTableDescriptor *d = [MTL4ArgumentTableDescriptor new];
    d.maxBufferBindCount = 16;
    id<MTL4ArgumentTable> table = [gpu newArgumentTableWithDescriptor:d
                                                                error:&error];
    uint32_t constant, *words;
    uint64_t constantAddress;
    if (!table || take_constant(&constant, &words, &constantAddress))
      return -1;
    StageOp *op = [StageOp new];
    op.constant = constant + 1; // released with op on any early return
    op.generation = generation;
    for (int i = 0; i < 8; i++)
      words[i] = params ? params[i] : 0;
    for (unsigned i = 0; i < count; i++) {
      if (ids[i] >= buffers.count)
        return -1;
      MTLGPUAddress address = buffers[ids[i]].gpuAddress;
      if (mappedRanges) {
        NSValue *range = mappedRanges[@(ids[i])];
        if (range) {
          if (!(readMask & (1u << i))) return -1;
          address += range.rangeValue.location;
        }
      }
      [table setAddress:address atIndex:i];
    }
    [table setAddress:constantAddress atIndex:15];
    op.pipeline = p;
    op.table = table;
    op.groups = MTLSizeMake(gx, gy, gz);
    op.width = width;
    op.kernel = name;
    [ops addObject:op];
    return 0;
  }
}

static double uptime(void);

int stage_compile_pipelines(const char *const *kernels, uint32_t count);
int stage_slots_busy(void);

// Some model graphs never use clear_counts. An empty submission can make
// weights resident without actually waking compute. Prepare one real, reusable
// dispatch per stage session, independent of the active adapter's kernel list.
static int prepare_warm_dispatch(void) {
  if (warmTable)
    return 0;
  const char *kernel = "clear_counts";
  if (!pipelines[@"clear_counts"] && stage_compile_pipelines(&kernel, 1))
    return -1;
  id<MTLBuffer> scratch =
      [gpu newBufferWithLength:256 * sizeof(uint32_t)
                       options:MTLResourceStorageModeShared];
  MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
  td.maxBufferBindCount = 1;
  id<MTL4ArgumentTable> table = [gpu newArgumentTableWithDescriptor:td error:nil];
  if (!scratch || !table)
    return -1;
  [table setAddress:scratch.gpuAddress atIndex:0];
  warmScratch = scratch;
  warmTable = table;
  [residency addAllocation:warmScratch];
  residencyDirty = YES;
  return 0;
}

// The first commit waits for newly mapped weights. Later commits keep the
// GPU warm during the server's idle window. Return elapsed seconds or -1.
double stage_warm_residency(void) {
  if (!queue || stage_slots_busy())
    return -1;
  @autoreleasepool {
    if (prepare_warm_dispatch())
      return -1;
    ensure_residency();
    double start = uptime();
    [allocator reset];
    [command beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> enc = [command computeCommandEncoder];
    if (!enc) {
      [command endCommandBuffer];
      return -1;
    }
    [enc setComputePipelineState:pipelines[@"clear_counts"]];
    [enc setArgumentTable:warmTable];
    [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [command endCommandBuffer];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    __block NSError *failure = nil;
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      failure = feedback.error;
      dispatch_semaphore_signal(done);
    }];
    [queue commit:&command count:1 options:opts];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    if (failure) {
      fprintf(stderr, "%s\n", failure.description.UTF8String);
      return -1;
    }
    return uptime() - start;
  }
}

// Compile the named compute pipelines that are not compiled yet, several at
// a time, so a later stage_op does not compile on first use. Returns -1 if
// any fails.
int stage_compile_pipelines(const char *const *kernels, uint32_t count) {
  @autoreleasepool {
    NSMutableArray<NSString *> *names = [NSMutableArray new];
    for (uint32_t i = 0; i < count; ++i) {
      NSString *name = @(kernels[i]);
      if (!pipelines[name] && ![names containsObject:name])
        [names addObject:name];
    }
    NSUInteger n = names.count;
    NSMutableArray *compiled = [NSMutableArray arrayWithCapacity:n];
    for (NSUInteger i = 0; i < n; ++i)
      [compiled addObject:[NSNull null]];
    id<MTL4Compiler> shared = compiler;
    id<MTLLibrary> source = library;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t i) {
                     MTL4LibraryFunctionDescriptor *fn =
                         [MTL4LibraryFunctionDescriptor new];
                     fn.library = source;
                     fn.name = names[i];
                     MTL4ComputePipelineDescriptor *desc =
                         [MTL4ComputePipelineDescriptor new];
                     desc.computeFunctionDescriptor = fn;
                     NSError *error = nil;
                     id<MTLComputePipelineState> p =
                         [shared newComputePipelineStateWithDescriptor:desc
                                                   compilerTaskOptions:nil
                                                                 error:&error];
                     @synchronized(compiled) {
                       compiled[i] = p ? (id)p : (id)[NSNull null];
                     }
                   });
    int status = 0;
    for (NSUInteger i = 0; i < n; ++i) {
      if (compiled[i] == [NSNull null]) {
        fprintf(stderr, "%s: pipeline compilation failed\n", names[i].UTF8String);
        status = -1;
        continue;
      }
      if (!pipeline_fits(names[i], compiled[i])) {
        status = -1;
        continue;
      }
      pipelines[names[i]] = compiled[i];
    }
    if (status)
      unverified_hint();
    return status;
  }
}

int stage_op(const char *kernel, const uint32_t *ids, uint32_t count,
             const uint32_t *params, uint32_t gx, uint32_t gy, uint32_t gz,
             uint32_t width) {
  return stage_op_with_read_mask(kernel, ids, count, params, gx, gy, gz, width, 0);
}

// Single-owner stage context. Read after the completion semaphore fires.
static double last_gpu_seconds;
double stage_gpu_seconds(void) { return last_gpu_seconds; }

// Where the last submission's wall time went, in seconds: command objects,
// encoding, commit call, commit return to GPU start, GPU end to wake-up.
static double phases[5];
static double gpu_start, gpu_end;
double stage_phase_seconds(uint32_t i) { return i < 5 ? phases[i] : -1; }

// Optional GPU timestamps at the start of every barrier interval and after the
// last dispatch. Diagnostic only: precise timestamps can serialize the encoder.
enum { STAMP_CAPACITY = 4096 };
static id<MTL4CounterHeap> stamps;
static double stampFrequency;
static MTL4TimestampGranularity stampGranularity;
static uint32_t stampCount;
static uint32_t stampOps[STAMP_CAPACITY];
static double stampSeconds[STAMP_CAPACITY];
// Each interval's first kernel, kept because the op list is truncated after
// a submission.
static char stampKernels[STAMP_CAPACITY][48];
// mode 0 disables stamps, 1 requests precise and 2 relaxed timestamps.
int stage_profile_dispatches(uint32_t mode) {
  if (mode == 0 || mode > 2) {
    stamps = nil;
    stampCount = 0;
    return 0;
  }
  MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new];
  d.type = MTL4CounterHeapTypeTimestamp;
  d.count = STAMP_CAPACITY;
  NSError *error = nil;
  stamps = [gpu newCounterHeapWithDescriptor:d error:&error];
  if (!stamps) {
    fprintf(stderr, "counter heap: %s\n", error.description.UTF8String);
    return -1;
  }
  stampGranularity = mode == 1 ? MTL4TimestampGranularityPrecise : MTL4TimestampGranularityRelaxed;
  stampFrequency = (double)[gpu queryTimestampFrequency];
  return stampFrequency > 0 ? 0 : -1;
}
// Comma-separated kernel-name prefixes. When set, only intervals whose first
// op matches are bracketed, which keeps the timestamp perturbation small.
static NSArray<NSString *> *stampPrefixes;
void stage_profile_filter(const char *csv) {
  stampPrefixes = csv && *csv ? [@(csv) componentsSeparatedByString:@","] : nil;
}
static BOOL stamp_selected(StageOp *op) {
  if (!stampPrefixes) return YES;
  for (NSString *prefix in stampPrefixes)
    if ([op.kernel hasPrefix:prefix]) return YES;
  return NO;
}
// Timing probe only: ops whose kernel starts with one of these prefixes are
// not encoded, so results are garbage. The removal delta bounds a group's cost.
static NSArray<NSString *> *skipPrefixes;
void stage_profile_skip(const char *csv) {
  skipPrefixes = csv && *csv ? [@(csv) componentsSeparatedByString:@","] : nil;
}
static BOOL skipped(StageOp *op) {
  for (NSString *prefix in skipPrefixes)
    if ([op.kernel hasPrefix:prefix]) return YES;
  return NO;
}
uint32_t stage_stamp_count(void) { return stampCount; }
uint32_t stage_stamp_op(uint32_t k) { return k < stampCount ? stampOps[k] : UINT32_MAX; }
double stage_stamp_seconds(uint32_t k) { return k < stampCount ? stampSeconds[k] : -1; }
const char *stage_stamp_kernel(uint32_t k) { return k < stampCount ? stampKernels[k] : NULL; }
const char *stage_op_kernel(uint32_t i) {
  return i < ops.count ? ops[i].kernel.UTF8String : NULL;
}
static double uptime(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

// Encodes ops [begin, end) into one command buffer and waits for completion.
// barrier[i - begin] selects a full dispatch barrier before op i; NULL keeps
// one before every op after the first. Omitting a barrier between dependent
// ops races, so callers may do that only for timing probes.
// As stage_run_mask, calling ready(context) after encoding and before the
// commit; a nonzero result abandons the submission. Host work the GPU needs
// only at execution, such as reading file rows into a shared buffer, can
// overlap the encoding this way.
double stage_run_mask_then(uint32_t begin, uint32_t end, const uint8_t *barrier,
                           int (*ready)(void *), void *context) {
  if (begin >= end || end > ops.count || slotPending[0])
    return -1;
  slotEncoded[0] = NO;
  @autoreleasepool {
    ensure_residency();
    double start = uptime();
    [allocator reset];
    [command beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> enc = [command computeCommandEncoder];
    if (!enc) {
      // Close the shared buffer so the next submission can begin it again.
      [command endCommandBuffer];
      return -1;
    }
    double created = uptime();
    BOOL first = YES;
    BOOL selected = NO;
    BOOL pending = NO;
    uint32_t nstamps = 0;
    for (uint32_t i = begin; i < end; ++i) {
      StageOp *op = ops[i];
      if (skipPrefixes && skipped(op)) {
        pending = pending || (!first && (!barrier || barrier[i - begin]));
        continue;
      }
      BOOL fence = !first && (pending || !barrier || barrier[i - begin]);
      pending = NO;
      if (fence)
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
      if (stamps && (first || fence)) {
        BOOL next = stamp_selected(op);
        if ((selected || next) && nstamps + 1 < STAMP_CAPACITY) {
          stampOps[nstamps] = i;
          snprintf(stampKernels[nstamps], sizeof stampKernels[0], "%s", op.kernel.UTF8String);
          [enc writeTimestampWithGranularity:stampGranularity
                                    intoHeap:stamps
                                     atIndex:nstamps++];
        }
        selected = next;
      }
      first = NO;
      [enc setComputePipelineState:op.pipeline];
      [enc setArgumentTable:op.table];
      [enc dispatchThreadgroups:op.groups
          threadsPerThreadgroup:MTLSizeMake(op.width, 1, 1)];
    }
    if (stamps && selected) {
      [enc barrierAfterEncoderStages:MTLStageDispatch
                 beforeEncoderStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
      stampOps[nstamps] = end;
      stampKernels[nstamps][0] = 0;
      [enc writeTimestampWithGranularity:stampGranularity
                                intoHeap:stamps
                                 atIndex:nstamps++];
    }
    [enc endEncoding];
    [command endCommandBuffer];
    double encoded = uptime();
    if (ready && ready(context))
      return -1;
    double readied = uptime(); // the commit phase excludes the wait
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    __block NSError *failure = nil;
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      failure = feedback.error;
      gpu_start = feedback.GPUStartTime;
      gpu_end = feedback.GPUEndTime;
      last_gpu_seconds = gpu_end - gpu_start;
      dispatch_semaphore_signal(done);
    }];
    [queue commit:&command count:1 options:opts];
    double committed = uptime();
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    double woke = uptime();
    if (failure) {
      fprintf(stderr, "%s\n", failure.description.UTF8String);
      return -1;
    }
    stampCount = 0;
    if (stamps && nstamps) {
      NSData *data = [stamps resolveCounterRange:NSMakeRange(0, nstamps)];
      const MTL4TimestampHeapEntry *e = data.bytes;
      if (data.length >= nstamps * sizeof(*e)) {
        for (uint32_t k = 0; k < nstamps; k++)
          stampSeconds[k] = (double)(e[k].timestamp - e[0].timestamp) / stampFrequency;
        stampCount = nstamps;
      }
      [stamps invalidateCounterRange:NSMakeRange(0, nstamps)];
    }
    phases[0] = created - start;
    phases[1] = encoded - created;
    phases[2] = committed - readied;
    phases[3] = gpu_start - committed;
    phases[4] = woke - gpu_end;
    return woke - start;
  }
}
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier) {
  return stage_run_mask_then(begin, end, barrier, NULL, NULL);
}
double stage_run_range(uint32_t begin, uint32_t end) {
  return stage_run_mask(begin, end, NULL);
}

// Split submissions: two command buffers (slots 0 and 1), so one can be
// encoded while the other runs. Slot 0 shares the buffer of stage_run_mask, so
// neither may be used while the other's submission is pending. Encoding a
// slot waits for nothing; wait for a slot before encoding into it again.
// Dispatch timestamps are not supported: stage_encode_slot refuses while
// they are enabled. Timing (stage_gpu_seconds, stage_phase_seconds) describes
// the last slot waited for; its wake phase includes any host work done
// between the GPU finishing and the wait.
static dispatch_semaphore_t slotDone[2];
static NSError *slotFailure[2];
static double slotGPU[2][2];
static double slotTimes[2][4]; // start, created, encoded, committed
static double slotCommit[2];

int stage_profiling(void) { return stamps != nil; }

int stage_encode_slot(uint32_t slot, uint32_t begin, uint32_t end,
                      const uint8_t *barrier) {
  if (slot > 1 || begin >= end || end > ops.count || stamps || slotPending[slot])
    return -1;
  id<MTL4CommandAllocator> alloc = slot ? second_allocator : allocator;
  id<MTL4CommandBuffer> cb = slot ? second_command : command;
  @autoreleasepool {
    ensure_residency();
    double start = uptime();
    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
      [cb endCommandBuffer];
      return -1;
    }
    double created = uptime();
    BOOL first = YES, pending = NO;
    for (uint32_t i = begin; i < end; ++i) {
      StageOp *op = ops[i];
      if (skipPrefixes && skipped(op)) {
        pending = pending || (!first && (!barrier || barrier[i - begin]));
        continue;
      }
      if (!first && (pending || !barrier || barrier[i - begin]))
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
      pending = NO;
      first = NO;
      [enc setComputePipelineState:op.pipeline];
      [enc setArgumentTable:op.table];
      [enc dispatchThreadgroups:op.groups
          threadsPerThreadgroup:MTLSizeMake(op.width, 1, 1)];
    }
    [enc endEncoding];
    [cb endCommandBuffer];
    slotTimes[slot][0] = start;
    slotTimes[slot][1] = created;
    slotTimes[slot][2] = uptime();
    slotEncoded[slot] = YES;
    return 0;
  }
}

void stage_discard_slot(uint32_t slot) {
  if (slot <= 1 && !slotPending[slot])
    slotEncoded[slot] = NO;
}

int stage_commit_slot(uint32_t slot) {
  if (slot > 1 || !slotEncoded[slot])
    return -1;
  @autoreleasepool {
    if (!slotDone[slot])
      slotDone[slot] = dispatch_semaphore_create(0);
    dispatch_semaphore_t done = slotDone[slot];
    slotFailure[slot] = nil;
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      slotFailure[slot] = feedback.error;
      slotGPU[slot][0] = feedback.GPUStartTime;
      slotGPU[slot][1] = feedback.GPUEndTime;
      dispatch_semaphore_signal(done);
    }];
    id<MTL4CommandBuffer> cb = slot ? second_command : command;
    double before = uptime();
    [queue commit:&cb count:1 options:opts];
    slotTimes[slot][3] = uptime();
    slotCommit[slot] = slotTimes[slot][3] - before;
    slotEncoded[slot] = NO;
    slotPending[slot] = YES;
    return 0;
  }
}

// Wait for a committed slot. Returns its wall seconds from the start of
// encoding to wake-up, or -1 on a GPU error.
double stage_wait_slot(uint32_t slot) {
  if (slot > 1 || !slotPending[slot])
    return -1;
  dispatch_semaphore_wait(slotDone[slot], DISPATCH_TIME_FOREVER);
  double woke = uptime();
  slotPending[slot] = NO;
  if (slotFailure[slot]) {
    fprintf(stderr, "%s\n", slotFailure[slot].description.UTF8String);
    return -1;
  }
  gpu_start = slotGPU[slot][0];
  gpu_end = slotGPU[slot][1];
  last_gpu_seconds = gpu_end - gpu_start;
  stampCount = 0;
  phases[0] = slotTimes[slot][1] - slotTimes[slot][0];
  phases[1] = slotTimes[slot][2] - slotTimes[slot][1];
  phases[2] = slotCommit[slot];
  phases[3] = gpu_start - slotTimes[slot][3];
  phases[4] = woke - gpu_end;
  return woke - slotTimes[slot][0];
}

uint32_t stage_op_count(void) { return (uint32_t)ops.count; }
int stage_save_range(uint32_t begin, uint32_t end) {
  if (end > ops.count || end <= begin || savedOps.count >= 4096) return -1;
  @autoreleasepool {
    if (!savedOps)
      savedOps = [NSMutableArray new];
    [savedOps addObject:[ops subarrayWithRange:NSMakeRange(begin, end - begin)]];
  }
  return (int)savedOps.count - 1;
}
// Replace saved graph index with ops [begin, end); the old graph's ops and
// argument tables are released and their slots retired. Call only when no
// command buffer is encoded or pending (stage_slots_busy).
int stage_resave_range(uint32_t index, uint32_t begin, uint32_t end) {
  if (end > ops.count || end <= begin || index >= savedOps.count) return -1;
  @autoreleasepool {
    savedOps[index] = [ops subarrayWithRange:NSMakeRange(begin, end - begin)];
  }
  return 0;
}
// Call only after the previous submission has completed and only for
// privately saved graphs whose parameters are not shared with immutable replays.
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot, uint32_t value) {
  if (index >= savedOps.count || op >= savedOps[index].count || slot >= 8) return -1;
  uint32_t constant = savedOps[index][op].constant - 1;
  NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> slab = slabs[constant / SLAB_SLOTS];
  ((uint32_t *)((char *)slab.contents + (size_t)(constant % SLAB_SLOTS) * 32))[slot] = value;
  return 0;
}
int stage_replay_saved(uint32_t index) {
  if (index >= savedOps.count) return -1;
  @autoreleasepool {
    [ops addObjectsFromArray:savedOps[index]];
  }
  return 0;
}
void stage_truncate_ops(uint32_t count) {
  if (count >= ops.count)
    return;
  @autoreleasepool {
    [ops removeObjectsInRange:NSMakeRange(count, ops.count - count)];
  }
}
// Whether a slot holds an encoded or committed command buffer.
int stage_slots_busy(void) {
  return slotEncoded[0] || slotEncoded[1] || slotPending[0] || slotPending[1];
}
// Parameter slots made, and those held by live ops.
uint64_t stage_constant_slots(int live) {
  return live ? slotsMade - freeCount - retiringCount : slotsMade;
}
double stage_run(void) { return stage_run_range(0, (uint32_t)ops.count); }

void stage_close(void) {
  @autoreleasepool {
    if (residency) {
      if (queue && residencyAttached)
        [queue removeResidencySet:residency];
      [residency endResidency];
    }
    savedOps = nil;
    mappedRanges = nil;
    // Decoder shard pointers and synchronous PLE gathers are session-local.
    while (mapped_count) {
      --mapped_count;
      munmap((void *)mapped[mapped_count].base, (size_t)mapped[mapped_count].size);
    }
    ops = nil;
    slabs = nil;
    free(freeSlots);
    free(retiring);
    freeSlots = retiring = NULL;
    freeCount = retiringCount = retiringCap = slotsMade = 0;
    slotEncoded[0] = slotEncoded[1] = 0;
    slotPending[0] = slotPending[1] = 0;
    stamps = nil;
    stampCount = 0;
    buffers = nil;
    warmTable = nil;
    warmScratch = nil;
    pipelines = nil;
    residencyDirty = NO;
    residencyAttached = NO;
    residency = nil;
    compiler = nil;
    library = nil;
    command = nil;
    allocator = nil;
    second_command = nil;
    second_allocator = nil;
    queue = nil;
    gpu = nil;
  }
}
