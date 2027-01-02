#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include "hardware.h"
#include "stage_device.h"
#include "tile_qualification.h"
#include "tile_policy.h"
#include "tile_profiles.h"
#import <CommonCrypto/CommonDigest.h>
#include "weight_read.h"
#include <errno.h>
#include <libproc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
static dispatch_semaphore_t slotDone[2];
static MTL4CommitFeedbackHandler slotHandler[2];
static NSError *slotFailure[2];
static double slotGPU[2][2];
static double slotTimes[2][4]; // start, created, encoded, committed
static double slotCommit[2];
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
static uint32_t generation, next_generation;

static id<MTLLibrary> library, alternateLibrary, mmaLibrary, linearLibrary;
static unsigned tileMask;

static id<MTLLibrary> tile_source(unsigned group, id<MTLLibrary> primary,
                                   id<MTLLibrary> alternate, id<MTLLibrary> mma,
                                   id<MTLLibrary> linear, unsigned mask) {
  switch (qd_group_route(mask, group)) {
  case QD_ROUTE_PORTABLE: return alternate;
  case QD_ROUTE_MMA:      return mma;
  case QD_ROUTE_LINEAR:   return linear;
  default:                return primary;
  }
}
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
void stage_pin_buffers(void) { ensure_residency(); }
typedef struct {
  uint8_t valid;
  size_t location;
  size_t length;
} StageMappedSpan;

// Only mapped or sealed handles have a logical byte range within their backing buffer.
static StageMappedSpan *mappedSpans;
static uint32_t mappedSpanCap;
static NSMutableArray<StageOp *> *ops;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
// A recorded decode layer reuses the same immutable argument tables, including
// their parameter slots. Its model and scratch buffers belong to this device.
static NSMutableArray<NSArray<StageOp *> *> *savedOps;

// Flat C mirror of each saved op list: avoids per-op NSArray subscripting,
// StageOp ObjC property sends and slab array lookups in the hot dispatch and
// parameter-patching paths. Holds only __unsafe_unretained pointers kept alive
// by savedOps and raw contents pointers into slabs (never extends ARC lifetimes).
typedef struct {
  __unsafe_unretained id<MTLComputePipelineState> pipeline;
  __unsafe_unretained id<MTL4ArgumentTable> table;
  MTLSize groups;
  MTLSize threads;
  uint32_t *params;
} StageFlatOp;

typedef struct {
  StageFlatOp *ops;
  uint32_t count;
} StageFlatList;

static StageFlatList *savedFlat;
static uint32_t savedFlatCount, savedFlatCap;

// Process-wide cache of immutable Metal library, compiler and compiled compute
// pipelines, keyed by metallib identity and GPU. Never retains buffers, slabs,
// residency sets or StageOps across stage_close.
static struct {
  BOOL valid, qualified;
  dev_t dev;
  ino_t ino;
  off_t size;
  time_t mtimeSec;
  long mtimeNsec;
  uint64_t gpuRegistryID;
  id<MTLLibrary> library;
  id<MTL4Compiler> compiler;
  NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
} pipelineCache;

static void free_saved_flat(void) {
  for (uint32_t i = 0; i < savedFlatCount; ++i)
    free(savedFlat[i].ops);
  free(savedFlat);
  savedFlat = NULL;
  savedFlatCount = savedFlatCap = 0;
}

static int build_flat_list(NSArray<StageOp *> *list, StageFlatList *out) {
  uint32_t n = (uint32_t)list.count;
  StageFlatOp *flat = calloc(n ? n : 1u, sizeof *flat);
  if (!flat)
    return -1;
  @autoreleasepool {
    for (uint32_t i = 0; i < n; ++i) {
      StageOp *op = list[i];
      uint32_t *p = NULL;
      if (op.constant) {
        uint32_t c = op.constant - 1u;
        NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> slab = slabs[c / SLAB_SLOTS];
        p = (uint32_t *)((char *)slab.contents + (size_t)(c % SLAB_SLOTS) * 32u);
      }
      flat[i] = (StageFlatOp){
          .pipeline = op.pipeline,
          .table = op.table,
          .groups = op.groups,
          .threads = MTLSizeMake(op.width, 1, 1),
          .params = p,
      };
    }
  }
  // Once per saved variant, off the replay path. Never dump parameters
  // (they can contain token IDs) or buffer contents.
  const char *trace = getenv("QUENCH_GRAPH_SHAPES");
  if (trace && !strcmp(trace, "1")) {
    @autoreleasepool {
      NSCountedSet<NSString *> *shapes = [NSCountedSet new];
      for (StageOp *op in list) {
        MTLSize g = op.groups;
        [shapes addObject:[NSString stringWithFormat:@"%@ %lu %lu %lu %lu", op.kernel,
                           (unsigned long)g.width, (unsigned long)g.height,
                           (unsigned long)g.depth, (unsigned long)op.width]];
      }
      for (NSString *shape in [shapes.allObjects sortedArrayUsingSelector:@selector(compare:)])
        fprintf(stderr, "quench-shape %s %lu\n", shape.UTF8String,
                (unsigned long)[shapes countForObject:shape]);
    }
  }
  out->ops = flat;
  out->count = n;
  return 0;
}

static inline const StageMappedSpan *mapped_span(unsigned index) {
  return index < mappedSpanCap && mappedSpans[index].valid ? &mappedSpans[index]
                                                           : NULL;
}

static int set_mapped_span(unsigned index, size_t location, size_t length) {
  if (index >= mappedSpanCap) {
    uint32_t next = mappedSpanCap ? mappedSpanCap * 2u : 1024u;
    while (next <= index)
      next *= 2u;
    StageMappedSpan *grown = realloc(mappedSpans, (size_t)next * sizeof *grown);
    if (!grown) {
      errno = ENOMEM;
      return -1;
    }
    memset(grown + mappedSpanCap, 0,
           (size_t)(next - mappedSpanCap) * sizeof *grown);
    mappedSpans = grown;
    mappedSpanCap = next;
  }
  mappedSpans[index] =
      (StageMappedSpan){.valid = 1, .location = location, .length = length};
  return 0;
}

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
// is one the engine has not been verified on.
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

static int stage_open_raw(const char *path, const char *peer, const char *mma,
                          const char *linear, unsigned mask) {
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
    struct stat libStat;
    BOOL hasStat = (stat(path, &libStat) == 0);
    const char *noCacheEnv = getenv("QUENCH_NO_PIPELINE_CACHE");
    BOOL allowProcCache = !peer && !mma && !linear &&
        !(noCacheEnv && noCacheEnv[0] && strcmp(noCacheEnv, "0") != 0);
    BOOL cacheHit =
        allowProcCache && hasStat && pipelineCache.valid &&
        pipelineCache.dev == libStat.st_dev &&
        pipelineCache.ino == libStat.st_ino &&
        pipelineCache.size == libStat.st_size &&
        pipelineCache.mtimeSec == libStat.st_mtimespec.tv_sec &&
        pipelineCache.mtimeNsec == libStat.st_mtimespec.tv_nsec &&
        pipelineCache.gpuRegistryID == gpu.registryID;
    if (cacheHit) {
      library = pipelineCache.library;
      compiler = pipelineCache.compiler;
      pipelines = pipelineCache.pipelines;
    } else {
      library = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(path)]
                                 error:&error];
      if (!library) {
        snprintf(open_error, sizeof open_error, "cannot open Metal library %s: %s",
                 path, error.localizedDescription.UTF8String ?: "unknown error");
        unverified_hint();
        return -1;
      }
      compiler = [gpu newCompilerWithDescriptor:[MTL4CompilerDescriptor new]
                                          error:&error];
      pipelines = [NSMutableDictionary new];
      if (compiler && allowProcCache && hasStat) {
        pipelineCache.valid = YES;
        pipelineCache.qualified = NO;
        pipelineCache.dev = libStat.st_dev;
        pipelineCache.ino = libStat.st_ino;
        pipelineCache.size = libStat.st_size;
        pipelineCache.mtimeSec = libStat.st_mtimespec.tv_sec;
        pipelineCache.mtimeNsec = libStat.st_mtimespec.tv_nsec;
        pipelineCache.gpuRegistryID = gpu.registryID;
        pipelineCache.library = library;
        pipelineCache.compiler = compiler;
        pipelineCache.pipelines = pipelines;
      }
    }
    queue = [gpu newMTL4CommandQueue];
    allocator = [gpu newCommandAllocator];
    command = [gpu newCommandBuffer];
    second_allocator = [gpu newCommandAllocator];
    second_command = [gpu newCommandBuffer];
    residency =
        [gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                     error:&error];
    tileMask = mask;
    alternateLibrary = peer ? [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(peer)] error:&error] : nil;
    mmaLibrary = mma ? [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(mma)] error:&error] : nil;
    linearLibrary = linear ? [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(linear)] error:&error] : nil;
    if ((linear && !linearLibrary) || (mma && !mmaLibrary) || (peer && !alternateLibrary) || !library || !compiler || !queue || !residency || !allocator ||
        !command || !second_allocator || !second_command) {
      snprintf(open_error, sizeof open_error, "Metal initialization failed: %s",
               error.localizedDescription.UTF8String ?: "a command queue, allocator or residency set could not be created");
      unverified_hint();
      return -1;
    }
    for (uint32_t s = 0; s < 2; ++s) {
      slotDone[s] = dispatch_semaphore_create(0);
      slotFailure[s] = nil;
      slotEncoded[s] = NO;
      slotPending[s] = NO;
      dispatch_semaphore_t done = slotDone[s];
      slotHandler[s] = [^(id<MTL4CommitFeedback> feedback) {
        slotFailure[s] = feedback.error;
        slotGPU[s][0] = feedback.GPUStartTime;
        slotGPU[s][1] = feedback.GPUEndTime;
        dispatch_semaphore_signal(done);
      } copy];
    }
    buffers = [NSMutableArray new];
    free(mappedSpans);
    mappedSpans = NULL;
    mappedSpanCap = 0;
    ops = [NSMutableArray new];
    slabs = [NSMutableArray new];
    free_saved_flat();
    residencyDirty = NO;
    residencyAttached = NO;
    freeCount = retiringCount = slotsMade = 0;
    generation = ++next_generation;
    return 0;
  }
}

static unsigned qualified_open(const char *path, const char *peer, const char *mma,
                               const char *linear, unsigned mask,
                               int full, double *timing) {
  if (stage_open_raw(path, peer, mma, linear, mask))
    return 0;
  if (!peer && !mma && !linear && !full && pipelineCache.qualified && library == pipelineCache.library)
    return QD_ALL_TILES;
  unsigned passed = tile_qualify(full, timing);
  if (passed != QD_ALL_TILES) {
    snprintf(open_error, sizeof open_error, "Metal tile CPU check failed (groups 0x%x)",
             QD_ALL_TILES ^ passed);
    if (!peer && !mma && !linear && library == pipelineCache.library)
      pipelineCache.qualified = NO;
    return passed;
  }
  // No user buffers exist yet. Discard the fixtures without shifting any
  // adapter buffer indices or leaving probe dispatches on the command list.
  stage_truncate_ops(0);
  for (id<MTLBuffer> buffer in buffers)
    [residency removeAllocation:buffer];
  [buffers removeAllObjects];
  residencyDirty = YES;
  if (!peer && !mma && !linear && library == pipelineCache.library)
    pipelineCache.qualified = YES;
  return passed;
}

// Only substitute a peer of the stock library, never a caller's custom
// metallib. The portable implementation targets the minimum deployment OS.
static int tile_path(const char *path, const char *variant, char *out) {
  char resolved[PATH_MAX];
  struct stat a, b;
  if (!realpath(path, resolved) || stat(resolved, &a))
    return -1;
  char *slash = strrchr(resolved, '/');
  if (!slash || strcmp(slash + 1, "stages.metallib"))
    return -1;
  *slash = 0;
  slash = strrchr(resolved, '/');
  if (slash && (!strcmp(slash + 1, "metal41") || !strcmp(slash + 1, "metal273")))
    *slash = 0;
  int n = snprintf(out, PATH_MAX, "%s/stages-%s.metallib", resolved, variant);
  return n > 0 && n < PATH_MAX && !lstat(out, &b) && S_ISREG(b.st_mode) &&
         b.st_uid == a.st_uid && !(b.st_mode & 0022) ? 0 : -1;
}

// The process cache above is for compiled pipelines. This separate cache
// saves the result of the full fixture sweep, never a path or executable.
// A fresh process still has to pass the short live checks before use.
static NSString *tile_key(const char *path, const char *other, const char *mma,
                          const char *linear) {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (!device)
    return nil;
  NSMutableData *key = [NSMutableData data];
  NSString *os = NSProcessInfo.processInfo.operatingSystemVersionString;
  [key appendData:[[NSString stringWithFormat:@"tiles-v7/" QUENCH_VERSION "/%llu/%@/%@",
                    (unsigned long long)device.registryID, device.name, os]
                     dataUsingEncoding:NSUTF8StringEncoding]];
  NSMutableArray *libraries = [NSMutableArray arrayWithObjects:@(path), @(other), nil];
  if (mma)
    [libraries addObject:@(mma)];
  if (linear)
    [libraries addObject:@(linear)];
  for (NSString *name in libraries) {
    NSData *lib = [NSData dataWithContentsOfFile:name options:NSDataReadingMappedIfSafe error:nil];
    if (!lib || lib.length > UINT32_MAX)
      return nil;
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(lib.bytes, (CC_LONG)lib.length, bytes);
    [key appendBytes:bytes length:sizeof bytes];
  }
  unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(key.bytes, (CC_LONG)key.length, bytes);
  NSMutableString *file = [NSMutableString stringWithString:@"tiles-"];
  for (size_t i = 0; i < sizeof bytes; ++i)
    [file appendFormat:@"%02x", bytes[i]];
  return file;
}

static NSString *tile_record(const char *path, const char *other, const char *mma,
                             const char *linear) {
  const char *home = getenv("HOME");
  const char *disabled = getenv("QUENCH_NO_PIPELINE_CACHE");
  if (!home || home[0] != '/' || (disabled && *disabled && strcmp(disabled, "0")))
    return nil;
  NSString *file = tile_key(path, other, mma, linear);
  if (!file)
    return nil;
  NSString *dir = [@(home) stringByAppendingPathComponent:@".quench/tuning"];
  if (![NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES
                                               attributes:nil error:nil])
    return nil;
  return [dir stringByAppendingPathComponent:file];
}

static int cached_mask(NSString *record) {
  NSData *data = record ? [NSData dataWithContentsOfFile:record] : nil;
  if (data.length != 2 * sizeof(unsigned))
    return -1;
  unsigned v[2];
  memcpy(v, data.bytes, sizeof v);
  return qd_valid_routes(v[0]) && v[1] == ~v[0] ? (int)v[0] : -1;
}

// Include all shader digests and the actual plan in model calibration keys.
int stage_tile_identity(const char *path, char *key, size_t size) {
  @autoreleasepool {
    char other[PATH_MAX], mma[PATH_MAX], linear[PATH_MAX];
    if (tile_path(path, "portable", other))
      return -1;
    NSString *record = tile_record(path, other,
                                   tile_path(path, "mma", mma) ? NULL : mma,
                                   tile_path(path, "linear", linear) ? NULL : linear);
    int mask = cached_mask(record);
    if (mask < 0)
      return -1;
    snprintf(key, size, "%s-%d", record.lastPathComponent.UTF8String, mask);
    return mask;
  }
}

static unsigned routes;
unsigned stage_routes(void) { return routes; }

int stage_live_tile_identity(const char *path, char *key, size_t size) {
  @autoreleasepool {
    char other[PATH_MAX], mma[PATH_MAX], linear[PATH_MAX];
    if (tile_path(path, "portable", other))
      return -1;
    int have_mma = !tile_path(path, "mma", mma);
    int have_linear = !tile_path(path, "linear", linear);
    unsigned used_mma = (routes >> QD_GROUPS) & ~routes;
    unsigned used_lin = routes & (routes >> QD_GROUPS);
    if ((!have_mma && used_mma) || (!have_linear && used_lin))
      return -1;
    NSString *name = tile_key(path, other, have_mma ? mma : NULL,
                              have_linear ? linear : NULL);
    if (!name)
      return -1;
    int n = snprintf(key, size, "%s-%u", name.UTF8String, routes);
    return n > 0 && (size_t)n < size ? 0 : -1;
  }
}

static int open_routes(const char *path, const char *other, const char *mma,
                       const char *linear, unsigned mask, int full) {
  routes = mask;
  unsigned simd = mask & ~(mask >> QD_GROUPS);
  unsigned matrix = (mask >> QD_GROUPS) & ~mask;
  unsigned lin = mask & (mask >> QD_GROUPS);
  // When no group uses native, don't require a loadable native library.
  if ((simd | matrix | lin) == QD_ALL_TILES) {
    if (lin) {
      path = linear;
      mask &= ~(lin | (lin << QD_GROUPS));
      lin = 0;
    } else if (matrix) {
      path = mma;
      mask = simd;
      matrix = 0;
    } else {
      path = other;
      mask = 0;
      simd = 0;
    }
  }
  return qualified_open(path, simd ? other : NULL, matrix ? mma : NULL,
                        lin ? linear : NULL, mask, full, NULL) == QD_ALL_TILES ? 0 : -1;
}

static int select_tiles(const char *path, int diagnostic) {
  char other[PATH_MAX], mma[PATH_MAX], linear_path[PATH_MAX];
  int have_mma = !tile_path(path, "mma", mma);
  int have_linear = !tile_path(path, "linear", linear_path);
  if (tile_path(path, "portable", other) || (diagnostic && !have_mma)) {
    if (diagnostic) {
      fprintf(stderr, "missing or unsafe portable or MMA tile library\n");
      return 1;
    }
    return open_routes(path, NULL, NULL, NULL, 0, 1);
  }
  NSString *record = tile_record(path, other, have_mma ? mma : NULL,
                                 have_linear ? linear_path : NULL);
  int cached = cached_mask(record);
  if (!diagnostic && cached >= 0) {
    unsigned cm = (unsigned)cached;
    unsigned need_mma = (cm >> QD_GROUPS) & ~cm;
    unsigned need_lin = cm & (cm >> QD_GROUPS);
    if ((have_mma || !need_mma) && (have_linear || !need_lin)) {
      if (!open_routes(path, other, mma, linear_path, cm, 0))
        return 0;
      stage_close();
      [NSFileManager.defaultManager removeItemAtPath:record error:nil];
    }
  }

  qd_hardware hw = {0};
  qd_hardware_probe(&hw);
  if (!diagnostic && qd_native_profile(&hw)) {
    if (!open_routes(path, NULL, NULL, NULL, 0, 1)) {
      unsigned bytes[] = {0, ~0u};
      if (record)
        [[NSData dataWithBytes:bytes length:sizeof bytes] writeToFile:record atomically:YES];
      return 0;
    }
    stage_close();
  }
  double n[QD_GROUPS + 1] = {0}, s[QD_GROUPS + 1] = {0};
  unsigned native = qualified_open(path, NULL, NULL, NULL, 0, diagnostic ? 1 : QD_TILE_RECHECK,
                                   diagnostic ? n : NULL);
  // When every group passed, qd_select_routes always returns zero.
  // Only a diagnostic needs measurements for unreachable alternatives.
  if (!diagnostic && native == QD_ALL_TILES) {
    unsigned bytes[] = {0, ~0u};
    if (record)
      [[NSData dataWithBytes:bytes length:sizeof bytes] writeToFile:record atomically:YES];
    return 0;
  }
  if (native != QD_ALL_TILES)
    fprintf(stderr, "quench: native: %s\n", stage_open_error());
  stage_close();
  unsigned portable = qualified_open(other, NULL, NULL, NULL, 0, 1, s);
  if (portable != QD_ALL_TILES)
    fprintf(stderr, "quench: portable: %s\n", stage_open_error());
  stage_close();
  double m[QD_GROUPS + 1] = {0};
  unsigned matrix = 0;
  if (have_mma) {
    matrix = qualified_open(mma, NULL, NULL, NULL, 0, 1, m);
    if (matrix != QD_ALL_TILES)
      fprintf(stderr, "quench: mma: %s\n", stage_open_error());
    stage_close();
  }
  double l[QD_GROUPS + 1] = {0};
  unsigned lin = 0;
  // Report schema 2 validates the three legacy backends (native/portable/mma).
  if (have_linear && diagnostic != 2) {
    lin = qualified_open(linear_path, NULL, NULL, NULL, 0, 1, l);
    if (lin != QD_ALL_TILES)
      fprintf(stderr, "quench: linear: %s\n", stage_open_error());
    stage_close();
  }
  unsigned mask = qd_select_routes_with_linear(native, lin, portable, matrix, l, s, m);
  int valid = qd_valid_routes(mask);
  if (valid) {
    // Verify the actual combination before publishing it.
    valid = !open_routes(path, other, mma, linear_path, mask, mask && mask != QD_ALL_TILES);
    if (diagnostic || !valid)
      stage_close();
  }
  if (diagnostic) {
    if (diagnostic == 2) {
      unsigned chip = 0;
      if (sscanf(hw.gpu, "Apple M%u", &chip) != 1)
        chip = 0;
      printf("{\"schema\":2,\"chip\":%u,\"family\":%u,\"os\":[%u,%u],"
             "\"measured\":%s,\"thermal\":%d,\"qualified\":%s,\"operations\":{",
             chip, hw.apple_family, hw.os_major, hw.os_minor,
             hw.measured && !hw.simulated ? "true" : "false", stage_thermal(),
             valid ? "true" : "false");
    }
    for (unsigned i = 0; i < QD_GROUPS; ++i) {
      unsigned bit = 1u << i;
      unsigned r = qd_group_route(mask, i);
      const char *choice = !valid ? "none"
                           : r == QD_ROUTE_PORTABLE ? "portable"
                           : r == QD_ROUTE_MMA      ? "mma"
                           : r == QD_ROUTE_LINEAR   ? "linear"
                                                    : "native";
      if (diagnostic == 2)
        printf("%s\"%s\":{\"native_pass\":%s,\"portable_pass\":%s,"
               "\"native_us\":%.3f,\"portable_us\":%.3f,\"mma_pass\":%s,\"mma_us\":%.3f,\"selected\":\"%s\"}",
               i ? "," : "", qd_group_names[i], native & bit ? "true" : "false",
               portable & bit ? "true" : "false", n[i]*1e6, s[i]*1e6, matrix & bit ? "true" : "false", m[i]*1e6, choice);
      else if (have_linear)
        printf("%s: native %s %.2f us, linear %s %.2f us, portable %s %.2f us, mma %s %.2f us, selected %s\n",
               qd_group_names[i], native & bit ? "PASS" : "FAIL", n[i]*1e6,
               lin & bit ? "PASS" : "FAIL", l[i]*1e6,
               portable & bit ? "PASS" : "FAIL", s[i]*1e6, matrix & bit ? "PASS" : "FAIL", m[i]*1e6, choice);
      else
        printf("%s: native %s %.2f us, portable %s %.2f us, mma %s %.2f us, selected %s\n",
               qd_group_names[i], native & bit ? "PASS" : "FAIL", n[i]*1e6,
               portable & bit ? "PASS" : "FAIL", s[i]*1e6, matrix & bit ? "PASS" : "FAIL", m[i]*1e6, choice);
    }
    if (diagnostic == 2)
      printf("},\"attention_127_keys_us\":{\"native\":%.3f,\"portable\":%.3f,\"mma\":%.3f}}\n",
             n[QD_GROUPS]*1e6, s[QD_GROUPS]*1e6, m[QD_GROUPS]*1e6);
  }
  if (!valid) {
    snprintf(open_error, sizeof open_error, "no qualified Metal tile combination");
    return diagnostic ? 1 : -1;
  }
  unsigned bytes[] = {mask, ~mask};
  if (![[NSData dataWithBytes:bytes length:sizeof bytes] writeToFile:record ?: @"" atomically:YES])
    fprintf(stderr, "quench: cannot save the kernel choice in ~/.quench/tuning, so every start "
                    "checks the kernels again and takes longer\n");
  return diagnostic == 1 && (native != QD_ALL_TILES || portable != QD_ALL_TILES || matrix != QD_ALL_TILES ||
                             (have_linear && lin != QD_ALL_TILES));
}

int stage_prepare_tiles(const char *path) {
  if (gpu || buffers || library)
    return -1;
  int rc = stage_open(path);
  stage_close();
  return rc;
}

int stage_tile_report(const char *path) {
  @autoreleasepool {
    return select_tiles(path, 2);
  }
}

int stage_open(const char *path) {
  @autoreleasepool {
    return select_tiles(path, 0);
  }
}

int stage_check_kernels(const char *path) {
  @autoreleasepool {
    return select_tiles(path, 1);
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
// The memory of a group of growing buffers: a heap for each step, which holds
// that step of every part of every buffer in turn. A sparse buffer has to be private, so a
// shared buffer over the whole heap gives the CPU the same bytes. The group is
// attached to its buffers and goes with them.
enum { GROW_PAGE = 16384 };
@interface StageGroup : NSObject {
@public
  unsigned first, count, parts; // parts in each buffer
  size_t part, ready;           // bytes of a part, and those with memory
  NSMutableArray<id<MTLHeap>> *heaps;
  NSMutableArray<id<MTLBuffer>> *views;
}
@end
@implementation StageGroup
@end
static char groupKey;

static StageGroup *group_of(unsigned index) {
  return index < buffers.count ? objc_getAssociatedObject(buffers[index], &groupKey) : nil;
}

// Wait for everything committed so far, mapping updates included.
static int drain_queue(void) {
  id<MTLSharedEvent> event = [gpu newSharedEvent];
  if (!event)
    return -1;
  [queue signalEvent:event value:1];
  return [event waitUntilSignaledValue:1 timeoutMS:60000] ? 0 : -1;
}

static void map_step(StageGroup *g, id<MTLHeap> heap, size_t from, size_t bytes) {
  size_t pages = bytes / GROW_PAGE;
  for (unsigned i = 0; i < g->count * g->parts; ++i) {
    size_t at = i % g->parts * g->part + from;
    MTL4UpdateSparseBufferMappingOperation op = {
        .mode = heap ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap,
        .bufferRange = NSMakeRange(at / GROW_PAGE, pages),
        .heapOffset = heap ? i * pages : 0};
    [queue updateBufferMappings:buffers[g->first + i / g->parts]
                           heap:heap
                     operations:&op
                          count:1];
  }
}

int stage_growing_buffers(size_t bytes, uint32_t parts, uint32_t count) {
  @autoreleasepool {
    unsigned first = (unsigned)buffers.count;
    BOOL sparse = NO;
    if (@available(macOS 26.4, *))
      sparse = gpu.supportsPlacementSparse;
    const char *off = getenv("QUENCH_GROWING_KV");
    if (off && !strcmp(off, "off"))
      sparse = NO;
    if (!bytes || !parts || !count || bytes > gpu.maxBufferLength - GROW_PAGE)
      return -1;
    if (parts > 1 && bytes % ((size_t)parts * GROW_PAGE))
      sparse = NO;
    if (!sparse) {
      for (uint32_t i = 0; i < count; ++i)
        if (stage_buffer(bytes) < 0)
          return -1;
      return (int)first;
    }
    StageGroup *g = [StageGroup new];
    g->first = first;
    g->count = count;
    g->parts = parts;
    g->heaps = [NSMutableArray new];
    g->views = [NSMutableArray new];
    size_t length = (bytes + GROW_PAGE - 1) / GROW_PAGE * GROW_PAGE;
    g->part = length / parts;
    for (uint32_t i = 0; i < count; ++i) {
      id<MTLBuffer> b = [gpu newBufferWithLength:length
                                         options:MTLResourceStorageModePrivate
                         placementSparsePageSize:MTLSparsePageSize16];
      if (!b)
        return -1;
      objc_setAssociatedObject(b, &groupKey, g, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
      [residency addAllocation:b];
      [buffers addObject:b];
    }
    residencyDirty = YES;
    return (int)first;
  }
}

int stage_grow(unsigned first, size_t bytes) {
  @autoreleasepool {
    StageGroup *g = group_of(first);
    if (first >= buffers.count || bytes > (g ? g->part : buffers[first].length))
      return -1;
    if (!g || bytes <= g->ready)
      return 0;
    size_t step = (bytes - g->ready + GROW_PAGE - 1) / GROW_PAGE * GROW_PAGE;
    MTLHeapDescriptor *d = [MTLHeapDescriptor new];
    d.type = MTLHeapTypePlacement;
    d.storageMode = MTLStorageModeShared;
    d.size = step * g->count * g->parts;
    d.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize16;
    id<MTLHeap> heap = [gpu newHeapWithDescriptor:d];
    id<MTLBuffer> view = [heap newBufferWithLength:d.size
                                           options:MTLResourceStorageModeShared
                                            offset:0];
    if (!view)
      return -1;
    [residency addAllocation:heap];
    residencyDirty = YES;
    ensure_residency();
    map_step(g, heap, g->ready, step);
    [g->heaps addObject:heap];
    [g->views addObject:view];
    g->ready += step;
    return drain_queue() ? -1 : 1;
  }
}

int stage_trim(unsigned first, size_t bytes) {
  @autoreleasepool {
    StageGroup *g = group_of(first);
    if (!g)
      return first < buffers.count ? 0 : -1;
    while (g->heaps.count) {
      id<MTLHeap> heap = g->heaps.lastObject;
      size_t step = g->views.lastObject.length / (g->count * g->parts);
      if (g->ready - step < bytes)
        break;
      map_step(g, nil, g->ready - step, step);
      if (drain_queue())
        return -1;
      [residency removeAllocation:heap];
      residencyDirty = YES;
      ensure_residency();
      [g->views removeLastObject];
      [g->heaps removeLastObject];
      g->ready -= step;
    }
    return 0;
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
  if (mapped_span(index) || group_of(index))
    return NULL;
  return index < buffers.count ? buffer_contents(index) : NULL;
}
void *stage_span(unsigned index, size_t offset, size_t *bytes) {
  size_t length = stage_length(index);
  if (mapped_span(index) || offset >= length)
    return NULL;
  StageGroup *g = group_of(index);
  if (!g) {
    *bytes = length - offset;
    return (char *)buffer_contents(index) + offset;
  }
  size_t slot = (index - g->first) * g->parts + offset / g->part, at = offset % g->part;
  for (NSUInteger i = 0; i < g->views.count; ++i) {
    // As in buffer_contents: a view that outlives stage_trim keeps its heap.
    NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> view = g->views[i];
    size_t step = view.length / (g->count * g->parts);
    if (at < step) {
      *bytes = step - at;
      return (char *)view.contents + slot * step + at;
    }
    at -= step;
  }
  return NULL;
}
int stage_transfer(unsigned index, void *host, size_t bytes, int to_buffer) {
  for (size_t at = 0, n; at < bytes; at += n) {
    char *data = stage_span(index, at, &n), *with = (char *)host + at;
    if (!data)
      return -1;
    if (n > bytes - at)
      n = bytes - at;
    memcpy(to_buffer ? data : with, to_buffer ? with : data, n);
  }
  return 0;
}
// Bytes a handle covers: its range for a mapping view, else the buffer.
size_t stage_length(unsigned index) {
  if (index >= buffers.count) return 0;
  const StageMappedSpan *span = mapped_span(index);
  return span ? span->length : buffers[index].length;
}
const void *stage_mapped_data(unsigned index) {
  const StageMappedSpan *span = mapped_span(index);
  if (!span) return NULL;
  return (const char *)buffer_contents(index) + span->location;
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
    unsigned index = (unsigned)buffers.count;
    if (set_mapped_span(index, skip, bytes))
      return -1;
    [residency addAllocation:b];
    residencyDirty = YES;
    [buffers addObject:b];
    return (int)index;
  }
}

int stage_mapped_slice(unsigned source, size_t skip, size_t size) {
  @autoreleasepool {
    const StageMappedSpan *parent = mapped_span(source);
    if (!parent) { errno = EINVAL; return -1; }
    size_t parent_loc = parent->location, parent_len = parent->length;
    if (!size || skip > parent_len || size > parent_len - skip) {
      errno = EINVAL;
      return -1;
    }
    if (skip == 0 && size == parent_len) return (int)source;
    unsigned index = (unsigned)buffers.count;
    if (set_mapped_span(index, parent_loc + skip, size))
      return -1;
    [buffers addObject:buffers[source]];
    return (int)index;
  }
}
// An aligned copy of an unaligned file tensor has the same read-only binding
// contract as a file mapping. Preserve subrange and typed host-view support.
int stage_seal_buffer(unsigned index) {
  if (index >= buffers.count || mapped_span(index)) return -1;
  return set_mapped_span(index, 0, buffers[index].length);
}
uint64_t stage_footprint(void) {
  struct rusage_info_v4 usage = {};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage))
    return 0;
  return usage.ri_phys_footprint;
}
// Read into the final shared allocation, leaving nothing in the file cache.
int stage_read_file(uint32_t index, int fd, uint64_t offset, size_t size) {
  if (mapped_span(index)) {
    errno = EACCES;
    return -1;
  }
  if (index >= buffers.count || size > buffers[index].length ||
      offset > INT64_MAX || size > INT64_MAX - offset) {
    errno = EINVAL;
    return -1;
  }
  return qd_weight_read_one(fd, buffer_contents(index), offset, size);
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
  // PLE hashes scatter each token's rows across the table. Reading adjacent
  // pages on a miss wastes I/O. Keep the mapping even if the hint fails.
  (void)madvise(m, (size_t)st.st_size, MADV_RANDOM);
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
    NSString *key = name;
    unsigned group = QD_LAYOUT;
    if (tileMask) {
      unsigned base = qd_tile_group(kernel);
      group = qd_shape_group(base, params);
      if (group != base)
        key = [name stringByAppendingString:@"#split"];
    }
    id<MTLComputePipelineState> p = pipelines[key];
    if (!p) {
      MTL4LibraryFunctionDescriptor *fn = [MTL4LibraryFunctionDescriptor new];
      fn.library = tile_source(group, library, alternateLibrary, mmaLibrary, linearLibrary, tileMask);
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
      pipelines[key] = p;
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
      const StageMappedSpan *span = mapped_span(ids[i]);
      if (span) {
        if (!(readMask & (1u << i))) return -1;
        address += span->location;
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
    if (!n)
      return 0;
    NSMutableArray *compiled = [NSMutableArray arrayWithCapacity:n];
    for (NSUInteger i = 0; i < n; ++i)
      [compiled addObject:[NSNull null]];
    id<MTL4Compiler> shared = compiler;
    id<MTLLibrary> source = library, alternate = alternateLibrary, mma = mmaLibrary,
                   linear = linearLibrary;
    unsigned mask = tileMask;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t i) {
                     MTL4LibraryFunctionDescriptor *fn =
                         [MTL4LibraryFunctionDescriptor new];
                     fn.library = tile_source(qd_tile_group(names[i].UTF8String), source, alternate, mma, linear, mask);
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
static stage_sample_fn sample;
void stage_profile_observer(stage_sample_fn observer) { sample = observer; }
static uint32_t stampCount;
static uint32_t stampOps[STAMP_CAPACITY];
static double stampSeconds[STAMP_CAPACITY];
// Each interval's first kernel, kept because the op list is truncated after
// a submission.
static char stampKernels[STAMP_CAPACITY][48];
// mode 0 disables stamps, 1 requests precise and 2 relaxed timestamps.
int stage_profile_dispatches(uint32_t mode) {
  if (mode == 0 || mode > 2) {
    sample = NULL;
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
// Fast flat-array encoder: avoids NSArray subscripting, StageOp property
// message sends, redundant pipeline state binds, and ARC traffic.
static void encode_flat_ops(id<MTL4ComputeCommandEncoder> enc,
                            const StageFlatOp *flat, uint32_t count,
                            const uint8_t *barrier) {
  typedef void (*BarrierFn)(id, SEL, MTLStages, MTLStages,
                            MTL4VisibilityOptions);
  typedef void (*SetPsoFn)(id, SEL, __unsafe_unretained id);
  typedef void (*SetTableFn)(id, SEL, __unsafe_unretained id);
  typedef void (*DispatchFn)(id, SEL, MTLSize, MTLSize);
  NSObject *obj = (NSObject *)enc;
  SEL sBarrier =
      @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:);
  SEL sPso = @selector(setComputePipelineState:);
  SEL sTable = @selector(setArgumentTable:);
  SEL sDispatch = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
  BarrierFn fnBarrier = (BarrierFn)[obj methodForSelector:sBarrier];
  SetPsoFn fnPso = (SetPsoFn)[obj methodForSelector:sPso];
  SetTableFn fnTable = (SetTableFn)[obj methodForSelector:sTable];
  DispatchFn fnDispatch = (DispatchFn)[obj methodForSelector:sDispatch];
  __unsafe_unretained id lastPso = nil;
  for (uint32_t i = 0; i < count; ++i) {
    if (i && (!barrier || barrier[i]))
      fnBarrier(enc, sBarrier, MTLStageDispatch, MTLStageDispatch,
                MTL4VisibilityOptionDevice);
    const StageFlatOp *f = &flat[i];
    if (f->pipeline != lastPso) {
      fnPso(enc, sPso, f->pipeline);
      lastPso = f->pipeline;
    }
    fnTable(enc, sTable, f->table);
    fnDispatch(enc, sDispatch, f->groups, f->threads);
  }
}

// The flat ops of several saved graphs end to end, or NULL when one has none or
// timestamps or skipped kernels need the op objects. Valid until the next call.
static const StageFlatOp *join_saved(const uint32_t *saved, uint32_t graphs,
                                     uint32_t *count) {
  static StageFlatOp *joined;
  static uint32_t cap;
  uint32_t total = 0;
  if (stamps || skipPrefixes)
    return NULL;
  for (uint32_t g = 0; g < graphs; ++g) {
    if (saved[g] >= savedFlatCount || !savedFlat[saved[g]].ops)
      return NULL;
    total += savedFlat[saved[g]].count;
  }
  *count = total;
  if (graphs == 1)
    return savedFlat[saved[0]].ops;
  if (total > cap) {
    StageFlatOp *grown = realloc(joined, (size_t)total * sizeof *grown);
    if (!grown)
      return NULL;
    joined = grown;
    cap = total;
  }
  for (uint32_t g = 0, at = 0; g < graphs; ++g) {
    const StageFlatList *f = &savedFlat[saved[g]];
    memcpy(joined + at, f->ops, (size_t)f->count * sizeof *joined);
    at += f->count;
  }
  return joined;
}

// list may be nil when flat holds the end ops to run.
static double run_op_list(NSArray<StageOp *> *list, const StageFlatOp *flat,
                          uint32_t begin, uint32_t end, const uint8_t *barrier,
                          int (*ready)(void *), void *context) {
  if ((!list && !flat) || begin >= end || (list && end > list.count) || slotPending[0])
    return -1;
  slotEncoded[0] = NO;
  @autoreleasepool {
    ensure_residency();
    double start = uptime();
    [allocator reset];
    [command beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> enc = [command computeCommandEncoder];
    if (!enc) {
      [command endCommandBuffer];
      return -1;
    }
    double created = uptime();
    uint32_t nstamps = 0;
    if (flat && !skipPrefixes && !stamps && begin == 0) {
      encode_flat_ops(enc, flat, end, barrier);
    } else {
      BOOL first = YES;
      BOOL selected = NO;
      BOOL pending = NO;
      __unsafe_unretained id lastPso = nil;
      for (uint32_t i = begin; i < end; ++i) {
        StageOp *op = list[i];
        if (skipPrefixes && skipped(op)) {
          pending = pending || (!first && (!barrier || barrier[i - begin]));
          continue;
        }
        BOOL fence = !first && ((stamps && sample) || pending || !barrier || barrier[i - begin]);
        pending = NO;
        if (fence)
          [enc barrierAfterEncoderStages:MTLStageDispatch
                     beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
        if (stamps && (first || fence)) {
          BOOL next = stamp_selected(op);
          if ((selected || next) && nstamps + 1 < STAMP_CAPACITY) {
            stampOps[nstamps] = i;
            snprintf(stampKernels[nstamps], sizeof stampKernels[0], "%s",
                     op.kernel.UTF8String);
            [enc writeTimestampWithGranularity:stampGranularity
                                      intoHeap:stamps
                                       atIndex:nstamps++];
          }
          selected = next;
        }
        first = NO;
        id<MTLComputePipelineState> p = op.pipeline;
        if (p != lastPso) {
          [enc setComputePipelineState:p];
          lastPso = p;
        }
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
    }
    [enc endEncoding];
    [command endCommandBuffer];
    double encoded = uptime();
    if (ready && ready(context))
      return -1;
    double readied = uptime(); // the commit phase excludes the wait
    slotFailure[0] = nil;
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:slotHandler[0]];
    [queue commit:&command count:1 options:opts];
    double committed = uptime();
    dispatch_semaphore_wait(slotDone[0], DISPATCH_TIME_FOREVER);
    double woke = uptime();
    if (slotFailure[0]) {
      fprintf(stderr, "%s\n", slotFailure[0].description.UTF8String);
      return -1;
    }
    gpu_start = slotGPU[0][0];
    gpu_end = slotGPU[0][1];
    last_gpu_seconds = gpu_end - gpu_start;
    stampCount = 0;
    if (stamps && nstamps) {
      NSData *data = [stamps resolveCounterRange:NSMakeRange(0, nstamps)];
      const MTL4TimestampHeapEntry *e = data.bytes;
      if (data.length >= nstamps * sizeof(*e)) {
        for (uint32_t k = 0; k < nstamps; k++)
          stampSeconds[k] = (double)(e[k].timestamp - e[0].timestamp) / stampFrequency;
        stampCount = nstamps;
        if (sample) {
          for (uint32_t k = 1; k < nstamps; ++k) {
            // A full heap leaves one interval spanning the unsampled tail.
            if (stampOps[k] != stampOps[k-1] + 1 || e[k].timestamp < e[k-1].timestamp)
              sample(NULL, 0);
            else
              sample(stampKernels[k-1], (e[k].timestamp - e[k-1].timestamp) / stampFrequency);
          }
        }
      } else if (sample) {
        sample(NULL, 0);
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

double stage_run_mask_then(uint32_t begin, uint32_t end, const uint8_t *barrier,
                           int (*ready)(void *), void *context) {
  return run_op_list(ops, NULL, begin, end, barrier, ready, context);
}

double stage_run_saved(uint32_t saved_index, const uint8_t *barrier) {
  if (!savedOps || saved_index >= savedOps.count)
    return -1;
  NSArray<StageOp *> *list = savedOps[saved_index];
  const StageFlatOp *flat =
      saved_index < savedFlatCount ? savedFlat[saved_index].ops : NULL;
  return run_op_list(list, flat, 0, (uint32_t)list.count, barrier, NULL, NULL);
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

int stage_profiling(void) { return stamps != nil; }

static BOOL orderSlots;
void stage_order_slots(int on) { orderSlots = on != 0; }

static int encode_op_list_slot(uint32_t slot, NSArray<StageOp *> *list,
                               const StageFlatOp *flat, uint32_t begin,
                               uint32_t end, const uint8_t *barrier) {
  if ((!list && !flat) || slot > 1 || begin >= end ||
      (list && end > list.count) || stamps || slotPending[slot])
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
    if (orderSlots)
      [enc barrierAfterQueueStages:MTLStageDispatch
                      beforeStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    double created = uptime();
    if (flat && !skipPrefixes && begin == 0) {
      encode_flat_ops(enc, flat, end, barrier);
    } else {
      BOOL first = YES, pending = NO;
      __unsafe_unretained id lastPso = nil;
      for (uint32_t i = begin; i < end; ++i) {
        StageOp *op = list[i];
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
        id<MTLComputePipelineState> p = op.pipeline;
        if (p != lastPso) {
          [enc setComputePipelineState:p];
          lastPso = p;
        }
        [enc setArgumentTable:op.table];
        [enc dispatchThreadgroups:op.groups
            threadsPerThreadgroup:MTLSizeMake(op.width, 1, 1)];
      }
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

int stage_encode_slot(uint32_t slot, uint32_t begin, uint32_t end,
                      const uint8_t *barrier) {
  return encode_op_list_slot(slot, ops, NULL, begin, end, barrier);
}

int stage_encode_saved_slot(uint32_t slot, uint32_t saved_index,
                            const uint8_t *barrier) {
  if (!savedOps || saved_index >= savedOps.count)
    return -1;
  NSArray<StageOp *> *list = savedOps[saved_index];
  const StageFlatOp *flat =
      saved_index < savedFlatCount ? savedFlat[saved_index].ops : NULL;
  return encode_op_list_slot(slot, list, flat, 0, (uint32_t)list.count, barrier);
}

// Copy saved graphs onto the live op list, for the paths that need op objects.
static int replay_graphs(const uint32_t *saved, uint32_t graphs) {
  for (uint32_t g = 0; g < graphs; ++g)
    if (stage_replay_saved(saved[g])) {
      stage_truncate_ops(0);
      return -1;
    }
  return 0;
}

double stage_run_saved_list(const uint32_t *saved, uint32_t graphs,
                            const uint8_t *barrier, int (*ready)(void *),
                            void *context) {
  uint32_t count = 0;
  const StageFlatOp *flat = join_saved(saved, graphs, &count);
  if (flat)
    return run_op_list(nil, flat, 0, count, barrier, ready, context);
  if (ops.count || replay_graphs(saved, graphs))
    return -1;
  double seconds = stage_run_mask_then(0, (uint32_t)ops.count, barrier, ready, context);
  stage_truncate_ops(0);
  return seconds;
}

int stage_encode_saved_list(uint32_t slot, const uint32_t *saved,
                            uint32_t graphs, const uint8_t *barrier) {
  uint32_t count = 0;
  const StageFlatOp *flat = join_saved(saved, graphs, &count);
  if (flat)
    return encode_op_list_slot(slot, nil, flat, 0, count, barrier);
  if (ops.count || replay_graphs(saved, graphs))
    return -1;
  int status = stage_encode_slot(slot, 0, (uint32_t)ops.count, barrier);
  stage_truncate_ops(0);
  return status;
}

void stage_discard_slot(uint32_t slot) {
  if (slot <= 1 && !slotPending[slot])
    slotEncoded[slot] = NO;
}

int stage_commit_slot(uint32_t slot) {
  if (slot > 1 || !slotEncoded[slot])
    return -1;
  @autoreleasepool {
    slotFailure[slot] = nil;
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:slotHandler[slot]];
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
    NSArray<StageOp *> *sub =
        [ops subarrayWithRange:NSMakeRange(begin, end - begin)];
    StageFlatList flat = {0};
    if (build_flat_list(sub, &flat))
      return -1;
    if (savedFlatCount == savedFlatCap) {
      uint32_t cap = savedFlatCap ? savedFlatCap * 2u : 64u;
      StageFlatList *grown = realloc(savedFlat, (size_t)cap * sizeof *grown);
      if (!grown) {
        free(flat.ops);
        return -1;
      }
      savedFlat = grown;
      savedFlatCap = cap;
    }
    savedFlat[savedFlatCount++] = flat;
    [savedOps addObject:sub];
  }
  return (int)savedOps.count - 1;
}
// Replace saved graph index with ops [begin, end); the old graph's ops and
// argument tables are released and their slots retired. Call only when no
// command buffer is encoded or pending (stage_slots_busy).
int stage_resave_range(uint32_t index, uint32_t begin, uint32_t end) {
  if (end > ops.count || end <= begin || index >= savedOps.count) return -1;
  @autoreleasepool {
    NSArray<StageOp *> *sub =
        [ops subarrayWithRange:NSMakeRange(begin, end - begin)];
    StageFlatList flat = {0};
    if (build_flat_list(sub, &flat))
      return -1;
    if (index < savedFlatCount) {
      free(savedFlat[index].ops);
      savedFlat[index] = flat;
    } else {
      free(flat.ops);
    }
    savedOps[index] = sub;
  }
  return 0;
}
// Call only after the previous submission has completed and only for
// privately saved graphs whose parameters are not shared with immutable replays.
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot, uint32_t value) {
  if (index >= savedFlatCount || op >= savedFlat[index].count || slot >= 8)
    return -1;
  uint32_t *p = savedFlat[index].ops[op].params;
  if (!p)
    return -1;
  p[slot] = value;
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
    free_saved_flat();
    savedOps = nil;
    free(mappedSpans);
    mappedSpans = NULL;
    mappedSpanCap = 0;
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
    slotHandler[0] = slotHandler[1] = nil;
    slotDone[0] = slotDone[1] = nil;
    slotFailure[0] = slotFailure[1] = nil;
    sample = NULL;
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
    alternateLibrary = mmaLibrary = linearLibrary = nil;
    tileMask = 0;
    command = nil;
    allocator = nil;
    second_command = nil;
    second_allocator = nil;
    queue = nil;
    gpu = nil;
  }
}

struct qd_stage_ctx {
  id<MTLDevice> gpu;
  qd_gpu_support support;
  id<MTL4CommandQueue> queue;
  id<MTL4CommandAllocator> allocator, second_allocator;
  id<MTL4CommandBuffer> command, second_command;
  BOOL slotEncoded[2], slotPending[2];
  dispatch_semaphore_t slotDone[2];
  MTL4CommitFeedbackHandler slotHandler[2];
  NSError *slotFailure[2];
  double slotGPU[2][2], slotTimes[2][4], slotCommit[2];
  id<MTLBuffer> warmScratch;
  id<MTL4ArgumentTable> warmTable;
  NSMutableArray<id<MTLBuffer>> *slabs;
  uint32_t *freeSlots, *retiring;
  size_t freeCount, retiringCount, retiringCap, slotsMade;
  uint32_t generation;
  id<MTLLibrary> alternate, mma, linear;
  unsigned mask;
  id<MTLLibrary> library;
  id<MTL4Compiler> compiler;
  id<MTLResidencySet> residency;
  BOOL residencyDirty, residencyAttached;
  NSMutableArray<id<MTLBuffer>> *buffers;
  StageMappedSpan *mappedSpans;
  uint32_t mappedSpanCap;
  NSMutableArray<StageOp *> *ops;
  NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
  NSMutableArray<NSArray<StageOp *> *> *savedOps;
  StageFlatList *savedFlat;
  uint32_t savedFlatCount, savedFlatCap;
  double last_gpu_seconds, phases[5], gpu_start, gpu_end;
  id<MTL4CounterHeap> stamps;
  double stampFrequency;
  MTL4TimestampGranularity stampGranularity;
  stage_sample_fn observer;
  uint32_t stampCount;
  typeof(mapped) fileMaps;
  uint32_t fileMapCount;
  typeof(stampOps) profileOps;
  typeof(stampSeconds) profileSeconds;
  typeof(stampKernels) profileKernels;
};

static struct qd_stage_ctx default_stage_ctx;
static struct qd_stage_ctx *bound_stage_ctx = &default_stage_ctx;

static void snapshot_stage_ctx(struct qd_stage_ctx *c) {
  c->gpu = gpu;
  c->support = support;
  c->queue = queue;
  c->allocator = allocator;
  c->second_allocator = second_allocator;
  c->command = command;
  c->second_command = second_command;
  memcpy(c->slotEncoded, slotEncoded, sizeof slotEncoded);
  memcpy(c->slotPending, slotPending, sizeof slotPending);
  c->slotDone[0] = slotDone[0];
  c->slotDone[1] = slotDone[1];
  c->slotHandler[0] = slotHandler[0];
  c->slotHandler[1] = slotHandler[1];
  c->slotFailure[0] = slotFailure[0];
  c->slotFailure[1] = slotFailure[1];
  memcpy(c->slotGPU, slotGPU, sizeof slotGPU);
  memcpy(c->slotTimes, slotTimes, sizeof slotTimes);
  memcpy(c->slotCommit, slotCommit, sizeof slotCommit);
  c->warmScratch = warmScratch;
  c->warmTable = warmTable;
  c->slabs = slabs;
  c->freeSlots = freeSlots;
  c->retiring = retiring;
  c->freeCount = freeCount;
  c->retiringCount = retiringCount;
  c->retiringCap = retiringCap;
  c->slotsMade = slotsMade;
  c->generation = generation;
  c->library = library;
  c->alternate = alternateLibrary;
  c->mma = mmaLibrary;
  c->linear = linearLibrary;
  c->mask = tileMask;
  c->compiler = compiler;
  c->residency = residency;
  c->residencyDirty = residencyDirty;
  c->residencyAttached = residencyAttached;
  c->buffers = buffers;
  c->mappedSpans = mappedSpans;
  c->mappedSpanCap = mappedSpanCap;
  c->ops = ops;
  c->pipelines = pipelines;
  c->savedOps = savedOps;
  c->savedFlat = savedFlat;
  c->savedFlatCount = savedFlatCount;
  c->savedFlatCap = savedFlatCap;
  c->last_gpu_seconds = last_gpu_seconds;
  memcpy(c->phases, phases, sizeof phases);
  c->gpu_start = gpu_start;
  c->gpu_end = gpu_end;
  c->stamps = stamps;
  c->stampFrequency = stampFrequency;
  c->stampGranularity = stampGranularity;
  c->observer = sample;
  c->stampCount = stampCount;
  c->fileMapCount = mapped_count;
  memcpy(c->fileMaps, mapped, sizeof mapped);
  memcpy(c->profileOps, stampOps, sizeof stampOps);
  memcpy(c->profileSeconds, stampSeconds, sizeof stampSeconds);
  memcpy(c->profileKernels, stampKernels, sizeof stampKernels);
}

static void restore_stage_ctx(struct qd_stage_ctx *c) {
  gpu = c->gpu;
  support = c->support;
  queue = c->queue;
  allocator = c->allocator;
  second_allocator = c->second_allocator;
  command = c->command;
  second_command = c->second_command;
  memcpy(slotEncoded, c->slotEncoded, sizeof slotEncoded);
  memcpy(slotPending, c->slotPending, sizeof slotPending);
  slotDone[0] = c->slotDone[0];
  slotDone[1] = c->slotDone[1];
  slotHandler[0] = c->slotHandler[0];
  slotHandler[1] = c->slotHandler[1];
  slotFailure[0] = c->slotFailure[0];
  slotFailure[1] = c->slotFailure[1];
  memcpy(slotGPU, c->slotGPU, sizeof slotGPU);
  memcpy(slotTimes, c->slotTimes, sizeof slotTimes);
  memcpy(slotCommit, c->slotCommit, sizeof slotCommit);
  warmScratch = c->warmScratch;
  warmTable = c->warmTable;
  slabs = c->slabs;
  freeSlots = c->freeSlots;
  retiring = c->retiring;
  freeCount = c->freeCount;
  retiringCount = c->retiringCount;
  retiringCap = c->retiringCap;
  slotsMade = c->slotsMade;
  generation = c->generation;
  library = c->library;
  alternateLibrary = c->alternate;
  mmaLibrary = c->mma;
  linearLibrary = c->linear;
  tileMask = c->mask;
  compiler = c->compiler;
  residency = c->residency;
  residencyDirty = c->residencyDirty;
  residencyAttached = c->residencyAttached;
  buffers = c->buffers;
  mappedSpans = c->mappedSpans;
  mappedSpanCap = c->mappedSpanCap;
  ops = c->ops;
  pipelines = c->pipelines;
  savedOps = c->savedOps;
  savedFlat = c->savedFlat;
  savedFlatCount = c->savedFlatCount;
  savedFlatCap = c->savedFlatCap;
  last_gpu_seconds = c->last_gpu_seconds;
  memcpy(phases, c->phases, sizeof phases);
  gpu_start = c->gpu_start;
  gpu_end = c->gpu_end;
  stamps = c->stamps;
  stampFrequency = c->stampFrequency;
  stampGranularity = c->stampGranularity;
  sample = c->observer;
  stampCount = c->stampCount;
  mapped_count = c->fileMapCount;
  memcpy(mapped, c->fileMaps, sizeof mapped);
  memcpy(stampOps, c->profileOps, sizeof stampOps);
  memcpy(stampSeconds, c->profileSeconds, sizeof stampSeconds);
  memcpy(stampKernels, c->profileKernels, sizeof stampKernels);
  // The globals now own the live resources. Drop the snapshot's ARC retains.
  *c = (qd_stage_ctx){0};
}

qd_stage_ctx *stage_ctx_create(const char *library_path, char *error,
                               size_t error_size) {
  if (!library_path) {
    if (error && error_size)
      snprintf(error, error_size, "missing Metal library path");
    return NULL;
  }
  qd_stage_ctx *c = calloc(1, sizeof *c);
  if (!c) {
    if (error && error_size)
      snprintf(error, error_size, "out of memory allocating stage context");
    return NULL;
  }
  qd_stage_ctx *prev = stage_ctx_bind(c);
  if (stage_open(library_path) < 0) {
    if (error && error_size)
      snprintf(error, error_size, "%s", stage_open_error());
    stage_close();
    stage_ctx_bind(prev);
    *c = (qd_stage_ctx){0};
    free(c);
    return NULL;
  }
  stage_ctx_bind(prev);
  return c;
}

qd_stage_ctx *stage_ctx_current(void) { return bound_stage_ctx; }

qd_stage_ctx *stage_ctx_bind(qd_stage_ctx *ctx) {
  qd_stage_ctx *target = ctx ? ctx : &default_stage_ctx;
  qd_stage_ctx *prev = bound_stage_ctx;
  if (target != prev) {
    // Slot callbacks write the currently bound globals until signalled.
    for (unsigned slot = 0; slot < 2; ++slot)
      if (slotPending[slot])
        stage_wait_slot(slot);
    snapshot_stage_ctx(prev);
    restore_stage_ctx(target);
    bound_stage_ctx = target;
  }
  return prev;
}

void stage_ctx_destroy(qd_stage_ctx *ctx) {
  if (!ctx || ctx == &default_stage_ctx)
    return;
  qd_stage_ctx *prev = bound_stage_ctx;
  if (prev != ctx)
    stage_ctx_bind(ctx);
  for (unsigned slot = 0; slot < 2; ++slot)
    if (slotPending[slot])
      stage_wait_slot(slot);
  stage_close();
  stage_ctx_bind(prev == ctx ? &default_stage_ctx : prev);
  *ctx = (qd_stage_ctx){0};
  free(ctx);
}
