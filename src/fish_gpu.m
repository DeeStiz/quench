#include "fish.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

// Mapped shards retain their CPU ownership. Destroy this object before
// unmapping them. Only per-session state and activations need new storage.
@interface FishGPU : NSObject {
@public
  id<MTLCommandQueue> queue;
  NSDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
  id<MTLBuffer> buffers[17];
  uintptr_t base[17];
  size_t bytes[17];
}
@end
@implementation FishGPU
@end

void *fish_gpu_open(const fish_model *m) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    FishGPU *g = [FishGPU new];
    g->queue = [d newCommandQueue];
    NSURL *dir =
        NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
    NSError *err = nil;
    id<MTLLibrary> lib =
        [d newLibraryWithURL:[dir URLByAppendingPathComponent:@"fish.metallib"]
                       error:&err];
    if (!lib || !g->queue) {
      fprintf(stderr, "Fish Metal library unavailable: %s\n",
              err.localizedDescription.UTF8String);
      return NULL;
    }
    NSMutableDictionary *table = [NSMutableDictionary dictionary];
    for (NSString *name in lib.functionNames) {
      id<MTLFunction> fn = [lib newFunctionWithName:name];
      id<MTLComputePipelineState> ps =
          [d newComputePipelineStateWithFunction:fn error:&err];
      if (!ps || ps.threadExecutionWidth != 32) {
        fprintf(stderr, "Fish pipeline failed: %s\n", name.UTF8String);
        return NULL;
      }
      table[name] = ps;
    }
    g->pipelines = table;
    size_t page = getpagesize();
    for (int i = 0; i < 17; i++) {
      if (i < 15) {
        size_t len = (m->lengths[i] + page - 1) / page * page;
        g->buffers[i] = [d newBufferWithBytesNoCopy:m->maps[i]
                                             length:len
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
      } else {
        // Recurrent and convolution state, full-attention K/V, then row
        // scratch.
        size_t floats = i == 15
                            ? 30 * (4096 * 128 + 3 * 8192) + 10 * 1024 * 1024
                            : 65536 * FISH_CONTEXT + FISH_VOCAB;
        g->buffers[i] = [d newBufferWithLength:floats * sizeof(float)
                                       options:MTLResourceStorageModeShared];
      }
      if (!g->buffers[i]) {
        fprintf(stderr, "Fish Metal buffer %d unavailable\n", i);
        return NULL;
      }
      g->base[i] = (uintptr_t)g->buffers[i].contents;
      g->bytes[i] = i < 15 ? m->lengths[i] : g->buffers[i].length;
    }
    return (void *)CFBridgingRetain(g);
  }
}
void fish_gpu_close(void *handle) {
  if (handle)
    CFBridgingRelease(handle);
}

static bool encode(FishGPU *g, id<MTLComputeCommandEncoder> e, NSString *name,
                   unsigned width, unsigned count, const unsigned p[4],
                   const void *const *ptr) {
  id<MTLComputePipelineState> ps = g->pipelines[name];
  if (!ps)
    return false;
  [e setComputePipelineState:ps];
  [e setBytes:p length:16 atIndex:10];
  for (int arg = 0; ptr[arg]; arg++) {
    int i = 16;
    uintptr_t addr = (uintptr_t)ptr[arg];
    while (i >= 0 && addr - g->base[i] >= g->bytes[i])
      --i;
    if (i < 0 || (addr & 3))
      return false;
    [e setBuffer:g->buffers[i] offset:addr - g->base[i] atIndex:arg];
  }
  [e dispatchThreads:MTLSizeMake(width, count, 1)
      threadsPerThreadgroup:MTLSizeMake(MIN(width, 128u), 1, 1)];
  return true;
}

#define RUN(fn, width, height, u, v, w, ...)                                   \
  do {                                                                         \
    if (!encode(g, e, @ #fn, width, height, (unsigned[4]){u, v, w, 0},         \
                (const void *[]){__VA_ARGS__, NULL})) {                        \
      fprintf(stderr, "Cannot bind Fish kernel %s\n", #fn);                    \
      [e endEncoding];                                                         \
      return -1;                                                               \
    }                                                                          \
  } while (0)
#define MV(y, w, x, r, c) RUN(dense, (r) * 32, n, c, r, 0, x, w, y)

int fish_gpu_forward(void *handle, const fish_model *m, int start,
                     const float *input, int n, float *logits) {
  @autoreleasepool {
    FishGPU *g = (__bridge FishGPU *)handle;
    if (!g || n < 1 || start < 0 || n > FISH_CONTEXT - start)
      return -1;
    float *state = g->buffers[15].contents;
    if (!start)
      memset(state, 0, g->bytes[15]);
    // Scratch offsets in channels per position. The two attention types and
    // expert block reuse the same temporary space.
    float *x = g->buffers[16].contents, *h = x + n * 2048, *y = h + n * 2048,
          *tmp = y + n * 4096;
    float *head = x + 65536 * FISH_CONTEXT;
    memcpy(x, input, n * 2048 * sizeof(float));
    id<MTLCommandBuffer> cmd = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    if (!e)
      return -1;
    for (int i = 0; i < 40; i++) {
      const fish_layer *l = m->layers + i;
      RUN(norm, 32, n, 0, 0, 0, x, l->pre, h);
      if (i % 4 == 3) {
        float *k = state + 30 * (4096 * 128 + 3 * 8192) + (i / 4) * 1024 * 1024;
        float *v = k + 1024 * 512;
        MV(tmp, l->q, h, 8192, 2048);
        MV(k + start * 512, l->k, h, 512, 2048);
        MV(v + start * 512, l->v, h, 512, 2048);
        RUN(rotary, 16 * 32, n, 8192, 512, start, tmp, l->qnorm);
        RUN(rotary, 2 * 32, n, 512, 256, start, k + start * 512, l->knorm);
        RUN(attend, 16 * 32, n, start, 0, 0, tmp, k, v, y);
      } else {
        float *s = state + (i - i / 4) * (4096 * 128 + 3 * 8192);
        float *z = tmp + n * 8192, *a = z + n * 4096, *b = a + n * 32;
        MV(tmp, l->qkv, h, 8192, 2048);
        MV(z, l->z, h, 4096, 2048);
        MV(a, l->a, h, 32, 2048);
        MV(b, l->b, h, 32, 2048);
        RUN(conv, 8192, 1, n, start, 0, tmp, l->conv, s + 4096 * 128);
        RUN(qk, 1024, n, 0, 0, 0, tmp);
        RUN(rates, 32, n, 0, 0, 0, a, b, l->dt, l->rate);
        RUN(recurrence, 4096 * 32, 1, n, 0, 0, tmp, a, b, s, y);
        RUN(delta_gate, 1024, n, 0, 0, 0, y, l->norm, z);
      }
      MV(h, l->out, y, 2048, 4096);
      RUN(residual, 2048, n, 0, 0, 0, x, h);
      RUN(norm, 32, n, 0, 0, 0, x, l->post, h);
      float *shared = tmp, *gate = shared + n * 2048, *ids = gate + 32 * n,
            *weights = ids + 8 * n;
      float *score = weights + 8 * n, *mid = score + 256 * n,
            *out = mid + 8192 * n;
      MV(gate, l->shared_gate, h, 1, 2048);
      MV(y, l->gate, h, 512, 2048);
      MV(y + 512 * n, l->up, h, 512, 2048);
      RUN(shared_gate, 512, n, 0, 0, 0, y, y + 512 * n);
      MV(shared, l->down, y, 2048, 512);
      MV(score, l->router, h, 256, 2048);
      RUN(route, 1, n, 0, 0, 0, score, ids, weights);
      RUN(expert, 8 * 1024 * 32, n, 2048, 1024, 0, h, l->gate_up_experts, ids,
          mid);
      RUN(activate, 4096, n, 0, 0, 0, mid, y);
      RUN(expert, 8 * 2048 * 32, n, 512, 2048, 0, y, l->down_experts, ids, out);
      RUN(mix_experts, 2048, n, 0, 0, 0, x, shared, gate, out, weights);
    }
    RUN(norm, 32, 1, 0, 0, 0, x + (n - 1) * 2048, m->norm, h);
    RUN(dense, FISH_VOCAB * 32, 1, 2048, FISH_VOCAB, 0, h, m->head, head);
    [e endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
      fprintf(stderr, "Fish Metal submission failed: %s\n",
              cmd.error.localizedDescription.UTF8String);
      return -1;
    }
    memcpy(logits, head, sizeof(float) * FISH_VOCAB);
    return 0;
  }
}
