// MPS handles large vision linear projections. Storage is shared so the
// host can normalize rows and widen one BF16 matrix at a time in place.
#include "vision_metal.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

@interface QVWorkspace : NSObject
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong)
    NSMutableDictionary<NSValue *, id<MTLBuffer>> *buffers;
@end
@implementation QVWorkspace
@end

void *qv_gpu_open(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device || !MPSSupportsMTLDevice(device))
      return NULL;
    QVWorkspace *ctx = [QVWorkspace new];
    ctx.queue = [device newCommandQueue];
    if (!ctx.queue)
      return NULL;
    ctx.buffers = [NSMutableDictionary dictionary];
    return (__bridge_retained void *)ctx;
  }
}

void qv_gpu_close(void *handle) {
  if (handle)
    CFRelease(handle);
}

float *qv_alloc(void *handle, size_t bytes) {
  if (!handle)
    return malloc(bytes);
  @autoreleasepool {
    QVWorkspace *ctx = (__bridge QVWorkspace *)handle;
    id<MTLBuffer> buffer =
        [ctx.queue.device newBufferWithLength:bytes
                                      options:MTLResourceStorageModeShared];
    if (!buffer)
      return NULL;
    ctx.buffers[[NSValue valueWithPointer:buffer.contents]] = buffer;
    return buffer.contents;
  }
}

static MPSMatrix *matrix(QVWorkspace *ctx, const float *x, int rows, int cols) {
  id<MTLBuffer> buf = ctx.buffers[[NSValue valueWithPointer:x]];
  MPSMatrixDescriptor *desc =
      [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                            columns:cols
                                           rowBytes:cols * sizeof(float)
                                           dataType:MPSDataTypeFloat32];
  return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
}

int qv_gpu_linear(void *handle, const float *x, const float *w, float *y, int n,
                  int in, int out, int residual) {
  @autoreleasepool {
    QVWorkspace *ctx = (__bridge QVWorkspace *)handle;
    MPSMatrixMultiplication *op =
        [[MPSMatrixMultiplication alloc] initWithDevice:ctx.queue.device
                                          transposeLeft:NO
                                         transposeRight:YES
                                             resultRows:n
                                          resultColumns:out
                                        interiorColumns:in
                                                  alpha:1
                                                   beta:residual ? 1 : 0];
    id<MTLCommandBuffer> command = [ctx.queue commandBuffer];
    if (!op || !command)
      return -1;
    [op encodeToCommandBuffer:command
                   leftMatrix:matrix(ctx, x, n, in)
                  rightMatrix:matrix(ctx, w, out, in)
                 resultMatrix:matrix(ctx, y, n, out)];
    [command commit];
    [command waitUntilCompleted];
    return command.status == MTLCommandBufferStatusCompleted ? 0 : -1;
  }
}
