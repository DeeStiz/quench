#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <err.h>
#include <stdio.h>
#include <time.h>

// Standalone Metal 4 gate probe for Qwen4's BF16 router projection.
int main(int argc, const char **argv) {
  @autoreleasepool {
    if (argc != 5)
      errx(2, "usage: router_gate LIBRARY INPUT.bf16 WEIGHT.bf16 OUTPUT.bf16");
    NSError *error = nil;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    // The capabilities this probe uses, as the engine checks them
    // (src/hardware_common.c). Its timings mean something only on the GPU
    // they were taken on.
    if (!device || ![device supportsFamily:MTLGPUFamilyMetal4])
      errx(1, "the router gate needs a GPU with the Metal 4 feature set "
              "(Apple GPU family 7, M1, or newer on macOS 26.2 or newer)");
    NSURL *libraryURL = [NSURL fileURLWithPath:@(argv[1])];
    id<MTLLibrary> library = [device newLibraryWithURL:libraryURL error:&error];
    if (!library)
      errx(1, "library: %s", error.localizedDescription.UTF8String);
    id<MTL4Compiler> compiler =
        [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new]
                                    error:&error];
    MTL4LibraryFunctionDescriptor *function =
        [MTL4LibraryFunctionDescriptor new];
    function.library = library;
    function.name = @"router";
    MTL4ComputePipelineDescriptor *desc = [MTL4ComputePipelineDescriptor new];
    desc.computeFunctionDescriptor = function;
    id<MTLComputePipelineState> pso =
        [compiler newComputePipelineStateWithDescriptor:desc
                                    compilerTaskOptions:nil
                                                  error:&error];
    if (!pso)
      errx(1, "pipeline: %s", error.localizedDescription.UTF8String);
    NSData *input = [NSData dataWithContentsOfFile:@(argv[2])];
    NSData *weight = [NSData dataWithContentsOfFile:@(argv[3])];
    if (!input.length || input.length % 4096 || input.length / 4096 > 65536 ||
        weight.length != 256 * 4096)
      errx(1, "expected BF16 [rows,2048] input and [256,2048] weight");
    uint32_t rows = (uint32_t)(input.length / 4096);
    uint32_t padded = (rows + 31u) & ~31u;
    id<MTLBuffer> x = [device newBufferWithLength:(NSUInteger)padded * 4096
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> w = [device newBufferWithBytes:weight.bytes
                                          length:weight.length
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> y =
        [device newBufferWithLength:(NSUInteger)padded * 256 * sizeof(uint16_t)
                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> n = [device newBufferWithBytes:&padded
                                          length:sizeof(padded)
                                         options:MTLResourceStorageModeShared];
    if (!x || !w || !y || !n)
      errx(1, "buffer allocation failed");
    memset(x.contents, 0, x.length);
    memcpy(x.contents, input.bytes, input.length);
    MTL4ArgumentTableDescriptor *bindings = [MTL4ArgumentTableDescriptor new];
    bindings.maxBufferBindCount = 4;
    id<MTL4ArgumentTable> table =
        [device newArgumentTableWithDescriptor:bindings error:&error];
    id<MTLResidencySet> set =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                        error:&error];
    if (!table || !set)
      errx(1, "binding allocation failed");
    NSArray<id<MTLBuffer>> *buffers = @[ x, w, y, n ];
    for (NSUInteger i = 0; i < buffers.count; ++i) {
      [set addAllocation:buffers[i]];
      [table setAddress:buffers[i].gpuAddress atIndex:i];
    }
    [set commit];
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    if (!queue)
      errx(1, "command queue unavailable");
    for (NSUInteger trial = 0; trial < 6; ++trial) {
      if (getchar() != '\n')
        errx(1, "expected one newline per dispatch");
      uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
      id<MTL4CommandBuffer> command = [device newCommandBuffer];
      if (!command || !allocator)
        errx(1, "command allocation failed");
      [command beginCommandBufferWithAllocator:allocator];
      [command useResidencySet:set];
      id<MTL4ComputeCommandEncoder> encoder = [command computeCommandEncoder];
      if (!encoder)
        errx(1, "compute encoder unavailable");
      [encoder setComputePipelineState:pso];
      [encoder setArgumentTable:table];
      [encoder dispatchThreadgroups:MTLSizeMake(8, padded / 32, 1)
              threadsPerThreadgroup:MTLSizeMake(4 * pso.threadExecutionWidth, 1,
                                                1)];
      [encoder endEncoding];
      [command endCommandBuffer];
      dispatch_semaphore_t done = dispatch_semaphore_create(0);
      MTL4CommitOptions *opts = [MTL4CommitOptions new];
      __block NSError *failure = nil;
      __block double elapsed = 0;
      [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        failure = feedback.error;
        elapsed = feedback.GPUEndTime - feedback.GPUStartTime;
        dispatch_semaphore_signal(done);
      }];
      [queue commit:&command count:1 options:opts];
      if (dispatch_semaphore_wait(
              done, dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_SEC)))
        errx(1, "GPU timeout");
      if (failure)
        errx(1, "%s", failure.localizedDescription.UTF8String);
      double wall =
          (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e9;
      printf("%.9f %.9f\n", elapsed, wall);
      fflush(stdout);
    }
    NSData *result =
        [NSData dataWithBytes:y.contents
                       length:(NSUInteger)rows * 256 * sizeof(uint16_t)];
    if (![result writeToFile:@(argv[4])
                     options:NSDataWritingAtomic
                       error:&error])
      errx(1, "%s", error.localizedDescription.UTF8String);
  }
  return 0;
}
