// Request diagnostics for a disposable oMLX benchmark process. Observe the
// public timing properties of its completed Metal command buffers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

static FILE *output;
static void (*originalCommit)(id, SEL);
static int64_t clockOffset;

static void recordCommit(id<MTLCommandBuffer> buffer, SEL selector) {
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusCompleted && done.GPUStartTime > 0 &&
            done.GPUEndTime >= done.GPUStartTime) {
            int64_t start = clockOffset + llround(done.GPUStartTime * 1e9);
            int64_t end = clockOffset + llround(done.GPUEndTime * 1e9);
            fprintf(output, "%lld,%lld\n", (long long)start, (long long)end);
        }
    }];
    originalCommit(buffer, selector);
}

int startCommandTimes(const char *path) {
    @autoreleasepool {
        if (output) return -1;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> sample = [queue commandBuffer];
        Class cls = object_getClass(sample);
        Method commit = class_getInstanceMethod(cls, @selector(commit));
        if (!commit) return -1;
        output = fopen(path, "wx");
        if (!output) return -1;
        setvbuf(output, NULL, _IOLBF, 0);
        // Metal's GPUStartTime/GPUEndTime use system uptime in seconds.
        uint64_t before = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        uint64_t wall = clock_gettime_nsec_np(CLOCK_REALTIME);
        uint64_t after = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        clockOffset = (int64_t)wall - (int64_t)(before + (after - before) / 2);
        originalCommit = (void (*)(id, SEL))method_getImplementation(commit);
        class_replaceMethod(cls, @selector(commit), (IMP)recordCommit, method_getTypeEncoding(commit));
        return 0;
    }
}
