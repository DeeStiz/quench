#include "hardware.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string.h>

int qd_hardware_probe(qd_hardware *h) {
  @autoreleasepool {
    memset(h, 0, sizeof *h);
    h->memory = NSProcessInfo.processInfo.physicalMemory;
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    if (!gpu) {
      h->measured = h->memory != 0; // measured: no Metal device
      return h->memory ? 0 : -1;
    }
    strlcpy(h->gpu, gpu.name.UTF8String ?: "", sizeof h->gpu);
    h->working_set = gpu.recommendedMaxWorkingSetSize;
    h->max_buffer = gpu.maxBufferLength;
    h->unified = gpu.hasUnifiedMemory;
    // Families are numbered upward from MTLGPUFamilyApple1 (1001). Probe past
    // the newest name this SDK knows so a future GPU reports its own family.
    for (uint32_t n = 1; n <= 32; ++n)
      if ([gpu supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + (NSInteger)n - 1)])
        h->apple_family = n;
    h->measured = 1;
    return 0;
  }
}
