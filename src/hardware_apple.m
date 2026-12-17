#include "hardware.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string.h>

int qd_hardware_probe_device(qd_hardware *h, void *metal_device) {
  @autoreleasepool {
    id<MTLDevice> gpu = (__bridge id<MTLDevice>)metal_device;
    NSProcessInfo *host = NSProcessInfo.processInfo;
    memset(h, 0, sizeof *h);
    h->memory = host.physicalMemory;
    NSOperatingSystemVersion os = host.operatingSystemVersion;
    h->os_major = (uint16_t)MIN(os.majorVersion, UINT16_MAX);
    h->os_minor = (uint16_t)MIN(os.minorVersion, UINT16_MAX);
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
    h->metal4 = [gpu supportsFamily:MTLGPUFamilyMetal4] ? QD_HW_YES : QD_HW_NO;
    h->max_threads = (uint32_t)MIN(gpu.maxThreadsPerThreadgroup.width, UINT32_MAX);
    h->threadgroup_memory = (uint32_t)MIN(gpu.maxThreadgroupMemoryLength, UINT32_MAX);
    h->measured = 1;
    qd_hardware_apply_override(h);
    return 0;
  }
}

int qd_hardware_probe(qd_hardware *h) {
  @autoreleasepool {
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    return qd_hardware_probe_device(h, (__bridge void *)gpu);
  }
}
