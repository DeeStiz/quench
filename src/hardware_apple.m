#include "hardware.h"

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <mach/mach.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint32_t read_core_count(io_registry_entry_t entry) {
  if (!entry)
    return 0;
  CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("gpu-core-count"),
                                                   kCFAllocatorDefault, 0);
  uint32_t cores = 0;
  if (prop) {
    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
      int64_t value = 0;
      if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt64Type, &value) && value > 0 &&
          value <= 4096)
        cores = (uint32_t)value;
    }
    CFRelease(prop);
  }
  return cores;
}

static uint32_t probe_gpu_cores(id<MTLDevice> gpu) {
  uint32_t cores = 0;
  if (gpu.registryID) {
    io_service_t entry = IOServiceGetMatchingService(kIOMainPortDefault,
                                                     IORegistryEntryIDMatching(gpu.registryID));
    if (entry) {
      cores = read_core_count(entry);
      IOObjectRelease(entry);
    }
  }
  if (!cores) {
    io_service_t entry = IOServiceGetMatchingService(kIOMainPortDefault,
                                                     IOServiceMatching("AGXAccelerator"));
    if (entry) {
      cores = read_core_count(entry);
      IOObjectRelease(entry);
    }
  }
  return cores;
}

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
    h->gpu_cores = h->apple_family ? probe_gpu_cores(gpu) : 0;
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

int qd_memory_elsewhere_checked(uint64_t *bytes) {
  const char *given = getenv("QUENCH_OTHER_APPS_GIB");
  if (given) {
    char *end;
    double gib = strtod(given, &end);
    if (end == given || *end || !isfinite(gib) || gib < 0 || gib >= 0x1p34)
      return -1;
    *bytes = (uint64_t)(gib * (double)(1ull << 30));
    return 0;
  }
  vm_statistics64_data_t vm = {0};
  task_vm_info_data_t own = {0};
  mach_msg_type_number_t vm_count = HOST_VM_INFO64_COUNT, own_count = TASK_VM_INFO_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &vm_count) ||
      task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&own, &own_count) ||
      !vm_kernel_page_size || !own.phys_footprint || !vm.internal_page_count)
    return -1;
  // Mapped weights are file-backed, so no count has them.
  uint64_t pages = (uint64_t)vm.internal_page_count + vm.compressor_page_count;
  if (pages < vm.purgeable_count)
    return -1;
  uint64_t held = (pages - vm.purgeable_count) * vm_kernel_page_size;
  *bytes = held > own.phys_footprint ? held - own.phys_footprint : 0;
  return 0;
}

uint64_t qd_memory_elsewhere(void) {
  uint64_t bytes;
  return qd_memory_elsewhere_checked(&bytes) ? 0 : bytes;
}
