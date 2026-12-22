#include "bench_host.h"

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <sys/sysctl.h>

static void read_text(const char *name, char *out, size_t size) {
  size_t length = size;
  if (sysctlbyname(name, out, &length, NULL, 0))
    out[0] = 0;
  out[size - 1] = 0;
}

void qb_host_read(qb_host *host) {
  *host = (qb_host){0};
  read_text("kern.osproductversion", host->version, sizeof host->version);
  read_text("kern.osversion", host->build, sizeof host->build);
  // Metal does not say how many cores a GPU has, and chips of one name differ.
  io_service_t gpu =
      IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
  if (!gpu)
    return;
  CFTypeRef cores =
      IORegistryEntryCreateCFProperty(gpu, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
  int64_t count = 0;
  if (cores && CFGetTypeID(cores) == CFNumberGetTypeID() &&
      CFNumberGetValue(cores, kCFNumberSInt64Type, &count) && count > 0 && count < 65536)
    host->gpu_cores = (uint32_t)count;
  if (cores)
    CFRelease(cores);
  IOObjectRelease(gpu);
}

void qb_load_read(qb_load *load) {
  *load = (qb_load){0};
  struct xsw_usage swap;
  size_t size = sizeof swap;
  if (!sysctlbyname("vm.swapusage", &swap, &size, NULL, 0))
    load->swap_used = swap.xsu_used;
  vm_statistics64_data_t vm;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) ==
      KERN_SUCCESS)
    load->swapped_out = vm.swapouts * vm_kernel_page_size;
  load->low_power = NSProcessInfo.processInfo.lowPowerModeEnabled;
}
