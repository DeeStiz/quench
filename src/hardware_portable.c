// Hosts without Metal (portable checks): physical memory only, measured, so
// quench check reports the GPU as unsupported.
#include "hardware.h"

#include <string.h>
#include <unistd.h>

int qd_hardware_probe(qd_hardware *h) {
  memset(h, 0, sizeof *h);
  long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || size <= 0)
    return -1;
  h->memory = (uint64_t)pages * (uint64_t)size;
  h->measured = 1;
  return 0;
}
