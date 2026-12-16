// The GPU verdict quench check gives (src/hardware_common.c).
#include "../src/hardware.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  qd_hardware h;
  qd_hardware_assume(&h, 64ull << 30);
  assert(qd_hardware_runs_engine(&h) == -1); // simulated, no family given
  h.apple_family = 9;
  assert(qd_hardware_runs_engine(&h) == 0);
  h.apple_family = QD_MIN_APPLE_FAMILY;
  assert(qd_hardware_runs_engine(&h) == 1);
  h.apple_family = 31; // a future family
  assert(qd_hardware_runs_engine(&h) == 1);
  // Measured on an Intel Mac: a Metal GPU of no Apple family.
  memset(&h, 0, sizeof h);
  h.memory = 32ull << 30, h.measured = 1;
  strcpy(h.gpu, "AMD Radeon Pro 5500M");
  assert(qd_hardware_runs_engine(&h) == 0);
  h.gpu[0] = 0; // no Metal device at all
  assert(qd_hardware_runs_engine(&h) == 0);
  puts("hardware verdicts: ok");
  return 0;
}
