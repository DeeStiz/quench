// What this Mac offers a model: memory, Metal limits and the GPU family.
// Pure C; src/hardware_apple.m reads it from Metal, src/hardware_portable.c
// from the OS where Metal is absent, and qd_hardware_assume describes a Mac
// that is not this one (planning for another machine, CPU tests).
#ifndef QUENCH_HARDWARE_H
#define QUENCH_HARDWARE_H

#include <stdint.h>

typedef struct {
  char gpu[96];          // device name; empty when unknown
  uint64_t memory;       // physical memory, bytes
  uint64_t working_set;  // Metal's recommended working set; 0 when unknown
  uint64_t max_buffer;   // largest single Metal buffer; 0 when unknown
  // Highest MTLGPUFamilyAppleN the GPU supports (7 = M1, 8 = M2, 9 = M3 and
  // M4, 10 = M5), probed past the SDK's last named family so a newer GPU
  // reports its own number. 0 when unknown or not Apple silicon.
  uint32_t apple_family;
  uint8_t unified;       // CPU and GPU share memory
  uint8_t measured;      // 1: read from this machine; 0: assumed
} qd_hardware;

// This machine. Returns 0 with measured set, or -1 when nothing could be
// read (memory is then 0).
int qd_hardware_probe(qd_hardware *h);

// A hypothetical Apple silicon Mac with memory bytes of unified memory, with
// Metal's limits estimated from the memory size (measured = 0). The family
// is 0 (unknown) unless the caller sets it.
void qd_hardware_assume(qd_hardware *h, uint64_t memory);

// The bytes a model's GPU allocations may use: the working set when known,
// else the estimate qd_hardware_assume would make.
uint64_t qd_hardware_gpu_limit(const qd_hardware *h);

#endif
