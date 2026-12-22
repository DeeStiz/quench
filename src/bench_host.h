// What quench bench reports about the Mac beyond its GPU limits (hardware.h).
// Nothing here identifies the machine or its owner.
#ifndef QUENCH_BENCH_HOST_H
#define QUENCH_BENCH_HOST_H

#include <stdint.h>

typedef struct {
  char version[32], build[32]; // "27.3" and "26C62"; empty when unknown
  uint32_t gpu_cores;          // 0 when unknown
} qb_host;

// Readings that change while a bench runs.
typedef struct {
  uint64_t swap_used;   // bytes of swap in use
  uint64_t swapped_out; // bytes written to swap since the Mac started
  int low_power;        // Low Power Mode is on
} qb_load;

void qb_host_read(qb_host *host);
void qb_load_read(qb_load *load);

#endif
