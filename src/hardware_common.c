#include "hardware.h"

#include <string.h>

// Metal recommends about three quarters of unified memory for the GPU on
// Apple silicon (measured 0.78 on a 48 GiB M5 Max) and allows single buffers
// of roughly half of it (0.585 there). Estimates err low.
static uint64_t working_set_estimate(uint64_t memory) { return memory / 4 * 3; }

void qd_hardware_assume(qd_hardware *h, uint64_t memory) {
  memset(h, 0, sizeof *h);
  h->memory = memory;
  h->working_set = working_set_estimate(memory);
  h->max_buffer = memory / 2;
  h->unified = 1;
}

uint64_t qd_hardware_gpu_limit(const qd_hardware *h) {
  return h->working_set ? h->working_set : working_set_estimate(h->memory);
}
