#include "hardware.h"

#include <string.h>

static uint64_t working_set_estimate(uint64_t memory) {
  return memory < (36ull << 30) ? memory / 3 * 2 : memory / 4 * 3;
}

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

int qd_hardware_runs_engine(const qd_hardware *h) {
  return h->apple_family ? h->apple_family >= QD_MIN_APPLE_FAMILY : -1;
}
