#ifndef QUENCH_OPTIMIZATION_PROBE_H
#define QUENCH_OPTIMIZATION_PROBE_H

#include "optimization_registry.h"

// Maximum prompt plus continuation history and generated tokens, less one.
#define QD_PROBE_CAPACITY 2111u
// The same for the comparison of four rows with a wide chunk.
#define QD_NARROW_CAPACITY 567u

typedef struct {
  int exact, exercised;
  int prefill_only; // four prompt rows with an unchanged plain decode route
  double total_s[2], first_s[2], decode_s[2];
  uint64_t peak_bytes[2];
} qd_probe_result;

// Runs two bounded orders against plain greedy references. The caller owns
// hardware access, profile storage and final selection. A candidate can fail
// its accuracy or activity checks even when the overall probe returns zero.
int qd_probe_candidates(qd_arch arch, const char *directory, const char *library,
                        const qd_engine_options *e,
                        const qd_candidate *candidates, size_t count,
                        qd_probe_result *results);

#endif
