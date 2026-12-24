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
// Returns 1 when time ran out and -1 when another start may do better.
int qd_probe_candidates(qd_arch arch, const char *directory, const char *library,
                        const qd_engine_options *e,
                        const qd_candidate *candidates, size_t count,
                        qd_probe_result *results);

// Times prompts of these lengths four rows at a time and in e->chunk rows.
// Returns 0 with the seconds to the first token, 1 when this setup gives no
// answer (wrong IDs or out of time), and -1 when another start may.
static const uint32_t qd_narrow_lengths[2] = {64, 512};
// The longest limit taken from them. Two M1 Max crossed near 590 and 680.
#define QD_NARROW_MOST 1024u
int qd_probe_narrow(const char *directory, const char *library, const qd_engine_options *e,
                    double narrow[2], double wide[2]);

#endif
