// Verified coding plans. The CLI never runs a benchmark during selection.
#ifndef QUENCH_CODING_PROFILE_H
#define QUENCH_CODING_PROFILE_H

#include "model_family.h"

#include <stdint.h>

#define QD_REPAIR_SUITE "34f46bd9637c2865636d67c980f8ff041b5f57a63d81a341dcac7020cd2a0f25"

int qd_coding_flags(qd_arch arch, const char **args, int n);
int qd_coding_calibration(const char *model, uint32_t capacity, const char *reasoning,
                          const char *draft, uint32_t rows);
// Prints or starts the fastest calibrated plan that still applies. -1 without
// one, after saying what changed since the fastest that no longer does.
int qd_coding_select(uint32_t capacity, int recommend, int serve, const char *port);

#endif
