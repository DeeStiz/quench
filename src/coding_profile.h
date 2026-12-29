// Verified coding plans. The CLI never runs a benchmark during selection.
#ifndef QUENCH_CODING_PROFILE_H
#define QUENCH_CODING_PROFILE_H

#include "model_family.h"

#include <stdint.h>

#define QD_REPAIR_SUITE "6e6c508eb6e91008e56744b426099577413c80c1f7639bf59fa02c32dff09ced"

int qd_coding_flags(qd_arch arch, const char **args, int n);
int qd_coding_calibration(const char *model, uint32_t capacity, const char *reasoning,
                          const char *draft, uint32_t rows);
int qd_coding_select(uint32_t capacity, int recommend, int serve, const char *port);

#endif
