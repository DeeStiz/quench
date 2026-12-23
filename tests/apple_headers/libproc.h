// Linux stand-in for the parts of macOS's <libproc.h> that src/server_main.c
// uses, so `make server-compile-test` can type-check it (mk/server_queue.mk).
// Nothing links or runs these declarations, and the Mac never sees this file.
#ifndef QUENCH_TESTS_APPLE_LIBPROC_H
#define QUENCH_TESTS_APPLE_LIBPROC_H

#include <stdint.h>

#define RUSAGE_INFO_V4 4

typedef void *rusage_info_t;

struct rusage_info_v4 {
  uint64_t ri_pageins;
  uint64_t ri_phys_footprint;
};

int proc_pid_rusage(int pid, int flavor, rusage_info_t *buffer);

#endif
