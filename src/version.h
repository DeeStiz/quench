#ifndef QUENCH_VERSION_H
#define QUENCH_VERSION_H

#include <stdio.h>
#include <string.h>

#ifndef QUENCH_VERSION
#define QUENCH_VERSION "0.0.0-dev"
#endif

#ifndef QUENCH_GIT_SHA
#define QUENCH_GIT_SHA ""
#endif

static inline int quench_is_version_flag(const char *arg) {
  return arg && (!strcmp(arg, "--version") || !strcmp(arg, "-V"));
}

static inline void quench_print_version(const char *tool) {
  if (QUENCH_GIT_SHA[0])
    printf("%s %s (%s)\n", tool, QUENCH_VERSION, QUENCH_GIT_SHA);
  else
    printf("%s %s\n", tool, QUENCH_VERSION);
}

#endif
