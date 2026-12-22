#ifndef QUENCH_PROGRAM_PATH_H
#define QUENCH_PROGRAM_PATH_H

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

// Finds a file that ships beside this program, however it was started: by path,
// from PATH, or through a link such as Homebrew's bin folder. The folder it was
// started from comes first, then the folder of the file it links to. When
// neither has the file, out names the first, for the caller's error message.
static inline int qd_beside_program(const char *name, char *out, size_t size) {
  char exe[PATH_MAX], target[PATH_MAX];
#ifdef __APPLE__
  uint32_t length = sizeof exe;
  if (_NSGetExecutablePath(exe, &length))
    return -1;
#else
  ssize_t length = readlink("/proc/self/exe", exe, sizeof exe - 1);
  if (length <= 0)
    return -1;
  exe[length] = 0;
#endif
  const char *const from[] = {exe, realpath(exe, target), exe};
  for (int i = 0; i < 3; ++i) {
    const char *slash = from[i] ? strrchr(from[i], '/') : NULL;
    if (!slash)
      continue;
    int n = snprintf(out, size, "%.*s/%s", (int)(slash - from[i]), from[i], name);
    if (n < 0 || (size_t)n >= size)
      return -1;
    if (i == 2 || !access(out, F_OK))
      return 0;
  }
  return -1;
}

#endif
