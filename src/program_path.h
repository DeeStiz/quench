// Finds the files that ship beside this program, however it was started: by
// path, from PATH, or through a link such as Homebrew's bin folder. Only the
// folder of the program itself counts, never a link's folder or the current one.
#ifndef QUENCH_PROGRAM_PATH_H
#define QUENCH_PROGRAM_PATH_H

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

// The running program's own path, with links resolved. Returns 0, or -1.
static inline int qd_program_path(char *out, size_t size) {
  char resolved[PATH_MAX];
#ifdef __APPLE__
  char path[PATH_MAX];
  uint32_t n = sizeof path;
  if (_NSGetExecutablePath(path, &n) || !realpath(path, resolved))
    return -1;
#else
  if (!realpath("/proc/self/exe", resolved))
    return -1;
#endif
  return snprintf(out, size, "%s", resolved) < (int)size ? 0 : -1;
}

// The path of a file beside program. Returns 0, or -1 when program names no
// folder or the result does not fit.
static inline int qd_beside(const char *program, const char *name, char *out, size_t size) {
  const char *slash = strrchr(program, '/');
  int n = slash ? snprintf(out, size, "%.*s/%s", (int)(slash - program), program, name) : -1;
  return n >= 0 && (size_t)n < size ? 0 : -1;
}

// The path of a file beside this program.
static inline int qd_beside_program(const char *name, char *out, size_t size) {
  char program[PATH_MAX];
  return qd_program_path(program, sizeof program) ? -1 : qd_beside(program, name, out, size);
}

#endif
