// Finding the libraries and programs the server loads (server_paths.h).
#include "server_paths.h"
#include "program_path.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <unistd.h>

void *qm_dlopen_sibling(const char *override_path, const char *program,
                        const char *lib_name, const char *target,
                        char *error, size_t err_size) {
  char sibling[PATH_MAX];
  const char *path = override_path && *override_path ? override_path : sibling;
  const char *why = "unknown program folder";
  if (path != sibling || !qd_beside(program, lib_name, sibling, sizeof sibling)) {
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (h)
      return h;
    why = dlerror();
  }
  snprintf(error, err_size, "cannot load %s (%s); run `make %s`", lib_name,
           why ? why : "dlopen failed", target);
  return NULL;
}

int qm_find_media_bin(const char *override_path, const char *program, char *out,
                      size_t out_size, char *error, size_t err_size) {
  if (override_path && *override_path) {
    if (access(override_path, X_OK) == 0) {
      snprintf(out, out_size, "%s", override_path);
      return 0;
    }
    snprintf(error, err_size, "media binary %s is not executable", override_path);
    return -1;
  }
  if (!qd_beside(program, "quench-media", out, out_size) && access(out, X_OK) == 0)
    return 0;
  snprintf(error, err_size,
           "cannot find quench-media beside the server; build it with "
           "`make build/quench-media` or name it with --media-bin");
  return -1;
}
