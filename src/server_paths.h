// Where quench-server finds the lane libraries and the helper program it runs:
// at the path the user gave, or beside its own executable. The current folder
// is never searched. It can be a downloaded one, whose files would then run.
#ifndef QUENCH_SERVER_PATHS_H
#define QUENCH_SERVER_PATHS_H

#include <stddef.h>

// Opens override_path, or lib_name beside program. target is what the user can
// make when it is missing. Returns the handle, or NULL with the reason.
void *qm_dlopen_sibling(const char *override_path, const char *program,
                        const char *lib_name, const char *target,
                        char *error, size_t err_size);

// The quench-media program: override_path, or the one beside program.
int qm_find_media_bin(const char *override_path, const char *program, char *out,
                      size_t out_size, char *error, size_t err_size);

#endif
