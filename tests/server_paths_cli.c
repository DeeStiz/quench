// Test driver for src/server_paths.c (tests/server_paths_test.py).
//   server_paths_cli library OVERRIDE PROGRAM   loads quench_planted_lane.dylib
//   server_paths_cli media OVERRIDE PROGRAM     prints the quench-media path
//   server_paths_cli program                    prints its own path
#include "../src/program_path.h"
#include "../src/server_paths.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
  char error[1024] = "", path[PATH_MAX];
  int failed = 1;
  if (argc == 4 && !strcmp(argv[1], "library")) {
    failed = !qm_dlopen_sibling(argv[2], argv[3], "quench_planted_lane.dylib",
                                "build/quench_planted_lane.dylib", error, sizeof error);
  } else if (argc == 4 && !strcmp(argv[1], "media")) {
    failed = qm_find_media_bin(argv[2], argv[3], path, sizeof path, error, sizeof error);
    if (!failed)
      puts(path);
  } else if (argc == 2 && !strcmp(argv[1], "program")) {
    failed = qd_program_path(path, sizeof path);
    if (!failed)
      puts(path);
  }
  if (failed)
    fprintf(stderr, "%s\n", error);
  return failed != 0;
}
