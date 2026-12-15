// Stream the original projected Gemma checkpoint into a sibling GGUF.
#include "ltx.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
  if (argc != 3 || (strcmp(argv[1], "q8") && strcmp(argv[1], "bf16"))) {
    fprintf(stderr, "usage: quench-ltx-pack q8|bf16 LTX_MODEL_DIRECTORY\n");
    return 2;
  }
  if (chdir(argv[2])) {
    perror(argv[2]);
    return 1;
  }
  bool q8 = !strcmp(argv[1], "q8");
  const char *output = q8 ? LTX_Q8 : LTX_PACKED;
  struct stat st;
  if (stat(LTX_BF16, &st) || !S_ISREG(st.st_mode) ||
      st.st_size != 26263858182LL || access(LTX_BF16, R_OK) ||
      !lstat(output, &st) || errno != ENOENT) {
    fprintf(stderr, "Require readable %s and absent %s\n", LTX_BF16, output);
    return 1;
  }
  char temp[] = ".ltx-XXXXXX";
  if (!mkdtemp(temp)) {
    perror("mkdtemp");
    return 1;
  }
  char path[PATH_MAX];
  snprintf(path, sizeof path, "%s/encoder.gguf", temp);
  int rc = 1;
  umask(077);
  if (!convert(LTX_BF16, NULL, path, q8 ? SD_TYPE_Q8_0 : SD_TYPE_COUNT, "",
               false))
    fprintf(stderr, "Gemma conversion failed\n");
  else if (stat(path, &st) ||
           st.st_size != (q8 ? 15044333056LL : 26231635456LL))
    fprintf(stderr, "Incomplete or unexpected GGUF size\n");
  else if (link(path, output))
    perror(output);
  else
    rc = 0;
  unlink(path);
  rmdir(temp);
  return rc;
}
