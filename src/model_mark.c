#include "model_mark.h"

#include "park_store.h"

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int model_file(const struct dirent *entry) {
  const char *name = entry->d_name, *end = strrchr(name, '.');
  return name[0] != '.' && ((end && (!strcmp(end, ".safetensors") || !strcmp(end, ".gguf"))) ||
                            !strcmp(name, "config.json") || !strcmp(name, "tokenizer.json"));
}

// A digest of
// the sizes of its config, tokenizer and weight files and of 256 blocks from
// across each. Reading 35 GB whole would take longer than the run. Empty when
// a file cannot be read.
void qd_model_mark(const char *dir, char out[13]) {
  enum { BLOCK = 4096, BLOCKS = 256 };
  uint8_t state[32 + BLOCK] = {0}, digest[32]; // each digest covers the one before
  struct dirent **names = NULL;
  int count = scandir(dir, &names, model_file, alphasort), read_all = count > 0;
  for (int i = 0; i < count; ++i) {
    char path[PATH_MAX];
    struct stat st;
    int fits = snprintf(path, sizeof path, "%s/%s", dir, names[i]->d_name) < (int)sizeof path;
    int fd = fits ? open(path, O_RDONLY | O_CLOEXEC) : -1;
    free(names[i]);
    if (fd < 0 || fstat(fd, &st)) {
      read_all = 0;
      st.st_size = 0;
    }
    off_t step = st.st_size / BLOCKS > BLOCK ? st.st_size / BLOCKS : BLOCK;
    for (off_t at = 0; at < st.st_size && read_all; at += step) {
      ssize_t n = pread(fd, state + 32, BLOCK, at);
      read_all = n > 0;
      qp_sha256(state, 32 + (size_t)(n > 0 ? n : 0), digest);
      memcpy(state, digest, 32);
    }
    int n = snprintf((char *)state + 32, BLOCK, "%lld", (long long)st.st_size);
    qp_sha256(state, 32 + (size_t)n, digest);
    memcpy(state, digest, 32);
    if (fd >= 0)
      close(fd);
  }
  free(names);
  out[0] = 0;
  for (int i = 0; i < 6 && read_all; ++i)
    snprintf(out + 2 * i, 3, "%02x", state[i]);
}
