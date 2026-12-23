// File identity for the checkpoint measured with Qwen4 rows-mtp.
// The metadata identifies the published index and configuration. The regular
// checkpoint binder still validates the tensors when opening the model.
#ifndef QUENCH_OPTIMIZATION_IDENTITY_H
#define QUENCH_OPTIMIZATION_IDENTITY_H

#include "park_store.h"
#include "program_path.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int qd_metadata_matches(int directory, const char *name,
                                      size_t size, const uint8_t expected[32]) {
  int fd = openat(directory, name, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0)
    return 0;
  struct stat info;
  int matched = 0;
  if (!fstat(fd, &info) && S_ISREG(info.st_mode) && info.st_size == (off_t)size) {
    uint8_t *data = malloc(size + 1);
    if (data) {
      size_t read_bytes = 0;
      for (;;) {
        ssize_t got = read(fd, data + read_bytes, size + 1 - read_bytes);
        if (got < 0 && errno == EINTR)
          continue;
        if (got <= 0) {
          if (!got && read_bytes == size) {
            uint8_t digest[32];
            qp_sha256(data, size, digest);
            matched = !memcmp(digest, expected, sizeof digest);
          }
          break;
        }
        read_bytes += (size_t)got;
        if (read_bytes > size)
          break;
      }
      free(data);
    }
  }
  close(fd);
  return matched;
}

// A NULL library means the default stages.metallib beside the executable.
// Symlinks and alternate spellings of that same file are equivalent.
static inline int qd_optimization_qualified(const char *directory,
                                            const char *library) {
  static const uint8_t config_sha[32] = {
      0xce, 0xec, 0x61, 0x64, 0xf0, 0x0a, 0x58, 0x17,
      0xc3, 0xaa, 0x12, 0x0c, 0x40, 0x8b, 0xfb, 0xb4,
      0x2a, 0xf2, 0x65, 0x52, 0xea, 0xee, 0xf8, 0x53,
      0x20, 0x69, 0x39, 0xfb, 0x97, 0xd7, 0x97, 0x66,
  };
  static const uint8_t index_sha[32] = {
      0x39, 0xda, 0x62, 0x2c, 0xc8, 0xb0, 0x59, 0xfd,
      0x94, 0x7c, 0x57, 0x4c, 0xed, 0xde, 0x7a, 0x3c,
      0x9b, 0x82, 0x5e, 0xb5, 0x37, 0x8f, 0xf1, 0x5c,
      0xc7, 0x5e, 0x1c, 0xb7, 0xc9, 0x76, 0xde, 0x14,
  };
  struct stat stock, supplied;
  char stock_path[PATH_MAX];
  if (!directory || qd_beside_program("stages.metallib", stock_path, sizeof stock_path) ||
      stat(stock_path, &stock) || !S_ISREG(stock.st_mode) || stock.st_size <= 0)
    return 0;
  if (library && (stat(library, &supplied) || stock.st_dev != supplied.st_dev ||
                  stock.st_ino != supplied.st_ino))
    return 0;
  int fd = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0)
    return 0;
  int qualified = qd_metadata_matches(fd, "config.json", 220063, config_sha) &&
                  qd_metadata_matches(fd, "model.safetensors.index.json", 351614, index_sha);
  close(fd);
  return qualified;
}

#endif
