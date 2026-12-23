// Reads weights into memory of their own without leaving a second copy in the
// file cache.
//
// A plain read goes through macOS's file cache, which keeps the pages. For a
// model whose weights are copied that is the whole model twice, and when memory
// runs short macOS compresses other programs before it drops those pages.
// F_NOCACHE alone doesn't prevent it: a read that doesn't start and end on a
// page still leaves most of the file behind. So these read whole pages into a
// bounce buffer, several windows at once, and copy the tensors out.
//
// Weights that the GPU reads in place don't belong here. They are mapped, and the
// file cache holds their only copy. tests/file_cache_lint_test.py lists every
// other read and mapping in src/ with its reason.
#ifndef QUENCH_WEIGHT_READ_H
#define QUENCH_WEIGHT_READ_H

#include <stdint.h>

typedef struct {
  void *data;
  uint64_t offset, bytes; // in the file
} qd_weight_piece;

// Reads the pieces, in any order. Neighbours are read together, so pass all of a
// file's at once. -1 with errno, EIO where the file ends too early.
int qd_weight_read(int fd, const qd_weight_piece *pieces, uint32_t count);
int qd_weight_read_one(int fd, void *data, uint64_t offset, uint64_t bytes);

// Drops a file's pages from the file cache, after a library that reads through it
// (MLX) has made its own copy. Not for a file that is mapped: its pages would be
// read again. Does nothing outside macOS.
void qd_file_cache_drop(const char *path);

#endif
