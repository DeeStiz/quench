#include "nemochonk_embedding.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int nk_input_map(nk_input_view *v, int fd, const qd_tensor *t, uint32_t vocab) {
  struct stat s;
  size_t stride = nk_row_bytes(t, vocab);
  long page = sysconf(_SC_PAGESIZE);
  if (v->mapping || !stride || page <= 0 || fstat(fd, &s) || s.st_size < 0 ||
      t->offset > (uint64_t)s.st_size || t->bytes > (uint64_t)s.st_size - t->offset)
    return -1;
  size_t skip = t->offset % (size_t)page;
  size_t length = skip + t->bytes;
  void *data = mmap(NULL, length, PROT_READ, MAP_PRIVATE, fd, (off_t)(t->offset - skip));
  if (data == MAP_FAILED)
    return -1;
  // Token order is unrelated to row order. Avoid fetching the rest of a
  // sequential window for a cold token.
  madvise(data, length, MADV_RANDOM);
  *v = (nk_input_view){.mapping = data, .length = length, .stride = stride,
                       .rows = (const unsigned char *)data + skip};
  return 0;
}

void nk_input_close(nk_input *input) {
  for (unsigned i = 0; i < NK_TABLES; ++i) {
    nk_input_view *v = &input->view[i];
    if (v->mapping)
      munmap(v->mapping, v->length);
  }
  *input = (nk_input){0};
}

int nk_input_stage(const nk_input *input, const uint32_t *ids, uint32_t count) {
  if (!count || count > input->capacity)
    return -1;
  for (uint32_t r = 0; r < count; ++r) {
    if (ids[r] >= input->vocab)
      return -1;
    for (unsigned i = 0; i < NK_TABLES; ++i) {
      const nk_input_view *v = &input->view[i];
      if (!v->stride) // GGUF has no scale and bias tables
        continue;
      memcpy(v->chunk + r * v->stride, v->rows + ids[r] * v->stride, v->stride);
    }
  }
  return 0;
}
