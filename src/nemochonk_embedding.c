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

// Pixtral inserts a text separator after each grid row, including the last.
int nk_images_valid(const qv_prompt *v, const uint32_t *ids, uint32_t count, uint32_t dim) {
  if (!v->count || v->count > QV_IMAGES || v->dim != dim || v->pad != NK_IMG)
    return 0;
  uint32_t end = 0;
  for (uint32_t k = 0; k < v->count; ++k) {
    const qv_image *im = v->images + k;
    if (!im->features || !im->height || !im->width || im->width > QV_GROUPS ||
        im->height > QV_GROUPS / im->width || im->start < end || im->start >= count ||
        im->height * (im->width + 1) > count - im->start)
      return 0;
    end = im->start;
    for (uint32_t y = 0; y < im->height; ++y) {
      for (uint32_t x = 0; x < im->width; ++x)
        if (ids[end++] != NK_IMG)
          return 0;
      if (ids[end++] != (y + 1 == im->height ? NK_END : NK_BREAK))
        return 0;
    }
  }
  return 1;
}

// Overlay only the projected patches in this chunk of the BF16 input table.
void nk_images_stage(const nk_input *input, const qv_prompt *v, uint32_t pos, uint32_t rows) {
  const nk_input_view *t = &input->view[NK_CODES];
  for (uint32_t k = 0; k < v->count; ++k) {
    const qv_image *im = v->images + k;
    for (uint32_t y = 0; y < im->height; ++y) {
      uint32_t start = im->start + y * (im->width + 1);
      uint32_t a = start > pos ? start : pos;
      uint32_t b = start + im->width < pos + rows ? start + im->width : pos + rows;
      if (a < b)
        memcpy(t->chunk + (a - pos) * t->stride,
               im->features + (size_t)(y * im->width + a - start) * v->dim,
               (b - a) * t->stride);
    }
  }
}
