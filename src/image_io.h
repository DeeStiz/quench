#ifndef QUENCH_IMAGE_IO_H
#define QUENCH_IMAGE_IO_H
#include <stddef.h>
#include <stdint.h>
int image_read(const char *path, int w, int h, float *rgb);
int image_decode_memory(const uint8_t *data, size_t len, int *w_io, int *h_io,
                        float **rgb_out);
int image_encode_png(int w, int h, const float *rgb, uint8_t **out_data,
                     size_t *out_len);
int image_write(const char *path, int w, int h, const float *rgb);

#endif
