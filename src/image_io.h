#pragma once
#include <stddef.h>
#include <stdint.h>
int image_read(const char *path, int w, int h, float *rgb);
int image_encode_png(int w, int h, const float *rgb, uint8_t **out_data,
                     size_t *out_len);
int image_write(const char *path, int w, int h, const float *rgb);
