#pragma once
int image_read(const char *path, int w, int h, float *rgb);
int image_write(const char *path, int w, int h, const float *rgb);
