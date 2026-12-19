#ifndef QUENCH_MEDIA_OUTPUT_H
#define QUENCH_MEDIA_OUTPUT_H
#include <stable-diffusion.h>
int media_png(const char *out, int w, int h, const sd_tensor_t *image);
int media_mp4(const char *out, int w, int h, int frames,
              const sd_video_t *video);

#endif
