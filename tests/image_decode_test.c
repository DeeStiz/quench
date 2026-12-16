// image_decode_memory: upright pixels for an EXIF-rotated JPEG (src/image_io.c).
#include "../src/image_io.h"

#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

// A 512x256 JPEG, left half red and right half blue, tagged with orientation 6
// (display rotated 90 degrees clockwise: upright it is 256x512, red on top).
static CFDataRef rotated_jpeg(void) {
  enum { W = 512, H = 256 };
  unsigned char *px = calloc(W * H * 4, 1);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      unsigned char *p = px + 4 * (y * W + x);
      p[x < W / 2 ? 0 : 2] = 255;
      p[3] = 255;
    }
  CGColorSpaceRef color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  CGContextRef ctx = CGBitmapContextCreate(px, W, H, 8, W * 4, color,
                                           kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
  CGImageRef image = CGBitmapContextCreateImage(ctx);
  CFMutableDataRef data = CFDataCreateMutable(NULL, 0);
  CGImageDestinationRef dst = CGImageDestinationCreateWithData(data, CFSTR("public.jpeg"), 1, NULL);
  int six = 6;
  CFNumberRef o = CFNumberCreate(NULL, kCFNumberIntType, &six);
  const void *keys[] = {kCGImagePropertyOrientation};
  const void *values[] = {o};
  CFDictionaryRef props = CFDictionaryCreate(NULL, keys, values, 1, &kCFTypeDictionaryKeyCallBacks,
                                             &kCFTypeDictionaryValueCallBacks);
  CGImageDestinationAddImage(dst, image, props);
  assert(CGImageDestinationFinalize(dst));
  CFRelease(props), CFRelease(o), CFRelease(dst), CGImageRelease(image);
  CGContextRelease(ctx), CGColorSpaceRelease(color), free(px);
  return data;
}

int main(void) {
  CFDataRef jpeg = rotated_jpeg();
  int w = 0, h = 0;
  float *rgb = NULL;
  assert(!image_decode_memory(CFDataGetBytePtr(jpeg), (size_t)CFDataGetLength(jpeg), &w, &h,
                              &rgb));
  assert(w == 256 && h == 512);
  const float *top = rgb + 3 * (64 * w + w / 2), *bottom = rgb + 3 * (448 * w + w / 2);
  assert(top[0] > 0.8f && top[2] < -0.8f);       // red
  assert(bottom[2] > 0.8f && bottom[0] < -0.8f); // blue
  free(rgb);
  // A requested size is used as given.
  w = 320, h = 320;
  assert(!image_decode_memory(CFDataGetBytePtr(jpeg), (size_t)CFDataGetLength(jpeg), &w, &h,
                              &rgb));
  assert(w == 320 && h == 320);
  free(rgb);
  CFRelease(jpeg);
  puts("image decode: EXIF orientation applied");
  return 0;
}
