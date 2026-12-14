// Decode a single same-size, upright reference and write an opaque sRGB PNG.
#include "image_io.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int image_read(const char *path, int w, int h, float *rgb) {
  CFURLRef url = CFURLCreateFromFileSystemRepresentation(
      NULL, (const UInt8 *)path, strlen(path), false);
  CGImageSourceRef src = url ? CGImageSourceCreateWithURL(url, NULL) : NULL;
  if (url)
    CFRelease(url);
  if (!src)
    return -1;
  if (CGImageSourceGetStatus(src) != kCGImageStatusComplete ||
      CGImageSourceGetCount(src) != 1) {
    CFRelease(src);
    return -1;
  }
  int rc = -1;
  CGImageRef image = NULL;
  CGColorSpaceRef color = NULL;
  CGContextRef ctx = NULL;
  unsigned char *bytes = NULL;
  CFStringRef type = CGImageSourceGetType(src);
  if (!type || (!CFEqual(type, CFSTR("public.png")) &&
                !CFEqual(type, CFSTR("public.jpeg"))))
    goto done;
  CFDictionaryRef info = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
  if (!info)
    goto done;
  int width = 0, height = 0, orientation = 1;
  CFNumberRef x = CFDictionaryGetValue(info, kCGImagePropertyPixelWidth);
  CFNumberRef y = CFDictionaryGetValue(info, kCGImagePropertyPixelHeight);
  CFNumberRef o = CFDictionaryGetValue(info, kCGImagePropertyOrientation);
  if (x)
    CFNumberGetValue(x, kCFNumberIntType, &width);
  if (y)
    CFNumberGetValue(y, kCFNumberIntType, &height);
  if (o)
    CFNumberGetValue(o, kCFNumberIntType, &orientation);
  CFRelease(info);
  if (width != w || height != h || orientation != 1)
    goto done;
  image = CGImageSourceCreateImageAtIndex(src, 0, NULL);
  color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  bytes = malloc(w * h * 4);
  if (!image || !color || !bytes)
    goto done;
  ctx = CGBitmapContextCreate(bytes, w, h, 8, w * 4, color,
                              kCGImageAlphaNoneSkipLast |
                                  kCGBitmapByteOrder32Big);
  if (!ctx)
    goto done;
  memset(bytes, 255, w * h * 4);
  CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), image);
  for (int i = 0; i < w * h; i++)
    for (int c = 0; c < 3; c++)
      rgb[3 * i + c] = bytes[4 * i + c] / 127.5f - 1.f;
  rc = 0;
done:
  if (ctx)
    CGContextRelease(ctx);
  free(bytes);
  if (image)
    CGImageRelease(image);
  if (color)
    CGColorSpaceRelease(color);
  CFRelease(src);
  return rc;
}
// A partially written PNG must never occupy the requested output name.
static int publish(const char *path, CFDataRef data) {
  char *temp = NULL;
  if (asprintf(&temp, "%s.XXXXXX", path) < 0)
    return -1;
  int fd = mkstemp(temp);
  int rc = -1;
  if (fd >= 0) {
    FILE *f = fdopen(fd, "wb");
    if (f) {
      size_t n = (size_t)CFDataGetLength(data);
      bool ok = fwrite(CFDataGetBytePtr(data), 1, n, f) == n;
      if (!fclose(f) && ok)
        rc = link(temp, path);
    } else {
      close(fd);
    }
    unlink(temp);
  }
  free(temp);
  return rc;
}

int image_write(const char *path, int w, int h, const float *rgb) {
  int rc = -1;
  unsigned char *bytes = malloc(w * h * 3);
  if (!bytes)
    return -1;
  for (int i = 0; i < w * h * 3; i++) {
    if (!isfinite(rgb[i])) {
      free(bytes);
      return -1;
    }
    bytes[i] =
        (unsigned char)lrintf(fminf(255, fmaxf(0, (rgb[i] + 1) * 127.5f)));
  }
  CGDataProviderRef provider =
      CGDataProviderCreateWithData(NULL, bytes, w * h * 3, NULL);
  CGColorSpaceRef color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  CGImageRef image =
      (provider && color)
          ? CGImageCreate(w, h, 8, 24, w * 3, color, kCGImageAlphaNone,
                          provider, NULL, false, kCGRenderingIntentDefault)
          : NULL;
  CFMutableDataRef png = CFDataCreateMutable(NULL, 0);
  CGImageDestinationRef dst =
      png ? CGImageDestinationCreateWithData(png, CFSTR("public.png"), 1, NULL)
          : NULL;
  if (image && dst) {
    CGImageDestinationAddImage(dst, image, NULL);
    if (CGImageDestinationFinalize(dst))
      rc = publish(path, png);
  }
  if (dst)
    CFRelease(dst);
  if (png)
    CFRelease(png);
  if (image)
    CGImageRelease(image);
  if (provider)
    CGDataProviderRelease(provider);
  if (color)
    CGColorSpaceRelease(color);
  free(bytes);
  return rc;
}
