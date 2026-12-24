// Decode references (a same-size upright file, or any encoded image in memory
// with its EXIF orientation applied) and write an opaque sRGB PNG.
#include "image_io.h"
#include "image_size.h"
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

static int clamp_round16(int v) {
  if (v < 256)
    v = 256;
  if (v > 2048)
    v = 2048;
  v = ((v + 8) / 16) * 16;
  if (v < 256)
    v = 256;
  if (v > 2048)
    v = 2048;
  return v;
}

int image_decode_memory(const uint8_t *data, size_t len, int *w_io, int *h_io,
                        float **rgb_out) {
  if (!data || !len || !w_io || !h_io || !rgb_out)
    return -1;
  *rgb_out = NULL;
  CFDataRef cf = CFDataCreateWithBytesNoCopy(NULL, data, (CFIndex)len,
                                             kCFAllocatorNull);
  CGImageSourceRef src = cf ? CGImageSourceCreateWithData(cf, NULL) : NULL;
  if (cf)
    CFRelease(cf);
  if (!src)
    return -1;
  if (CGImageSourceGetStatus(src) != kCGImageStatusComplete ||
      CGImageSourceGetCount(src) < 1) {
    CFRelease(src);
    return -1;
  }
  int rc = -1;
  // Upright pixels: ImageIO applies the EXIF orientation (phone photos are
  // often stored sideways) at full size.
  int width = 0, height = 0;
  CFDictionaryRef info = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
  if (info) {
    CFNumberRef x = CFDictionaryGetValue(info, kCGImagePropertyPixelWidth);
    CFNumberRef y = CFDictionaryGetValue(info, kCGImagePropertyPixelHeight);
    if (x)
      CFNumberGetValue(x, kCFNumberIntType, &width);
    if (y)
      CFNumberGetValue(y, kCFNumberIntType, &height);
    CFRelease(info);
  }
  int longest = width > height ? width : height;
  CGImageRef image = NULL;
  if (width > 0 && height > 0 && image_size_ok((size_t)width, (size_t)height)) {
    CFNumberRef size = CFNumberCreate(NULL, kCFNumberIntType, &longest);
    const void *keys[] = {kCGImageSourceCreateThumbnailFromImageAlways,
                          kCGImageSourceCreateThumbnailWithTransform,
                          kCGImageSourceThumbnailMaxPixelSize};
    const void *values[] = {kCFBooleanTrue, kCFBooleanTrue, size};
    CFDictionaryRef options =
        size ? CFDictionaryCreate(NULL, keys, values, 3, &kCFTypeDictionaryKeyCallBacks,
                                  &kCFTypeDictionaryValueCallBacks)
             : NULL;
    if (options)
      image = CGImageSourceCreateThumbnailAtIndex(src, 0, options);
    if (options)
      CFRelease(options);
    if (size)
      CFRelease(size);
  }
  CGColorSpaceRef color = NULL;
  CGContextRef ctx = NULL;
  unsigned char *bytes = NULL;
  float *rgb = NULL;
  if (!image)
    goto done;
  int w = *w_io;
  int h = *h_io;
  if (w <= 0 || h <= 0) {
    w = clamp_round16((int)CGImageGetWidth(image));
    h = clamp_round16((int)CGImageGetHeight(image));
  }
  color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  bytes = malloc((size_t)w * (size_t)h * 4);
  rgb = malloc((size_t)w * (size_t)h * 3 * sizeof(float));
  if (!color || !bytes || !rgb)
    goto done;
  ctx = CGBitmapContextCreate(bytes, (size_t)w, (size_t)h, 8, (size_t)w * 4,
                              color,
                              kCGImageAlphaNoneSkipLast |
                                  kCGBitmapByteOrder32Big);
  if (!ctx)
    goto done;
  memset(bytes, 255, (size_t)w * (size_t)h * 4);
  CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
  CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), image);
  for (size_t i = 0; i < (size_t)w * (size_t)h; i++)
    for (int c = 0; c < 3; c++)
      rgb[3 * i + c] = bytes[4 * i + c] / 127.5f - 1.f;
  *w_io = w;
  *h_io = h;
  *rgb_out = rgb;
  rgb = NULL;
  rc = 0;
done:
  free(rgb);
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

static CFMutableDataRef encode_png_cf(int w, int h, const float *rgb) {
  unsigned char *bytes = malloc((size_t)w * (size_t)h * 3);
  if (!bytes)
    return NULL;
  for (int i = 0; i < w * h * 3; i++) {
    if (!isfinite(rgb[i])) {
      free(bytes);
      return NULL;
    }
    bytes[i] =
        (unsigned char)lrintf(fminf(255, fmaxf(0, (rgb[i] + 1) * 127.5f)));
  }
  CGDataProviderRef provider =
      CGDataProviderCreateWithData(NULL, bytes, (size_t)w * (size_t)h * 3, NULL);
  CGColorSpaceRef color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  CGImageRef image =
      (provider && color)
          ? CGImageCreate((size_t)w, (size_t)h, 8, 24, (size_t)w * 3, color,
                          kCGImageAlphaNone, provider, NULL, false,
                          kCGRenderingIntentDefault)
          : NULL;
  CFMutableDataRef png = CFDataCreateMutable(NULL, 0);
  CGImageDestinationRef dst =
      png ? CGImageDestinationCreateWithData(png, CFSTR("public.png"), 1, NULL)
          : NULL;
  int ok = 0;
  if (image && dst) {
    CGImageDestinationAddImage(dst, image, NULL);
    ok = CGImageDestinationFinalize(dst);
  }
  if (dst)
    CFRelease(dst);
  if (image)
    CGImageRelease(image);
  if (provider)
    CGDataProviderRelease(provider);
  if (color)
    CGColorSpaceRelease(color);
  free(bytes);
  if (!ok && png) {
    CFRelease(png);
    return NULL;
  }
  return png;
}

int image_encode_png(int w, int h, const float *rgb, uint8_t **out_data,
                     size_t *out_len) {
  if (!out_data || !out_len || w <= 0 || h <= 0 || !rgb)
    return -1;
  *out_data = NULL;
  *out_len = 0;
  CFMutableDataRef png = encode_png_cf(w, h, rgb);
  if (!png)
    return -1;
  size_t len = (size_t)CFDataGetLength(png);
  uint8_t *buf = len ? malloc(len) : NULL;
  if (!buf) {
    CFRelease(png);
    return -1;
  }
  memcpy(buf, CFDataGetBytePtr(png), len);
  CFRelease(png);
  *out_data = buf;
  *out_len = len;
  return 0;
}

int image_write(const char *path, int w, int h, const float *rgb) {
  CFMutableDataRef png = encode_png_cf(w, h, rgb);
  if (!png)
    return -1;
  int rc = publish(path, png);
  CFRelease(png);
  return rc;
}
