// Keep image parsing local. Never resolve URLs or open user-supplied paths.
#include "vision_input.h"
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

enum { MAX_IMAGE_BYTES = 16 << 20 };

static int decode(json_t *value, qv_image *im, uint8_t **pixels) {
  if (json_is_object(value))
    value = json_object_get(value, "url");
  const char *url = json_string_value(value);
  if (!url || json_string_length(value) > 4 * (MAX_IMAGE_BYTES / 3 + 1) + 64)
    return -1;
  const char *mime = !strncmp(url, "data:image/png;base64,", 22) ? "public.png"
                     : !strncmp(url, "data:image/jpeg;base64,", 23)
                         ? "public.jpeg"
                         : NULL;
  if (!mime || strlen(url) != json_string_length(value))
    return -1;
  NSString *b64 = [NSString stringWithUTF8String:strchr(url, ',') + 1];
  NSData *data = [[NSData alloc] initWithBase64EncodedString:b64 options:0];
  if (!data.length || data.length > MAX_IMAGE_BYTES)
    return -1;
  CGImageSourceRef source =
      CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL);
  if (!source)
    return -1;
  NSString *type = (__bridge NSString *)CGImageSourceGetType(source);
  NSDictionary *meta =
      CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, NULL));
  NSUInteger w = [meta[(__bridge NSString *)kCGImagePropertyPixelWidth]
      unsignedIntegerValue];
  NSUInteger h = [meta[(__bridge NSString *)kCGImagePropertyPixelHeight]
      unsignedIntegerValue];
  if (![type isEqualToString:[NSString stringWithUTF8String:mime]] ||
      CGImageSourceGetCount(source) != 1 || !w || !h || w > 16384 ||
      h > 16384 || w * h > 40000000 || w > h * 64 || h > w * 64) {
    CFRelease(source);
    return -1;
  }
  NSDictionary *opts = @{
    (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
    (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform : @YES,
    (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize : @4096
  };
  CGImageRef image = CGImageSourceCreateThumbnailAtIndex(
      source, 0, (__bridge CFDictionaryRef)opts);
  CFRelease(source);
  if (!image)
    return -1;
  w = CGImageGetWidth(image);
  h = CGImageGetHeight(image);
  double scale = fmax(sqrt(64.0 / (w * h)),
                      fmin(1.0 / 32, sqrt((double)QV_GROUPS / (w * h))));
  im->width = MAX(1, lround(w * scale));
  im->height = MAX(1, lround(h * scale));
  while (im->width * im->height > QV_GROUPS || im->width > 128 ||
         im->height > 128) {
    if (im->width > im->height)
      --im->width;
    else
      --im->height;
  }
  w = im->width * 32;
  h = im->height * 32;
  *pixels = malloc(w * h * 4);
  CGColorSpaceRef rgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  CGContextRef ctx =
      *pixels && rgb
          ? CGBitmapContextCreate(*pixels, w, h, 8, w * 4, rgb,
                                  kCGBitmapByteOrder32Big |
                                      (uint32_t)kCGImageAlphaPremultipliedLast)
          : NULL;
  if (rgb)
    CGColorSpaceRelease(rgb);
  if (ctx) {
    CGRect rect = CGRectMake(0, 0, w, h);
    CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
    CGContextFillRect(ctx, rect);
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, rect, image);
    CGContextRelease(ctx);
  }
  CGImageRelease(image);
  return ctx ? 0 : -1;
}

void qv_free(qv_prompt *v) {
  for (uint32_t i = 0; i < v->count; ++i)
    free(v->images[i].features);
  *v = (qv_prompt){0};
}

int qv_prepare(const char *dir, json_t *messages, qt_ids *ids,
               uint32_t capacity, qv_prompt *v, char *error, size_t size) {
  uint8_t *pixels[QV_IMAGES] = {0};
  qd_checkpoint *ck = NULL;
  qt_ids expanded = {0};
  int rc = -1;
  size_t i, j;
  json_t *message, *part;
  json_array_foreach(messages, i, message) {
    json_t *content = json_object_get(message, "content");
    json_array_foreach(content, j, part) {
      const char *type = json_string_value(json_object_get(part, "type"));
      if (!type || (strcmp(type, "image_url") && strcmp(type, "image")))
        continue;
      if (v->count == QV_IMAGES) {
        snprintf(error, size, "at most %d images per request", QV_IMAGES);
        goto done;
      }
      uint32_t k = v->count++;
      @autoreleasepool {
        if (decode(json_object_get(part, type), &v->images[k], &pixels[k])) {
          snprintf(error, size,
                   "image %u requires a valid inline PNG or JPEG data URL "
                   "within size limits",
                   k + 1);
          goto done;
        }
      }
    }
  }
  if (!v->count)
    return 0;
  uint32_t k = 0;
  for (i = 0; i < ids->count; ++i) {
    uint32_t repeat = 1;
    if (ids->ids[i] == QV_PAD) {
      if (k == v->count || !i || i + 1 == ids->count ||
          ids->ids[i - 1] != 248053 || ids->ids[i + 1] != 248054)
        goto mismatch;
      qv_image *im = &v->images[k++];
      im->start = (uint32_t)expanded.count;
      repeat = im->width * im->height;
    }
    for (uint32_t r = 0; r < repeat; ++r) {
      if (capacity < 2 || expanded.count >= capacity - 1 ||
          qt_ids_push(&expanded, ids->ids[i])) {
        snprintf(error, size,
                 "image prompt exceeds available context or memory");
        goto done;
      }
    }
  }
  if (k != v->count) {
  mismatch:
    snprintf(error, size, "image parts do not match Qwen4 image tokens");
    goto done;
  }
  ck = qd_checkpoint_open(dir, error, size);
  if (!ck)
    goto done;
  for (k = 0; k < v->count; ++k)
    if (qv_encode(ck, &v->images[k], pixels[k], error, size))
      goto done;
  qt_ids_free(ids);
  *ids = expanded;
  expanded = (qt_ids){0};
  rc = 0;
done:
  for (i = 0; i < v->count; ++i)
    free(pixels[i]);
  qd_checkpoint_close(ck);
  qt_ids_free(&expanded);
  if (rc)
    qv_free(v);
  return rc;
}
