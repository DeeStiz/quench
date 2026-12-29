// Keep image parsing local. Never resolve URLs or open user-supplied paths.
#include "vision_input.h"
#include "nemochonk_embedding.h"
#include "inkling2_vision_file.h"
#include "nemochonk_vision_file.h"
#include "image_size.h"
#include <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <sys/sysctl.h>

enum { MAX_IMAGE_BYTES = 16 << 20 };

int qv_decode_image(json_t *value, qv_image *im, uint8_t **pixels, unsigned budget,
                    int layout) {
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
      CGImageSourceGetCount(source) != 1 || !image_size_ok(w, h) || w > h * 64 ||
      h > w * 64) {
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
  int rc = qv_raster(image, im, pixels, budget, layout);
  CGImageRelease(image);
  return rc;
}

uint32_t qv_side(qd_arch arch) {
  return arch == QD_ARCH_MISTRAL5 ? NKV_PIXELS : arch == QD_ARCH_INKLING2 ? I2V_PIXELS : 32;
}

// Inkling-2 sees transparent pixels on a grey checkerboard of 8 x 8 squares. Pixels are
// premultiplied; outside w x h, alpha 0 marks the padding for the encoder.
static void checker(uint8_t *pixels, size_t stride, size_t rows, size_t w, size_t h) {
  for (size_t y = 0; y < rows; ++y)
    for (size_t x = 0; x < stride; ++x) {
      uint8_t *p = pixels + (y * stride + x) * 4;
      if (y >= h || x >= w) {
        memset(p, 0, 4);
        continue;
      }
      unsigned under = (x / 8 + y / 8) % 2 ? 153 : 204;
      for (int k = 0; k < 3; ++k)
        p[k] = (uint8_t)MIN(255u, p[k] + (under * (255u - p[3]) + 127) / 255);
      p[3] = 255;
    }
}

int qv_raster(CGImageRef image, qv_image *im, uint8_t **pixels,
              unsigned budget, int layout) {
  size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
  if (!w || !h || w > 64 * h || h > 64 * w)
    return -1;
  size_t drawn_w = 0, drawn_h = 0; // QV_TILES: the image without its padding
  if (budget) {
    double factor = sqrt((double)budget / (w * h));
    im->width = floor(w * factor);
    im->height = floor(h * factor);
    if (!im->width) {
      im->width = 1;
      im->height = MIN(budget, h / w);
    }
    if (!im->height) {
      im->height = 1;
      im->width = MIN(budget, w / h);
    }
    w = im->width * 48;
    h = im->height * 48;
  } else if (layout == QV_PIXTRAL) {
    // Round each edge up to a merged patch. Downscale large images to
    // Quench's per-image patch budget and the projector's longest edge.
    double scale = fmin(1., (double)NKV_MAX_SIDE / MAX(w, h));
    scale = fmin(scale, NKV_PIXELS * sqrt((double)QV_GROUPS / (w * h)));
    im->width = MAX(1, (lrint(w * scale) + NKV_PIXELS - 1) / NKV_PIXELS);
    im->height = MAX(1, (lrint(h * scale) + NKV_PIXELS - 1) / NKV_PIXELS);
    while (im->width * im->height > QV_GROUPS) {
      if (im->width * h > im->height * w)
        --im->width;
      else
        --im->height;
    }
    w = im->width * NKV_PIXELS;
    h = im->height * NKV_PIXELS;
  } else if (layout == QV_TILES) {
    // Whole tiles from the top left corner, at the image's own size. Images past
    // Quench's budget of tokens are made smaller first.
    const uint32_t side = I2V_PIXELS;
    double scale = 1, area = (double)w * h;
    for (;;) {
      drawn_w = MAX(1, lrint(w * scale));
      drawn_h = MAX(1, lrint(h * scale));
      im->width = (uint32_t)(drawn_w + side - 1) / side;
      im->height = (uint32_t)(drawn_h + side - 1) / side;
      if (im->width * im->height <= QV_GROUPS && im->width <= 128 && im->height <= 128)
        break;
      scale = scale == 1 ? fmin(0.999, side * sqrt(QV_GROUPS / area)) : scale * 0.995;
    }
    w = im->width * side;
    h = im->height * side;
  } else if (layout == QV_DUST) {
    // Sandflow fit(): nearest 32 pixels, then floor both scaled sides
    // when the rounded area would exceed 512 squared.
    im->width = MAX(1, lrint(w / 32.0));
    im->height = MAX(1, lrint(h / 32.0));
    if (im->width * im->height > 256) {
      double scale = sqrt(256.0 / (w * h));
      im->width = MAX(1, floor(w * scale));
      im->height = MAX(1, floor(h * scale));
    }
    w = im->width * 32;
    h = im->height * 32;
  } else {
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
  }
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
    if (drawn_w) {
      CGContextClearRect(ctx, rect);
      rect = CGRectMake(0, h - drawn_h, drawn_w, drawn_h); // y points up
    } else {
      CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
      CGContextFillRect(ctx, rect);
    }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, rect, image);
    CGContextRelease(ctx);
    if (drawn_w)
      checker(*pixels, w, h, drawn_w, drawn_h);
  }
  return ctx ? 0 : -1;
}

// Each active model owns one small LRU. Hash normalized pixels and grid,
// never client-supplied filenames. Returned features are request-owned.
typedef struct {
  unsigned char key[CC_SHA256_DIGEST_LENGTH];
  uint32_t width, height;
  uint64_t tick;
  uint16_t *data;
} cached_image;

struct qv_cache {
  const qv_connector *owner;
  uint64_t tick;
  cached_image entries[QV_IMAGES];
};

qv_cache *qv_cache_open(const qv_connector *c) {
  qv_cache *cache = c->ops ? calloc(1, sizeof *cache) : NULL;
  if (cache)
    cache->owner = c;
  return cache;
}

static void clear_cache(qv_cache *cache) {
  for (int i = 0; i < QV_IMAGES; i++) {
    free(cache->entries[i].data);
    cache->entries[i] = (cached_image){0};
  }
}

void qv_cache_close(qv_cache *cache) {
  if (cache)
    clear_cache(cache);
  free(cache);
}

static int encode(const qv_connector *c, qv_cache *cache, const char *dir,
                  qd_checkpoint **ck, qv_prompt *v, qv_image *im,
                  const uint8_t *pixels, char *error, size_t size) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  size_t bytes = (size_t)im->height * im->width * c->out * sizeof(uint16_t);
  cached_image *old = NULL;
  if (cache && cache->owner == c) {
    uint32_t side = qv_side(c->ops->arch);
    CC_SHA256(pixels, im->width * im->height * side * side * 4, digest);
    for (int i = 0; i < QV_IMAGES; i++) {
      cached_image *e = cache->entries + i;
      if (e->data && e->width == im->width && e->height == im->height &&
          !memcmp(e->key, digest, sizeof digest)) {
        im->features = malloc(bytes);
        if (!im->features) {
          snprintf(error, size, "cannot copy visual features");
          return -1;
        }
        memcpy(im->features, e->data, bytes);
        e->tick = ++cache->tick;
        ++v->cache_hits;
        return 0;
      }
      if (!old || e->tick < old->tick)
        old = e;
    }
  }
  if (!*ck && c->ops->weights) { // else the encoder opens its own file
    *ck = qd_checkpoint_open(dir, error, size);
    if (!*ck)
      return -1;
  }
  qv_connector local = *c;
  local.directory = dir;
  if (c->ops->encode(&local, *ck, im, pixels, c->metal, error, size))
    return -1;
  if (old) {
    free(old->data);
    *old = (cached_image){.width = im->width,
                          .height = im->height,
                          .tick = ++cache->tick,
                          .data = malloc(bytes)};
    if (old->data) {
      memcpy(old->data, im->features, bytes);
      memcpy(old->key, digest, sizeof digest);
    }
  }
  return 0;
}

void qv_free(qv_prompt *v) {
  for (uint32_t i = 0; i < v->count; ++i)
    free(v->images[i].features);
  *v = (qv_prompt){0};
}

int qv_prepare(const qv_connector *c, qv_cache *cache, const char *dir,
               json_t *messages, qt_ids *ids, uint32_t capacity, qv_prompt *v,
               char *error, size_t size) {
  int pixtral = c->ops && c->ops->arch == QD_ARCH_MISTRAL5;
  int layout = pixtral                                          ? QV_PIXTRAL
               : c->ops && c->ops->arch == QD_ARCH_INKLING2 ? QV_TILES
                                                                : c->dust;
  uint8_t *pixels[QV_IMAGES] = {0};
  qd_checkpoint *ck = NULL;
  qt_ids expanded = {0};
  int rc = -1;
  size_t i, j;
  json_t *message, *part;
  json_array_foreach(messages, i, message) {
    json_t *content = json_object_get(message, "content");
    json_array_foreach(content, j, part) {
      json_t *kind = json_object_get(part, "type");
      const char *type = json_string_value(kind);
      // A tokenizer may render placeholders for modalities the engine cannot
      // encode. Never let an attachment reach inference as a bare placeholder.
      if (!type)
        continue;
      if (strlen(type) != json_string_length(kind)) {
        snprintf(error, size, "invalid content part type");
        goto done;
      }
      if (!strcmp(type, "text") || !strcmp(type, "input_text"))
        continue;
      if (strcmp(type, "image_url") && strcmp(type, "image")) {
        snprintf(error, size, "unsupported content part type");
        goto done;
      }
      if (!c->ops || !c->ops->encode) {
        snprintf(error, size, "active checkpoint does not support image input");
        goto done;
      }
      if (v->count == QV_IMAGES) {
        snprintf(error, size, "at most %d images per request", QV_IMAGES);
        goto done;
      }
      uint32_t k = v->count++;
      @autoreleasepool {
        if (qv_decode_image(json_object_get(part, type), &v->images[k],
                            &pixels[k], 0, layout)) {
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
  v->dim = c->out;
  v->pad = c->pad;
  int pressure = 0;
  size_t len = sizeof pressure;
  if (cache &&
      !sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &len,
                    NULL, 0) &&
      pressure > 1) {
    clear_cache(cache);
    cache = NULL;
  }
  uint32_t k = 0;
  for (i = 0; i < ids->count; ++i) {
    uint32_t repeat = 1, stride = 0;
    if (ids->ids[i] == c->pad) {
      if (k == v->count || (!pixtral && (!i || i + 1 == ids->count ||
          ids->ids[i - 1] != c->start || ids->ids[i + 1] != c->end)))
        goto mismatch;
      qv_image *im = &v->images[k++];
      im->start = (uint32_t)expanded.count;
      stride = pixtral ? im->width + 1 : 0;
      repeat = (im->width + pixtral) * im->height;
    }
    for (uint32_t r = 0; r < repeat; ++r) {
      uint32_t id = ids->ids[i];
      if (stride && (r + 1) % stride == 0)
        id = r + 1 == repeat ? NK_END : NK_BREAK;
      if (capacity < 2 || expanded.count >= capacity - 1 ||
          qt_ids_push(&expanded, id)) {
        snprintf(error, size,
                 "image prompt exceeds available context or memory");
        goto done;
      }
    }
  }
  if (k != v->count) {
  mismatch:
    snprintf(error, size, "image parts do not match image tokens");
    goto done;
  }
  for (k = 0; k < v->count; ++k)
    if (encode(c, cache, dir, &ck, v, &v->images[k], pixels[k], error, size))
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
