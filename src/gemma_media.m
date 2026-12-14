// Local-only Gemma Unified inputs. No paths or external media references.
#include "vision_input.h"
#import <AVFoundation/AVFoundation.h>
#include <fcntl.h>
#include <unistd.h>
enum { MAX_BYTES = 16 << 20 };

static NSData *payload(json_t *v, const char *prefix) {
  if (json_is_object(v))
    v = json_object_get(v, "url");
  const char *s = json_string_value(v);
  if (!s || json_string_length(v) > 4 * (MAX_BYTES / 3 + 1) + 64 ||
      strlen(s) != json_string_length(v) || strncmp(s, prefix, strlen(prefix)))
    return nil;
  NSData *d = [[NSData alloc]
      initWithBase64EncodedString:[NSString
                                      stringWithUTF8String:s + strlen(prefix)]
                          options:0];
  return d.length && d.length <= MAX_BYTES ? d : nil;
}
static uint32_t le16(const uint8_t *b) { return b[0] | (b[1] << 8); }
static uint32_t le32(const uint8_t *b) { return le16(b) | (le16(b + 2) << 16); }
static float sample(const uint8_t *p, unsigned channels) {
  float y = (int16_t)le16(p) / 32768.f;
  return channels == 1 ? y : (y + (int16_t)le16(p + 2) / 32768.f) * .5f;
}
// Interleaved mono or stereo PCM16. Downmix and resample to 16 kHz.
static int wav(json_t *v, qv_image *im, void **out) {
  NSData *data;
  if (json_object_get(v, "data")) {
    const char *fmt = json_string_value(json_object_get(v, "format"));
    if (!fmt || strcmp(fmt, "wav"))
      return -1;
    data = payload(json_object_get(v, "data"), "");
  } else
    data = payload(v, "data:audio/wav;base64,");
  const uint8_t *p = data.bytes;
  size_t len = data.length;
  if (len < 44 || memcmp(p, "RIFF", 4) || memcmp(p + 8, "WAVE", 4) ||
      le32(p + 4) != len - 8)
    return -1;
  unsigned channels = 0, rate = 0;
  for (size_t i = 12; i + 8 <= len;) {
    size_t n = le32(p + i + 4);
    if (n > len - i - 8)
      return -1;
    const uint8_t *q = p + i + 8;
    if (!memcmp(p + i, "fmt ", 4)) {
      if (n < 16 || le16(q) != 1 || le16(q + 14) != 16)
        return -1;
      channels = le16(q + 2);
      rate = le32(q + 4);
      if (!channels || channels > 2 || rate < 8000 || rate > 96000 ||
          le16(q + 12) != 2 * channels)
        return -1;
    } else if (!memcmp(p + i, "data", 4)) {
      if (!channels || !n || n % (2 * channels))
        return -1;
      size_t frames = n / (2 * channels);
      if (frames > 30 * rate)
        return -1;
      size_t samples = (frames * 16000 + rate - 1) / rate;
      im->height = 1;
      im->width = (samples + 639) / 640;
      float *x = calloc(im->width * 640, sizeof *x);
      if (!x)
        return -1;
      for (size_t j = 0; j < samples; j++) {
        size_t a = j * rate / 16000;
        float t = (j * rate % 16000) / 16000.f;
        size_t b = a + 1 < frames ? a + 1 : a;
        x[j] = (1 - t) * sample(q + 2 * channels * a, channels) +
               t * sample(q + 2 * channels * b, channels);
      }
      *out = x;
      return 0;
    }
    i += 8 + n + (n & 1);
  }
  return -1;
}

typedef struct {
  qv_prompt *v;
  qt_ids tokens;
  const qt_tokenizer *tok;
  void *raw[QV_MEDIA];
  uint32_t cap;
} expansion;
static int insert(expansion *e, uint32_t marker) {
  qv_image *im = &e->v->images[e->v->count++];
  uint32_t n = im->height * im->width;
  if (!n || e->tokens.count + n + 2 >= e->cap ||
      qt_ids_push(&e->tokens, marker == GEM_AUDIO ? 256000 : 255999))
    return -1;
  im->start = e->tokens.count;
  for (uint32_t j = 0; j < n; j++)
    if (qt_ids_push(&e->tokens, marker))
      return -1;
  return qt_ids_push(&e->tokens, marker == GEM_AUDIO ? 258883 : 258882);
}

// Synchronous extraction runs on the serialized inference worker. Each
// sampled frame is a distinct bidirectional block preceded by mm:ss.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static int frames(expansion *e, NSURL *url) {
  AVURLAsset *a =
      [AVURLAsset URLAssetWithURL:url
                          options:@{
                            AVURLAssetReferenceRestrictionsKey :
                                @(AVAssetReferenceRestrictionForbidAll)
                          }];
  double seconds = CMTimeGetSeconds(a.duration);
  if (!isfinite(seconds) || seconds <= 0 || seconds > 120)
    return -1;
  AVAssetTrack *track = [a tracksWithMediaType:AVMediaTypeVideo].firstObject;
  CGSize s = track.naturalSize;
  if (!track || !(s.width >= 1 && s.height >= 1 && s.width <= 4096 &&
                  s.height <= 4096 && s.width * s.height <= 9000000 &&
                  s.width <= 64 * s.height && s.height <= 64 * s.width))
    return -1;
  AVAssetImageGenerator *g =
      [AVAssetImageGenerator assetImageGeneratorWithAsset:a];
  g.appliesPreferredTrackTransform = YES;
  g.maximumSize = CGSizeMake(2048, 2048);
  g.requestedTimeToleranceBefore = g.requestedTimeToleranceAfter =
      CMTimeMake(1, 4);
  int count = MIN(8, (int)ceil(seconds));
  for (int i = 0; i < count; i++)
    @autoreleasepool {
      if (e->v->count >= QV_MEDIA)
        return -1;
      double at = seconds > 8 ? (i + .5) * seconds / count : i;
      CMTime actual;
      CGImageRef frame = [g copyCGImageAtTime:CMTimeMakeWithSeconds(at, 600)
                                   actualTime:&actual
                                        error:NULL];
      if (!frame)
        return -1;
      uint32_t k = e->v->count;
      uint8_t *pixels = NULL;
      int rc = qv_raster(frame, &e->v->images[k], &pixels, 70);
      CGImageRelease(frame);
      e->raw[k] = pixels;
      if (rc)
        return -1;
      double tm = CMTimeGetSeconds(actual);
      if (!isfinite(tm) || tm < 0 || tm > 121)
        return -1;
      char stamp[16];
      snprintf(stamp, sizeof stamp, "%s%02d:%02d ", i ? " " : "", (int)tm / 60,
               (int)tm % 60);
      if (qt_encode(e->tok, stamp, strlen(stamp), 0, &e->tokens) ||
          insert(e, GEM_VIDEO))
        return -1;
    }
  return 0;
}
#pragma clang diagnostic pop
static int video(expansion *e, json_t *v) {
  NSData *d = payload(v, "data:video/mp4;base64,");
  if (!d || d.length < 16 || memcmp((const char *)d.bytes + 4, "ftyp", 4))
    return -1;
  // Give AVFoundation a private, seekable file with a server-selected name.
  char path[PATH_MAX];
  if (snprintf(path, sizeof path, "%squench-XXXXXX.mp4",
               NSTemporaryDirectory().fileSystemRepresentation) >=
      (int)sizeof path)
    return -1;
  int fd = mkstemps(path, 4);
  if (fd < 0)
    return -1;
  ssize_t n = write(fd, d.bytes, d.length);
  close(fd);
  int rc =
      n == (ssize_t)d.length
          ? frames(e,
                   [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]])
          : -1;
  unlink(path);
  return rc;
}
int qv_gemma_prepare(const qv_connector *c, const char *dir,
                     const qt_tokenizer *tok, json_t *messages, qt_ids *ids,
                     uint32_t capacity, qv_prompt *v, char *error,
                     size_t size) {
  expansion e = {.v = v, .cap = capacity, .tok = tok};
  json_t *parts[QV_IMAGES], *m, *part;
  uint32_t types[QV_IMAGES], n = 0, k = 0;
  int rc = -1;
  size_t i, j;
  snprintf(error, size,
           "invalid Gemma media: use up to four inline JPEG, PNG, PCM16 WAV or "
           "MP4 inputs");
  json_array_foreach(messages, i, m) {
    json_array_foreach(json_object_get(m, "content"), j, part) {
      json_t *type = json_object_get(part, "type");
      const char *key = json_string_value(type);
      if (!key || strlen(key) != json_string_length(type))
        goto done;
      if (!strcmp(key, "text") || !strcmp(key, "input_text"))
        continue;
      if (!c->ops || n >= QV_IMAGES)
        goto done;
      types[n] =
          (!strcmp(key, "image") || !strcmp(key, "image_url"))     ? GEM_IMAGE
          : (!strcmp(key, "audio") || !strcmp(key, "input_audio")) ? GEM_AUDIO
          : (!strcmp(key, "video") || !strcmp(key, "video_url"))   ? GEM_VIDEO
                                                                   : 0;
      if (!types[n])
        goto done;
      parts[n++] = json_object_get(part, key);
    }
  }
  if (!n) {
    for (i = 0; i < ids->count; i++)
      if (ids->ids[i] == GEM_IMAGE || ids->ids[i] == GEM_VIDEO ||
          ids->ids[i] == GEM_AUDIO)
        goto done;
    return 0;
  }
  v->dim = 3840;
  for (i = 0; i < ids->count; i++) {
    uint32_t id = ids->ids[i];
    if (id != GEM_IMAGE && id != GEM_AUDIO && id != GEM_VIDEO) {
      if (e.tokens.count + 1 >= capacity || qt_ids_push(&e.tokens, id))
        goto done;
      continue;
    }
    if (k >= n || id != types[k] || v->count >= QV_MEDIA)
      goto done;
    json_t *value = parts[k++];
    @autoreleasepool {
      if (id == GEM_VIDEO) {
        if (video(&e, value))
          goto done;
      } else {
        uint32_t idx = v->count;
        qv_image *im = v->images + idx;
        if (id == GEM_IMAGE) {
          uint8_t *pixels = NULL;
          int st = qv_decode_image(value, im, &pixels, 280);
          e.raw[idx] = pixels;
          if (st)
            goto done;
        } else if (wav(value, im, &e.raw[idx]))
          goto done;
        if (insert(&e, id))
          goto done;
      }
    }
  }
  if (k != n || qv_gemma_project(dir, v, e.tokens.ids, e.raw, error, size))
    goto done;
  qt_ids_free(ids);
  *ids = e.tokens;
  e.tokens = (qt_ids){0};
  rc = 0;
done:
  for (i = 0; i < QV_MEDIA; i++)
    free(e.raw[i]);
  qt_ids_free(&e.tokens);
  if (rc)
    qv_free(v);
  return rc;
}
