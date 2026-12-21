// Modular media lane helpers for quench-server.
#include "lane_abi.h"
#include "server_media.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

char *qm_base64_encode(const uint8_t *src, size_t len) {
  static const char tbl[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  size_t out_len = ((len + 2) / 3) * 4;
  char *out = malloc(out_len + 1);
  if (!out)
    return NULL;
  size_t j = 0;
  for (size_t i = 0; i < len; i += 3) {
    uint32_t v = (uint32_t)src[i] << 16;
    if (i + 1 < len)
      v |= (uint32_t)src[i + 1] << 8;
    if (i + 2 < len)
      v |= (uint32_t)src[i + 2];
    out[j++] = tbl[(v >> 18) & 63];
    out[j++] = tbl[(v >> 12) & 63];
    out[j++] = (i + 1 < len) ? tbl[(v >> 6) & 63] : '=';
    out[j++] = (i + 2 < len) ? tbl[v & 63] : '=';
  }
  out[j] = 0;
  return out;
}

static int b64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z')
    return c - 'A';
  if (c >= 'a' && c <= 'z')
    return c - 'a' + 26;
  if (c >= '0' && c <= '9')
    return c - '0' + 52;
  if (c == '+')
    return 62;
  if (c == '/')
    return 63;
  return -1;
}

int qm_base64_decode(const char *src, size_t len, uint8_t **out,
                     size_t *out_len) {
  if (!src || !out || !out_len)
    return -1;
  *out = NULL;
  *out_len = 0;
  uint8_t *buf = malloc((len / 4 + 1) * 3 + 1);
  if (!buf)
    return -1;
  size_t n = 0;
  uint32_t acc = 0;
  int bits = 0;
  int saw_pad = 0;
  for (size_t i = 0; i < len; ++i) {
    unsigned char c = (unsigned char)src[i];
    if (isspace(c))
      continue;
    if (c == '=') {
      saw_pad = 1;
      continue;
    }
    if (saw_pad) {
      free(buf);
      return -1;
    }
    int v = b64_val(c);
    if (v < 0) {
      free(buf);
      return -1;
    }
    acc = (acc << 6) | (uint32_t)v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      buf[n++] = (uint8_t)((acc >> bits) & 0xffu);
    }
  }
  *out = buf;
  *out_len = n;
  return 0;
}

static const uint8_t *find_bytes(const uint8_t *hay, size_t hay_len,
                                 const uint8_t *needle, size_t needle_len) {
  if (!needle_len || hay_len < needle_len)
    return NULL;
  for (size_t i = 0; i + needle_len <= hay_len; ++i)
    if (hay[i] == needle[0] && memcmp(hay + i, needle, needle_len) == 0)
      return hay + i;
  return NULL;
}

int qm_multipart_extract(const char *content_type, const uint8_t *body,
                         size_t body_len, const uint8_t **file_out,
                         size_t *file_len, char *model_out, size_t model_cap) {
  if (!content_type || !body || !body_len || !file_out || !file_len)
    return -1;
  *file_out = NULL;
  *file_len = 0;
  if (model_out && model_cap)
    model_out[0] = 0;

  // Find boundary=... case-insensitively in Content-Type.
  const char *p = content_type;
  const char *bstart = NULL;
  while (*p) {
    if (strncasecmp(p, "boundary=", 9) == 0) {
      bstart = p + 9;
      break;
    }
    ++p;
  }
  if (!bstart || !*bstart)
    return -1;
  char delim[160];
  delim[0] = '-';
  delim[1] = '-';
  size_t dlen = 2;
  int quoted = (*bstart == '"');
  if (quoted)
    ++bstart;
  while (*bstart && dlen + 1 < sizeof delim) {
    if (quoted ? (*bstart == '"')
               : (*bstart == ';' || isspace((unsigned char)*bstart)))
      break;
    delim[dlen++] = *bstart++;
  }
  delim[dlen] = 0;
  if (dlen <= 2)
    return -1;

  const uint8_t *cur = find_bytes(body, body_len, (const uint8_t *)delim, dlen);
  while (cur) {
    cur += dlen;
    size_t rem = (size_t)((body + body_len) - cur);
    if (rem >= 2 && cur[0] == '-' && cur[1] == '-')
      break; // closing boundary
    if (rem >= 2 && cur[0] == '\r' && cur[1] == '\n') {
      cur += 2;
      rem -= 2;
    } else if (rem >= 1 && cur[0] == '\n') {
      cur += 1;
      rem -= 1;
    }
    const uint8_t *hdr_end =
        find_bytes(cur, rem, (const uint8_t *)"\r\n\r\n", 4);
    size_t sep_len = 4;
    if (!hdr_end) {
      hdr_end = find_bytes(cur, rem, (const uint8_t *)"\n\n", 2);
      sep_len = 2;
    }
    if (!hdr_end)
      break;
    const uint8_t *part_start = hdr_end + sep_len;
    size_t part_rem = (size_t)((body + body_len) - part_start);
    const uint8_t *next =
        find_bytes(part_start, part_rem, (const uint8_t *)delim, dlen);
    if (!next)
      break;
    const uint8_t *part_end = next;
    if (part_end > part_start && part_end[-1] == '\n')
      --part_end;
    if (part_end > part_start && part_end[-1] == '\r')
      --part_end;
    size_t plen = (size_t)(part_end - part_start);

    // Inspect Content-Disposition header for name="file" or name="model".
    size_t hlen = (size_t)(hdr_end - cur);
    char hdr[1024];
    if (hlen >= sizeof hdr)
      hlen = sizeof hdr - 1;
    memcpy(hdr, cur, hlen);
    hdr[hlen] = 0;
    if (strstr(hdr, "name=\"file\"")) {
      *file_out = part_start;
      *file_len = plen;
    } else if (model_out && model_cap && strstr(hdr, "name=\"model\"")) {
      size_t copy = plen < model_cap - 1 ? plen : model_cap - 1;
      memcpy(model_out, part_start, copy);
      model_out[copy] = 0;
    }
    cur = next;
  }
  return (*file_out && *file_len > 0) ? 0 : -1;
}

int qm_multipart_extract_image_edit(const char *content_type,
                                    const uint8_t *body, size_t body_len,
                                    qm_image_edit_parts *out) {
  if (!content_type || !body || !body_len || !out)
    return -1;
  memset(out, 0, sizeof *out);

  const char *p = content_type;
  const char *bstart = NULL;
  while (*p) {
    if (strncasecmp(p, "boundary=", 9) == 0) {
      bstart = p + 9;
      break;
    }
    ++p;
  }
  if (!bstart || !*bstart)
    return -1;
  char delim[160];
  delim[0] = '-';
  delim[1] = '-';
  size_t dlen = 2;
  int quoted = (*bstart == '"');
  if (quoted)
    ++bstart;
  while (*bstart && dlen + 1 < sizeof delim) {
    if (quoted ? (*bstart == '"')
               : (*bstart == ';' || isspace((unsigned char)*bstart)))
      break;
    delim[dlen++] = *bstart++;
  }
  delim[dlen] = 0;
  if (dlen <= 2)
    return -1;

  const uint8_t *cur = find_bytes(body, body_len, (const uint8_t *)delim, dlen);
  while (cur) {
    cur += dlen;
    size_t rem = (size_t)((body + body_len) - cur);
    if (rem >= 2 && cur[0] == '-' && cur[1] == '-')
      break;
    if (rem >= 2 && cur[0] == '\r' && cur[1] == '\n') {
      cur += 2;
      rem -= 2;
    } else if (rem >= 1 && cur[0] == '\n') {
      cur += 1;
      rem -= 1;
    }
    const uint8_t *hdr_end =
        find_bytes(cur, rem, (const uint8_t *)"\r\n\r\n", 4);
    size_t sep_len = 4;
    if (!hdr_end) {
      hdr_end = find_bytes(cur, rem, (const uint8_t *)"\n\n", 2);
      sep_len = 2;
    }
    if (!hdr_end)
      break;
    const uint8_t *part_start = hdr_end + sep_len;
    size_t part_rem = (size_t)((body + body_len) - part_start);
    const uint8_t *next =
        find_bytes(part_start, part_rem, (const uint8_t *)delim, dlen);
    if (!next)
      break;
    const uint8_t *part_end = next;
    if (part_end > part_start && part_end[-1] == '\n')
      --part_end;
    if (part_end > part_start && part_end[-1] == '\r')
      --part_end;
    size_t plen = (size_t)(part_end - part_start);

    size_t hlen = (size_t)(hdr_end - cur);
    char hdr[1024];
    if (hlen >= sizeof hdr)
      hlen = sizeof hdr - 1;
    memcpy(hdr, cur, hlen);
    hdr[hlen] = 0;

    if (strstr(hdr, "name=\"image\"") || strstr(hdr, "name=\"image[]\"")) {
      if (!out->image_data && plen > 0) {
        out->image_data = part_start;
        out->image_len = plen;
      }
    } else if (strstr(hdr, "name=\"prompt\"")) {
      size_t copy = plen < sizeof(out->prompt) - 1 ? plen : sizeof(out->prompt) - 1;
      memcpy(out->prompt, part_start, copy);
      out->prompt[copy] = 0;
    } else if (strstr(hdr, "name=\"model\"")) {
      size_t copy = plen < sizeof(out->model) - 1 ? plen : sizeof(out->model) - 1;
      memcpy(out->model, part_start, copy);
      out->model[copy] = 0;
    } else if (strstr(hdr, "name=\"size\"")) {
      size_t copy = plen < sizeof(out->size) - 1 ? plen : sizeof(out->size) - 1;
      memcpy(out->size, part_start, copy);
      out->size[copy] = 0;
    } else if (strstr(hdr, "name=\"response_format\"")) {
      size_t copy = plen < sizeof(out->response_format) - 1 ? plen : sizeof(out->response_format) - 1;
      memcpy(out->response_format, part_start, copy);
      out->response_format[copy] = 0;
    }
    cur = next;
  }
  return (out->image_data && out->image_len > 0 && out->prompt[0]) ? 0 : -1;
}

void *qm_dlopen_sibling(const char *override_path, const char *argv0,
                            const char *lib_name, const char *fallback,
                            char *error, size_t err_size) {
  char candidate[PATH_MAX];
  const char *paths[3] = {NULL, NULL, NULL};
  int n = 0;
  if (override_path && *override_path) {
    paths[n++] = override_path;
  } else {
    snprintf(candidate, sizeof candidate, "%s", argv0);
    char *slash = strrchr(candidate, '/');
    snprintf(slash ? slash + 1 : candidate,
             sizeof candidate - (size_t)(slash ? slash + 1 - candidate : 0),
             "%s", lib_name);
    paths[n++] = candidate;
    paths[n++] = fallback;
  }
  const char *last_err = "dlopen failed";
  for (int i = 0; i < n; ++i) {
    void *h = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
    if (h)
      return h;
    const char *e = dlerror();
    if (e)
      last_err = e;
  }
  snprintf(error, err_size, "cannot load %s (%s); run `make %s`", lib_name,
           last_err, fallback);
  return NULL;
}

static int check_lane_abi(void *h, qd_lane_plugin_kind kind, size_t struct_bytes,
                          const char *lib_name, char *error, size_t err_size) {
  qd_lane_abi_fn fn = (qd_lane_abi_fn)dlsym(h, "quench_lane_abi");
  if (!fn) {
    snprintf(error, err_size, "%s missing quench_lane_abi symbol; rebuild lane",
             lib_name);
    return -1;
  }
  const qd_lane_abi_info *info = fn();
  if (!info || info->abi_version != QUENCH_LANE_ABI_VERSION ||
      info->kind != (uint32_t)kind || info->struct_bytes != struct_bytes) {
    snprintf(error, err_size,
             "%s ABI mismatch (got v%u kind %u size %u, expected v%u kind %u size %zu)",
             lib_name, info ? info->abi_version : 0u, info ? info->kind : 0u,
             info ? info->struct_bytes : 0u, QUENCH_LANE_ABI_VERSION,
             (uint32_t)kind, struct_bytes);
    return -1;
  }
  return 0;
}

int qm_load_image_lane_api(const char *override_path, const char *argv0,
                           qi_lane_api *api, char *error, size_t err_size) {
  memset(api, 0, sizeof *api);
  void *h = qm_dlopen_sibling(override_path, argv0, "quench_image_lane.dylib",
                           "build/quench_image_lane.dylib", error, err_size);
  if (!h)
    return -1;
  if (check_lane_abi(h, QD_LANE_PLUGIN_IMAGE, sizeof *api,
                     "quench_image_lane.dylib", error, err_size)) {
    dlclose(h);
    return QD_LANE_ABI_MISMATCH;
  }
  api->dl_handle = h;
  *(void **)&api->open = dlsym(h, "qi_open");
  *(void **)&api->unload = dlsym(h, "qi_unload");
  *(void **)&api->close = dlsym(h, "qi_close");
  *(void **)&api->is_loaded = dlsym(h, "qi_is_loaded");
  *(void **)&api->estimated_bytes = dlsym(h, "qi_estimated_bytes");
  *(void **)&api->generate_png = dlsym(h, "qi_generate_png");
  *(void **)&api->result_free = dlsym(h, "qi_result_free");
  if (!api->open || !api->unload || !api->close || !api->is_loaded ||
      !api->estimated_bytes || !api->generate_png || !api->result_free) {
    dlclose(h);
    memset(api, 0, sizeof *api);
    snprintf(error, err_size, "quench_image_lane.dylib missing qi_* symbols");
    return -1;
  }
  return 0;
}

int qm_load_voice_lane_api(const char *override_path, const char *argv0,
                           qv_voice_lane_api *api, char *error,
                           size_t err_size) {
  memset(api, 0, sizeof *api);
  void *h = qm_dlopen_sibling(override_path, argv0, "quench_voice_lane.dylib",
                           "build/quench_voice_lane.dylib", error, err_size);
  if (!h)
    return -1;
  if (check_lane_abi(h, QD_LANE_PLUGIN_VOICE, sizeof *api,
                     "quench_voice_lane.dylib", error, err_size)) {
    dlclose(h);
    return QD_LANE_ABI_MISMATCH;
  }
  api->dl_handle = h;
  *(void **)&api->tts_open = dlsym(h, "qv_tts_open");
  *(void **)&api->tts_close = dlsym(h, "qv_tts_close");
  *(void **)&api->tts_synthesize_wav = dlsym(h, "qv_tts_synthesize_wav");
  *(void **)&api->tts_result_free = dlsym(h, "qv_tts_result_free");
  *(void **)&api->asr_open = dlsym(h, "qv_asr_open");
  *(void **)&api->asr_close = dlsym(h, "qv_asr_close");
  *(void **)&api->asr_transcribe_wav = dlsym(h, "qv_asr_transcribe_wav");
  *(void **)&api->asr_result_free = dlsym(h, "qv_asr_result_free");
  *(void **)&api->tts_open_voice = dlsym(h, "qv_tts_open_voice");
  *(void **)&api->tts_synthesize_voice_wav = dlsym(h, "qv_tts_synthesize_voice_wav");
  *(void **)&api->tts_device = dlsym(h, "qv_tts_device");
  *(void **)&api->tts_architecture = dlsym(h, "qv_tts_architecture");
  *(void **)&api->tts_resident_bytes = dlsym(h, "qv_tts_resident_bytes");
  *(void **)&api->tts_planned_bytes = dlsym(h, "qv_tts_planned_bytes");
  *(void **)&api->tts_unload = dlsym(h, "qv_tts_unload");
  *(void **)&api->tts_synthesize_voice_lang_wav =
      dlsym(h, "qv_tts_synthesize_voice_lang_wav");
  *(void **)&api->tts_synthesize_stream = dlsym(h, "qv_tts_synthesize_stream");
  *(void **)&api->tts_variant = dlsym(h, "qv_tts_variant");
  *(void **)&api->tts_size = dlsym(h, "qv_tts_size");
  *(void **)&api->tts_sample_rate = dlsym(h, "qv_tts_sample_rate");
  *(void **)&api->tts_speaker_count = dlsym(h, "qv_tts_speaker_count");
  *(void **)&api->tts_speaker_name = dlsym(h, "qv_tts_speaker_name");
  if (!api->tts_open || !api->tts_close || !api->tts_synthesize_wav ||
      !api->tts_result_free || !api->asr_open || !api->asr_close ||
      !api->asr_transcribe_wav || !api->asr_result_free) {
    dlclose(h);
    memset(api, 0, sizeof *api);
    snprintf(error, err_size, "quench_voice_lane.dylib missing qv_* symbols");
    return -1;
  }
  return 0;
}

int qm_find_media_bin(const char *override_path, const char *argv0, char *out,
                      size_t out_size, char *error, size_t err_size) {
  if (override_path && *override_path) {
    if (access(override_path, X_OK) == 0) {
      snprintf(out, out_size, "%s", override_path);
      return 0;
    }
    snprintf(error, err_size, "media binary %s is not executable", override_path);
    return -1;
  }
  char candidate[PATH_MAX];
  snprintf(candidate, sizeof candidate, "%s", argv0);
  char *slash = strrchr(candidate, '/');
  snprintf(slash ? slash + 1 : candidate,
           sizeof candidate - (size_t)(slash ? slash + 1 - candidate : 0),
           "quench-media");
  if (access(candidate, X_OK) == 0) {
    snprintf(out, out_size, "%s", candidate);
    return 0;
  }
  if (access("build/quench-media", X_OK) == 0) {
    snprintf(out, out_size, "build/quench-media");
    return 0;
  }
  snprintf(error, err_size,
           "cannot find quench-media executable; build it with `make build/quench-media`");
  return -1;
}

static int file_exists(const char *dir, const char *name) {
  char path[PATH_MAX];
  if (snprintf(path, sizeof path, "%s/%s", dir, name) >= (int)sizeof path)
    return 0;
  struct stat st;
  return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

int qm_validate_ltx_dir(const char *dir, int *has_mlx_q4, int *has_mlx_q6,
                        int *has_upscaler, char *error, size_t err_size) {
  if (!dir || !*dir) {
    snprintf(error, err_size, "missing LTX-2.5 directory");
    return -1;
  }
  if (!file_exists(dir, "ltx-2.5-video-vae-conv-bf16.safetensors") ||
      !file_exists(dir, "ltx-2.5-audio-vae-bf16.safetensors")) {
    snprintf(error, err_size,
             "%s does not contain LTX-2.5 video/audio VAE safetensors", dir);
    return -1;
  }
  if (has_mlx_q4)
    *has_mlx_q4 = file_exists(dir, "ltx-2.5-22b-distilled-mlx-q4.safetensors");
  if (has_mlx_q6)
    *has_mlx_q6 = file_exists(dir, "ltx-2.5-22b-distilled-mlx-q6.safetensors");
  if (has_upscaler)
    *has_upscaler =
        file_exists(dir, "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors");
  return 0;
}

int qm_normalize_png_to_file(const uint8_t *img_bytes, size_t img_len,
                             int target_w, int target_h, const char *out_path,
                             char *error, size_t err_size) {
  if (!img_bytes || !img_len || target_w <= 0 || target_h <= 0 || !out_path) {
    snprintf(error, err_size, "invalid image input");
    return -1;
  }
  CFDataRef src_data =
      CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, img_bytes,
                                  (CFIndex)img_len, kCFAllocatorNull);
  CGImageSourceRef src =
      src_data ? CGImageSourceCreateWithData(src_data, NULL) : NULL;
  if (src_data)
    CFRelease(src_data);
  if (!src || CGImageSourceGetCount(src) < 1) {
    if (src)
      CFRelease(src);
    snprintf(error, err_size, "could not decode image_b64 (expected PNG or JPEG)");
    return -1;
  }

  // Decode with EXIF orientation applied so the resulting CGImage is upright.
  int max_dim = target_w > target_h ? target_w : target_h;
  CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
  int src_w = 0, src_h = 0;
  if (props) {
    CFNumberRef pw = CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
    CFNumberRef ph = CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
    if (pw)
      CFNumberGetValue(pw, kCFNumberIntType, &src_w);
    if (ph)
      CFNumberGetValue(ph, kCFNumberIntType, &src_h);
    CFRelease(props);
  }
  int thumb_max = src_w > src_h ? src_w : src_h;
  if (thumb_max < max_dim)
    thumb_max = max_dim;
  CFNumberRef max_px =
      CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &thumb_max);
  const void *keys[] = {kCGImageSourceCreateThumbnailFromImageAlways,
                        kCGImageSourceCreateThumbnailWithTransform,
                        kCGImageSourceThumbnailMaxPixelSize};
  const void *vals[] = {kCFBooleanTrue, kCFBooleanTrue, max_px};
  CFDictionaryRef opts =
      max_px ? CFDictionaryCreate(kCFAllocatorDefault, keys, vals, 3,
                                  &kCFTypeDictionaryKeyCallBacks,
                                  &kCFTypeDictionaryValueCallBacks)
             : NULL;
  CGImageRef img = opts ? CGImageSourceCreateThumbnailAtIndex(src, 0, opts) : NULL;
  if (!img)
    img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
  if (opts)
    CFRelease(opts);
  if (max_px)
    CFRelease(max_px);
  CFRelease(src);
  if (!img) {
    snprintf(error, err_size, "failed to create CGImage from image_b64");
    return -1;
  }

  // Center-crop to match target_w : target_h aspect ratio without stretching.
  size_t iw = CGImageGetWidth(img);
  size_t ih = CGImageGetHeight(img);
  CGImageRef cropped = NULL;
  if (iw > 0 && ih > 0) {
    double src_ar = (double)iw / (double)ih;
    double dst_ar = (double)target_w / (double)target_h;
    if (src_ar > dst_ar + 1e-4) {
      double cw = (double)ih * dst_ar;
      CGRect crop = CGRectMake(((double)iw - cw) * 0.5, 0, cw, (double)ih);
      cropped = CGImageCreateWithImageInRect(img, crop);
    } else if (src_ar < dst_ar - 1e-4) {
      double ch = (double)iw / dst_ar;
      CGRect crop = CGRectMake(0, ((double)ih - ch) * 0.5, (double)iw, ch);
      cropped = CGImageCreateWithImageInRect(img, crop);
    }
  }
  CGImageRef draw_img = cropped ? cropped : img;

  int rc = -1;
  CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  CGContextRef ctx =
      cs ? CGBitmapContextCreate(NULL, (size_t)target_w, (size_t)target_h, 8,
                                 (size_t)target_w * 4, cs,
                                 kCGImageAlphaNoneSkipLast |
                                     kCGBitmapByteOrder32Big)
         : NULL;
  CGImageRef resized = NULL;
  CFURLRef url = NULL;
  CGImageDestinationRef dst = NULL;
  if (ctx) {
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, target_w, target_h), draw_img);
    resized = CGBitmapContextCreateImage(ctx);
  }
  if (resized) {
    url = CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, (const UInt8 *)out_path, (CFIndex)strlen(out_path),
        false);
    dst = url ? CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, NULL)
              : NULL;
    if (dst) {
      CGImageDestinationAddImage(dst, resized, NULL);
      if (CGImageDestinationFinalize(dst))
        rc = 0;
    }
  }
  if (rc)
    snprintf(error, err_size, "failed writing normalized %dx%d PNG", target_w,
             target_h);
  if (dst)
    CFRelease(dst);
  if (url)
    CFRelease(url);
  if (resized)
    CFRelease(resized);
  if (ctx)
    CGContextRelease(ctx);
  if (cs)
    CGColorSpaceRelease(cs);
  if (cropped)
    CGImageRelease(cropped);
  CGImageRelease(img);
  return rc;
}

int qm_video_generate(const qm_video_request *req, qm_video_result *out,
                      char *error, size_t err_size) {
  if (!req || !out || !req->media_bin || !req->model_dir || !req->prompt) {
    snprintf(error, err_size, "invalid video request");
    return -1;
  }
  memset(out, 0, sizeof *out);

  // quench-media requires a fresh non-existent .mp4 path.
  char tmp_mp4[256];
  snprintf(tmp_mp4, sizeof tmp_mp4, "/tmp/quench-vid-%d-%08x%08x.mp4",
           (int)getpid(), arc4random(), arc4random());
  unlink(tmp_mp4);

  char w_s[16], h_s[16], sec_s[16], seed_s[32];
  snprintf(w_s, sizeof w_s, "%d", req->width);
  snprintf(h_s, sizeof h_s, "%d", req->height);
  snprintf(sec_s, sizeof sec_s, "%d", req->seconds);
  snprintf(seed_s, sizeof seed_s, "%llu", (unsigned long long)req->seed);

  const char *argv[28];
  int argc = 0;
  argv[argc++] = req->media_bin;
  argv[argc++] = "--model";
  argv[argc++] = "ltx-2.5";
  argv[argc++] = "--weights";
  argv[argc++] = req->model_dir;
  argv[argc++] = "--prompt";
  argv[argc++] = req->prompt;
  argv[argc++] = "--width";
  argv[argc++] = w_s;
  argv[argc++] = "--height";
  argv[argc++] = h_s;
  argv[argc++] = "--seconds";
  argv[argc++] = sec_s;
  argv[argc++] = "--seed";
  argv[argc++] = seed_s;
  if (req->image_path && *req->image_path) {
    argv[argc++] = "--image";
    argv[argc++] = req->image_path;
  }
  if (req->sampler && *req->sampler) {
    argv[argc++] = "--sampler";
    argv[argc++] = req->sampler;
  }
  if (req->two_stage)
    argv[argc++] = "--two-stage";
  argv[argc++] = "--output";
  argv[argc++] = tmp_mp4;
  argv[argc] = NULL;

  int err_pipe[2];
  if (pipe(err_pipe) != 0) {
    snprintf(error, err_size, "pipe failed: %s", strerror(errno));
    return -1;
  }

  double start = now_s();
  pid_t pid = fork();
  if (pid < 0) {
    close(err_pipe[0]);
    close(err_pipe[1]);
    snprintf(error, err_size, "fork failed: %s", strerror(errno));
    return -1;
  }
  if (pid == 0) {
    // Child: grant exclusive slot (parent already evicted conflicting GPU lanes)
    // and ensure Homebrew tools (ffmpeg for MP4 muxing) are reachable under launchd.
    setenv("QUENCH_SLOT", "exclusive", 1);
    const char *cur_path = getenv("PATH");
    if (!cur_path || !strstr(cur_path, "/opt/homebrew/bin")) {
      char new_path[2048];
      snprintf(new_path, sizeof new_path, "/opt/homebrew/bin:/usr/local/bin:%s",
               cur_path ? cur_path : "/usr/bin:/bin:/usr/sbin:/sbin");
      setenv("PATH", new_path, 1);
    }
    close(err_pipe[0]);
    dup2(err_pipe[1], STDERR_FILENO);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      dup2(devnull, STDOUT_FILENO);
      close(devnull);
    }
    close(err_pipe[1]);
    execv(req->media_bin, (char *const *)argv);
    dprintf(STDERR_FILENO, "execv(%s) failed: %s\n", req->media_bin,
            strerror(errno));
    _exit(127);
  }
  close(err_pipe[1]);

  if (req->progress_cb)
    req->progress_cb("Preparing video model", 0, 0, 0.05f, req->progress_user);

  char child_err[1024] = {0};
  size_t err_got = 0;
  char line_buf[512];
  size_t line_len = 0;
  for (;;) {
    char chunk[256];
    ssize_t n = read(err_pipe[0], chunk, sizeof chunk);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      break;
    if (req->progress_cb) {
      for (ssize_t i = 0; i < n; ++i) {
        char ch = chunk[i];
        if (ch == '\n' || ch == '\r' || line_len + 1 >= sizeof line_buf) {
          line_buf[line_len] = 0;
          if (line_len > 0) {
            int s_cur = 0, s_tot = 0;
            const char *sp = strstr(line_buf, "step ");
            if (!sp) sp = strstr(line_buf, "Step ");
            if (sp && sscanf(sp + 5, "%d/%d", &s_cur, &s_tot) == 2 && s_tot > 0) {
              float frac = 0.15f + 0.65f * ((float)s_cur / (float)s_tot);
              if (frac > 0.85f) frac = 0.85f;
              req->progress_cb("Generating video", s_cur, s_tot, frac, req->progress_user);
            } else if (strstr(line_buf, "upscal") || strstr(line_buf, "Upscal")) {
              req->progress_cb("Upscaling video", 0, 0, 0.82f, req->progress_user);
            } else if (strstr(line_buf, "decod") || strstr(line_buf, "Decod")) {
              req->progress_cb("Decoding video", 0, 0, 0.90f, req->progress_user);
            } else if (strstr(line_buf, "encod") || strstr(line_buf, "Encod")) {
              req->progress_cb("Encoding prompt", 0, 0, 0.12f, req->progress_user);
            }
          }
          line_len = 0;
        } else {
          line_buf[line_len++] = ch;
        }
      }
    }
    // Keep the tail of child stderr so the final failure reason is preserved.
    if (err_got + (size_t)n < sizeof child_err) {
      memcpy(child_err + err_got, chunk, (size_t)n);
      err_got += (size_t)n;
      child_err[err_got] = 0;
    } else {
      size_t keep = sizeof child_err - 1;
      if ((size_t)n >= keep) {
        memcpy(child_err, chunk + ((size_t)n - keep), keep);
      } else {
        size_t shift = keep - (size_t)n;
        memmove(child_err, child_err + (err_got - shift), shift);
        memcpy(child_err + shift, chunk, (size_t)n);
      }
      err_got = keep;
      child_err[err_got] = 0;
    }
  }
  close(err_pipe[0]);

  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
    ;
  double total = now_s() - start;

  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    unlink(tmp_mp4);
    // Sanitize stderr to printable ASCII so error JSON is always valid UTF-8.
    char clean[sizeof child_err];
    size_t clen = 0;
    for (size_t i = 0; i < err_got && clen + 1 < sizeof clean; ++i) {
      unsigned char ch = (unsigned char)child_err[i];
      if (ch == '\r')
        ch = '\n';
      if (ch == '\n' || (ch >= 32 && ch < 127))
        clean[clen++] = (char)ch;
    }
    while (clen > 0 && isspace((unsigned char)clean[clen - 1]))
      --clen;
    clean[clen] = 0;
    const char *tail = strrchr(clean, '\n');
    tail = tail ? tail + 1 : clean;
    snprintf(error, err_size, "LTX-2.5 failed (exit %d): %s",
             WIFEXITED(status) ? WEXITSTATUS(status) : -1,
             *tail ? tail : "unknown error");
    return -1;
  }

  FILE *f = fopen(tmp_mp4, "rb");
  if (!f) {
    unlink(tmp_mp4);
    snprintf(error, err_size, "cannot read generated video %s: %s", tmp_mp4,
             strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fileno(f), &st) != 0 || st.st_size <= 0 ||
      st.st_size > (off_t)(200 << 20)) {
    fclose(f);
    unlink(tmp_mp4);
    snprintf(error, err_size, "unexpected generated video size");
    return -1;
  }
  size_t mp4_len = (size_t)st.st_size;
  uint8_t *mp4 = malloc(mp4_len);
  size_t got = mp4 ? fread(mp4, 1, mp4_len, f) : 0;
  fclose(f);
  unlink(tmp_mp4);
  if (!mp4 || got != mp4_len) {
    free(mp4);
    snprintf(error, err_size, "failed reading generated MP4");
    return -1;
  }

  out->mp4_data = mp4;
  out->mp4_len = mp4_len;
  out->seed = req->seed;
  out->width = req->width;
  out->height = req->height;
  out->seconds = req->seconds;
  out->two_stage = req->two_stage;
  out->total_s = total;
  return 0;
}

void qm_video_result_free(qm_video_result *out) {
  if (!out)
    return;
  free(out->mp4_data);
  memset(out, 0, sizeof *out);
}
