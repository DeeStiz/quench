#include "media_output.h"
#include "image_io.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static bool rgb(const sd_tensor_t *t, int w, int h, int frames) {
  return t && sd_tensor_type(t) == SD_TENSOR_U8 &&
         sd_tensor_rank(t) == (frames == 1 ? 3 : 4) &&
         sd_tensor_dim(t, 0) == 3 && sd_tensor_dim(t, 1) == w &&
         sd_tensor_dim(t, 2) == h &&
         (frames == 1 || sd_tensor_dim(t, 3) == frames) &&
         sd_tensor_byte_size(t) == (size_t)3 * w * h * frames &&
         sd_tensor_data(t);
}

int media_png(const char *out, int w, int h, const sd_tensor_t *image) {
  if (!rgb(image, w, h, 1))
    return -1;
  const uint8_t *pixels = sd_tensor_data(image);
  size_t n = sd_tensor_byte_size(image);
  float *data = malloc(n * sizeof(float));
  if (!data)
    return -1;
  for (size_t i = 0; i < n; i++)
    data[i] = pixels[i] / 127.5f - 1;
  int rc = image_write(out, w, h, data);
  free(data);
  return rc;
}

static bool write_file(const char *path, const void *buf, size_t size) {
  FILE *f = fopen(path, "wbx");
  if (!f)
    return false;
  bool ok = fwrite(buf, 1, size, f) == size;
  return !fclose(f) && ok;
}

// Fit to the picture before AAC encoding. Use one gain for both channels.
// Quiet clips can need substantial gain. Limit it to 36 dB and keep peak
// headroom.
static bool soundtrack(const char *path, const float *data, size_t available,
                       size_t target) {
  size_t count = available < target ? available : target;
  double peak = 0, energy = 0;
  for (size_t i = 0; i < count; i++) {
    double x = data[i];
    peak = fmax(peak, fabs(x));
    energy += x * x;
  }
  if (!peak)
    return false;
  double rms = sqrt(energy / count);
  double gain = fmin(0.8 / peak, fmin(63.0, fmax(1.0, 0.07 / rms)));
  float *scaled = calloc(target, sizeof(float));
  if (!scaled)
    return false;
  for (size_t i = 0; i < count; i++)
    scaled[i] = (float)(data[i] * gain);
  fprintf(stderr, "Audio gain %.1f dB\n", 20 * log10(gain));
  bool ok = write_file(path, scaled, target * sizeof(float));
  free(scaled);
  return ok;
}

static int encode(char *video, char *audio, char *mp4, int w, int h, int rate,
                  int channels) {
  char size[32], hz[16], ch[16];
  snprintf(size, sizeof size, "%dx%d", w, h);
  snprintf(hz, sizeof hz, "%d", rate);
  snprintf(ch, sizeof ch, "%d", channels);
  char *args[] = {
      "ffmpeg",  "-v",         "error",    "-nostdin",  "-n",
      "-f",      "rawvideo",   "-pix_fmt", "rgb24",     "-video_size",
      size,      "-framerate", "24",       "-i",        video,
      "-f",      "f32le",      "-ar",      hz,          "-ac",
      ch,        "-i",         audio,      "-map",      "0:v:0",
      "-map",    "1:a:0",      "-c:v",     "libx264",   "-pix_fmt",
      "yuv420p", "-c:a",       "aac",      "-movflags", "+faststart",
      "-f",      "mp4",        mp4,        NULL};
  pid_t child;
  int rc = posix_spawnp(&child, args[0], NULL, NULL, args, environ);
  if (rc) {
    fprintf(stderr, "ffmpeg: %s\n", strerror(rc));
    return -1;
  }
  int status;
  while (waitpid(child, &status, 0) < 0)
    if (errno != EINTR)
      return -1;
  return WIFEXITED(status) && !WEXITSTATUS(status) ? 0 : -1;
}

int media_mp4(const char *out, int w, int h, int frames,
              const sd_video_t *video) {
  if (!video || video->fps != 24 || frames < 2 ||
      !rgb(video->data, w, h, frames))
    return -1;
  const sd_tensor_t *audio = video->audio.data;
  uint32_t rate = video->audio.sample_rate;
  if (!audio || sd_tensor_type(audio) != SD_TENSOR_F32 ||
      sd_tensor_rank(audio) != 2 || rate < 8000 || rate > 96000)
    return -1;
  int64_t channels = sd_tensor_dim(audio, 0), samples = sd_tensor_dim(audio, 1);
  const float *data = sd_tensor_data(audio);
  // Permit small decoder padding, never silently make a soundtrack from a short
  // fragment.
  int64_t target = (int64_t)(frames - 1) * rate / 24;
  if (!data || channels < 1 || channels > 2 || samples < target - rate / 10 ||
      samples > target + rate / 10 ||
      sd_tensor_byte_size(audio) != (size_t)samples * channels * sizeof(float))
    return -1;
  for (int64_t i = 0; i < channels * samples; i++)
    if (!isfinite(data[i]))
      return -1;

  // A private sibling directory keeps publication on the destination volume.
  // Absolute filenames keep user paths out of FFmpeg's protocol syntax.
  char tmp[PATH_MAX], dir[PATH_MAX], v[PATH_MAX], a[PATH_MAX], m[PATH_MAX];
  if (snprintf(tmp, sizeof tmp, "%s.XXXXXX", out) >= PATH_MAX || !mkdtemp(tmp))
    return -1;
  int rc = -1;
  if (realpath(tmp, dir) &&
      snprintf(v, sizeof v, "%s/frames", dir) < PATH_MAX &&
      snprintf(a, sizeof a, "%s/audio", dir) < PATH_MAX &&
      snprintf(m, sizeof m, "%s/clip.mp4", dir) < PATH_MAX) {
    // The final (8n+1) frame is the boundary of the next second.
    if (write_file(v, sd_tensor_data(video->data),
                   (size_t)3 * w * h * (frames - 1)) &&
        soundtrack(a, data, (size_t)samples * channels,
                   (size_t)target * channels) &&
        !encode(v, a, m, w, h, (int)rate, (int)channels))
      rc = link(m, out);
    unlink(v);
    unlink(a);
    unlink(m);
  }
  rmdir(tmp);
  return rc;
}
