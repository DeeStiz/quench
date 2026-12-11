// RIFF/WAVE writer. See audio_io.h.
#include "audio_io.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct qa_wav {
  FILE *f;
  int owned, failed;
  qa_wav_format format;
  uint16_t channels, bytes; // bytes per sample
  uint64_t frames, data_bytes;
  long header; // offset of the RIFF header in the stream, or -1 unseekable
  uint32_t data_size_at, riff_size_at; // offsets of the size fields
};

static void le16(unsigned char *p, uint16_t v) {
  p[0] = (unsigned char)v;
  p[1] = (unsigned char)(v >> 8);
}
static void le32(unsigned char *p, uint32_t v) {
  for (int i = 0; i < 4; ++i)
    p[i] = (unsigned char)(v >> (8 * i));
}

// Header: RIFF, fmt (16 bytes for PCM; 18 with cbSize 0 plus a fact chunk for
// float, as the format requires for non-PCM data), data.
static int write_header(qa_wav *w, uint32_t rate, uint32_t riff, uint32_t data,
                        uint32_t fact_frames) {
  unsigned char h[58];
  size_t n = 0;
  int is_float = w->format == QA_WAV_FLOAT32;
  uint32_t block = (uint32_t)w->channels * w->bytes;
  memcpy(h, "RIFF", 4);
  le32(h + 4, riff);
  memcpy(h + 8, "WAVEfmt ", 8);
  le32(h + 16, is_float ? 18 : 16);
  le16(h + 20, is_float ? 3 : 1);
  le16(h + 22, w->channels);
  le32(h + 24, rate);
  le32(h + 28, rate * block);
  le16(h + 32, (uint16_t)block);
  le16(h + 34, (uint16_t)(8 * w->bytes));
  n = 36;
  if (is_float) {
    le16(h + 36, 0);
    memcpy(h + 38, "fact", 4);
    le32(h + 42, 4);
    le32(h + 46, fact_frames);
    n = 50;
  }
  memcpy(h + n, "data", 4);
  le32(h + n + 4, data);
  w->riff_size_at = 4;
  w->data_size_at = (uint32_t)n + 4;
  return fwrite(h, 1, n + 8, w->f) == n + 8 ? 0 : -1;
}

static qa_wav *wav_open(FILE *f, int owned, uint32_t rate, uint16_t channels,
                        qa_wav_format format) {
  if (!f || !rate || !channels ||
      (format != QA_WAV_PCM16 && format != QA_WAV_PCM24 &&
       format != QA_WAV_FLOAT32))
    return NULL;
  qa_wav *w = calloc(1, sizeof *w);
  if (!w)
    return NULL;
  w->f = f;
  w->owned = owned;
  w->format = format;
  w->channels = channels;
  w->bytes = format == QA_WAV_PCM16 ? 2 : format == QA_WAV_PCM24 ? 3 : 4;
  if ((uint64_t)rate * channels * w->bytes > UINT32_MAX) {
    free(w);
    return NULL;
  }
  w->header = ftell(f);
  if (write_header(w, rate, UINT32_MAX, UINT32_MAX, UINT32_MAX)) {
    free(w);
    return NULL;
  }
  return w;
}

qa_wav *qa_wav_create(const char *path, uint32_t sample_rate, uint16_t channels,
                      qa_wav_format format) {
  FILE *f = fopen(path, "wb");
  if (!f)
    return NULL;
  qa_wav *w = wav_open(f, 1, sample_rate, channels, format);
  if (!w)
    fclose(f);
  return w;
}

qa_wav *qa_wav_stream(FILE *stream, uint32_t sample_rate, uint16_t channels,
                      qa_wav_format format) {
  return wav_open(stream, 0, sample_rate, channels, format);
}

uint64_t qa_wav_frames(const qa_wav *w) { return w ? w->frames : 0; }

// Largest data payload that keeps the RIFF size (data + header - 8) in 32 bits.
static uint64_t data_limit(const qa_wav *w) {
  uint64_t header = w->format == QA_WAV_FLOAT32 ? 58 : 44;
  return UINT32_MAX - (header - 8) - 1; // -1: room for a pad byte
}

int qa_wav_write(qa_wav *w, const float *x, size_t frames) {
  if (!w || w->failed)
    return -1;
  uint64_t values = (uint64_t)frames * w->channels;
  if (w->data_bytes + values * w->bytes > data_limit(w)) {
    w->failed = 1;
    return -1;
  }
  enum { CHUNK = 4096 };
  unsigned char buf[CHUNK * 4];
  uint64_t done = 0;
  const double full = w->format == QA_WAV_PCM16 ? 32768.0 : 8388608.0;
  while (done < values) {
    size_t n = values - done < CHUNK ? (size_t)(values - done) : CHUNK;
    for (size_t i = 0; i < n; ++i) {
      float v = x[done + i];
      if (!isfinite(v)) {
        w->failed = 1;
        return -1;
      }
      unsigned char *o = buf + i * w->bytes;
      if (w->format == QA_WAV_FLOAT32) {
        uint32_t bits;
        memcpy(&bits, &v, 4);
        le32(o, bits);
        continue;
      }
      double r = rint((double)v * full); // nearest, ties to even
      if (r > full - 1)
        r = full - 1;
      if (r < -full)
        r = -full;
      int32_t q = (int32_t)r;
      o[0] = (unsigned char)q;
      o[1] = (unsigned char)(q >> 8);
      if (w->bytes == 3)
        o[2] = (unsigned char)(q >> 16);
    }
    if (fwrite(buf, w->bytes, n, w->f) != n) {
      w->failed = 1;
      return -1;
    }
    done += n;
  }
  w->frames += frames;
  w->data_bytes += values * w->bytes;
  return 0;
}

int qa_wav_close(qa_wav *w) {
  if (!w)
    return -1;
  int status = w->failed ? -1 : 0;
  if (!status && (w->data_bytes & 1)) {
    // RIFF chunks are word aligned; an odd payload (PCM24, odd frames, mono)
    // gets a pad byte that the data size does not count.
    if (fputc(0, w->f) == EOF)
      status = -1;
  }
  if (!status && w->header >= 0) {
    long end = ftell(w->f);
    uint32_t data = (uint32_t)w->data_bytes;
    uint32_t header = w->data_size_at + 4;
    uint32_t riff = header - 8 + data + (uint32_t)(w->data_bytes & 1);
    unsigned char v[4];
    if (end >= 0 && !fseek(w->f, w->header + w->riff_size_at, SEEK_SET)) {
      le32(v, riff);
      status |= fwrite(v, 1, 4, w->f) == 4 ? 0 : -1;
      if (w->format == QA_WAV_FLOAT32) {
        // fact chunk sample frames, 8 bytes before the data size field.
        status |= fseek(w->f, w->header + w->data_size_at - 8, SEEK_SET);
        le32(v, (uint32_t)(w->frames > UINT32_MAX ? UINT32_MAX : w->frames));
        status |= fwrite(v, 1, 4, w->f) == 4 ? 0 : -1;
      }
      status |= fseek(w->f, w->header + w->data_size_at, SEEK_SET);
      le32(v, data);
      status |= fwrite(v, 1, 4, w->f) == 4 ? 0 : -1;
      status |= fseek(w->f, end, SEEK_SET);
    }
    // Unseekable: leave the streaming placeholders.
  }
  if (fflush(w->f))
    status = -1;
  if (w->owned && fclose(w->f))
    status = -1;
  free(w);
  return status ? -1 : 0;
}
