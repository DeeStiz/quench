// quench-tts: Qwen3-TTS text to a WAV file (docs/qwen3-tts.md).
#include "audio_io.h"
#include "qwen3_tts_cpu.h"
#include "qwen3_tts_engine.h"

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void put_u16le(uint8_t *p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void put_u32le(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
  p[2] = (uint8_t)((v >> 16) & 0xffu);
  p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static int16_t float_to_pcm16(float s) {
  if (!isfinite(s))
    s = 0.0f;
  if (s > 1.0f)
    s = 1.0f;
  else if (s < -1.0f)
    s = -1.0f;
  long v = lrintf(s * 32767.0f);
  if (v > 32767)
    v = 32767;
  if (v < -32768)
    v = -32768;
  return (int16_t)v;
}

static int write_pcm16(FILE *fp, const float *pcm, size_t samples) {
  enum { CHUNK = 4096 };
  uint8_t buf[CHUNK * 2];
  size_t done = 0;
  while (done < samples) {
    size_t n = samples - done < CHUNK ? samples - done : CHUNK;
    for (size_t i = 0; i < n; ++i)
      put_u16le(buf + i * 2, (uint16_t)float_to_pcm16(pcm[done + i]));
    if (fwrite(buf, 2, n, fp) != n)
      return -1;
    done += n;
  }
  return 0;
}

static int write_wav_header(FILE *fp, uint32_t sample_rate, uint32_t data_bytes) {
  uint8_t h[44];
  uint32_t riff = data_bytes == UINT32_MAX ? UINT32_MAX : 36u + data_bytes;
  memcpy(h + 0, "RIFF", 4);
  put_u32le(h + 4, riff);
  memcpy(h + 8, "WAVEfmt ", 8);
  put_u32le(h + 16, 16u);
  put_u16le(h + 20, 1u); // PCM
  put_u16le(h + 22, 1u); // mono
  put_u32le(h + 24, sample_rate);
  put_u32le(h + 28, sample_rate * 2u);
  put_u16le(h + 32, 2u);
  put_u16le(h + 34, 16u);
  memcpy(h + 36, "data", 4);
  put_u32le(h + 40, data_bytes);
  return fwrite(h, 1, sizeof h, fp) == sizeof h ? 0 : -1;
}

static int patch_wav_header(FILE *fp, long header_pos, uint32_t data_bytes) {
  long end = ftell(fp);
  if (end < 0 || fseek(fp, header_pos + 4, SEEK_SET))
    return 0; // unseekable stream: leave placeholder sizes
  uint8_t v[4];
  int bad = 0;
  put_u32le(v, 36u + data_bytes);
  bad |= fwrite(v, 1, 4, fp) != 4;
  bad |= fseek(fp, header_pos + 40, SEEK_SET) != 0;
  put_u32le(v, data_bytes);
  bad |= fwrite(v, 1, 4, fp) != 4;
  bad |= fseek(fp, end, SEEK_SET) != 0;
  return bad ? -1 : 0;
}

typedef struct {
  FILE *fp;
  uint64_t bytes;
  int is_wav;
  int failed;
  int err;
} stream_ctx;

static int stream_audio(const float *pcm, size_t samples, void *ctx) {
  stream_ctx *sc = ctx;
  if (!samples)
    return 0;
  if (sc->is_wav && (samples > (size_t)(UINT32_MAX - 36) / 2 ||
                     sc->bytes + (uint64_t)samples * 2 > (uint64_t)(UINT32_MAX - 36))) {
    sc->failed = 1;
    sc->err = EFBIG;
    return 1;
  }
  if (write_pcm16(sc->fp, pcm, samples) || fflush(sc->fp)) {
    sc->failed = 1;
    sc->err = errno ? errno : EIO;
    return 1;
  }
  sc->bytes += (uint64_t)samples * 2;
  return 0;
}

static void usage_to(FILE *out) {
  fprintf(out,
          "usage: quench-tts MODEL --text TEXT --out OUT|- [--format wav|pcm] [--stream]\n"
          "                  [--ref VOICE.wav] [--speaker NAME] [--language NAME|auto]\n"
          "                  [--seed N] [--greedy] [--temperature T] [--top-k K]\n"
          "                  [--max-frames N]\n"
          "Base checkpoints need --ref (a clip of the voice, 3-20 s); CustomVoice ones --speaker.\n"
          "--out - writes audio to stdout and the JSON timing line to out; otherwise prints\n"
          "the JSON timing line to stdout. --stream writes PCM16 blocks as they are decoded.\n");
}

static int usage(void) {
  usage_to(stderr);
  return 2;
}

int main(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    usage_to(stdout);
    return 0;
  }
  if (argc < 2)
    return usage();
  const char *model = argv[1], *text = NULL, *out = NULL, *ref = NULL, *speaker = NULL,
             *language = "auto", *format = "wav";
  int greedy = 0, stream = 0, have_seed = 0, have_t = 0, have_k = 0;
  unsigned long long seed = 0;
  double temperature = 0;
  unsigned long top_k = 0, max_frames = 0;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--greedy")) {
      greedy = 1;
      continue;
    }
    if (!strcmp(a, "--stream")) {
      stream = 1;
      continue;
    }
    if (!v)
      return usage();
    ++i;
    if (!strcmp(a, "--text"))
      text = v;
    else if (!strcmp(a, "--out"))
      out = v;
    else if (!strcmp(a, "--format"))
      format = v;
    else if (!strcmp(a, "--ref"))
      ref = v;
    else if (!strcmp(a, "--speaker"))
      speaker = v;
    else if (!strcmp(a, "--language"))
      language = v;
    else if (!strcmp(a, "--seed"))
      seed = strtoull(v, NULL, 10), have_seed = 1;
    else if (!strcmp(a, "--temperature"))
      temperature = strtod(v, NULL), have_t = 1;
    else if (!strcmp(a, "--top-k"))
      top_k = strtoul(v, NULL, 10), have_k = 1;
    else if (!strcmp(a, "--max-frames"))
      max_frames = strtoul(v, NULL, 10);
    else
      return usage();
  }
  int fmt_pcm = 0;
  if (!strcmp(format, "wav"))
    fmt_pcm = 0;
  else if (!strcmp(format, "pcm"))
    fmt_pcm = 1;
  else
    return usage();
  if (!text || !out || max_frames > QT_MAX_FRAMES)
    return usage();
  int out_stdout = !strcmp(out, "-");
  if (stream || out_stdout)
    signal(SIGPIPE, SIG_IGN);
  char error[512] = {0};
  qt_engine *e = qt_engine_open(model, max_frames > QT_DEFAULT_FRAMES ? (uint32_t)max_frames : 0,
                                error, sizeof error);
  if (!e) {
    fprintf(stderr, "quench-tts: %s\n", error);
    return 1;
  }
  qt_request r = {.language = language, .speaker = speaker, .max_frames = (uint32_t)max_frames};
  qt_engine_sampling(e, &r.sampling);
  r.sampling.greedy = greedy;
  if (have_seed)
    r.sampling.seed = seed;
  if (have_t)
    r.sampling.temperature = r.sampling.sub_temperature = (float)temperature;
  if (have_k)
    r.sampling.top_k = r.sampling.sub_top_k = (uint32_t)top_k;
  float *xvector = NULL;
  FILE *fp = NULL;
  long header_pos = -1;
  int rc = 1;
  if (ref) {
    float *pcm = NULL;
    uint32_t rate = 0, channels = 0;
    long frames = qt_wav_read(ref, &pcm, &rate, &channels, error, sizeof error);
    xvector = frames > 0 ? malloc(qt_engine_config(e)->talker.hidden * sizeof *xvector) : NULL;
    if (frames <= 0 || !xvector ||
        qt_engine_xvector(e, pcm, (size_t)frames, rate, channels, xvector, error, sizeof error)) {
      fprintf(stderr, "quench-tts: %s: %s\n", ref, error[0] ? error : "out of memory");
      free(pcm);
      goto done;
    }
    free(pcm);
    r.xvector = xvector;
  }
  uint32_t sample_rate = qt_engine_config(e)->sample_rate;
  stream_ctx sc = {.is_wav = !fmt_pcm};
  if (stream) {
    fp = out_stdout ? stdout : fopen(out, "wb");
    if (!fp) {
      fprintf(stderr, "quench-tts: cannot write %s\n", out);
      goto done;
    }
    sc.fp = fp;
    if (!fmt_pcm) {
      header_pos = ftell(fp);
      if (write_wav_header(fp, sample_rate, UINT32_MAX) || fflush(fp)) {
        fprintf(stderr, "quench-tts: cannot write %s\n", out_stdout ? "stdout" : out);
        goto done;
      }
    }
    r.on_audio = stream_audio;
    r.ctx = &sc;
  }
  qt_result res;
  if (qt_engine_synthesize(e, text, &r, &res, error, sizeof error)) {
    fprintf(stderr, "quench-tts: %s\n", error);
    goto done;
  }
  if (stream) {
    if (sc.failed) {
      fprintf(stderr, "quench-tts: audio write failed (%s): %s\n", out_stdout ? "stdout" : out,
              strerror(sc.err ? sc.err : EIO));
      qt_result_free(&res);
      goto done;
    }
    int bad = 0;
    if (!fmt_pcm && header_pos >= 0)
      bad |= patch_wav_header(fp, header_pos, (uint32_t)sc.bytes);
    bad |= fflush(fp) != 0;
    if (!out_stdout) {
      bad |= fclose(fp) != 0;
      fp = NULL;
    }
    if (bad) {
      fprintf(stderr, "quench-tts: cannot finalize %s\n", out_stdout ? "stdout" : out);
      qt_result_free(&res);
      goto done;
    }
  } else if (fmt_pcm) {
    fp = out_stdout ? stdout : fopen(out, "wb");
    int bad = !fp || write_pcm16(fp, res.pcm, res.samples) || fflush(fp);
    if (fp && !out_stdout) {
      bad |= fclose(fp) != 0;
      fp = NULL;
    }
    if (bad) {
      fprintf(stderr, "quench-tts: cannot write %s\n", out_stdout ? "stdout" : out);
      qt_result_free(&res);
      goto done;
    }
  } else {
    qa_wav *w = out_stdout ? qa_wav_stream(stdout, sample_rate, 1, QA_WAV_PCM16)
                           : qa_wav_create(out, sample_rate, 1, QA_WAV_PCM16);
    if (!w || qa_wav_write(w, res.pcm, res.samples) || qa_wav_close(w)) {
      fprintf(stderr, "quench-tts: cannot write %s\n", out_stdout ? "stdout" : out);
      qt_result_free(&res);
      goto done;
    }
  }
  double audio_s = (double)res.samples / sample_rate;
  FILE *meta = out_stdout ? stderr : stdout;
  fprintf(meta,
          "{\"audio_s\":%.3f,\"frames\":%u,\"stopped\":%s,\"text_ids\":%u,\"prompt_rows\":%u,"
          "\"prompt_s\":%.4f,\"prefill_s\":%.4f,\"first_audio_s\":%.4f,\"talker_s\":%.3f,"
          "\"total_s\":%.3f,\"frame_ms\":%.2f,\"rtf\":%.3f,\"gpu_allocated_gib\":%.2f}\n",
          audio_s, res.frames, res.stopped ? "true" : "false", res.text_ids, res.prompt_rows,
          res.prompt_s, res.prefill_s, res.first_audio_s, res.talker_s, res.total_s, res.frame_ms,
          audio_s > 0 ? res.total_s / audio_s : 0, (double)res.gpu_allocated / (1u << 30));
  if (!res.stopped)
    fprintf(stderr, "quench-tts: stopped at the %u-frame limit before the model ended the utterance\n",
            res.frames);
  qt_result_free(&res);
  rc = 0;
done:
  if (fp && !out_stdout)
    fclose(fp);
  free(xvector);
  qt_engine_close(e);
  return rc;
}
