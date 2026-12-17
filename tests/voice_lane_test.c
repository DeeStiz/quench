// CPU-only test for build/quench_voice_lane.dylib (Supertonic TTS + Qwen3-ASR).
// Runs with zero GPU usage. Pass TTS_DIR ASR_DIR to exercise live ONNX round-trip.
#include "../src/voice_engine.h"

#include <assert.h>
#include <ctype.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void lower_str(const char *s, char *out, size_t cap) {
  size_t n = 0;
  for (; *s && n + 1 < cap; ++s)
    out[n++] = (char)tolower((unsigned char)*s);
  out[n] = 0;
}

// Qwen3-TTS through the lane without a GPU: open on the synthetic checkpoint
// that build/qwen3_tts_config_test writes, voice checks, sentence splitting.
static void write_tone(const char *path, double seconds) {
  FILE *f = fopen(path, "wb");
  assert(f);
  uint32_t n = (uint32_t)(16000 * seconds), bytes = n * 2;
  uint8_t h[44] = "RIFF____WAVEfmt ";
  uint32_t v32[] = {36 + bytes};
  memcpy(h + 4, v32, 4);
  uint32_t fmt_len = 16, rate = 16000, byte_rate = 32000;
  uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
  memcpy(h + 16, &fmt_len, 4), memcpy(h + 20, &pcm, 2), memcpy(h + 22, &ch, 2);
  memcpy(h + 24, &rate, 4), memcpy(h + 28, &byte_rate, 4), memcpy(h + 32, &align, 2);
  memcpy(h + 34, &bits, 2), memcpy(h + 36, "data", 4), memcpy(h + 40, &bytes, 4);
  fwrite(h, 1, 44, f);
  for (uint32_t i = 0; i < n; ++i) {
    int16_t s = (int16_t)(8000 * ((i / 40) % 2 ? 1 : -1));
    fwrite(&s, 2, 1, f);
  }
  fclose(f);
}

static void qwen3_tts_checks(void *h) {
  const char *fixture = "build/qwen3_tts_fixture";
  qv_tts *(*open_voice)(const char *, const char *, char *, size_t);
  int (*speak)(qv_tts *, const char *, const char *, qv_tts_result *, char *, size_t);
  const char *(*device)(const qv_tts *);
  const char *(*arch)(const qv_tts *);
  uint64_t (*resident)(qv_tts *);
  uint64_t (*planned)(const qv_tts *);
  int (*unload)(qv_tts *);
  void (*close_tts)(qv_tts *);
  uint32_t (*split)(const char *, size_t, size_t *, size_t *, uint32_t);
  *(void **)&open_voice = dlsym(h, "qv_tts_open_voice");
  *(void **)&speak = dlsym(h, "qv_tts_synthesize_voice_wav");
  *(void **)&device = dlsym(h, "qv_tts_device");
  *(void **)&arch = dlsym(h, "qv_tts_architecture");
  *(void **)&resident = dlsym(h, "qv_tts_resident_bytes");
  *(void **)&planned = dlsym(h, "qv_tts_planned_bytes");
  *(void **)&unload = dlsym(h, "qv_tts_unload");
  *(void **)&close_tts = dlsym(h, "qv_tts_close");
  *(void **)&split = dlsym(h, "qt_lane_split");
  assert(open_voice && speak && device && arch && resident && planned && unload && split);

  size_t st[8], ln[8];
  const char *t = "One. Two!  Three? Four";
  assert(split(t, 400, st, ln, 8) == 1 && ln[0] == strlen(t));
  assert(split(t, 6, st, ln, 8) == 4);
  assert(!strncmp(t + st[0], "One.", ln[0]) && ln[0] == 4);
  assert(!strncmp(t + st[1], "Two!", ln[1]) && ln[1] == 4);
  assert(!strncmp(t + st[3], "Four", ln[3]) && ln[3] == 4);
  assert(split("aaaa bbbb cccc", 9, st, ln, 8) == 2 && ln[0] == 9 && ln[1] == 4);
  assert(split("   \n ", 9, st, ln, 8) == 0);
  // Multibyte text with no spaces splits on character boundaries.
  const char *cjk = "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C";
  assert(split(cjk, 7, st, ln, 8) == 2 && ln[0] == 6 && ln[1] == 6);
  assert(split("\xE4\xBD\xA0\xE5\xA5\xBD\xE3\x80\x82\xE4\xB8\x96", 10, st, ln, 8) == 2 && ln[0] == 9);

  FILE *probe = fopen("build/qwen3_tts_fixture/config.json", "r");
  if (!probe) {
    puts("voice_lane_test: no build/qwen3_tts_fixture; Qwen3-TTS lane checks skipped");
    return;
  }
  fclose(probe);
  char err[512] = {0};
  assert(!open_voice(fixture, NULL, err, sizeof err) && strstr(err, "--tts-voice"));
  assert(!open_voice(fixture, "build/qwen3_tts_fixture/missing.wav", err, sizeof err));
  write_tone("build/qwen3_tts_fixture/voices_default.wav", 1.0);
  qv_tts *q = open_voice(fixture, "build/qwen3_tts_fixture/voices_default.wav", err, sizeof err);
  if (!q) {
    fprintf(stderr, "qwen3 open: %s\n", err);
    assert(0);
  }
  assert(!strcmp(device(q), "metal") && !strcmp(arch(q), "qwen3_tts"));
  assert(resident(q) == 0 && planned(q) > 0 && unload(q) == 0);
  qv_tts_result r = {0};
  assert(speak(q, "Hello.", "../etc", &r, err, sizeof err) == QV_TTS_BAD_REQUEST);
  assert(speak(q, "   ", NULL, &r, err, sizeof err) == QV_TTS_BAD_REQUEST);
  assert(resident(q) == 0);
  close_tts(q);
  puts("voice_lane_test: Qwen3-TTS lane checks passed (no GPU)");
}

int main(int argc, char **argv) {
  void *h = dlopen("build/quench_voice_lane.dylib", RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }
  qv_voice_lane_api api = {0};
  *(void **)&api.tts_open = dlsym(h, "qv_tts_open");
  *(void **)&api.tts_close = dlsym(h, "qv_tts_close");
  *(void **)&api.tts_synthesize_wav = dlsym(h, "qv_tts_synthesize_wav");
  *(void **)&api.tts_result_free = dlsym(h, "qv_tts_result_free");
  *(void **)&api.asr_open = dlsym(h, "qv_asr_open");
  *(void **)&api.asr_close = dlsym(h, "qv_asr_close");
  *(void **)&api.asr_transcribe_wav = dlsym(h, "qv_asr_transcribe_wav");
  *(void **)&api.asr_result_free = dlsym(h, "qv_asr_result_free");
  assert(api.tts_open && api.tts_close && api.tts_synthesize_wav &&
         api.tts_result_free && api.asr_open && api.asr_close &&
         api.asr_transcribe_wav && api.asr_result_free);

  char err[256] = {0};
  assert(api.tts_open("/nonexistent/tts", err, sizeof err) == NULL);
  assert(api.asr_open("/nonexistent/asr", err, sizeof err) == NULL);

  if (argc >= 3) {
    qv_tts *tts = api.tts_open(argv[1], err, sizeof err);
    if (!tts) {
      fprintf(stderr, "tts_open failed: %s\n", err);
      return 1;
    }
    qv_asr *asr = api.asr_open(argv[2], err, sizeof err);
    if (!asr) {
      fprintf(stderr, "asr_open failed: %s\n", err);
      api.tts_close(tts);
      return 1;
    }

    // Exercise smart quotes + multi-sentence chunking + 44.1kHz -> 16kHz ASR.
    const char *phrase = "Hello there — Quench voice lane is running live on CPU.";
    qv_tts_result tres = {0};
    if (api.tts_synthesize_wav(tts, phrase, &tres, err, sizeof err)) {
      fprintf(stderr, "tts failed: %s\n", err);
      return 1;
    }
    assert(tres.wav_data && tres.wav_len > 44);
    assert(memcmp(tres.wav_data, "RIFF", 4) == 0);
    assert(memcmp(tres.wav_data + 8, "WAVE", 4) == 0);
    assert(tres.sample_rate == 44100);
    assert(tres.duration_s > 0.5);

    // Invalid WAV rejected cleanly.
    qv_asr_result bad = {0};
    const uint8_t junk[16] = "not a wav file!";
    assert(api.asr_transcribe_wav(asr, junk, sizeof junk, &bad, err, sizeof err) != 0);

    // Round-trip: 44.1 kHz TTS WAV -> 16 kHz ASR transcription.
    qv_asr_result ares = {0};
    if (api.asr_transcribe_wav(asr, tres.wav_data, tres.wav_len, &ares, err,
                               sizeof err)) {
      fprintf(stderr, "asr failed: %s\n", err);
      return 1;
    }
    assert(ares.text && ares.text[0]);
    char low[512];
    lower_str(ares.text, low, sizeof low);
    printf("voice_lane_test: TTS %.2fs audio in %.2fs (%zu bytes) -> ASR in %.2fs: \"%s\"\n",
           tres.duration_s, tres.total_s, tres.wav_len, ares.total_s, ares.text);
    assert(strstr(low, "hello") != NULL || strstr(low, "voice") != NULL ||
           strstr(low, "cpu") != NULL);

    api.asr_result_free(&ares);
    api.tts_result_free(&tres);
    api.asr_close(asr);
    api.tts_close(tts);
  } else {
    puts("voice_lane_test: dylib ABI and invalid-path checks passed");
  }
  qwen3_tts_checks(h);
  dlclose(h);
  return 0;
}
