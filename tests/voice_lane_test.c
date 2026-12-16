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
  dlclose(h);
  return 0;
}
