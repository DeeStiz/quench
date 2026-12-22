// CPU-only test for build/quench_voice_lane.dylib (Supertonic TTS + Qwen3-ASR).
// Runs with zero GPU usage. Pass TTS_DIR ASR_DIR to exercise live ONNX round-trip.
#include "../src/voice_engine.h"

#include <assert.h>
#include <ctype.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int dummy_pcm_cb(const int16_t *pcm, size_t samples, uint32_t rate, void *ctx) {
  (void)pcm;
  (void)samples;
  (void)rate;
  (void)ctx;
  return 0;
}

static void write_text_file(const char *path, const char *text) {
  FILE *f = fopen(path, "w");
  assert(f);
  fputs(text, f);
  fclose(f);
}

static void write_stub_safetensors(const char *path) {
  FILE *f = fopen(path, "wb");
  assert(f);
  static const uint8_t stub[16] = {8, 0, 0, 0, 0, 0, 0, 0, '{', '}', ' ', ' ', ' ', ' ', ' ', ' '};
  assert(fwrite(stub, 1, sizeof stub, f) == sizeof stub);
  fclose(f);
}

static void write_custom_voice_fixture(const char *dir) {
  char path[512];
  mkdir(dir, 0755);
  snprintf(path, sizeof path, "%s/speech_tokenizer", dir);
  mkdir(path, 0755);
  static const char *k_cv =
      "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
      "\"tts_model_type\":\"custom_voice\",\"tts_model_size\":\"1b7\",\"im_start_token_id\":151644,"
      "\"im_end_token_id\":151645,\"assistant_token_id\":77091,\"tts_bos_token_id\":151672,"
      "\"tts_eos_token_id\":151673,\"tts_pad_token_id\":151671,"
      "\"talker_config\":{\"hidden_size\":64,\"intermediate_size\":96,\"num_hidden_layers\":2,"
      "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,\"rms_norm_eps\":1e-06,"
      "\"rope_theta\":1000000,\"vocab_size\":3072,\"text_vocab_size\":151936,\"text_hidden_size\":16,"
      "\"num_code_groups\":4,\"rope_scaling\":{\"mrope_section\":[4,2,2],\"rope_type\":\"default\"},"
      "\"codec_bos_id\":2149,\"codec_eos_token_id\":2150,\"codec_think_id\":2154,"
      "\"codec_nothink_id\":2155,\"codec_pad_id\":2148,\"codec_think_bos_id\":2156,"
      "\"codec_think_eos_id\":2157,\"codec_language_id\":{\"english\":2050,\"chinese\":2055,"
      "\"beijing_dialect\":2074},\"spk_id\":{\"ryan\":3061,\"dylan\":2878},"
      "\"spk_is_dialect\":{\"ryan\":false,\"dylan\":\"beijing_dialect\"},"
      "\"code_predictor_config\":{\"hidden_size\":32,\"intermediate_size\":48,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":16,"
      "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":2048}}}";
  static const char *k_cv_codec =
      "{\"model_type\":\"qwen3_tts_tokenizer_12hz\",\"output_sample_rate\":24000,"
      "\"decode_upsample_rate\":16,\"decoder_config\":{\"latent_dim\":32,\"codebook_dim\":16,"
      "\"codebook_size\":2048,\"decoder_dim\":64,\"hidden_size\":32,\"intermediate_size\":48,"
      "\"head_dim\":16,\"num_attention_heads\":2,\"num_hidden_layers\":1,\"num_key_value_heads\":2,"
      "\"num_quantizers\":4,\"rms_norm_eps\":1e-05,\"rope_theta\":10000,\"sliding_window\":8,"
      "\"upsample_rates\":[2,2],\"upsampling_ratios\":[2,2]}}";
  snprintf(path, sizeof path, "%s/config.json", dir);
  write_text_file(path, k_cv);
  snprintf(path, sizeof path, "%s/speech_tokenizer/config.json", dir);
  write_text_file(path, k_cv_codec);
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  write_stub_safetensors(path);
  snprintf(path, sizeof path, "%s/speech_tokenizer/model.safetensors", dir);
  write_stub_safetensors(path);
}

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
  int (*speak_lang)(qv_tts *, const char *, const char *, const char *, qv_tts_result *, char *,
                    size_t);
  int (*speak_stream)(qv_tts *, const char *, const char *, const char *, qv_tts_pcm_fn, void *,
                      qv_tts_stream_stats *, char *, size_t);
  const char *(*device)(const qv_tts *);
  const char *(*arch)(const qv_tts *);
  const char *(*variant)(const qv_tts *);
  const char *(*size)(const qv_tts *);
  uint32_t (*sample_rate)(const qv_tts *);
  uint32_t (*speaker_count)(const qv_tts *);
  const char *(*speaker_name)(const qv_tts *, uint32_t);
  uint64_t (*resident)(qv_tts *);
  uint64_t (*planned)(const qv_tts *);
  int (*unload)(qv_tts *);
  void (*close_tts)(qv_tts *);
  uint32_t (*split)(const char *, size_t, size_t *, size_t *, uint32_t);
  *(void **)&open_voice = dlsym(h, "qv_tts_open_voice");
  *(void **)&speak = dlsym(h, "qv_tts_synthesize_voice_wav");
  *(void **)&speak_lang = dlsym(h, "qv_tts_synthesize_voice_lang_wav");
  *(void **)&speak_stream = dlsym(h, "qv_tts_synthesize_stream");
  *(void **)&device = dlsym(h, "qv_tts_device");
  *(void **)&arch = dlsym(h, "qv_tts_architecture");
  *(void **)&variant = dlsym(h, "qv_tts_variant");
  *(void **)&size = dlsym(h, "qv_tts_size");
  *(void **)&sample_rate = dlsym(h, "qv_tts_sample_rate");
  *(void **)&speaker_count = dlsym(h, "qv_tts_speaker_count");
  *(void **)&speaker_name = dlsym(h, "qv_tts_speaker_name");
  *(void **)&resident = dlsym(h, "qv_tts_resident_bytes");
  *(void **)&planned = dlsym(h, "qv_tts_planned_bytes");
  *(void **)&unload = dlsym(h, "qv_tts_unload");
  *(void **)&close_tts = dlsym(h, "qv_tts_close");
  *(void **)&split = dlsym(h, "qt_lane_split");
  assert(open_voice && speak && speak_lang && speak_stream && device && arch && variant && size &&
         sample_rate && speaker_count && speaker_name && resident && planned && unload &&
         close_tts && split);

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
  assert(variant(q) && !strcmp(variant(q), "base"));
  assert(sample_rate(q) == 24000);
  assert(speaker_count(q) == 0 && speaker_name(q, 0) == NULL);
  assert(resident(q) == 0 && planned(q) > 0 && unload(q) == 0);
  qv_tts_result r = {0};
  qv_tts_stream_stats st_stats = {0};
  assert(speak(q, "Hello.", "../etc", &r, err, sizeof err) == QV_TTS_BAD_REQUEST);
  assert(speak(q, "   ", NULL, &r, err, sizeof err) == QV_TTS_BAD_REQUEST);
  assert(speak_lang(q, "Hello.", NULL, "klingon", &r, err, sizeof err) == QV_TTS_BAD_REQUEST);
  assert(speak_stream(q, "", NULL, NULL, dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(speak_stream(q, "   ", NULL, NULL, dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(speak_stream(q, "Hello.", "../etc", NULL, dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(speak_stream(q, "Hello.", NULL, "klingon", dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(speak_stream(q, "Hello.", NULL, NULL, NULL, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  char too_long[8194];
  memset(too_long, 'a', 8193);
  too_long[8193] = 0;
  assert(speak_stream(q, too_long, NULL, NULL, dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(resident(q) == 0);
  close_tts(q);

  // Synthetic CustomVoice fixture checks (no GPU).
  const char *cv_fixture = "build/qwen3_tts_custom_fixture";
  write_custom_voice_fixture(cv_fixture);
  qv_tts *cv = open_voice(cv_fixture, NULL, err, sizeof err);
  if (!cv) {
    fprintf(stderr, "qwen3 custom_voice open(NULL): %s\n", err);
    assert(0);
  }
  assert(!strcmp(device(cv), "metal") && !strcmp(arch(cv), "qwen3_tts"));
  assert(variant(cv) && !strcmp(variant(cv), "custom_voice"));
  assert(size(cv) && !strcmp(size(cv), "1b7"));
  assert(sample_rate(cv) == 24000);
  assert(speaker_count(cv) == 2 && speaker_name(cv, 2) == NULL);
  int has_ryan = 0, has_dylan = 0;
  for (uint32_t i = 0; i < speaker_count(cv); ++i) {
    const char *nm = speaker_name(cv, i);
    assert(nm);
    if (!strcmp(nm, "ryan"))
      has_ryan = 1;
    if (!strcmp(nm, "dylan"))
      has_dylan = 1;
  }
  assert(has_ryan && has_dylan);
  assert(resident(cv) == 0 && planned(cv) > 0 && unload(cv) == 0);
  err[0] = 0;
  assert(speak_lang(cv, "Hello.", "nobody", NULL, &r, err, sizeof err) == QV_TTS_BAD_REQUEST);
  assert(strstr(err, "dylan") && strstr(err, "ryan"));
  assert(speak_lang(cv, "Hello.", "ryan", "klingon", &r, err, sizeof err) == QV_TTS_BAD_REQUEST);
  assert(speak_stream(cv, "Hello.", "nobody", NULL, dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(speak_stream(cv, "Hello.", "ryan", "klingon", dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(speak_stream(cv, "", "ryan", NULL, dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(speak_stream(cv, too_long, "ryan", NULL, dummy_pcm_cb, NULL, &st_stats, err, sizeof err) ==
         QV_TTS_BAD_REQUEST);
  assert(resident(cv) == 0);
  close_tts(cv);
  // A server-wide WAV path is ignored for CustomVoice, and a speaker name is accepted.
  cv = open_voice(cv_fixture, "/some/default.wav", err, sizeof err);
  assert(cv && resident(cv) == 0);
  close_tts(cv);
  cv = open_voice(cv_fixture, "ryan", err, sizeof err);
  assert(cv && resident(cv) == 0);
  close_tts(cv);

  puts("voice_lane_test: Qwen3-TTS lane checks passed (no GPU)");
}

// Longer than the recognizer takes at once, so the lane has to cut it. One word
// from every sentence has to come back, in order. Each reading sounds a little
// different and can lose a word or two, but a lost part would cost more.
static void long_clip_check(const qv_voice_lane_api *api, qv_tts *tts, qv_asr *asr) {
  static const char *const story =
      "The harbor was quiet when Maria opened the old workshop. "
      "Dust lay on every bench, and the morning light came through one broken window. "
      "She had promised her brother that the wooden boat would float again before summer. "
      "First she swept the floor and carried the rotten planks outside. "
      "Then she drew a careful plan on the back of a letter. "
      "The baker across the street brought warm bread and asked about the color of the sails. "
      "Blue, she told him, because her grandfather had always sailed under blue. "
      "By noon the rain had started, and water dripped from the roof into a row of tin buckets. "
      "A gray cat slept beside the stove and ignored the noise. "
      "Maria measured each board twice and cut it once, just as she had been taught. "
      "In the evening her brother arrived with a lantern and a box of copper nails. "
      "They worked without talking until the church bell rang at midnight. "
      "A week later the hull was tight, and the whole street came to watch the launch. "
      "The boat slid down the stones, rocked once, and settled gently on the water. "
      "Nobody cheered at first, because everyone was holding their breath. "
      "Then the baker laughed, the bell rang again, and the little blue sail filled with wind.";
  static const char *const words[] = {
      "harbor",  "dust",  "promised", "planks",  "letter",   "bread",  "grandfather", "buckets",
      "stove",   "twice", "lantern",  "midnight", "launch",  "settled", "breath",     "wind"};
  char err[256] = {0};
  qv_tts_result speech = {0};
  qv_asr_result heard = {0};
  if (api->tts_synthesize_wav(tts, story, &speech, err, sizeof err) ||
      api->asr_transcribe_wav(asr, speech.wav_data, speech.wav_len, &heard, err, sizeof err)) {
    fprintf(stderr, "long clip failed: %s\n", err);
    exit(1);
  }
  printf("voice_lane_test: %.2fs clip -> ASR in %.2fs: \"%s\"\n", heard.audio_s, heard.total_s,
         heard.text);
  assert(heard.audio_s > 30);
  char low[8192];
  lower_str(heard.text, low, sizeof low);
  const char *at = low;
  int missed = 0;
  for (size_t i = 0; i < sizeof words / sizeof *words; i++) {
    const char *found = strstr(at, words[i]);
    if (found)
      at = found;
    else
      fprintf(stderr, "missing or out of order: %s\n", words[i]), missed++;
  }
  assert(missed <= 2);
  api->asr_result_free(&heard);
  api->tts_result_free(&speech);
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
    const char *phrase = "Hello — Quench voice lane is running live on CPU.";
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
    long_clip_check(&api, tts, asr);
    api.asr_close(asr);
    api.tts_close(tts);
  } else {
    puts("voice_lane_test: dylib ABI and invalid-path checks passed");
  }
  qwen3_tts_checks(h);
  dlclose(h);
  return 0;
}
