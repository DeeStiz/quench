// The server's transcription path with a stand-in recognizer, so it needs no
// model: long recordings are cut, transcribed in parts and joined.
#include "../src/voice_engine.c"

#include <assert.h>

// The recognizer gives these replies in turn. "" is a part without speech and
// NULL a failure. Like the real one it refuses more than 30 s.
static const char *const *replies;
static int calls, heard;

qwen_asr *qwen_asr_open(const char *) { return (qwen_asr *)&calls; }
void qwen_asr_close(qwen_asr *) {}
int qwen_asr_transcribe(qwen_asr *, const float *, int count, char *text,
                        size_t size, _Atomic bool *) {
  const char *reply = replies[calls++];
  heard += count;
  if (!reply || count > 30 * 16000)
    return -1;
  snprintf(text, size, "%s", reply);
  return !*reply;
}

// The lane also speaks, which is not under test.
fish_voice *fish_voice_open(const char *, int) { return NULL; }
void fish_voice_close(fish_voice *) {}
float *fish_voice_render(fish_voice *, const char *, size_t *, fish_cancel, void *) {
  return NULL;
}
int qt_is_checkpoint(const char *) { return 0; }
const char *qt_variant_name(qt_variant) { return ""; }
qt_lane *qt_lane_open(const char *, const char *, char *, size_t) { return NULL; }
void qt_lane_close(qt_lane *) {}
const qt_config *qt_lane_config(const qt_lane *) { return NULL; }
uint64_t qt_lane_planned_bytes(const qt_lane *) { return 0; }
uint64_t qt_lane_resident_bytes(qt_lane *) { return 0; }
int qt_lane_unload(qt_lane *) { return 0; }
int qt_lane_synthesize_ex(qt_lane *, const char *, const char *, const char *,
                          float **, size_t *, uint32_t *, char *, size_t) {
  return -1;
}
int qt_lane_synthesize_stream(qt_lane *, const char *, const char *, const char *,
                              qt_lane_audio_fn, void *, qt_lane_stats *, char *,
                              size_t) {
  return -1;
}

// Transcribes a recording with the scripted replies. The text or error has to
// be want, after as many calls as given.
static void check(int seconds, const char *const *script, int want_calls,
                  const char *want) {
  char error[256] = {0};
  qv_asr *asr = qv_asr_open("model", error, sizeof error);
  size_t samples = (size_t)seconds * 16000, size = 0;
  float *pcm = malloc(samples * sizeof *pcm);
  uint8_t *wav = NULL;
  assert(asr && pcm);
  for (size_t i = 0; i < samples; i++)
    pcm[i] = .1f;
  assert(!encode_wav_pcm16(pcm, samples, 16000, &wav, &size));
  replies = script;
  calls = heard = 0;
  qv_asr_result out;
  int rc = qv_asr_transcribe_wav(asr, wav, size, &out, error, sizeof error);
  const char *got = rc ? error : out.text;
  if (strcmp(got, want) || calls != want_calls)
    fprintf(stderr, "%d s: %d calls, \"%s\"\n", seconds, calls, got);
  assert(!strcmp(got, want) && calls == want_calls);
  assert(rc ? !out.text : heard == seconds * 16000);
  qv_asr_result_free(&out);
  qv_asr_close(asr);
  free(wav);
  free(pcm);
}

int main(void) {
  check(10, (const char *const[]){" It was quiet. "}, 1, "It was quiet.");

  // Every part of a longer recording is heard, in order. Parts without words
  // leave no gap in the text.
  check(100, (const char *const[]){"It was quiet.", "", " ", " Then it rained.\n"}, 4,
        "It was quiet. Then it rained.");
  check(120, (const char *const[]){"One", "two", "three", "four", "five"}, 5,
        "One two three four five");

  // Half a transcript is not an answer.
  check(100, (const char *const[]){"It was quiet.", NULL}, 2,
        "Qwen3-ASR transcription failed");
  check(40, (const char *const[]){"", ""}, 2, "no speech found in the audio");
  check(121, NULL, 0, "audio exceeds 120 s limit (121.0 s)");

  puts("voice_asr_test: ok");
  return 0;
}
