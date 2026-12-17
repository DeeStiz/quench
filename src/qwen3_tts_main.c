// quench-tts: Qwen3-TTS text to a WAV file (docs/qwen3-tts.md).
#include "audio_io.h"
#include "qwen3_tts_cpu.h"
#include "qwen3_tts_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int usage(void) {
  fprintf(stderr,
          "usage: quench-tts MODEL --text TEXT --out OUT.wav [--ref VOICE.wav] [--speaker NAME]\n"
          "                  [--language NAME|auto] [--seed N] [--greedy] [--temperature T]\n"
          "                  [--top-k K] [--max-frames N]\n"
          "Base checkpoints need --ref (a clip of the voice, 3-20 s); CustomVoice ones --speaker.\n"
          "Prints one JSON line of timings to stdout.\n");
  return 2;
}

int main(int argc, char **argv) {
  if (argc < 2)
    return usage();
  const char *model = argv[1], *text = NULL, *out = NULL, *ref = NULL, *speaker = NULL,
             *language = "auto";
  int greedy = 0, have_seed = 0, have_t = 0, have_k = 0;
  unsigned long long seed = 0;
  double temperature = 0;
  unsigned long top_k = 0, max_frames = 0;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--greedy")) {
      greedy = 1;
      continue;
    }
    if (!v)
      return usage();
    ++i;
    if (!strcmp(a, "--text"))
      text = v;
    else if (!strcmp(a, "--out"))
      out = v;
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
  if (!text || !out || max_frames > QT_MAX_FRAMES)
    return usage();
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
  qt_result res;
  if (qt_engine_synthesize(e, text, &r, &res, error, sizeof error)) {
    fprintf(stderr, "quench-tts: %s\n", error);
    goto done;
  }
  qa_wav *w = qa_wav_create(out, qt_engine_config(e)->sample_rate, 1, QA_WAV_PCM16);
  if (!w || qa_wav_write(w, res.pcm, res.samples) || qa_wav_close(w)) {
    fprintf(stderr, "quench-tts: cannot write %s\n", out);
    qt_result_free(&res);
    goto done;
  }
  double audio_s = (double)res.samples / qt_engine_config(e)->sample_rate;
  printf("{\"audio_s\":%.3f,\"frames\":%u,\"stopped\":%s,\"text_ids\":%u,\"prompt_rows\":%u,"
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
  free(xvector);
  qt_engine_close(e);
  return rc;
}
