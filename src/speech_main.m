#include "audio_io.h"
#include "docs_url.h"
#include "fish.h"
#include "fish_voice.h"
#include "pcm_input.h"
#include "qwen_asr.h"
#import "speech_chat.h"
#import "speech_live.h"
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void usage_to(FILE *out) {
  fprintf(
      out,
      "usage: quench-speech --listen [--headphones] [--think | --no-think]\n"
      "       quench-speech (--qwen | --model ID | --gemma | --fish DIR) "
      "INPUT.wav "
      "OUTPUT.wav [PROMPT]\n"
      "       quench-speech --encoder DIR INPUT.wav\n"
      "       quench-speech --check DIR\n"
      "       quench-speech --transcribe ASR_DIR INPUT.wav\n");
  fprintf(out, "       quench-speech (--qwen | --model ID | --gemma | "
                  "--fish DIR) [--metal] [--s2 "
                  "DIR | --fast-voice DIR | --system] --listen [--headphones]\n"
                  "       Chat options: --asr DIR, --think, --no-think. Gemma: "
                  "--smart or --direct.\n"
                  "       File mode accepts --metal, --s2 DIR, --fast-voice "
                  "DIR or --system "
                  "before INPUT.wav. Use --text-only to omit OUTPUT.wav.\n"
                  "       quench-speech --mic-check [--headphones]\n");
}

static int usage(void) {
  usage_to(stderr);
  return 2;
}

static int cancelled(void *ctx) { return ctx && *(_Atomic bool *)ctx; }

static NSDictionary *question(NSData *wav, NSString *prompt) {
  NSDictionary *audio = @{
    @"type" : @"input_audio",
    @"input_audio" :
        @{@"format" : @"wav", @"data" : [wav base64EncodedStringWithOptions:0]}
  };
  return @{
    @"role" : @"user",
    @"content" : @[ @{@"type" : @"text", @"text" : prompt}, audio ]
  };
}
// Buffer a bounded utterance before creating the destination. System voices
// can deliver many buffers. A zero-frame buffer marks the end.
static NSData *system_voice(NSString *text, unsigned *hz,
                            _Atomic bool *cancel) {
  AVSpeechSynthesizer *synth = [[AVSpeechSynthesizer alloc] init];
  AVSpeechUtterance *u = [[AVSpeechUtterance alloc] initWithString:text];
  // Prefer an installed high quality voice in the system voice's locale.
  AVSpeechSynthesisVoice *best = [AVSpeechSynthesisVoice voiceWithLanguage:nil];
  for (AVSpeechSynthesisVoice *voice in AVSpeechSynthesisVoice.speechVoices)
    if ([voice.language isEqual:best.language] && voice.quality > best.quality)
      best = voice;
  u.voice = best;
  u.rate = AVSpeechUtteranceDefaultSpeechRate * .95f;
  NSMutableData *samples = [NSMutableData data];
  __block BOOL done = NO, failed = NO;
  __block uint32_t rate = 0;
  [synth writeUtterance:u
       toBufferCallback:^(AVAudioBuffer *buffer) {
         @synchronized(samples) {
           if (done)
             return;
           if (![buffer isKindOfClass:[AVAudioPCMBuffer class]]) {
             failed = done = YES;
             return;
           }
           AVAudioPCMBuffer *b = (AVAudioPCMBuffer *)buffer;
           if (!b.frameLength) {
             done = YES;
             return;
           }
           double hz = b.format.sampleRate;
           if (!(hz >= 8000 && hz <= 96000) || (rate && hz != rate) ||
               b.format.channelCount != 1 ||
               samples.length + b.frameLength * sizeof(float) >
                   64 * 1024 * 1024) {
             failed = done = YES;
             return;
           }
           rate = (uint32_t)hz;
           if (b.floatChannelData) {
             [samples appendBytes:b.floatChannelData[0]
                           length:b.frameLength * sizeof(float)];
           } else if (b.int16ChannelData) {
             const int16_t *pcm = b.int16ChannelData[0];
             size_t start = samples.length;
             [samples increaseLengthBy:b.frameLength * sizeof(float)];
             float *out = (float *)((char *)samples.mutableBytes + start);
             for (unsigned i = 0; i < b.frameLength; i++)
               out[i] = pcm[i] / 32768.f;
           } else
             failed = done = YES;
         }
       }];
  double until = NSProcessInfo.processInfo.systemUptime + 90;
  while (!cancelled(cancel) && NSProcessInfo.processInfo.systemUptime < until) {
    @synchronized(samples) {
      if (done)
        break;
    }
    [NSRunLoop.currentRunLoop
        runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.02]];
  }
  @synchronized(samples) {
    if (!done || failed || !samples.length || cancelled(cancel)) {
      done = YES;
      return nil;
    }
  }
  *hz = rate;
  return samples;
}

static BOOL save(NSData *samples, unsigned rate, const char *path) {
  int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
  FILE *fp = fd < 0 ? NULL : fdopen(fd, "wb");
  if (!fp) {
    perror(path);
    if (fd >= 0) {
      close(fd);
      remove(path);
    }
    return NO;
  }
  qa_wav *wav = qa_wav_stream(fp, rate, 1, QA_WAV_PCM16);
  int bad =
      !wav || qa_wav_write(wav, samples.bytes, samples.length / sizeof(float));
  if (wav)
    bad |= qa_wav_close(wav);
  bad |= fclose(fp);
  if (bad)
    remove(path);
  return !bad;
}

// Apple Silicon uses little endian PCM. Only Gemma needs a WAV envelope.
static NSData *wav_data(NSData *pcm) {
  // A little context at each boundary helps Gemma recognize clipped speech.
  unsigned frames = (unsigned)(pcm.length / sizeof(float));
  unsigned pad = MIN(3200u, (30u * 16000u - frames) / 2);
  unsigned count = frames + 2 * pad;
  unsigned header[11] = {0x46464952, 36 + count * 2, 0x45564157, 0x20746d66,
                         16,         0x10001,        16000,      32000,
                         0x100002,   0x61746164,     count * 2};
  NSMutableData *data = [NSMutableData dataWithBytes:header length:44];
  [data increaseLengthBy:count * 2];
  int16_t *out = (int16_t *)((char *)data.mutableBytes + 44);
  const float *in = pcm.bytes;
  for (unsigned i = 0; i < frames; i++)
    out[i + pad] = lrintf(fmaxf(-32768, fminf(32767, in[i] * 32768)));
  return data;
}

static NSString *think(fish_model *m, void *gpu, NSData *input,
                       NSString *prompt, BOOL encoder, NSData *previous,
                       NSString *last, NSData **features,
                       _Atomic bool *cancel) {
  char error[512] = {0}, reply[32768];
  int count = (int)(input.length / sizeof(float));
  NSMutableData *storage = [NSMutableData
      dataWithLength:((count + 15999) / 16000) * 13 * FISH_D * sizeof(float)];
  float *out = storage.mutableBytes;
  int n = fish_encode(m, input.bytes, count, out);
  if (n <= 0 || cancelled(cancel))
    return nil;
  if (encoder) {
    double energy = 0;
    for (int i = 0; i < n * FISH_D; i++)
      energy += (double)out[i] * out[i];
    if (!(energy > 0))
      return nil;
    return [NSString stringWithFormat:@"%d x %d, RMS %.7f", n, FISH_D,
                                      sqrt(energy / (n * FISH_D))];
  }
  fish_options opt = {.gpu = gpu,
                      .cancel = cancel,
                      .previous = previous.bytes,
                      .rows = (int)(previous.length / (FISH_D * sizeof(float))),
                      .prompt = prompt.UTF8String,
                      .answer = last.UTF8String};
  if (fish_reply(&opt, m, out, n, prompt.UTF8String, reply, sizeof reply, error,
                 sizeof error)) {
    if (!cancelled(cancel))
      fprintf(stderr, "%s\n", error);
    return nil;
  }
  *features = storage;
  return [NSString stringWithUTF8String:reply];
}

static NSData *read_input(const char *path) {
  int fd = open(path, O_RDONLY | O_NONBLOCK);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      st.st_size > 16 * 1024 * 1024) {
    if (fd >= 0)
      close(fd);
    fprintf(stderr, "cannot read input WAV (16 MiB limit)\n");
    return nil;
  }
  NSMutableData *data = [NSMutableData dataWithLength:st.st_size];
  size_t got = 0;
  while (got < data.length) {
    ssize_t n = read(fd, (char *)data.mutableBytes + got, data.length - got);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      break;
    got += n;
  }
  close(fd);
  float *pcm = NULL;
  int count = got == data.length ? qa_pcm16_input(data.bytes, got, &pcm) : -1;
  if (count <= 0) {
    fprintf(stderr,
            "expected 8–96 kHz mono or stereo PCM16 WAV, up to 30 seconds\n");
    return nil;
  }

  return [NSData dataWithBytesNoCopy:pcm
                              length:count * sizeof(float)
                        freeWhenDone:YES];
}
static NSString *transcribe(qwen_asr *asr, NSData *pcm, _Atomic bool *cancel) {
  char text[8192];
  if (qwen_asr_transcribe(asr, pcm.bytes, (int)(pcm.length / sizeof(float)),
                          text, sizeof text, cancel))
    return nil;
  return [[NSString stringWithUTF8String:text]
      stringByTrimmingCharactersInSet:NSCharacterSet
                                          .whitespaceAndNewlineCharacterSet];
}

static int run(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    usage_to(stdout);
    return 0;
  }
  if (argc < 2)
    return usage();
  if (!strcmp(argv[1], "--transcribe")) {
    if (argc != 4)
      return usage();
    NSData *input = read_input(argv[3]);
    if (!input)
      return 1;
    qwen_asr *asr = qwen_asr_open(argv[2]);
    NSString *heard = transcribe(asr, input, NULL);
    qwen_asr_close(asr);
    if (!heard.length) {
      fprintf(stderr, "Qwen3-ASR could not transcribe this recording. Check "
                      "the model and ONNX Runtime support.\n");
      return 1;
    }
    puts(heard.UTF8String);
    return 0;
  }
  if (!strcmp(argv[1], "--mic-check")) {
    if (argc == 2)
      return speech_live(nil, NO);
    if (argc == 3 && !strcmp(argv[2], "--headphones"))
      return speech_live(nil, YES);
    return usage();
  }
  BOOL named = !strcmp(argv[1], "--model");
  if (named && (argc < 3 || !argv[2][0] || !strncmp(argv[2], "--", 2)))
    return usage();
  BOOL simple = !strcmp(argv[1], "--listen");
  BOOL gemma = !strcmp(argv[1], "--gemma");
  BOOL local = gemma || simple || named || !strcmp(argv[1], "--qwen"),
       encoder = !strcmp(argv[1], "--encoder"),
       check = !strcmp(argv[1], "--check");
  if (!local && (!encoder && !check && strcmp(argv[1], "--fish")))
    return usage();
  if (!local && argc < 3)
    return usage();
  NSString *model = named   ? [NSString stringWithUTF8String:argv[2]]
                    : gemma ? SPEECH_GEMMA
                            : SPEECH_QWEN;
  if (local && (!model.length || model.length > 256))
    return usage();
  int i = simple ? 1 : (local && !named ? 2 : 3);
  BOOL direct = NO, smart = NO, enable = NO, disable = NO;
  const char *asrDir = NULL;
  BOOL live = NO, metal = NO, headphones = NO, textOnly = encoder || check,
       system = NO;
  const char *s2 = NULL, *quick = NULL;
  while (!encoder && !check && i < argc && !strncmp(argv[i], "--", 2)) {
    const char *flag = argv[i++];
    if (!strcmp(flag, "--listen"))
      live = YES;
    else if (!strcmp(flag, "--direct"))
      direct = YES;
    else if (!strcmp(flag, "--smart"))
      smart = YES;
    else if (!strcmp(flag, "--think"))
      enable = YES;
    else if (!strcmp(flag, "--no-think"))
      disable = YES;
    else if (!strcmp(flag, "--asr") && i < argc)
      asrDir = argv[i++];
    else if (!strcmp(flag, "--headphones"))
      headphones = YES;
    else if (!strcmp(flag, "--text-only"))
      textOnly = YES;
    else if (!strcmp(flag, "--metal"))
      metal = YES;
    else if (!strcmp(flag, "--system"))
      system = YES;
    else if (!strcmp(flag, "--fast-voice") && i < argc)
      quick = argv[i++];
    else if (!strcmp(flag, "--s2") && i < argc)
      s2 = argv[i++];
    else
      return usage();
  }
  if ((!local && (direct || smart || enable || disable || asrDir)) ||
      (direct && (!gemma || smart || asrDir || enable || disable)) ||
      (enable && disable))
    return usage();
  BOOL conversation = local && !direct &&
                      (!gemma || live || smart || asrDir || enable || disable);
  BOOL thinking = enable || (!disable && [model isEqual:SPEECH_QWEN]);
  if (quick && (s2 || system || textOnly))
    return usage();
  if ((metal && local) || (headphones && !live) || (live && textOnly) ||
      (s2 && system) || (textOnly && (s2 || system)))
    return usage();
  int files = live || check ? 0 : textOnly ? 1 : 2;
  if (argc < i + files || argc > i + files + (!encoder && !check))
    return usage();
  NSString *prompt =
      argc > i + files ? [NSString stringWithUTF8String:argv[i + files]]
      : local ? @"Listen to the question. Give a brief spoken answer in plain "
                @"English. Spell out numbers."
              : @"Respond to the speaker in one short, natural sentence.";
  if (!prompt.length || strlen(prompt.UTF8String) > 4096)
    return usage();
  const char *dest = files == 2 ? argv[i + 1] : NULL;
  struct stat st;
  if (dest && (!lstat(dest, &st) || errno != ENOENT)) {
    fprintf(stderr, "supply a fresh output path\n");
    return 1;
  }
  if (metal &&
      [NSFileManager.defaultManager
          fileExistsAtPath:[NSHomeDirectory()
                               stringByAppendingPathComponent:
                                   @".config/build-router/quench"]] &&
      (!getenv("QUENCH_SLOT") || strcmp(getenv("QUENCH_SLOT"), "exclusive"))) {
    fprintf(stderr,
            "Use quench-build gpu in an exclusive window for --metal\n");
    return 1;
  }
  NSData *input = files ? read_input(argv[i]) : nil;
  if (files && !input)
    return 1;
  if (local && !speech_registered(model)) {
    fprintf(stderr, "Check the local server and /v1/models for %s\n",
            model.UTF8String);
    return 1;
  }
  char err[512] = {0};
  fish_model fish = {0};
  fish_model *m = &fish;
  if (!local && fish_open(m, argv[2], encoder, err, sizeof err)) {
    fprintf(stderr, "%s\n", err);
    return 1;
  }
  if (check) {
    puts("Fish checkpoint and tokenizer ready");
    fish_close(m);
    return 0;
  }
  void *gpu = metal ? fish_gpu_open(m) : NULL;
  if (metal && !gpu) {
    fish_close(m);
    return 1;
  }
  BOOL automatic = !quick && !s2 && !system && !textOnly;
  NSString *defaultDir = [NSHomeDirectory()
      stringByAppendingPathComponent:@"models/supertonic-2-quench"];
  if (automatic &&
      [NSFileManager.defaultManager
          fileExistsAtPath:[defaultDir
                               stringByAppendingPathComponent:@"vocoder.onnx"]])
    quick = defaultDir.fileSystemRepresentation;
  fish_voice *voice =
      s2 || quick ? fish_voice_open(s2 ? s2 : quick, quick != NULL) : NULL;
  if (automatic && !voice)
    quick = NULL;
  if ((quick || s2) && !voice) {
    fish_gpu_close(gpu);
    fish_close(m);
    return 1;
  }
  qwen_asr *asr = NULL;
  if (conversation) {
    NSString *dir = [NSHomeDirectory()
        stringByAppendingPathComponent:@"models/qwen3-asr-0.6b-onnx-int4"];
    asr = qwen_asr_open(asrDir ? asrDir : dir.fileSystemRepresentation);
    if (!asr) {
      if (gemma && !smart && !asrDir && !enable && !disable) {
        fprintf(stderr, "Qwen3-ASR unavailable. Using direct Gemma audio.\n");
        conversation = NO;
      } else {
        fprintf(stderr,
                "Install ONNX Runtime and prepare Qwen3-ASR with "
                "tools/fish_voice_pack.py --asr (see " QD_DOCS "speech.md).\n");
        fish_voice_close(voice);
        return 1;
      }
    }
  }
  SpeechConversation *dialog =
      conversation ? [[SpeechConversation alloc]
                         initWithInstruction:argc > i + files ? prompt : nil]
                   : nil;
  if (conversation)
    fprintf(stderr, "Qwen3-ASR -> %s (thinking %s)\n", model.UTF8String,
            thinking ? "on" : "off");
  __block NSData *prior = nil;
  __block NSString *last = nil;
  speech_handler respond = ^NSData *(NSData *pcm, unsigned *rate,
                                     _Atomic bool *cancel) {
    NSString *answer = nil;
    NSData *current = nil;
    NSString *heard = nil;
    if (conversation) {
      heard = transcribe(asr, pcm, cancel);
      if (cancelled(cancel))
        return nil;
      if (!heard.length || [heard containsString:@"<|"] ||
          [heard rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet]
                  .location != NSNotFound) {
        fprintf(stderr, "No clear transcript. Please repeat that.\n");
        return nil;
      }
      fprintf(stderr, "Heard: %s\n", heard.UTF8String);
      answer = speech_chat(model, [dialog messagesFor:heard], thinking, cancel);
    } else if (local) {
      current = wav_data(pcm);
      NSMutableArray *messages = [NSMutableArray array];
      if (prior) {
        [messages addObject:question(prior, prompt)];
        [messages addObject:@{@"role" : @"assistant", @"content" : last}];
      }
      [messages addObject:question(current, prompt)];
      answer = speech_chat(model, messages, NO, cancel);
    } else
      answer =
          think(m, gpu, pcm, prompt, encoder, prior, last, &current, cancel);
    if (cancelled(cancel))
      return nil;
    answer = [answer
        stringByTrimmingCharactersInSet:NSCharacterSet
                                            .whitespaceAndNewlineCharacterSet];
    if (!answer.length || answer.length > 8192 ||
        [answer containsString:@"<think"] ||
        [answer containsString:@"</think"] ||
        [answer containsString:@"<tool"] || [answer containsString:@"<|"]) {
      fprintf(stderr, "no complete speakable reply\n");
      return nil;
    }
    answer = [answer stringByReplacingOccurrencesOfString:@"**" withString:@""];
    if (!answer.length)
      return nil;
    puts(answer.UTF8String);

    fflush(stdout);
    if (textOnly)
      return [NSData data];
    NSData *spoken = nil;
    if (voice) {
      size_t length = 0;
      NSString *line = answer;
      if (quick) {
        line = [line stringByReplacingOccurrencesOfString:@"’" withString:@"'"];
        line = [line stringByReplacingOccurrencesOfString:@"—"
                                               withString:@", "];
        line = [line
            stringByReplacingOccurrencesOfString:@"\\s+"
                                      withString:@" "
                                         options:NSRegularExpressionSearch
                                           range:NSMakeRange(0, line.length)];
        if (![[NSCharacterSet characterSetWithCharactersInString:@".?!"]
                characterIsMember:[line characterAtIndex:line.length - 1]])
          line = [line stringByAppendingString:@"."];
      }
      float *audio =
          fish_voice_render(voice, line.UTF8String, &length, cancelled, cancel);
      if (audio)
        spoken = [NSData dataWithBytesNoCopy:audio
                                      length:length * sizeof(float)
                                freeWhenDone:YES];
      *rate = 44100;
      if (!spoken && quick && !cancelled(cancel)) {
        fprintf(stderr, "English voice unavailable for this reply, using the "
                        "system voice\n");
        spoken = system_voice(answer, rate, cancel);
      }
    } else
      spoken = system_voice(answer, rate, cancel);
    if (spoken && !cancelled(cancel)) {
      if (dialog)
        [dialog remember:heard answer:answer];
      else {
        prior = current;
        last = answer;
      }
    }
    return spoken;
  };
  int rc = 0;
  if (live)
    rc = speech_live(respond, headphones);
  else {
    unsigned rate = 0;
    NSData *spoken = respond(input, &rate, NULL);
    if (!spoken || (dest && !save(spoken, rate, dest))) {
      if (!textOnly)
        fprintf(stderr, "Could not render or write speech WAV\n");
      rc = 1;
    }
  }
  qwen_asr_close(asr);
  fish_voice_close(voice);
  fish_gpu_close(gpu);
  fish_close(m);
  return rc;
}
int main(int argc, char **argv) {
  @autoreleasepool {
    return run(argc, argv);
  }
}
