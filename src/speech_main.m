#include "audio_io.h"
#include "fish.h"
#include "fish_voice.h"
#include "pcm_input.h"
#import "speech_live.h"
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#include <curl/curl.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int usage(void) {
  fprintf(stderr, "usage: quench-speech (--fish DIR | --gemma) INPUT.wav "
                  "OUTPUT.wav [PROMPT]\n"
                  "       quench-speech --encoder DIR INPUT.wav\n"
                  "       quench-speech --check DIR\n");
  fprintf(stderr, "       quench-speech (--fish DIR | --gemma) [--metal] [--s2 "
                  "DIR | --fast-voice DIR | --system] --listen [--headphones]\n"
                  "       File mode accepts --metal, --s2 DIR, --fast-voice "
                  "DIR or --system "
                  "before INPUT.wav. Use --text-only to omit OUTPUT.wav.\n"
                  "       quench-speech --mic-check [--headphones]\n");
  return 2;
}

static size_t receive(char *ptr, size_t size, size_t n, void *ctx) {
  NSMutableData *d = (__bridge NSMutableData *)ctx;
  if (size * n > 1024 * 1024 - d.length)
    return 0;
  [d appendBytes:ptr length:size * n];
  return size * n;
}

// Gemma is an explicit alternative served by the existing local Quench
// instance.
static int cancelled(void *ctx) { return ctx && *(_Atomic bool *)ctx; }
static int progress(void *ctx, curl_off_t a, curl_off_t b, curl_off_t c,
                    curl_off_t d) {
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  return cancelled(ctx);
}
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
static NSString *gemma(NSArray *messages, _Atomic bool *cancel) {
  NSDictionary *body = @{
    @"model" : @"gemma-4-12B-it-4bit",
    @"max_tokens" : @256,
    @"temperature" : @0,
    @"enable_thinking" : @NO,
    @"messages" : messages
  };
  NSData *request = [NSJSONSerialization dataWithJSONObject:body
                                                    options:0
                                                      error:nil];
  if (!request)
    return nil;
  NSMutableData *data = [NSMutableData data];
  CURL *c = curl_easy_init();
  if (!c)
    return nil;
  struct curl_slist *headers =
      curl_slist_append(NULL, "Content-Type: application/json");
  curl_easy_setopt(c, CURLOPT_URL, "http://127.0.0.1:8090/v1/chat/completions");
  curl_easy_setopt(c, CURLOPT_PROXY, "");
  curl_easy_setopt(c, CURLOPT_TIMEOUT, 180L);
  curl_easy_setopt(c, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(c, CURLOPT_POSTFIELDS, request.bytes);
  curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE, (long)request.length);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, receive);
  curl_easy_setopt(c, CURLOPT_WRITEDATA, (__bridge void *)data);
  curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, progress);
  curl_easy_setopt(c, CURLOPT_XFERINFODATA, cancel);
  CURLcode status = curl_easy_perform(c);
  long code = 0;
  curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
  curl_easy_cleanup(c);
  curl_slist_free_all(headers);
  if (cancelled(cancel))
    return nil;
  if (status != CURLE_OK || code != 200) {
    fprintf(stderr, "local Gemma request failed (HTTP %ld, %s)\n", code,
            curl_easy_strerror(status));
    return nil;
  }
  id result = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  if (![result isKindOfClass:[NSDictionary class]] ||
      ![result[@"choices"] isKindOfClass:[NSArray class]])
    return nil;
  id first = [result[@"choices"] firstObject];
  if (![first isKindOfClass:[NSDictionary class]] ||
      ![first[@"finish_reason"] isEqual:@"stop"] ||
      ![first[@"message"] isKindOfClass:[NSDictionary class]])
    return nil;
  id content = first[@"message"][@"content"];
  return [content isKindOfClass:[NSString class]] ? content : nil;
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
static int run(int argc, char **argv) {
  if (argc < 2)
    return usage();
  if (!strcmp(argv[1], "--mic-check")) {
    if (argc == 2)
      return speech_live(nil, NO);
    if (argc == 3 && !strcmp(argv[2], "--headphones"))
      return speech_live(nil, YES);
    return usage();
  }
  BOOL local = !strcmp(argv[1], "--gemma"),
       encoder = !strcmp(argv[1], "--encoder"),
       check = !strcmp(argv[1], "--check");
  if (!local && (!encoder && !check && strcmp(argv[1], "--fish")))
    return usage();
  if (!local && argc < 3)
    return usage();
  int i = local ? 2 : 3;
  BOOL live = NO, metal = NO, headphones = NO, textOnly = encoder || check,
       system = NO;
  const char *s2 = NULL, *quick = NULL;
  while (!encoder && !check && i < argc && !strncmp(argv[i], "--", 2)) {
    const char *flag = argv[i++];
    if (!strcmp(flag, "--listen"))
      live = YES;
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
  char err[512] = {0};
  fish_model model = {0};
  fish_model *m = &model;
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
  __block NSData *prior = nil;
  __block NSString *last = nil;
  speech_handler respond = ^NSData *(NSData *pcm, unsigned *rate,
                                     _Atomic bool *cancel) {
    NSString *answer = nil;
    NSData *current = nil;
    if (local) {
      current = wav_data(pcm);
      NSMutableArray *messages = [NSMutableArray array];
      if (prior) {
        [messages addObject:question(prior, prompt)];
        [messages addObject:@{@"role" : @"assistant", @"content" : last}];
      }
      [messages addObject:question(current, prompt)];
      answer = gemma(messages, cancel);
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
      prior = current;
      last = answer;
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
