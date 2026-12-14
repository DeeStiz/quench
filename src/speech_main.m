// One local speech turn. No microphone, shell, network TTS or automatic
// playback.
#include "audio_io.h"
#include "fish.h"
#include "pcm_input.h"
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
static NSString *gemma(NSData *wav, NSString *prompt) {
  NSDictionary *audio = @{
    @"type" : @"input_audio",
    @"input_audio" :
        @{@"format" : @"wav", @"data" : [wav base64EncodedStringWithOptions:0]}
  };
  NSDictionary *body = @{
    @"model" : @"gemma-4-12B-it-4bit",
    @"max_tokens" : @256,
    @"temperature" : @0,
    @"enable_thinking" : @NO,
    @"messages" : @[ @{
      @"role" : @"user",
      @"content" : @[ audio, @{@"type" : @"text", @"text" : prompt} ]
    } ]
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
  CURLcode status = curl_easy_perform(c);
  long code = 0;
  curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
  curl_easy_cleanup(c);
  curl_slist_free_all(headers);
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
static BOOL speak(NSString *text, const char *path) {
  AVSpeechSynthesizer *synth = [[AVSpeechSynthesizer alloc] init];
  AVSpeechUtterance *u = [[AVSpeechUtterance alloc] initWithString:text];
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
  while (NSProcessInfo.processInfo.systemUptime < until) {
    @synchronized(samples) {
      if (done)
        break;
    }
    [NSRunLoop.currentRunLoop
        runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.02]];
  }
  @synchronized(samples) {
    if (!done || failed || !samples.length) {
      done = YES;
      return NO;
    }
  }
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

static NSString *think(const char *dir, const float *pcm, int count,
                       NSString *prompt, BOOL encoder) {
  char error[512] = {0}, reply[32768];
  fish_model m;
  if (fish_open(&m, dir, encoder, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return nil;
  }
  NSString *result = nil;
  if (!pcm)
    result = @"Fish checkpoint and tokenizer ready";
  else {
    float *out =
        malloc(((count + 15999) / 16000) * 13 * FISH_D * sizeof(float));
    int n = fish_encode(&m, pcm, count, out);
    if (n < 0)
      fprintf(stderr, "Fish audio encoding failed\n");
    else if (encoder) {
      double energy = 0;
      for (int i = 0; i < n * FISH_D; i++)
        energy += (double)out[i] * out[i];
      if (energy > 0)
        result = [NSString stringWithFormat:@"%d x %d, RMS %.7f", n, FISH_D,
                                            sqrt(energy / (n * FISH_D))];
    } else if (fish_reply(&m, out, n, prompt.UTF8String, reply, sizeof reply,
                          error, sizeof error)) {
      fprintf(stderr, "%s\n", error);
    } else
      result = [NSString stringWithUTF8String:reply];
    free(out);
  }
  fish_close(&m);
  return result;
}

static int run(int argc, char **argv) {
  if (argc < 3)
    return usage();
  BOOL encoder = !strcmp(argv[1], "--encoder"),
       local = !strcmp(argv[1], "--gemma");
  if (!strcmp(argv[1], "--check")) {
    if (argc != 3)
      return usage();
    NSString *r = think(argv[2], NULL, 0, nil, NO);
    if (!r)
      return 1;
    puts(r.UTF8String);
    return 0;
  }
  int in = local ? 2 : 3;
  if ((!local && !encoder && strcmp(argv[1], "--fish")) ||
      (encoder ? argc != 4 : (argc != in + 2 && argc != in + 3)))
    return usage();
  NSString *path = [NSString stringWithUTF8String:argv[in]];
  NSString *prompt =
      argc == in + 3
          ? [NSString stringWithUTF8String:argv[in + 2]]
          : @"Respond to the speaker in one short, natural sentence.";
  if (!path || !prompt.length || strlen(prompt.UTF8String) > 4096)
    return usage();
  struct stat existing;
  if (!encoder && (lstat(argv[in + 1], &existing) == 0 || errno != ENOENT)) {
    fprintf(stderr, "supply a fresh output path\n");
    return 1;
  }
  int fd = open(argv[in], O_RDONLY | O_NONBLOCK);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      st.st_size > 16 * 1024 * 1024) {
    if (fd >= 0)
      close(fd);
    fprintf(stderr, "cannot read input WAV (16 MiB limit)\n");
    return 1;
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
    return 1;
  }
  NSString *answer =
      local ? gemma(data, prompt) : think(argv[2], pcm, count, prompt, encoder);
  free(pcm);
  answer = [answer
      stringByTrimmingCharactersInSet:NSCharacterSet
                                          .whitespaceAndNewlineCharacterSet];
  if (!answer.length || answer.length > 8192 ||
      [answer containsString:@"<think"] || [answer containsString:@"</think"] ||
      [answer containsString:@"<tool"] || [answer containsString:@"<|"]) {
    fprintf(stderr, "no complete speakable reply\n");
    return 1;
  }
  puts(answer.UTF8String);
  if (!encoder && !speak(answer, argv[in + 1])) {
    fprintf(stderr, "could not write speech WAV (use a fresh path and an "
                    "installed voice)\n");
    return 1;
  }
  return 0;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    return run(argc, argv);
  }
}
