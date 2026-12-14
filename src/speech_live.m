#import "speech_live.h"
#include "speech_turn.h"
#import <AVFoundation/AVFoundation.h>
#include <signal.h>
#include <stdatomic.h>

// Single producer (audio tap), single consumer (main run loop). No model work,
// locks, allocation or disk I/O in the tap. Stop on overflow instead of
// passing a discontinuous utterance to the model.
enum { RING = 65536 };
typedef struct {
  _Atomic unsigned read, write;
  _Atomic bool failed;
  float ring[RING];
  double phase, sum;
  int count;
} capture;
static void push(capture *c, AVAudioPCMBuffer *b) {
  const float *in = b.floatChannelData ? b.floatChannelData[0] : NULL;
  double rate = b.format.sampleRate;
  if (!in || rate < 8000 || rate > 192000) {
    c->failed = true;
    return;
  }
  unsigned w = c->write, r = c->read;
  for (unsigned i = 0; i < b.frameLength; i++) {
    c->sum += in[i * b.stride];
    c->count++;
    c->phase += 16000;
    while (c->phase >= rate) {
      if (w - r >= RING) {
        c->failed = true;
        return;
      }
      c->ring[w++ % RING] = (float)(c->sum / c->count);
      c->phase -= rate;
      if (c->phase >= rate)
        continue;
      c->count = 0;
      c->sum = 0;
    }
  }
  c->write = w;
}
static volatile sig_atomic_t stopping;
static void stop(int sig) {
  (void)sig;
  stopping = 1;
}
static double now(void) { return NSProcessInfo.processInfo.systemUptime; }
static void pump(void) {
  [NSRunLoop.currentRunLoop
      runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.01]];
}
static BOOL authorized(void) {
  AVAuthorizationStatus s =
      [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
  if (s != AVAuthorizationStatusNotDetermined)
    return s == AVAuthorizationStatusAuthorized;
  dispatch_semaphore_t gate = dispatch_semaphore_create(0);
  __block BOOL ok = NO;
  [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio
                           completionHandler:^(BOOL granted) {
                             ok = granted;
                             dispatch_semaphore_signal(gate);
                           }];
  double until = now() + 45;
  while (!stopping && now() < until) {
    if (!dispatch_semaphore_wait(gate, DISPATCH_TIME_NOW))
      return ok;
    pump();
  }
  return NO;
}

static AVAudioPCMBuffer *playable(NSData *pcm, unsigned rate,
                                  AVAudioFormat *f) {
  size_t n = pcm.length / sizeof(float);
  if (!n || rate < 8000 || rate > 96000 || n > 16 * 1024 * 1024)
    return nil;
  unsigned frames = (unsigned)(n * f.sampleRate / rate);
  AVAudioPCMBuffer *b = [[AVAudioPCMBuffer alloc] initWithPCMFormat:f
                                                      frameCapacity:frames];
  if (!b)
    return nil;
  b.frameLength = frames;
  const float *src = pcm.bytes;
  for (unsigned i = 0; i < frames; i++) {
    double p = (double)i * rate / f.sampleRate;
    size_t j = (size_t)p;
    float t = p - j;
    b.floatChannelData[0][i] = src[j] + t * (src[MIN(j + 1, n - 1)] - src[j]);
  }
  return b;
}

static int capture_loop(AVAudioEngine *engine, AVAudioPlayerNode *player,
                        AVAudioFormat *format, capture *c,
                        speech_handler respond) {
  NSMutableData *storage = [NSMutableData dataWithLength:sizeof(speech_turn)];
  speech_turn *t = storage.mutableBytes;
  dispatch_queue_t worker =
      dispatch_queue_create("quench.speech", DISPATCH_QUEUE_SERIAL);
  __block _Atomic bool cancelled = false;
  __block BOOL busy = NO;
  NSData *pending = nil;
  double last = now(), start = last, energy = 0;
  size_t samples = 0;
  int status = 0;
  fprintf(stderr, "%s\n",
          respond ? "Listening. Speak to interrupt, Ctrl-C to quit."
                  : "Checking microphone levels for two seconds.");
  while (!stopping)
    @autoreleasepool {
      pump();
      if (!engine.running || c->failed || now() - last > 4) {
        fprintf(stderr, "Microphone stopped or overran\n");
        status = 1;
        break;
      }
      while (c->write - c->read >= BLOCK) {
        last = now();
        float block[BLOCK];
        unsigned r = c->read;
        for (int i = 0; i < BLOCK; i++)
          block[i] = c->ring[r++ % RING];
        c->read = r;
        if (!respond) {
          for (int i = 0; i < BLOCK; i++)
            energy += block[i] * block[i];
          samples += BLOCK;
          continue;
        }
        switch (turn_feed(t, block)) {
        case START:
          cancelled = true;
          pending = nil;
          [player stop];
          fprintf(stderr, "Speech detected\n");
          break;
        case END: {
          int n = turn_finish(t);
          pending = [NSData dataWithBytes:t->pcm length:n * sizeof(float)];
          break;
        }
        case WAITING:
          break;
        }
      }
      if (!respond && now() - start >= 2 && samples) {
        printf("Captured %.2f seconds, RMS %.6f\n", samples / 16000.,
               sqrt(energy / samples));
        status = energy > 0 ? 0 : 1;
        break;
      }
      if (!busy && pending) {
        busy = YES;
        cancelled = false;
        NSData *input = pending;
        pending = nil;
        dispatch_async(worker, ^{
          @autoreleasepool {
            unsigned hz = 0;
            NSData *audio = respond(input, &hz, &cancelled);
            AVAudioPCMBuffer *b =
                audio && !cancelled ? playable(audio, hz, format) : nil;
            dispatch_async(dispatch_get_main_queue(), ^{
              if (!cancelled && !stopping) {
                if (b) {
                  [player scheduleBuffer:b completionHandler:nil];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
                  if (@available(macOS 27, *)) {
                    NSError *err = nil;
                    if (![player playAtTime:nil error:&err])
                      fprintf(stderr, "Audio playback failed: %s\n",
                              err.localizedDescription.UTF8String);
                  } else
#endif
                    [player play];
#pragma clang diagnostic pop
                } else
                  fprintf(stderr, "No spoken reply. Listening again.\n");
              }
              busy = NO;
            });
          }
        });
      }
    }
  cancelled = true;
  [player stop];
  [engine stop];
  while (busy)
    pump();
  return status;
}
int speech_live(speech_handler respond, BOOL headphones) {
  signal(SIGINT, stop);
  signal(SIGTERM, stop);
  if (!authorized()) {
    fprintf(stderr, "Microphone access unavailable. Check Privacy & Security > "
                    "Microphone.\n");
    return 1;
  }
  NSError *error = nil;
  AVAudioEngine *engine = [AVAudioEngine new];
  AVAudioInputNode *mic = engine.inputNode;
  if (!headphones && ![mic setVoiceProcessingEnabled:YES error:&error]) {
    fprintf(stderr, "Could not enable voice processing: %s\n",
            error.localizedDescription.UTF8String);
    return 1;
  }
  AVAudioFormat *input = [mic outputFormatForBus:0];
  if (!input.channelCount || input.sampleRate < 8000) {
    fprintf(stderr, "No suitable input device\n");
    return 1;
  }
  AVAudioPlayerNode *player = [AVAudioPlayerNode new];
  AVAudioFormat *format =
      [[AVAudioFormat alloc] initStandardFormatWithSampleRate:44100 channels:1];
  [engine attachNode:player];
  NSMutableData *storage = [NSMutableData dataWithLength:sizeof(capture)];
  AVAudioNodeTapBlock tap = ^(AVAudioPCMBuffer *b, AVAudioTime *time) {
    (void)time;
    push(storage.mutableBytes, b);
  };
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
  if (@available(macOS 27, *)) {
    if (![engine connect:player
                      to:engine.mainMixerNode
                  format:format
                   error:&error] ||
        ![mic installTapOnBus:0
                   bufferSize:960
                       format:input
                        error:&error
                        block:tap]) {
      fprintf(stderr, "Could not set up audio: %s\n",
              error.localizedDescription.UTF8String);
      return 1;
    }
  } else
#endif
  {
    [engine connect:player to:engine.mainMixerNode format:format];
    [mic installTapOnBus:0 bufferSize:960 format:input block:tap];
#pragma clang diagnostic pop
  }
  int rc = 1;
  if ([engine startAndReturnError:&error])
    rc = capture_loop(engine, player, format, storage.mutableBytes, respond);
  else
    fprintf(stderr, "Microphone start failed: %s\n",
            error.localizedDescription.UTF8String);
  [mic removeTapOnBus:0];
  return rc;
}
