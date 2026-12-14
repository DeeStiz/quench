// Exercise the real run loop with a deterministic tap and a silent player.
// Neither microphone access nor a checkpoint is needed.
#include "../src/pcm_input.h"
#include "../src/speech_live.m"
#include <assert.h>

static void feed(capture *c, const float *clip, int n) {
  unsigned w = c->write;
  assert(w == c->read && n + PAUSE * BLOCK < RING);
  for (int i = 0; i < n; i++)
    c->ring[w++ % RING] = clip[i];
  for (int i = 0; i < PAUSE * BLOCK; i++)
    c->ring[w++ % RING] = 0;
  c->write = w;
}

@interface TestPlayer : NSObject
@property int plays, stops;
@property BOOL playing;
@property capture *source;
@property const float *clip;
@property int count;
@end

@implementation TestPlayer
- (BOOL)isRunning {
  return YES;
}
- (void)stop {
  if (self.playing) {
    self.stops++;
    self.playing = NO;
  }
}
- (void)scheduleBuffer:(AVAudioPCMBuffer *)b completionHandler:(id)handler {
  (void)handler;
  assert(b.frameLength > 0);
}
- (void)play {
  self.plays++;
  self.playing = YES;
  if (self.plays == 1)
    feed(self.source, self.clip, self.count);
  else
    stopping = 1;
}
- (BOOL)playAtTime:(AVAudioTime *)when error:(NSError **)error {
  (void)when;
  (void)error;
  [self play];
  return YES;
}
@end

static void boundaries(void) {
  speech_turn *t = calloc(1, sizeof *t);
  float low[BLOCK] = {0}, high[BLOCK];
  for (int i = 0; i < BLOCK; i++)
    high[i] = .1f;
  for (int i = 0; i < 100; i++)
    assert(turn_feed(t, low) == WAITING);
  for (int i = 0; i < 3; i++)
    assert(turn_feed(t, high) == WAITING);
  assert(turn_feed(t, low) == WAITING);
  for (int i = 0; i < 4; i++)
    assert(turn_feed(t, high) == (i == 3 ? START : WAITING));
  for (int i = 0; i < PAUSE - 1; i++)
    assert(turn_feed(t, low) == WAITING);
  assert(turn_feed(t, high) == WAITING);
  for (int i = 0; i < PAUSE; i++)
    assert(turn_feed(t, low) == (i == PAUSE - 1 ? END : WAITING));
  assert(turn_finish(t) == (LEAD + PAUSE + 8) * BLOCK);
  for (int i = 0; i < LIMIT; i++)
    assert(turn_feed(t, high) == (i == 3           ? START
                                  : i == LIMIT - 1 ? END
                                                   : WAITING));
  assert(turn_finish(t) == LIMIT * BLOCK);
  free(t);
}

int main(int argc, char **argv) {
  @autoreleasepool {
    boundaries();
    TestPlayer *player = [TestPlayer new];
    capture *c = calloc(1, sizeof *c);
    int n = BLOCK * 20;
    float *clip = NULL;
    if (argc == 2) {
      NSData *wav = [NSData
          dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]];
      n = qa_pcm16_input(wav.bytes, wav.length, &clip);
      assert(n > 0);
      n = n / BLOCK * BLOCK;
    } else {
      clip = calloc(n, sizeof(float));
      for (int i = 0; i < n; i++)
        clip[i] = .1f;
    }
    player.clip = clip;
    player.count = n;
    player.source = c;
    feed(c, clip, n);
    AVAudioFormat *f =
        [[AVAudioFormat alloc] initStandardFormatWithSampleRate:44100
                                                       channels:1];
    __block int turns = 0;
    int rc = capture_loop(
        (id)player, (id)player, f, c,
        ^NSData *(NSData *pcm, unsigned *hz, _Atomic bool *cancel) {
          turns++;
          if (turns == 1) {
            // A new question during generation must discard this reply even
            // when a backend returns audio after observing cancellation.
            dispatch_async(dispatch_get_main_queue(), ^{
              feed(c, clip, n);
            });
            double timeout = now() + 2;
            while (!*cancel && now() < timeout)
              [NSThread sleepForTimeInterval:.005];
            assert(*cancel);
          }
          *hz = 16000;
          return pcm;
        });
    assert(!rc && turns == 3 && player.plays == 2 && player.stops == 2);
    free(clip);
    free(c);
    puts("3 turns, 1 cancelled before playback, 1 playback interrupted");
  }
}
