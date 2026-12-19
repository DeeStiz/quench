// 16 kHz mono, 20 ms blocks. Keep the onset, use separate start/end
// thresholds and require sustained silence to avoid clipping mid-word.
#ifndef QUENCH_SPEECH_TURN_H
#define QUENCH_SPEECH_TURN_H
#include <math.h>
#include <string.h>
enum { BLOCK = 320, LEAD = 12, PAUSE = 32, LIMIT = 1500 };
typedef struct {
  float noise;
  int loud, quiet, active, blocks;
  float pcm[BLOCK * LIMIT];
} speech_turn;
enum turn_event { WAITING, START, END };
static enum turn_event turn_feed(speech_turn *t, const float *block) {
  float power = 0;
  for (int i = 0; i < BLOCK; i++)
    power += block[i] * block[i];
  float rms = sqrtf(power / BLOCK);
  if (!t->active && t->blocks >= LEAD) {
    memmove(t->pcm, t->pcm + BLOCK, (LEAD - 1) * BLOCK * sizeof(float));
    t->blocks = LEAD - 1;
  }
  memcpy(t->pcm + BLOCK * t->blocks++, block, BLOCK * sizeof(float));
  if (!t->active) {
    if (rms > fmaxf(.009f, t->noise * 3.5f)) {
      if (++t->loud >= 4) {
        t->active = 1;
        return START;
      }
    } else {
      t->noise = .96f * t->noise + .04f * rms;
      t->loud = 0;
    }
  } else {
    t->quiet = rms < fmaxf(.005f, t->noise * 2.f) ? t->quiet + 1 : 0;
    if (t->quiet >= PAUSE || t->blocks == LIMIT)
      return END;
  }
  return WAITING;
}
// On END consume pcm before calling turn_feed again.
static int turn_finish(speech_turn *t) {
  int n = t->blocks - (t->quiet > 8 ? t->quiet - 8 : 0);
  t->blocks = t->quiet = t->active = t->loud = 0;
  return n * BLOCK;
}

#endif
