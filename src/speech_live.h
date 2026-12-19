#ifndef QUENCH_SPEECH_LIVE_H
#define QUENCH_SPEECH_LIVE_H
#import <Foundation/Foundation.h>
#include <stdatomic.h>
// PCM inputs and outputs are mono float. Inputs are always 16 kHz.
typedef NSData * (^speech_handler)(NSData *, unsigned *, _Atomic bool *);
int speech_live(speech_handler respond,
                BOOL headphones); // nil measures levels only.

#endif
