#ifndef QUENCH_FISH_VOICE_H
#define QUENCH_FISH_VOICE_H
#include <stddef.h>
typedef struct fish_voice fish_voice;
typedef int (*fish_cancel)(void *);
fish_voice *fish_voice_open(const char *dir, int quick);
void fish_voice_close(fish_voice *v);
// Returns caller-owned mono float samples at 44.1 kHz, or NULL on error or
// cancellation.
float *fish_voice_render(fish_voice *v, const char *text, size_t *length,
                         fish_cancel cancel, void *user);

#endif
