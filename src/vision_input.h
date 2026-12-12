#ifndef QUENCH_VISION_INPUT_H
#define QUENCH_VISION_INPUT_H
#include "checkpoint.h"
#include "tokenizer.h"
#include "vision.h"
#include <jansson.h>

int qv_encode(const qd_checkpoint *ck, qv_image *im, const uint8_t *rgba,
              char *error, size_t size);
int qv_prepare(const char *dir, json_t *messages, qt_ids *ids,
               uint32_t capacity, qv_prompt *prompt, char *error, size_t size);
void qv_free(qv_prompt *prompt);
#endif
