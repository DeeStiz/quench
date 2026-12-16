#ifndef QUENCH_DECISION_INTERNAL_H
#define QUENCH_DECISION_INTERNAL_H
#include "decision.h"
#include "tokenizer.h"

enum { LAYERS = 34, HIDDEN = 4096, FF = 14336, HEAD = 128, KV = 1024,
       VOCAB = 131072, OPTIONS = 256, BLOCK = 16 };
typedef struct {
  const uint8_t *weight, *blocks; // NULL blocks means E4M3, otherwise E2M1
  float scale, input;
  int rows, cols;
  uint32_t weights_id, blocks_id;
} projection;

typedef struct {
  const uint16_t *pre, *post;
  uint32_t pre_id, post_id;
  projection q, k, v, o, gate, up, down;
} decision_layer;

struct decision {
  void *map;
  int fd;
  struct decision_gpu *gpu;
  size_t bytes;
  const uint16_t *embedding, *head, *norm;
  decision_layer layers[LAYERS];
  float fp8[256];
  qt_tokenizer *tok;
  json_t *labels;
  uint32_t codes[3][OPTIONS];
};

typedef struct {
  qt_ids tokens;
  size_t boundary;
  int kind, count;
  json_t *options;
} decision_prompt;

int decision_encode(decision *d, json_t *state, json_t *question, decision_prompt *prompt);
void decision_prompt_free(decision_prompt *p);
json_t *decision_answer(const decision_prompt *p, const float *logits);
void decision_yarn(float *angles, int n);
size_t decision_metal_bytes(const decision *d);
int decision_metal_forward(decision *d, const char *library, const decision_prompt *p,
                           int isolate, float *logits, char *error, size_t size);
int decision_forward(const decision *d, const decision_prompt *prompt, int isolate_state,
                     float *logits);
#endif
