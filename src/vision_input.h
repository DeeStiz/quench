#ifndef QUENCH_VISION_INPUT_H
#define QUENCH_VISION_INPUT_H
#include "adapter.h"
#include "checkpoint.h"
#include "tokenizer.h"
#include "vision.h"
#include <jansson.h>

typedef struct qv_connector {
  const struct qd_vision_adapter_ops *ops;
  const char *directory; // borrowed only for an encode call
  int width, head, ff, depth, out, metal;
  int hf_visual, dust;
  int clipped; // Gemma 4 E2B and E4B: projections with bounds, no standardized rows
  int mmproj;  // Gemma 4: the weights are in companions/ (gemma_mmproj.h)
  int kv_heads;         // LFM3: 0 for a tower without grouped K and V
  uint32_t conv_layers; // LFM3: one bit per convolution layer
  uint32_t pad, start, end; // the image token and the two around it
} qv_connector;

typedef struct qd_vision_adapter_ops {
  qd_arch arch;
  uint32_t capabilities;
  int (*config)(json_t *, qv_connector *);
  int (*weights)(const qv_connector *, const qd_checkpoint *);
  int (*encode)(const qv_connector *, const qd_checkpoint *, qv_image *,
                const uint8_t *, int metal, char *, size_t);
} qd_vision_adapter_ops;

qv_connector qv_probe(qd_arch arch, const char *directory);
int qv_qwen_weights(const qv_connector *, const qd_checkpoint *);
int qv_qwen_encode(const qv_connector *, const qd_checkpoint *, qv_image *,
                   const uint8_t *, int metal, char *, size_t);
int qv_lfm3_weights(const qv_connector *, const qd_checkpoint *);
int qv_lfm3_encode(const qv_connector *, const qd_checkpoint *, qv_image *,
                   const uint8_t *, int metal, char *, size_t);
int qv_gemma4_vit_weights(const qv_connector *, const qd_checkpoint *);
int qv_gemma4_vit_encode(const qv_connector *, const qd_checkpoint *, qv_image *,
                         const uint8_t *, int metal, char *, size_t);

typedef struct qv_cache qv_cache;
void qv_cache_close(qv_cache *cache);
qv_cache *qv_cache_open(const qv_connector *connector);
int qv_prepare(const qv_connector *connector, qv_cache *cache, const char *dir,
               json_t *messages, qt_ids *ids, uint32_t capacity,
               qv_prompt *prompt, char *error, size_t size);
void qv_free(qv_prompt *prompt);
enum { QV_DEFAULT, QV_DUST, QV_PIXTRAL, QV_TILES };
// The side in pixels of an image token whose pixels qv_prepare makes.
uint32_t qv_side(qd_arch arch);
int qv_decode_image(json_t *, qv_image *, uint8_t **, unsigned, int layout);
int qv_gemma_weights(const qv_connector *, const qd_checkpoint *);
int qv_gemma_project(const qv_connector *, const char *, qv_prompt *, const uint32_t *, void **,
                     char *, size_t);
int qv_gemma_prepare(const qv_connector *, const char *, const qt_tokenizer *,
                     json_t *, qt_ids *, uint32_t, qv_prompt *, char *, size_t);
#ifdef __OBJC__
#import <CoreGraphics/CoreGraphics.h>
int qv_raster(CGImageRef, qv_image *, uint8_t **, unsigned, int layout);
#endif
#endif
