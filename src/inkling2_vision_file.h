// The image encoder's weights of Inkling-2, from the MLX checkpoint's vision tensors
// or from the mmproj-*.gguf in companions/ beside a GGUF model. Both hold the same
// ones. No Metal: quench check and the server's catalog probe with it.
#ifndef QUENCH_INKLING2_VISION_FILE_H
#define QUENCH_INKLING2_VISION_FILE_H

#include "checkpoint.h"
#include "gguf.h"

#include <jansson.h>

enum {
  I2V_PATCH = 20, I2V_MERGE = 2, I2V_PIXELS = I2V_PATCH * I2V_MERGE, // an image token's side
  I2V_WIDTH = 1024, I2V_HEADS = 16, I2V_FF = 4096, I2V_BLOCKS = 23, I2V_GRID = 32,
  I2V_VALUES = 3 * I2V_PATCH * I2V_PATCH, // of a patch
  // <|content_image|>, <|unused_200054|> and <|end_message|>:
  I2V_START = 200005, I2V_PAD = 200054, I2V_END = 200010,
};

typedef enum {
  I2V_CLASS, I2V_CLASS_POSITION, I2V_PATCHES, I2V_POSITIONS, I2V_PRE, I2V_PRE_BIAS, I2V_PROJ_IN,
  I2V_PROJ_OUT, I2V_TOP,
  // Each block's:
  I2V_NORM1 = I2V_TOP, I2V_NORM1_BIAS, I2V_Q, I2V_Q_BIAS, I2V_K, I2V_K_BIAS, I2V_V, I2V_V_BIAS,
  I2V_O, I2V_O_BIAS, I2V_SCALE1, I2V_NORM2, I2V_NORM2_BIAS, I2V_FC1, I2V_FC1_BIAS, I2V_FC2,
  I2V_FC2_BIAS, I2V_SCALE2, I2V_PARTS
} i2v_part;

typedef struct {
  const qd_checkpoint *checkpoint; // borrowed; NULL for a companion
  qg_file *gguf;
  int fd;
  uint32_t out; // the language model's width
} i2v_file;

// Whether config.json describes this encoder.
int i2v_config(const json_t *config);
// The encoder in a checkpoint that is open. -1 when a tensor is missing or different.
int i2v_from_checkpoint(i2v_file *f, const qd_checkpoint *ck, uint32_t out);
// The companion of a GGUF model: 1 when there is none, -1 with error for one that
// Quench can't use or that belongs to another model.
int i2v_open(i2v_file *f, const char *directory, char *error, size_t size);
void i2v_close(i2v_file *f);
// Reads a part of block layer (-1 for the parts before I2V_TOP) into dst. Rows are
// outputs, and a patch is in row, column, channel order.
int i2v_read(const i2v_file *f, int layer, i2v_part part, float *dst);
// The rows and columns (1 for a vector) of a part.
void i2v_shape(const i2v_file *f, i2v_part part, uint32_t *rows, uint32_t *columns);

// The encoder's buffers for an image of `tokens`, those that Metal reads first. It
// allocates from this list, and the memory plan adds it up.
enum {
  I2V_MEM_WEIGHT, I2V_MEM_X, I2V_MEM_Y, I2V_MEM_Q, I2V_MEM_K, I2V_MEM_V, I2V_MEM_F, I2V_MEM_ROWS,
  I2V_MEM_SHARED, // how many of them those are
  I2V_MEM_VEC = I2V_MEM_SHARED, I2V_MEM_TABLE, I2V_MEM_SCORES, I2V_MEM_FEATURES, I2V_MEM_COUNT
};
void i2v_sizes(size_t tokens, size_t out, size_t bytes[I2V_MEM_COUNT]);

// Whether the model in a folder reads images.
int i2v_available(const char *directory);

#endif
