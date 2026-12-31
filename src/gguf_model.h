// A GGUF model as the rest of Quench knows models: a folder with a config.json,
// a tokenizer_config.json and tensors named as in the original safetensors.
// This file knows the format but no model. Each family that can be read from
// GGUF has a qd_gguf_family with its names and settings (src/gguf_<family>.c)
// and a row in k_families (src/gguf_model.c). Needs jansson, no Metal.
#ifndef QUENCH_GGUF_MODEL_H
#define QUENCH_GGUF_MODEL_H

#include "checkpoint.h"
#include "gguf.h"

#include <jansson.h>
#include <limits.h>

// How llama.cpp's converter changed a tensor.
enum {
  QD_GGUF_PLUS_ONE = 1,      // 1 was added to every value
  QD_GGUF_MINUS_EXP = 2,     // x is stored as -exp(x)
  // Value heads that share a key head are apart: all first ones, then all
  // second ones. In every row's columns, or in all rows, or in the last half.
  QD_GGUF_HEAD_ROWS = 4,
  QD_GGUF_HEAD_LAST_ROWS = 8,
  QD_GGUF_HEAD_COLUMNS = 16,
  // Half of each row. In a bank with a matrix per expert, half of each one's rows.
  QD_GGUF_LEFT = 32, QD_GGUF_RIGHT = 64,
  // The shape only: a matrix of one row is stored as a vector, and a last axis
  // of 1 (a convolution's) is left out.
  QD_GGUF_ONE_ROW = 128, QD_GGUF_LAST_AXIS = 256,
  // What the engine reads: MLX affine only (qd_gguf_name.group), so that a matrix
  // which isn't packed gets it too, or ggml's packed types as they are. With a
  // group as well, only the matrices that aren't packed become affine.
  QD_GGUF_AFFINE = 512, QD_GGUF_IN_PLACE = 1024,
  // Not a tensor of the original: config() reads and checks it.
  QD_GGUF_IN_CONFIG = 2048,
  // NemoChonk keeps the small residual and decay vectors in F32. Its converter
  // folds the read, write and retention gates and transposes the GDP updates.
  QD_GGUF_F32 = 4096, QD_GGUF_READ = 8192, QD_GGUF_WRITE = 16384,
  QD_GGUF_MIX = 32768, QD_GGUF_GDP_ROWS = 65536, QD_GGUF_GDP_CONV = 131072,
  // The rows of the original are the columns, or the columns from the last one.
  QD_GGUF_TRANSPOSED = 262144, QD_GGUF_REVERSED = 524288,
};

// A stored tensor, or rows of one, and the tensor it is. Two entries in a row
// with the same `to` are the first and the last rows of one tensor.
typedef struct {
  const char *from, *to;
  uint32_t change;
  uint32_t first, rows; // rows 0 takes all of them
  uint16_t group;       // a packed matrix becomes MLX affine (qd_stored.group), or 0
  uint8_t bits;         // of its codes: 0 for 8, or 6
  const char *with, *without; // only where the layer has this tensor, or hasn't
} qd_gguf_name;

// A metadata key without the architecture in front, and its name in config.json.
typedef struct {
  const char *from, *to;
} qd_gguf_setting;

typedef struct {
  const char *architecture; // general.architecture
  const qd_gguf_name *names; // each list ends with an empty entry
  const qd_gguf_name *layer_names; // blk.N.from is <layers>N.to
  const char *layers;
  // The layers after the model's own draft tokens. blk.N.from is <draft_layers>0.to
  // for layer_names, and plain `to` for draft_names. NULL without any.
  const char *draft_layers;
  const qd_gguf_name *draft_names;
  const qd_gguf_name *(*layer_names_for)(const qg_file *g); // optional override of layer_names
  int draft_model; // the file is a draft for another model, and all its layers draft
  json_t *(*config)(const qg_file *g); // as in config.json; NULL when out of memory
} qd_gguf_family;

extern const qd_gguf_family qd_gguf_qwen3, qd_gguf_qwen3moe, qd_gguf_qwen35, qd_gguf_qwen35moe,
    qd_gguf_qwen3next, qd_gguf_qwen4, qd_gguf_muse_glimmer, qd_gguf_nemochonk,
    qd_gguf_nemotron_h_moe, qd_gguf_gemma4, qd_gguf_gemma4_draft,
    qd_gguf_inkling2;

// The model's GGUF file in a folder, by name; of a split model, the first.
// 0 when there is none. 1 with error set when Quench can't tell which it is.
int qd_gguf_find(const char *directory, char file[NAME_MAX + 1], char *error, size_t size);
// Opens it. NULL with the reason, also when a part of a split model is missing.
qg_file *qd_gguf_open(const char *directory, char *error, size_t size);
// Whether the folder holds a whole GGUF model of a family above.
int qd_gguf_known(const char *directory);

// A file that goes with a GGUF model, PREFIX*.gguf in companions/ beside it. One with
// an ending earlier in preferred comes first (the list ends with NULL), and any other
// file last, so that one Quench can't use gets a message. 0 when there is none.
int qd_gguf_companion(const char *directory, const char *prefix, const char *const *preferred,
                      char path[PATH_MAX]);

typedef struct {
  char **files;
  uint32_t file_count, count;
  qd_tensor *tensors; // without components
  uint64_t file_bytes;
  int consolidated; // Mistral tensor names
} qd_gguf_listing;

// Every tensor under its safetensors name. The caller frees what it finds in l,
// also after a failure.
int qd_gguf_list(const char *directory, qd_gguf_listing *l, char *error, size_t size);

// Buffered parse of a tokenizer or other JSON file, without GGUF substitution.
json_t *qd_read_json_file(const char *path, size_t flags, json_error_t *error);

// json_load_file for a file in a model's folder. When the weights are a GGUF
// model's, config.json comes from that model, even if the folder has another one.
// So does tokenizer_config.json, if it isn't there.
json_t *qd_load_model_json(const char *path, size_t flags, json_error_t *error);

// ---- For the families ----

// Copies the settings that the file has. 0, or -1 when out of memory.
int qd_gguf_settings(json_t *config, const qg_file *g, const qd_gguf_setting *list);
// The value of a key with the architecture in front, or NULL.
const qg_kv *qd_gguf_value(const qg_file *g, const char *key);
json_t *qd_gguf_json(const qg_file *g, const qg_kv *kv); // new reference; NULL without kv
json_t *qd_gguf_real(float v); // the shortest decimal of v
// Whether the model has a tensor, in any part of a split one, and its rows.
int qd_gguf_tensor(const qg_file *g, const char *name, uint64_t *rows);
// The value that all elements of an F32 tensor have. -1 when they differ, and for
// other tensors and one with more than 4,096 elements.
int qd_gguf_constant(const qg_file *g, const char *name, float *value);
// The elements of an F32 tensor. How many, or 0 for other tensors and more than max.
uint64_t qd_gguf_floats(const qg_file *g, const char *name, float *out, uint64_t max);

#endif
