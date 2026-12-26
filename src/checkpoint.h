// Safetensors checkpoint index: every tensor's shard, file offset and size.
// Shared by the inspector (build/quench) and the native engine's loader.
#ifndef QUENCH_CHECKPOINT_H
#define QUENCH_CHECKPOINT_H

#include <stddef.h>
#include <stdint.h>

struct json_t;

// Validate dtype, the product of the declared dimensions and both offsets
// against the payload before adding the header or binding a Metal buffer.
int qd_draft_range(const char *name, const struct json_t *tensor, uint64_t payload,
                   uint64_t *begin, uint64_t *end, char *error, size_t size);

typedef struct {
  const char *name;
  uint32_t rows, columns, depth;
} qd_draft_layout;

int qd_matches_draft_layout(const qd_draft_layout *layouts, const char *name,
                            const struct json_t *tensor);

enum { QD_BACKBONE, QD_MTP, QD_PLE, QD_VISION, QD_AUDIO, QD_COMPONENTS };

// Typed layouts consumed directly by the native readers. Other supported
// formats still pass through the generic checkpoint index.
enum { QD_TYPE_OTHER, QD_TYPE_BF16, QD_TYPE_I64, QD_TYPE_U32, QD_TYPE_F32,
       QD_TYPE_U8, QD_TYPE_E4M3, QD_TYPE_F16, QD_TYPE_I16, QD_TYPE_I32,
       QD_TYPE_GGML = 64 }; // + the GGML type of packed blocks (src/gguf.h)

// Where the payload of a GGUF tensor is and how it differs from the tensor the
// engine expects. src/gguf_read.h undoes it.
typedef struct qd_stored {
  uint64_t offset[2], bytes[2]; // whole rows; the second part has the rows that follow
  uint32_t type;                // GGML type
  uint16_t groups, heads;       // key heads, and the value heads they share
  uint32_t change;               // QD_GGUF_* (src/gguf_model.h)
  // The matrix becomes MLX affine with codes of `bits` and a scale and a bias for
  // `group` inputs. Its .weight, .scales and .biases have the same offset. Or 0.
  uint16_t group;
  uint8_t bits;
} qd_stored;

typedef struct {
  char *name;
  uint32_t shard;  // index into the checkpoint's shard names
  uint64_t offset; // absolute file offset of the payload
  uint64_t bytes;
  uint64_t rows; // leading dimension; 1 for a scalar
  uint64_t columns; // second dimension, or 0 for scalars and vectors
  uint32_t rank;
  uint8_t component, dtype;
  uint8_t in_place; // packed in GGML blocks, which the family's kernels read
  // Set when the bytes in the file aren't the tensor. offset is then only its
  // place among the others.
  qd_stored *stored;
} qd_tensor;

typedef struct qd_checkpoint qd_checkpoint;

// Parse the index and shard headers, or a lone model.safetensors,
// checking that each shard's tensors tile its payload exactly. A folder with
// neither may hold a GGUF model, whose tensors get the names, shapes and types
// of the family's safetensors (src/gguf_model.h). NULL on failure, with a
// message in error.
qd_checkpoint *qd_checkpoint_open(const char *directory, char *error,
                                  size_t error_size);
// Index a dedicated draft checkpoint. The caller must validate every tensor
// against the assistant architecture before use. Keep the main namespace strict.
qd_checkpoint *qd_checkpoint_open_draft(const char *directory, char *error,
                                        size_t error_size);
// The same for a checkpoint without an index: one model.safetensors.
qd_checkpoint *qd_checkpoint_open_single(const char *directory, char *error,
                                         size_t error_size);
void qd_checkpoint_close(qd_checkpoint *c);
// -1 with the types in error when the weights are packed in GGML blocks, which
// no engine has kernels for yet.
int qd_checkpoint_runnable(const qd_checkpoint *c, char *error, size_t error_size);

uint32_t qd_checkpoint_count(const qd_checkpoint *c);
const qd_tensor *qd_checkpoint_tensor(const qd_checkpoint *c, uint32_t i);
const char *qd_checkpoint_shard(const qd_checkpoint *c, uint32_t i);
uint32_t qd_checkpoint_shards(const qd_checkpoint *c);
// The open checkpoint directory; shard names are relative to it.
int qd_checkpoint_directory(const qd_checkpoint *c);
// Payload bytes of a component, shard file bytes.
uint64_t qd_checkpoint_payload(const qd_checkpoint *c, uint32_t component);
uint64_t qd_checkpoint_disk_bytes(const qd_checkpoint *c);

#endif
