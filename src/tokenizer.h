// BPE tokenizer in C (src/tokenizer.c) for Qwen4's tiktoken.model
// (+ tokenizer_config.json) and HuggingFace ByteLevel BPE tokenizer.json
// (Inkling-2-Mini, Nemotron-H and Qwen3.5), plus Gemma 4 Unicode BPE.
#ifndef QUENCH_TOKENIZER_H
#define QUENCH_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

enum { QT_SPECIALS = 276 };
enum { QT_FORMAT_QWEN4 = 0, QT_FORMAT_INKLING2 = 1, QT_FORMAT_NEMOTRON_H = 2,
       QT_FORMAT_QWEN35 = 3, QT_FORMAT_GEMMA4 = 4 };

typedef struct {
  uint32_t *ids;
  size_t count, capacity;
} qt_ids;
int qt_ids_push(qt_ids *v, uint32_t id);
void qt_ids_free(qt_ids *v);

typedef struct qt_tokenizer qt_tokenizer;
// Auto-detects tiktoken.model (Qwen4) or tokenizer.json (HuggingFace BPE).
qt_tokenizer *qt_open(const char *directory, char *error, size_t error_size);
void qt_free(qt_tokenizer *t);
uint32_t qt_vocab(const qt_tokenizer *t);
int qt_format(const qt_tokenizer *t);
// Appends the IDs of len bytes of UTF-8 text. allow_special recognizes the
// special-token strings (tiktoken's allowed_special="all"); otherwise they are
// ordinary text (disallowed_special=()). Returns 0, or -1 out of memory.
int qt_encode(const qt_tokenizer *t, const char *text, size_t len,
              int allow_special, qt_ids *out);
// The bytes of one ID (a special token's name), or NULL outside the vocabulary.
const uint8_t *qt_bytes(const qt_tokenizer *t, uint32_t id, size_t *len);
// The ID of a special token's name, or -1.
int32_t qt_special(const qt_tokenizer *t, const char *name);

#endif
