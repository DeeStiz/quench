// Qwen4's tiktoken BPE tokenizer in C (src/tokenizer.c): the checkpoint's
// tiktoken.model ranks, its pre-tokenizer pattern and the 276 special tokens
// after the base vocabulary, as tokenization_qwen4.py builds them.
#ifndef QUENCH_TOKENIZER_H
#define QUENCH_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

enum { QT_SPECIALS = 276 };

typedef struct {
  uint32_t *ids;
  size_t count, capacity;
} qt_ids;
int qt_ids_push(qt_ids *v, uint32_t id);
void qt_ids_free(qt_ids *v);

typedef struct qt_tokenizer qt_tokenizer;
// Reads tiktoken.model and the special-token names in tokenizer_config.json
// from the checkpoint directory.
qt_tokenizer *qt_open(const char *directory, char *error, size_t error_size);
void qt_free(qt_tokenizer *t);
uint32_t qt_vocab(const qt_tokenizer *t);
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
