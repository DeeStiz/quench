// BPE tokenizer in C (src/tokenizer.c) for Qwen4's tiktoken.model
// (+ tokenizer_config.json) and HuggingFace ByteLevel BPE tokenizer.json
// (Inkling-2-Mini, Nemotron-H and Qwen3.5), plus Gemma 4 Unicode BPE.
#ifndef QUENCH_TOKENIZER_H
#define QUENCH_TOKENIZER_H

#include "model_family.h"

#include <stddef.h>
#include <stdint.h>

enum { QT_SPECIALS = 276 };
// A tokenizer's format is the model family whose chat protocol it speaks
// (model_family.h), or QT_FORMAT_PLAIN for a tokenizer.json with no known
// chat format (text encoders, ASR): it encodes and decodes, but chat refuses.
enum { QT_FORMAT_PLAIN = QD_ARCH_UNKNOWN, QT_FORMAT_QWEN4 = QD_ARCH_QWEN4,
       QT_FORMAT_INKLING2 = QD_ARCH_INKLING2,
       QT_FORMAT_NEMOTRON_H = QD_ARCH_NEMOTRON_H,
       QT_FORMAT_QWEN35 = QD_ARCH_QWEN35, QT_FORMAT_GEMMA4 = QD_ARCH_GEMMA4,
       QT_FORMAT_MISTRAL5 = QD_ARCH_MISTRAL5,
       QT_FORMAT_MUSE_GLIMMER = QD_ARCH_MUSE_GLIMMER,
       QT_FORMAT_LFM3 = QD_ARCH_LFM3,
       QT_FORMAT_QWEN4_EXP = QD_ARCH_QWEN4_EXP };

typedef struct {
  uint32_t *ids;
  size_t count, capacity;
} qt_ids;
int qt_ids_push(qt_ids *v, uint32_t id);
void qt_ids_free(qt_ids *v);

typedef struct qt_tokenizer qt_tokenizer;
// Auto-detects tiktoken.model (Qwen4), tokenizer.json (HuggingFace BPE),
// vocab.json + merges.txt (Qwen2 byte-level BPE, plain format) or a Mistral
// tekken.json (specials at IDs 0-999; special names in text stay text unless
// allow_special).
qt_tokenizer *qt_open(const char *directory, char *error, size_t error_size);
void qt_free(qt_tokenizer *t);
const char *qt_directory(const qt_tokenizer *t); // as given to qt_open()
// What the chat layer derives from the directory. qt_free() releases it.
typedef struct {
  void *value;
  void (*free)(void *value);
} qt_extra;
qt_extra *qt_chat_extra(const qt_tokenizer *t);
uint32_t qt_vocab(const qt_tokenizer *t);
// QT_FORMAT_* (a qd_arch value).
int qt_format(const qt_tokenizer *t);
// QD_TOK_* behaviours of the format's family.
uint32_t qt_quirks(const qt_tokenizer *t);
// The same for a checkpoint of this family, without reading its vocabulary.
uint32_t qt_quirks_in(const char *directory, qd_arch family);
// Appends the IDs of len bytes of UTF-8 text. allow_special recognizes the
// special-token strings (tiktoken's allowed_special="all"); otherwise they are
// ordinary text (disallowed_special=()). Returns 0, or -1 out of memory.
int qt_encode(const qt_tokenizer *t, const char *text, size_t len,
              int allow_special, qt_ids *out);
// The same for a rendered prompt, where from_data is 1 for each byte that came
// from a message or a tool. Special tokens are recognized only in the bytes
// that didn't.
int qt_encode_marked(const qt_tokenizer *t, const char *text,
                     const uint8_t *from_data, size_t len, qt_ids *out);
// The bytes of one ID (a special token's name), or NULL outside the vocabulary.
const uint8_t *qt_bytes(const qt_tokenizer *t, uint32_t id, size_t *len);
// Whether this text starts with an added token (for escaping user data).
int qt_starts_special(const qt_tokenizer *t, const char *text, size_t len);
// The ID of a special token's name, or -1.
int32_t qt_special(const qt_tokenizer *t, const char *name);
// One byte per ID, 1 for the added tokens above, for the caller to free.
uint8_t *qt_special_map(const qt_tokenizer *t);
// Mistral tekken.json: 1 for a control ID (0 to the special count - 1).
int qt_is_control(const qt_tokenizer *t, uint32_t id);
// 1 when tekken.json's model_settings_builder has a reasoning_effort enum.
int qt_tekken_settings(const qt_tokenizer *t);
// 1 when that enum accepts value.
int qt_tekken_accepts_effort(const qt_tokenizer *t, const char *value);

#endif
