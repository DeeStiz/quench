// Internal shared definitions between tokenizer.c (core + tiktoken + Unicode)
// and tokenizer_hf.c (HuggingFace tokenizer.json ByteLevel & Gemma 4 BPE).
#ifndef QUENCH_TOKENIZER_INTERNAL_H
#define QUENCH_TOKENIZER_INTERNAL_H

#include "tokenizer.h"

#include <stddef.h>
#include <stdint.h>

enum { QT_TABLE_BITS = 19, QT_MERGE_BITS = 20, QT_NO_RANK = UINT32_MAX };
// More than any real vocabulary. A tokenizer file that asks for more is refused.
enum { QT_MAX_VOCAB = 1 << 22, QT_MAX_MERGES = 1 << 24 };
// The longest piece, in bytes, merged by scanning instead of with a heap.
enum { QT_SHORT_PIECE = 128 };

// How text is cut into pieces before merging. Digits form a piece each, or up
// to three with _3. tokenizer_hf.c has the patterns.
typedef enum {
  QT_SPLIT_MARKS,   // words of letters and marks (tiktoken.model as well)
  QT_SPLIT_LETTERS, // words of letters
  QT_SPLIT_LETTERS_3,
  QT_SPLIT_CASED,   // words also end where a capital follows a small letter
  QT_SPLIT_CASED_3, // and take a contraction with them (o200k)
} qt_split;

enum {
  QT_LETTER = 1,
  QT_MARK = 2,
  QT_NUMBER = 4,
  QT_SPACE = 8,
  QT_NEWLINE = 16,
  QT_UPPER = 32,
  QT_LOWER = 64,
  QT_OTHER_L = 128,
};

typedef struct {
  uint64_t pair; // ((uint64_t)left << 32) | right; UINT64_MAX = empty
  uint32_t rank;
  uint32_t merged;
} qt_hf_merge;

struct qt_tokenizer {
  char *directory;
  qt_extra chat;
  int format;        // QT_FORMAT_* (qd_arch of the chat family)
  uint32_t quirks;   // QD_TOK_* of that family, set with format
  int ignore_merges; // use an existing whole-piece token before BPE
  uint32_t base, vocab;
  uint8_t *pool;     // every token's bytes
  uint64_t *offsets; // vocab + 1 offsets into pool
  uint32_t *table;   // open addressing: id + 1, or 0 for empty
  uint32_t mask;
  // HuggingFace BPE merge table (used when merges != NULL):
  qt_hf_merge *merges;
  uint32_t merge_mask;
  uint32_t byte_id[256];
  uint8_t *decoded;
  size_t *decoded_offsets;
  uint32_t *special_ids;
  uint32_t special_count;
  uint8_t special_start[256]; // whether a special token starts with this byte, other than "<"
  int special_starts;         // whether any does
  int nfc; // normalize text to NFC first
  qt_split split;
  uint32_t *added_table, added_mask;
  size_t added_max_len;
  // Mistral tekken.json (tokenizer_tekken.c): specials are IDs 0..base-1.
  int tekken;
  int tekken_single_digit; // pattern uses \p{N} instead of \p{N}{1,3}
  char tekken_version[8];
  int tekken_settings;          // model_settings_builder has reasoning_effort
  char tekken_efforts[64];      // its values, comma-separated
  char tekken_effort_default[16];
};

typedef struct {
  const uint8_t *s;
  size_t len;
} qt_text;

// Defined in tokenizer.c
int qt_fail(char *error, size_t size, const char *format, ...);
uint64_t qt_hash(const uint8_t *s, size_t n);
uint32_t qt_rank(const qt_tokenizer *t, const uint8_t *s, size_t n);
uint32_t qt_table_mask(size_t entries, unsigned bits);
uint32_t qt_next_utf8(const uint8_t *s, size_t len, size_t i, size_t *width);
unsigned qt_class_at(qt_text t, size_t i, size_t *width);
size_t qt_run(qt_text t, size_t i, unsigned want);

// Defined in tokenizer_hf.c
int qt_load_hf_bpe(qt_tokenizer *t, const char *path, char *error, size_t size);
// vocab.json + merges.txt (Qwen2 tokenizer without tokenizer.json).
int qt_load_vocab_merges(qt_tokenizer *t, const char *directory, char *error,
                         size_t size);
// The tokenizer inside a GGUF model.
int qt_load_gguf(qt_tokenizer *t, const char *directory, char *error, size_t size);
size_t qt_digits(qt_text t, size_t i, int most);
size_t qt_piece_end_cased(qt_text t, size_t i, int contractions, int digits);
int qt_merge_hf(const qt_tokenizer *t, const uint8_t *p, size_t n, qt_ids *out);
int qt_gemma_bpe(const qt_tokenizer *t, const uint8_t *p, size_t len,
                 qt_ids *out);

// Defined in tokenizer_tekken.c
int qt_load_tekken(qt_tokenizer *t, const char *path, char *error, size_t size);
// tokenizer.json written from a tekken.json.
int qt_load_tekken_hf(qt_tokenizer *t, const char *path, char *error, size_t size);
// ByteLevel ranks and leading control tokens from tokenizer.json or GGUF.
int qt_load_tekken_vocab(qt_tokenizer *t, const char *path, const json_t *vocab,
                         const json_t *added, char *error, size_t size);
size_t qt_piece_end_tekken(qt_text t, size_t i);
size_t qt_piece_end_tekken_digits(qt_text t, size_t i, int single_digit);
// The end of [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ at i, or 0.
size_t qt_upper_then_lower(qt_text t, size_t i);

#endif
