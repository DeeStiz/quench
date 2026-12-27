// Byte-level grammars for constrained decoding (src/grammar.c).
//
// A grammar is a small program of byte tests, token tests, choices and rule
// calls. It is built back to front: every builder takes the place to continue
// at (QG_END returns from the rule) and gives back the place where the new
// piece starts. A run follows every open parse at once, so a choice needs no
// look-ahead, and tokens may split the text anywhere, even inside a character.
#ifndef QUENCH_GRAMMAR_H
#define QUENCH_GRAMMAR_H

#include <stddef.h>
#include <stdint.h>

typedef struct qg_grammar qg_grammar;

enum {
  QG_END = 0,         // the place that returns from a rule
  QG_CLASSES = 16,    // byte classes of one switch
  QG_EXCEPT = 12,     // IDs one qg_free_tokens can leave out
  QG_MAX_DEPTH = 256, // nested rule calls; a deeper parse is dropped
  QG_MAX_PARSES = 4096, // open at once; further ones are dropped
  QG_MAX_PLACES = 1 << 20,
};
#define QG_NONE UINT32_MAX // no place, no rule

qg_grammar *qg_new(void);
void qg_free(qg_grammar *g);

// Builders. After an allocation failure or past QG_MAX_PLACES they return
// QG_END and qg_finish reports it, so callers need no checks of their own. A
// piece that must continue at QG_NONE cannot match and is QG_NONE itself, as
// is a call of the rule QG_NONE.
uint32_t qg_text(qg_grammar *g, const char *s, size_t n, uint32_t next);
// One byte of the set; ranges holds count pairs of inclusive bounds.
uint32_t qg_bytes(qg_grammar *g, const uint8_t (*ranges)[2], size_t count, uint32_t next);
// One byte, continuing at next[classes[byte]]; QG_NONE rejects it.
uint32_t qg_switch(qg_grammar *g, const uint8_t classes[256],
                   const uint32_t next[QG_CLASSES]);
// One whole token by ID. Special tokens only ever match this way, so a marker
// can never pass for the text that spells it.
uint32_t qg_token(qg_grammar *g, uint32_t id, uint32_t next);
// Any number of whole tokens, special or not, except the count IDs listed.
uint32_t qg_free_tokens(qg_grammar *g, const uint32_t *except, size_t count, uint32_t next);
uint32_t qg_or(qg_grammar *g, uint32_t a, uint32_t b);
// A repeat: reserve a place, build the body so that it continues there, then
// close it. The place then means "body again, or next".
uint32_t qg_loop(qg_grammar *g);
void qg_loop_close(qg_grammar *g, uint32_t loop, uint32_t body, uint32_t next);
uint32_t qg_rule(qg_grammar *g);
void qg_define(qg_grammar *g, uint32_t rule, uint32_t start);
uint32_t qg_call(qg_grammar *g, uint32_t rule, uint32_t next);

// Fixed strings, each with its own continuation. Shared beginnings are merged.
typedef struct {
  const char *text;
  size_t len;
  uint32_t next;
} qg_word;
uint32_t qg_words(qg_grammar *g, qg_word *words, size_t count); // sorts words
// For a chain of qg_or(tail call, rest), share literal prefixes and calls
// to the whitespace rule at qg_finish if there is room.
void qg_share_prefixes(qg_grammar *g, uint32_t choice, uint32_t space);

// Checks the program, fixes its first rule and removes choices that could never
// be completed. Returns 0, or -1 with a reason: out of memory, too large, a
// rule that calls itself before reading a byte, or nothing that can match.
int qg_finish(qg_grammar *g, uint32_t root, char *error, size_t size);
uint32_t qg_places(const qg_grammar *g); // QG_MAX_PLACES once a builder failed

// ---- Running ---------------------------------------------------------------

typedef struct {
  uint32_t place, stack;
} qg_thread;
typedef struct {
  qg_thread *threads;
  uint32_t count, capacity;
} qg_state;
void qg_state_free(qg_state *s);
int qg_state_copy(qg_state *to, const qg_state *from); // 0, or -1 out of memory

// Holds the call stacks of the states it makes. Not for concurrent use.
typedef struct qg_run qg_run;
qg_run *qg_run_new(const qg_grammar *g);
void qg_run_free(qg_run *r);
int qg_failed(const qg_run *r); // an allocation failed; states are unreliable
void qg_start(qg_run *r, qg_state *s);
// Both return 1 and fill to when the grammar accepts the input, else 0.
// from and to must differ.
int qg_step(qg_run *r, const qg_state *from, uint8_t byte, qg_state *to);
int qg_step_token(qg_run *r, const qg_state *from, uint32_t id, qg_state *to);
// 1 when the text so far is complete.
int qg_complete(const qg_state *s);

// ---- Masks -----------------------------------------------------------------

// A vocabulary sorted by bytes. bytes returns an ID's bytes and sets special
// for an ID that never stands for its bytes; NULL leaves the ID out.
typedef struct qg_vocab qg_vocab;
typedef const uint8_t *(*qg_token_bytes)(void *context, uint32_t id, size_t *len, int *special);
qg_vocab *qg_vocab_new(uint32_t count, qg_token_bytes bytes, void *context);
void qg_vocab_free(qg_vocab *v);
int qg_vocab_special(const qg_vocab *v, uint32_t id);
uint32_t qg_vocab_ids(const qg_vocab *v); // the bits of a mask
// One ID: 1 and the state after it, or 0.
int qg_accept(qg_run *r, const qg_vocab *v, const qg_state *from, uint32_t id, qg_state *to);
// Sets bit id of allowed (qg_vocab_ids bits) for every ID the state accepts, clears
// the rest, and returns how many there are.
uint32_t qg_mask(qg_run *r, const qg_vocab *v, const qg_state *s, uint32_t *allowed);

#endif
