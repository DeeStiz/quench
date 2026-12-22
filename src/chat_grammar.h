// The grammar of a whole reply (src/chat_grammar.c): reasoning, then content
// that is JSON or tool calls, written as the model's family writes them and as
// its reader in src/chat_<family>.c reads them.
#ifndef QUENCH_CHAT_GRAMMAR_H
#define QUENCH_CHAT_GRAMMAR_H

#include "chat.h"
#include "grammar.h"

enum {
  QC_CALLS_NONE,
  QC_CALLS_AUTO, // calls or content, as the model likes
  QC_CALLS_SOME, // one call or more, and no content
};

typedef struct {
  const json_t *schema;  // the content is JSON that satisfies it, or NULL
  int relax;             // skip what cannot be enforced instead of refusing it
  const json_t *tools;   // as in the request, or NULL
  const char *function;  // the only one that may be called, or NULL
  int calls;             // QC_CALLS_*
  int one_call;          // no second call
  int in_reasoning;      // as for qc_parser_new
} qc_reply_format;

// The grammar, or NULL with a reason. A call's arguments always follow its
// function's schema, as far as that can be enforced. A function that says
// "strict": true is refused when some part of its schema cannot.
qg_grammar *qc_reply_grammar(const qt_tokenizer *t, const qc_reply_format *f, char *error,
                             size_t error_size);
int qc_has_reply_grammar(int format); // by family, as qc_chat_ops_for_format

// The tokenizer's IDs for qg_accept and qg_mask; the tokenizer must outlive it.
qg_vocab *qc_reply_vocab(const qt_tokenizer *t);

#endif
