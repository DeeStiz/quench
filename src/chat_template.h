// Prompts from a checkpoint's own chat template, rendered as transformers'
// apply_chat_template() renders them. src/jinja.h runs the template.
#ifndef QUENCH_CHAT_TEMPLATE_H
#define QUENCH_CHAT_TEMPLATE_H

#include "chat.h"

#include <time.h>

typedef struct qc_template qc_template;
// Reads chat_template.jinja, or chat_template in tokenizer_config.json. NULL
// with the reason in error when there is none or it uses something that the
// interpreter doesn't support.
qc_template *qc_template_open(const char *directory, char *error, size_t error_size);
void qc_template_free(qc_template *p);
// Whether the text of the template that chats without tools use has this in it.
bool qc_template_names(const qc_template *p, const char *text);

typedef struct {
  const json_t *messages;  // as in the OpenAI API
  const json_t *tools;     // the same; NULL or empty for none
  const json_t *variables; // more for the template, such as enable_thinking; may be NULL
  bool generation_prompt;  // end with the start of the assistant's reply
  time_t now;              // for templates that print the date
} qc_template_input;
// Appends the prompt's IDs and, if text is not NULL, the prompt itself. Only
// the template's own text can become a control token: the name of one inside a
// message or a tool stays text. Returns 0, or -1 with the reason in error.
int qc_template_render(const qc_template *p, const qt_tokenizer *t, const qc_template_input *in,
                       qt_ids *ids, qc_buf *text, char *error, size_t error_size);

#endif
