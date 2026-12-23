// Where models are on this Mac: Quench's own folder first, then the folders
// where other apps keep theirs, so nobody downloads a model twice. Nothing
// here writes to those folders.
#ifndef QUENCH_MODEL_DIRS_H
#define QUENCH_MODEL_DIRS_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
  char name[512];      // NAME, or PUBLISHER/NAME, as commands take it
  char dir[PATH_MAX];  // the checkpoint folder
  const char *app;     // whose folder it is in; NULL for Quench's own
  int copy;            // 1 + the index of an earlier model with the same last name, else 0
} qd_found_model;

// Quench's own folder: $QUENCH_MODELS, or ~/.quench/models without it.
void qd_models_root(char *out, size_t size);

// Every model folder, Quench's own first and each app's sorted by name. A
// folder reached twice, through a link, is listed once. One in another app's
// folder counts only when all its weight files are there. Free with free().
uint32_t qd_find_models(qd_found_model **out);

// The same for one folder, whoever it belongs to.
uint32_t qd_find_models_in(const char *root, qd_found_model **out);

// The model folder a command-line argument names: an existing directory or an
// absolute or ./ path as given, else that NAME or PUBLISHER/NAME in Quench's
// folder, else in another app's. A plain NAME also finds PUBLISHER/NAME. When
// there is none, the path it would have in Quench's folder. Writes into out.
const char *qd_model_dir(const char *arg, char *out, size_t size);

// What to call the model in dir: the folder's own name, or the repository's
// for a snapshot in the Hugging Face cache, whose folder is named by commit.
void qd_model_name(const char *dir, char *out, size_t size);

#endif
