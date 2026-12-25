// Tells one copy of a model from another, wherever it is stored.
#ifndef QUENCH_MODEL_MARK_H
#define QUENCH_MODEL_MARK_H

// 12 hex digits, or an empty string when a file cannot be read.
void qd_model_mark(const char *dir, char out[13]);

#endif
