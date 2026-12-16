// Qwen4 config.json checks that need no GPU (src/qwen4_config.c).
#pragma once

#include <stddef.h>
#include <stdint.h>

// Fills kinds[Q4_LAYERS] (QD_LINEAR or QD_ATTENTION) and the PLE layer, or
// returns -1 with the first setting the graph does not implement.
int qwen4_layer_kinds(const char *directory, uint8_t *kinds, uint32_t *ple_layer,
                      char *error, size_t size);
