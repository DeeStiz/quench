// Shared ABI version handshake for dynamically loaded quench-server lanes
// (quench_image_lane.dylib, quench_voice_lane.dylib, quench_embed_lane.dylib).
#ifndef QUENCH_LANE_ABI_H
#define QUENCH_LANE_ABI_H

#include <stdint.h>

enum { QUENCH_LANE_ABI_VERSION = 1u };

typedef enum {
  QD_LANE_PLUGIN_IMAGE = 1,
  QD_LANE_PLUGIN_VOICE = 2,
  QD_LANE_PLUGIN_EMBED = 3,
} qd_lane_plugin_kind;

typedef struct {
  uint32_t abi_version;
  uint32_t kind;
  uint32_t struct_bytes;
  const char *name;
} qd_lane_abi_info;

typedef const qd_lane_abi_info *(*qd_lane_abi_fn)(void);

// Loader return value for a lane built against a different ABI. The server
// logs the message and runs with that lane disabled; other failures stay fatal.
enum { QD_LANE_ABI_MISMATCH = -2 };

#define QUENCH_EXPORT_LANE_ABI(KIND, NAME, API_TYPE)                           \
  const qd_lane_abi_info *quench_lane_abi(void) {                              \
    static const qd_lane_abi_info k_info = {                                   \
        .abi_version = QUENCH_LANE_ABI_VERSION,                                \
        .kind = (uint32_t)(KIND),                                              \
        .struct_bytes = (uint32_t)sizeof(API_TYPE),                            \
        .name = (NAME),                                                        \
    };                                                                         \
    return &k_info;                                                            \
  }

#endif
