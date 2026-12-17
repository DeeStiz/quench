// Qwen3-TTS talker and code predictor on Metal (docs/qwen3-tts.md, stage b).
//
// One engine runs one request at a time: qt_gpu_prefill feeds the prompt
// rows, then each qt_gpu_frame chooses the 16 codes of one 80 ms frame and
// feeds them back. A frame is one command buffer: the talker head and
// codebook-0 selection, the code predictor's 15 steps with on-GPU selection
// and embedding gathers, and the next talker step. Weights are BF16 bound in
// place from the mapped model file; activations and caches are float32.
#ifndef QUENCH_QWEN3_TTS_GPU_H
#define QUENCH_QWEN3_TTS_GPU_H

#include "qwen3_tts.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
  int greedy; // argmax for the talker and the predictor (upstream processors still apply)
  float temperature, sub_temperature;
  uint32_t top_k, sub_top_k;
  float repetition_penalty; // over earlier codebook-0 IDs of the request
  uint64_t seed;
} qt_sampling;

// Upstream's generation_config.json defaults: sample with temperature 0.9 and
// top-k 50 for both, repetition penalty 1.05, seed 0.
void qt_sampling_defaults(qt_sampling *s);
// The defaults overridden by directory/generation_config.json where present.
int qt_sampling_load(const char *directory, qt_sampling *s, char *error, size_t size);

typedef struct qt_gpu qt_gpu;

// max_positions bounds prompt rows plus frames per request (talker KV).
// The weights must outlive the engine.
qt_gpu *qt_gpu_open(const qt_weights *w, uint32_t max_positions, char *error, size_t size);
void qt_gpu_close(qt_gpu *g);

// Float32 [n, talker hidden] talker input rows. Resets the request (KV,
// repetition history, frame count). 0 or -1.
int qt_gpu_prefill(qt_gpu *g, const float *rows, uint32_t n);

// One frame. next_text is float32 [talker hidden], the text row added to this
// frame's codec embeddings (the next trailing text row, or tts_pad). force
// (optional, [groups]) teacher-forces the codes; the selection still runs.
// codes ([groups]) receives the frame. talker_logits ([talker vocab]) and
// predictor_logits ([groups-1][predictor vocab]) optionally receive the raw
// logits. Returns 1 when codebook 0 is EOS (nothing is fed; the request is
// over), 0 when the frame was fed, -1 on error.
int qt_gpu_frame(qt_gpu *g, const qt_sampling *s, const float *next_text, const int32_t *force,
                 int32_t *codes, float *talker_logits, float *predictor_logits);

// The talker's final-norm state the next frame starts from ([talker hidden]).
void qt_gpu_hidden(const qt_gpu *g, float *out);
// The uniforms the last frame drew ([groups], one per codebook).
const float *qt_gpu_uniforms(const qt_gpu *g);

typedef struct {
  double wall_ms, gpu_ms, encode_ms; // last submission
  uint32_t dispatches;               // last submission
  uint32_t position, frames;         // talker positions filled, frames fed
  uint64_t allocated;                // MTLDevice.currentAllocatedSize
} qt_gpu_stats;
void qt_gpu_get_stats(const qt_gpu *g, qt_gpu_stats *out);

// This process's Metal allocations on the default device and the device's
// recommended working set, for admission before qt_gpu_open.
void qt_gpu_device_memory(uint64_t *allocated, uint64_t *working_set);

#endif
