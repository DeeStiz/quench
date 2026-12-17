// Qwen3-TTS 12 Hz checkpoints (docs/qwen3-tts.md): configuration, the tensor
// layout every stage reads and the memory estimate quench check reports.
// Pure C23 plus jansson and the safetensors index (no Metal), so the planner
// and portable checks share it with the engine.
//
// A checkpoint directory holds config.json, generation_config.json,
// vocab.json, merges.txt and model.safetensors (talker, code predictor,
// speaker encoder) plus speech_tokenizer/ (the 12 Hz codec: config.json and
// model.safetensors). The family has Base (x-vector voice cloning, with a
// speaker encoder), CustomVoice (named speakers as codec-embedding rows) and
// VoiceDesign variants in 0.6B and 1.7B sizes; every dimension is read from
// config.json.
#ifndef QUENCH_QWEN3_TTS_H
#define QUENCH_QWEN3_TTS_H

#include <stddef.h>
#include <stdint.h>

typedef struct json_t json_t;

enum {
  QT_MAX_LAYERS = 64,
  QT_MAX_GROUPS = 32,    // codebooks per frame (num_code_groups)
  QT_MAX_NAMES = 48,     // languages or named speakers
  QT_MAX_SPK_BLOCKS = 8, // speaker encoder TDNN blocks
  QT_MAX_RATES = 8,      // codec upsampling stages
};

typedef enum { QT_BASE = 0, QT_CUSTOM_VOICE = 1, QT_VOICE_DESIGN = 2 } qt_variant;

// One decoder-only transformer stack (talker, code predictor, codec).
typedef struct {
  uint32_t layers, hidden, heads, kv_heads, head_dim, intermediate, vocab;
  float eps, theta;
} qt_stack;

typedef struct {
  char name[32];
  uint32_t id;
  char dialect[32]; // speakers only: the language row a dialect speaker uses
} qt_name;

typedef struct {
  qt_variant variant;
  char size[8]; // "1b7", "0b6"
  // Talker: text embeddings (text_vocab x text_hidden) projected to hidden,
  // codec embeddings (vocab x hidden) and a codec head over vocab.
  qt_stack talker;
  uint32_t text_vocab, text_hidden, groups;
  // Code predictor: predicts codebooks 1..groups-1 from the talker state.
  // predictor.vocab is the codebook size.
  qt_stack predictor;
  // Prompt and codec control IDs.
  uint32_t im_start, im_end, assistant, newline;
  uint32_t tts_bos, tts_eos, tts_pad;
  uint32_t codec_bos, codec_eos, codec_pad, codec_think, codec_nothink,
      codec_think_bos, codec_think_eos;
  qt_name languages[QT_MAX_NAMES], speakers[QT_MAX_NAMES];
  uint32_t language_count, speaker_count;
  // Speaker encoder (ECAPA-TDNN over a 128-bin log-mel), Base only.
  uint32_t spk_dim, mel_dim, spk_blocks, spk_attention, spk_scale, spk_se,
      spk_rate;
  uint32_t spk_channels[QT_MAX_SPK_BLOCKS], spk_kernels[QT_MAX_SPK_BLOCKS],
      spk_dilations[QT_MAX_SPK_BLOCKS];
  // Codec decoder: RVQ codebooks -> causal conv -> sliding-window
  // transformer -> ConvNeXt upsamplers -> Snake/transposed-conv vocoder.
  qt_stack codec;
  uint32_t codec_window, codebook_dim, codebook_size, quantizers, latent,
      decoder_dim, rate_count, ratio_count, sample_rate, samples_per_frame;
  uint32_t rates[QT_MAX_RATES], ratios[QT_MAX_RATES];
} qt_config;

// Parse config.json and speech_tokenizer/config.json (already loaded).
// 0, or -1 with a message naming the first missing or unsupported field.
int qt_config_parse(const json_t *config, const json_t *codec, qt_config *out,
                    char *error, size_t size);
// Load and parse both files from a checkpoint directory.
int qt_config_load(const char *directory, qt_config *out, char *error,
                   size_t size);
// 1 when directory/config.json declares model_type qwen3_tts.
int qt_is_checkpoint(const char *directory);
const char *qt_variant_name(qt_variant v);
// The row a language name (case-insensitive) selects, or -1. "auto" is -2.
int qt_language_id(const qt_config *c, const char *name);
// The codec row of a named CustomVoice speaker, or -1.
int qt_speaker_id(const qt_config *c, const char *name);

// The tensors the engine reads, in file order of use. dims[rank..2] are 1.
enum { QT_FILE_MODEL = 0, QT_FILE_CODEC = 1 };
enum { QT_BF16 = 1, QT_F32 = 2 };
typedef struct {
  char name[112];
  uint8_t file, dtype, rank;
  uint64_t dims[3];
} qt_tensor_spec;
typedef int (*qt_tensor_visit)(const qt_tensor_spec *t, void *ctx);
// Calls visit for every required tensor; stops at the first non-zero return
// and returns it.
int qt_each_tensor(const qt_config *c, qt_tensor_visit visit, void *ctx);

// Mapped checkpoint with every required tensor checked against the config
// (name, dtype and shape). Weights stay in the file mappings.
typedef struct qt_weights qt_weights;
qt_weights *qt_weights_open(const char *directory, char *error, size_t size);
void qt_weights_close(qt_weights *w);
const qt_config *qt_weights_config(const qt_weights *w);
// A required tensor's payload, or NULL for a name qt_each_tensor does not
// list. bytes and the spec are optional outputs.
const void *qt_tensor(const qt_weights *w, const char *name, uint64_t *bytes);
const void *qt_tensorf(const qt_weights *w, uint64_t *bytes, const char *fmt,
                       ...) __attribute__((format(printf, 3, 4)));
// The file mappings, for binding whole files as Metal buffers.
const void *qt_file_base(const qt_weights *w, int file, size_t *length);

// Memory for one engine that can hold frames codec frames per request.
typedef struct {
  uint64_t model_file, codec_file;  // safetensors bytes on disk
  uint64_t weights;                 // talker file mapped in full (Metal)
  uint64_t codec_weights;           // codec decoder tensors, copied
  uint64_t kv;                      // talker + predictor caches (float32)
  uint64_t scratch;                 // activations at the largest stage
  uint64_t total, largest_buffer;
  uint32_t frames, positions, chunk_frames;
} qt_memory_plan;
// QT_CODEC_CHUNK/CONTEXT are upstream's decode chunking; Quench's decoder
// streams with full causal state in blocks of QT_CODEC_BLOCK frames instead
// (src/qwen3_tts_cpu.h), which bounds its scratch whatever the length.
enum { QT_DEFAULT_FRAMES = 2048, QT_MAX_FRAMES = 8192, QT_PROMPT_POSITIONS = 512,
       QT_CODEC_CHUNK = 300, QT_CODEC_CONTEXT = 25, QT_CODEC_BLOCK = 25 };
// Floats in each of the codec decoder's four block buffers (the widest
// stage of QT_CODEC_BLOCK frames plus convolution history), and the
// decoder's whole scratch in bytes (those buffers, transformer rows and its
// key/value window).
uint64_t qt_codec_block_floats(const qt_config *c);
uint64_t qt_codec_scratch_plan(const qt_config *c);
int qt_plan(const char *directory, uint32_t frames, qt_memory_plan *p,
            char *error, size_t size);

#endif
