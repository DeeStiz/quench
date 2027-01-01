// quench-server --help, grouped. tests/options_doc_test.py checks that every
// option the parser accepts is here and in docs/server.md.
#include "docs_url.h"
#include "server_internal.h"

#include <stdio.h>

typedef struct {
  const char *option, *help; // help NULL starts a group
} help_line;

static const help_line k_help[] = {
    {"Common", NULL},
    {"--port N, --host ADDR", "Listening address (127.0.0.1:8090)"},
    {"--capacity [NAME=]N|max", "Context length; max is the most that fits (set per model)"},
    {"--dflash DIR", "Draft model for faster replies (Qwen4, Qwen3.8 27B, Muse Glimmer, LFM3, Gemma 4)"},
    {"--alt-model [NAME=]MODEL", "Another chat model to switch to; repeatable"},
    {"--models-dir DIR", "Offer every supported chat model in a folder"},
    {"--model-name NAME", "Name clients use for MODEL (its folder name)"},
    {"--api-key KEY", "Require this key"},
    {"--api-key-file PATH", "Read the key from a file"},
    {"--allow-origin ORIGIN", "Let this web page use the server; repeatable"},
    {"--plan", "Print the memory plan as JSON and exit"},
    {"--version", "Print the version"},

    {"Replies", NULL},
    {"--temperature T, --top-p P", "Sampling for requests that leave it out"},
    {"--top-k K, --presence-penalty X", "Sampling for requests that leave it out"},
    {"--repetition-penalty X", "Discourage repeats (1 disables, unavailable on NemoChonk)"},
    {"--reasoning-budget auto|coding|N|unlimited", "Defaults by model for short answers or coding, a Qwen4 target, or native"},
    {"--adaptive-reasoning", "Reason less on simple, routine requests (Qwen4)"},
    {"--step-reasoning", "Guide file lookups, budget tool steps and stop loops sooner"},
    {"--strict-model", "Reject unknown model names"},

    {"Speed", NULL},
    {"--dflash-max-rows [NAME=]N", "Most tokens checked per draft step"},
    {"--alt-dflash NAME=DIR", "Draft model for an --alt-model"},
    {"--bulk-copy", "Copy long passages faster (Qwen4 with a draft)"},
    {"--no-dspark", "Ignore Inkling's DSpark draft"},
    {"--nemo-mtp [NAME=]N", "Draft 1-3 tokens with NemoChonk's MTP head (off)"},
    {"--chunk N", "Prompt tokens per step, up to 2,048"},
    {"--prefill [NAME=]auto|bf16|int8", "Prompt precision; int8 is faster on an M5 (bf16)"},
    {"--optimize MODE", "auto, latency, throughput or memory"},
    {"--no-autotune", "Ignore saved quench tune settings"},
    {"--explain", "Print the settings tuning chose"},
    {"--keep-warm S", "Keep the GPU awake for S idle seconds (300)"},

    {"Memory and saved conversations", NULL},
    {"--kv-cache [NAME=]bf16|nvfp4|q8|k8v4", "Context precision; q8/k8v4/nvfp4 use less memory (bf16)"},
    {"--kv-profile FILE", "Qwen3.5: use qualified Q8 if BF16 lacks headroom at --capacity N"},
    {"--expert-memory [NAME=]auto|all|GIB", "Memory for experts, the rest on the SSD (auto)"},
    {"--gpu-budget-gib GIB", "GPU memory shared by all models (32)"},
    {"--allow-overcommit", "Load a model whose plan does not fit"},
    {"--plan-memory-gib GIB", "With --plan: plan for a Mac with this memory"},
    {"--plan-gpu-family N", "With --plan: plan for this Apple GPU family"},
    {"--park N, --park-gib [NAME=]GIB", "Idle conversations kept in memory (8, 8 GiB)"},
    {"--park-dir DIR", "Save prompt prefixes to disk, unencrypted"},
    {"--park-disk-gib GIB", "Disk space for --park-dir"},
    {"--qwen4-park-tokens N", "Save Qwen4 to disk in 8192-token steps up to N"},
    {"--glimmer-prefix-dir DIR", "The same for Muse Glimmer only"},
    {"--glimmer-prefix-gib GIB", "Disk space for --glimmer-prefix-dir"},
    {"--save-conversations", "Save whole Glimmer conversations there too, unencrypted"},
    {"--early-prefix-mark", "Save a reusable point early in each prompt"},
    {"--no-reuse", "Process every prompt from the start"},
    {"--cache-tokenizers", "Keep each model's tokenizer loaded"},

    {"Several requests at once", NULL},
    {"--queue-depth N", "Requests that may wait (64)"},
    {"--queue-wait S", "Longest wait in seconds (0, no limit)"},
    {"--queue-keepalive S", "Send waiting streams a comment every S seconds"},
    {"--preempt, --no-preempt", "Pause a long reply when another client waits (off)"},
    {"--preempt-slice-s S", "Shortest turn before a pause (0.5)"},
    {"--preempt-max-gib GIB", "Memory for one paused reply (2)"},
    {"--parallel N", "Threads accepting connections, 1-8"},

    {"Images, speech, video and other models", NULL},
    {"--image-model [NAME=]DIR", "FLUX.2 Klein images"},
    {"--image-staged", "Free image weights after each image"},
    {"--tts-model [NAME=]DIR", "Text to speech"},
    {"--tts-voice WAV", "Voice to clone with Qwen3-TTS"},
    {"--asr-model [NAME=]DIR", "Speech to text"},
    {"--video-model [NAME=]DIR", "LTX-2.5 video"},
    {"--embedding-model [NAME=]FILE", "EmbeddingGemma 2 text embeddings"},
    {"--decision-model [NAME=]DIR", "Nemotron Decision"},
    {"--decision-device metal|cpu", "Where Decision runs (metal)"},

    {"Coding tools", NULL},
    {"--compact-opencode-tools", "Shorten OpenCode's tool descriptions"},
    {"--stable-tool-context", "Sort named functions and shorten identical full file reads (default)"},
    {"--no-stable-tool-context", "Keep the checkpoint's original tool order and full reads"},
    {"--defer-opencode-background", "Run OpenCode's titles and checkpoints last"},
    {"--omlx-tool-descriptions", "Fill in missing tool descriptions as oMLX does"},

    {"Debugging", NULL},
    {"--record DIR", "Save full prompts and reply tokens for quench replay"},

    {"Files (found beside quench-server by default)", NULL},
    {"--metallib PATH", "Metal shader library"},
    {"--image-lane-lib PATH", "Image library"},
    {"--voice-lane-lib PATH", "Speech library"},
    {"--embedding-lane-lib PATH", "Embedding library"},
    {"--media-bin PATH", "quench-media, for video"},
};

int server_help(void) {
  puts("usage: quench-server MODEL [options]\n\n"
       "Serves OpenAI- and Anthropic-compatible APIs at http://127.0.0.1:8090/v1.\n"
       "MODEL is a folder, or the name of a model that quench list shows. MODEL is the\n"
       "only thing you need; quench serve MODEL also picks a draft model and a context\n"
       "that fits. Defaults are in brackets.\nDetails: " QD_DOCS "server.md");
  for (size_t i = 0; i < sizeof k_help / sizeof *k_help; ++i)
    if (k_help[i].help)
      printf("  %-32s %s\n", k_help[i].option, k_help[i].help);
    else
      printf("\n%s\n", k_help[i].option);
  return 0;
}
