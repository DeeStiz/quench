#include "tuning.h"
#include "stage_device.h"
#include "program_path.h"
#include "version.h"
#include <stdio.h>

static int kernel_check(int argc, char **argv) {
  return argc == 3 && !strcmp(argv[1], "check") && !strcmp(argv[2], "--kernels");
}

int main(int argc, char **argv) {
  if (argc == 2 && quench_is_version_flag(argv[1])) {
    quench_print_version("quench-tune");
    return 0;
  }
  if (argc == 2 && !strcmp(argv[1], "tile-report")) {
    char path[PATH_MAX];
    return qd_beside_program("stages.metallib", path, sizeof path) || stage_tile_report(path);
  }
  if (kernel_check(argc, argv)) {
    char path[PATH_MAX];
    return qd_beside_program("stages.metallib", path, sizeof path) ||
           stage_check_kernels(path);
  }
  int help = (argc == 2 || argc == 3) &&
             (!strcmp(argv[argc - 1], "--help") || !strcmp(argv[argc - 1], "-h"));
  int result = help ? 0 : tune_command(argc, argv);
  if (help || result == 2)
    fputs("usage: quench hardware\n"
          "       quench tune [--refresh | --deep | --show | --explain]\n"
          "                   [--model MODEL [--kv-cache bf16|nvfp4] [--dflash "
          "DIR]] [--json]\n"
          "\n"
          "Times Qwen4's GPU code on this Mac, once per build of Quench, and "
          "saves the fastest\nchoices. Stop other GPU work first.\n"
          "\n"
          "  --refresh       Measure again\n"
          "  --deep          Measure again with more samples. With --model, also "
          "test drafting\n"
          "  --show          Show the saved result without measuring\n"
          "  --explain       Like --show, with every setting\n"
          "  --model MODEL   Also time prompts on this Qwen4 model\n"
          "  --kv-cache KV   The cache format to time it with, bf16 or nvfp4\n"
          "  --dflash DIR    Test this draft model too (needs --deep)\n"
          "  --json          Print the profile as JSON\n",
          help ? stdout : stderr);
  return result;
}
