#include "tuning.h"
#include "version.h"
#include <stdio.h>

int main(int argc, char **argv) {
  if (argc == 2 && quench_is_version_flag(argv[1])) {
    quench_print_version("quench-tune");
    return 0;
  }
  int help = (argc == 2 || argc == 3) &&
             (!strcmp(argv[argc - 1], "--help") || !strcmp(argv[argc - 1], "-h"));
  int result = help ? 0 : tune_command(argc, argv);
  if (help || result == 2)
    fputs("usage: quench hardware\n"
          "       quench tune [--refresh | --deep | --show | --explain]\n"
          "                   [--model MODEL [--kv-cache bf16|nvfp4] [--dflash "
          "DIR]]\n"
          "Use --deep with --dflash. Only --show and --explain read profiles "
          "without tuning.\n",
          help ? stdout : stderr);
  return result;
}
