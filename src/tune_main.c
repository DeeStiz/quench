#include "tuning.h"
#include <stdio.h>

int main(int argc, char **argv) {
  int help = argc == 3 && !strcmp(argv[2], "--help");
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
