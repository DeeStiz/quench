// The everyday commands: quench list, quench serve and quench run. They pick
// a matching DFlash2 draft and a context that fits this Mac, then hand over to
// quench-server; inference itself never runs in this process.
#include "cli.h"

#include "bench.h"
#include "coding_profile.h"
#include "gemma4_draft.h"
#include "gguf_model.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "model_dirs.h"
#include "model_family.h"
#include "model_plan.h"
#include "program_path.h"
#include "provider_policy.h"
#include "replay.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <limits.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum { DEFAULT_PORT = 8090, MIN_CONTEXT = 4096 };

void quench_help(FILE *out) {
  fputs("Quench runs language models on Apple silicon.\n\n"
        "usage: quench COMMAND [options]\n\n"
        "  list                       Show the models you have and whether they fit this Mac\n"
        "  search TEXT                Filter installed chat models by name or family\n"
        "  pull PUBLISHER/MODEL       Print an hf download command without running it\n"
        "  recommend [options]        Find a memory fit or a calibrated coding plan\n"
        "  doctor                     Check GPU support and local server files\n"
        "  top [--port N]             Show the active model and queue now\n"
        "  run MODEL [PROMPT]         Ask one question, or chat when there is no prompt\n"
        "  serve MODEL [options]      Start the OpenAI- and Anthropic-compatible server\n"
        "  optimize [MODEL] [options] Plan a serve command for a workload\n"
        "  check MODEL [options]      Show a model's memory use and longest context\n"
        "  check --kernels            Check Metal tile products without loading a model\n"
        "  qualify --report           Compare Metal backends without a model (JSON)\n"
        "  diagnose MODEL --report    Compare kernel choices and check a synthetic ledger (JSON)\n"
        "  bench MODEL [options]      Measure a model's speed, check its output and print a report\n"
        "  replay FILE [options]      Run recorded chats again and compare the replies\n"
#ifdef __APPLE__
        "  tune [options]             Measure this Mac and save faster Qwen4 settings\n"
        "  hardware                   Print this Mac's GPU details as JSON\n"
#endif
        "  inspect CHECKPOINT         Validate a checkpoint's files and print its sizes\n"
        "  backbone-manifest CHECKPOINT  Print where each backbone tensor is stored\n"
        "  version                    Print the version\n\n"
        "MODEL is a folder, or the name of one in ~/.quench/models ($QUENCH_MODELS\n"
        "overrides that folder) or in another app's folder, such as the Hugging Face\n"
        "cache. Add --help to a command for its options.\n",
        out);
}

static int run_usage(FILE *out, int status) {
  fputs("usage: quench run MODEL [PROMPT] [options]\n\n"
        "Without a prompt it starts a chat, or reads the prompt from a pipe. It uses\n"
        "a Quench server that already has the model, or starts one and stops it after.\n\n"
        "  --think            Make the model reason first, and show the reasoning\n"
        "  --no-think         Answer without reasoning first\n"
        "  --system TEXT      Set a system message\n"
        "  --max-tokens N     Limit the reply's length\n"
        "  --temperature T    0 for the most likely reply; higher varies more\n"
        "  --port N           Port to look for a running server on (default 8090)\n"
        "  --dflash DIR       Use this draft model\n"
        "  --no-draft         Do not look for a draft model\n\n"
        "Set QUENCH_API_KEY if the running server needs a key.\n",
        out);
  return status;
}

static int optimize_usage(FILE *out, int status) {
  fputs("usage: quench optimize MODEL --workload coding|chat|long-context|lean [options]\n"
        "       quench optimize --workload coding [--capacity N] [--port N] [--serve]\n\n"
        "Without MODEL, use the fastest calibrated coding plan that fits, or else the\n"
        "installed model that did best in our repair tests.\n"
        "Print a memory-checked serve command. No benchmark or server starts by default.\n"
        "  --reasoning-budget auto|coding|N|unlimited  Defaults by model for the workload\n"
        "                   (auto, used for lean) or for coding, a Qwen4 limit\n"
        "                   (1-1048576), or the native model default\n"
        "  --capacity N    Require this many positions instead of sizing automatically\n"
        "  --port N        Select the server port (default 8090)\n"
        "  --serve         Start the server instead of printing the command\n"
        "  --calibration-plan  Emit a coding trial as JSON with MODEL and --capacity.\n"
        "                   Accepts --dflash DIR and --dflash-max-rows N for trials.\n", out);
  return status;
}

static int serve_usage(FILE *out, int status) {
  fputs("usage: quench serve MODEL [options]\n\n"
        "Starts quench-server with a matching draft model when you have one, and a\n"
        "context that fits this Mac. It listens on http://127.0.0.1:8090/v1.\n\n"
        "  --port N           Listen on another port\n"
        "  --capacity N|max   Set the context length, or use the most that fits\n"
        "  --kv-profile FILE  Use measured Qwen3.5 KV settings; skips draft discovery\n"
        "  --workspace-cache DIR  Save unencrypted prompt prefixes in a private folder\n"
        "  --dflash DIR       Use this draft model\n"
        "  --no-draft         Do not look for a draft model\n"
        "  --dry-run          Print the quench-server command and exit\n\n"
        "--workspace-cache sets --early-prefix-mark, --park-dir and --park-disk-gib\n"
        "(default 4). Don't combine it with --no-reuse, another --park-dir,\n"
        "--glimmer-prefix-dir or --glimmer-prefix-gib.\n\n"
        "Every quench-server option works too. See quench-server --help.\n",
        out);
  return status;
}

double cli_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

// ---- Installed models ----

// A path as people write it, with ~ for the home folder.
static const char *short_path(const char *path, char *out, size_t size) {
  const char *home = getenv("HOME");
  size_t n = home ? strlen(home) : 0;
  int inside = n > 1 && !strncmp(path, home, n) && path[n] == '/';
  snprintf(out, size, "%s%s", inside ? "~" : "", path + (inside ? n : 0));
  return out;
}

static json_t *load_config(const char *dir) {
  char path[PATH_MAX];
  if (snprintf(path, sizeof path, "%s/config.json", dir) >= (int)sizeof path)
    return NULL;
  return qd_load_model_json(path, 0, NULL);
}

static json_int_t config_int(const json_t *config, const char *key) {
  const json_t *v = json_object_get(config, key);
  if (!v)
    v = json_object_get(json_object_get(config, "text_config"), key);
  return json_integer_value(v);
}

// A DFlash2 draft has its settings in dflash_config or, in Liquid's, beside
// the rest. Gemma 4's drafts are a model type of their own.
static int is_draft_config(const json_t *config) {
  return json_is_object(json_object_get(config, "dflash_config")) ||
         json_is_integer(json_object_get(config, "selector_rank")) ||
         gemma4_is_draft(config, NULL);
}

// Whether a draft's config names a target of this shape.
static int drafts_for(const json_t *draft, json_int_t hidden, json_int_t vocab) {
  uint32_t target;
  if (gemma4_is_draft(draft, &target))
    return target == hidden;
  return is_draft_config(draft) && config_int(draft, "hidden_size") == hidden &&
         config_int(draft, "vocab_size") == vocab;
}

static int is_draft(const char *dir) {
  json_t *config = load_config(dir);
  int draft = is_draft_config(config);
  json_decref(config);
  return draft;
}

// ---- Choosing settings ----

typedef struct {
  char draft[PATH_MAX]; // empty for none
  uint32_t others;      // further drafts that match
  int measured;         // the draft is in k_measured_drafts
  uint32_t capacity;    // 0 keeps the server's default
  qd_arch arch;
} settings;

// The draft that measured fastest for a family (docs/experiments.md), or the
// only one the graded repairs ran with.
static const struct {
  qd_arch arch;
  const char *name;
} k_measured_drafts[] = {{QD_ARCH_QWEN4, "Qwen4-35B-A3B-DFlash2-r12"},
                         {QD_ARCH_MUSE_GLIMMER, "Muse-Glimmer-1.5-30B-INT4-assistant"},
                         {QD_ARCH_QWEN35, "Qwen3.8-27B-DFlash2"}};

static int is_measured_draft(qd_arch arch, const char *dir) {
  char name[PATH_MAX];
  qd_model_name(dir, name, sizeof name);
  for (size_t i = 0; i < sizeof k_measured_drafts / sizeof *k_measured_drafts; ++i)
    if (k_measured_drafts[i].arch == arch && !strcmp(k_measured_drafts[i].name, name))
      return 1;
  return 0;
}

// The draft in the target's companions folder. Otherwise the family's measured
// one, else the newest (by its config.json), beside the target or among the
// installed models, that has the target's shape and that the planner accepts. A draft only proposes tokens, so a poor match
// costs speed and never changes what the target picks.
static void find_draft(const char *target, qd_plan_context *plan, const qd_plan_options *given,
                       settings *s) {
  const qd_hardware *hw = given->hardware;
  const qd_provider_policy *pol = qd_provider_policy_for_arch(s->arch);
  json_t *config = qd_policy_has(pol, QD_CAP_DFLASH) ? load_config(target) : NULL;
  json_int_t hidden = config_int(config, "hidden_size"), vocab = config_int(config, "vocab_size");
  json_decref(config);
  if (!hidden || !vocab || (s->arch == QD_ARCH_GEMMA4 &&
                            !gemma4_draft_by_default((uint32_t)hidden, qd_gguf_known(target))))
    return;
  char beside[PATH_MAX], why[512];
  qd_plan_options companion = *given;
  qd_memory_plan plan_beside;
  companion.dflash_dir = beside;
  if (snprintf(beside, sizeof beside, "%s/companions", target) < (int)sizeof beside &&
      !access(beside, R_OK) && !qd_plan_eval(plan, &companion, &plan_beside, why, sizeof why) &&
      !(hw && qd_plan_fit(&plan_beside, hw) == QD_FIT_NO)) {
    snprintf(s->draft, sizeof s->draft, "%s", beside);
    return;
  }
  snprintf(beside, sizeof beside, "%s", target);
  size_t end = strlen(beside);
  while (end > 1 && beside[end - 1] == '/')
    beside[--end] = 0;
  char *slash = strrchr(beside, '/');
  if (slash)
    slash[slash == beside] = 0;
  else
    snprintf(beside, sizeof beside, ".");
  qd_found_model *lists[2];
  uint32_t counts[2] = {qd_find_models(&lists[0]), qd_find_models_in(beside, &lists[1])};
  time_t newest = 0;
  uint32_t found = 0;
  for (int r = 0; r < 2; ++r) {
    for (uint32_t i = 0; i < counts[r]; ++i) {
      const char *dir = lists[r][i].dir;
      char file[PATH_MAX], error[512];
      struct stat st;
      int ok = snprintf(file, sizeof file, "%s/config.json", dir) < (int)sizeof file &&
               !stat(file, &st);
      // A folder beside the target may be in the first list too.
      for (uint32_t j = 0; r && ok && j < counts[0]; ++j) {
        struct stat other;
        ok = stat(lists[0][j].dir, &other) || stat(dir, &st) || other.st_dev != st.st_dev ||
             other.st_ino != st.st_ino;
      }
      if (!ok || stat(file, &st))
        continue;
      json_t *draft = load_config(dir);
      ok = drafts_for(draft, hidden, vocab);
      json_decref(draft);
      qd_plan_options o = *given;
      o.dflash_dir = dir;
      qd_memory_plan p;
      if (!ok || qd_plan_eval(plan, &o, &p, error, sizeof error) ||
          (hw && qd_plan_fit(&p, hw) == QD_FIT_NO))
        continue;
      ++found;
      int measured = is_measured_draft(s->arch, dir);
      if (measured > s->measured || (measured == s->measured && st.st_mtime > newest)) {
        newest = st.st_mtime;
        s->measured = measured;
        snprintf(s->draft, sizeof s->draft, "%s", dir);
      }
    }
  }
  free(lists[0]);
  free(lists[1]);
  s->others = found ? found - 1 : 0;
}

static const qd_plan_options k_defaults = {.kv_nvfp4 = -1, .mtp_depth = -1};

// Fills the settings the user left open, planning with those in given. 0, or
// an exit status with a message.
static int choose(const char *dir, qd_plan_options given, int want_draft, settings *s) {
  *s = (settings){0};
  char error[1024];
  s->arch = qd_detect_arch(dir, error, sizeof error);
  if (s->arch == QD_ARCH_UNKNOWN) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  // The server's --nemo-mtp choice only overrides the draft policy for a
  // registered NemoChonk. Other families retain their usual defaults.
  if (given.mtp_depth > 0 && s->arch != QD_ARCH_MISTRAL5)
    given.mtp_depth = -1;
  qd_plan_context *plan = qd_plan_open(dir, error, sizeof error);
  if (!plan)
    return 0; // no planner for this checkpoint: the server decides
  qd_hardware hw;
  const qd_hardware *known = qd_hardware_probe(&hw) ? NULL : &hw;
  given.hardware = known;
  if (want_draft && !given.dflash_dir)
    find_draft(dir, plan, &given, s);
  if (!given.capacity && known) {
    qd_plan_options o = given;
    if (s->draft[0])
      o.dflash_dir = s->draft;
    // Before the SSD, a shorter context.
    if (!o.expert_bytes)
      o.expert_bytes = QD_EXPERTS_ALL;
    qd_memory_plan p;
    if (!qd_plan_eval(plan, &o, &p, error, sizeof error) && qd_plan_fit(&p, known) == QD_FIT_NO) {
      s->capacity = qd_plan_max_capacity(plan, &o, known, QD_FIT_YES);
      if (s->capacity < MIN_CONTEXT)
        s->capacity = qd_plan_max_capacity(plan, &o, known, QD_FIT_TIGHT);
      o.expert_bytes = given.expert_bytes;
      if (s->capacity < MIN_CONTEXT && !qd_plan_eval(plan, &o, &p, error, sizeof error) &&
          qd_plan_fit(&p, known) != QD_FIT_NO) {
        fprintf(stderr, "This model is larger than memory. %.1f of %.1f GiB of its experts stay in "
                        "memory, and the others are read from the SSD.\n",
                (double)p.experts / (1 << 30), (double)p.expert_all / (1 << 30));
        s->capacity = 0; // the server plans the same
      } else if (s->capacity < MIN_CONTEXT) {
        fprintf(stderr,
                "This model needs more memory than this Mac can give its GPU.\n"
                "Run `quench check %s` for the figures, or choose a smaller model.\n", dir);
        qd_plan_close(plan);
        return 1;
      }
    }
  }
  qd_plan_close(plan);
  return 0;
}

void cli_print_command(FILE *out, const char *const *args) {
  for (int i = 0; args[i]; ++i) {
    const char *s = args[i];
    if (i)
      fputc(' ', out);
    if (*s && !s[strspn(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-")]) {
      fputs(s, out);
      continue;
    }
    fputc('\'', out);
    for (; *s; ++s)
      if (*s == '\'')
        fputs("'\\''", out);
      else
        fputc(*s, out);
    fputc('\'', out);
  }
  fputc('\n', out);
}

static int repo_id(const char *s) {
  const char *slash = strchr(s, '/');
  return slash && slash != s && slash[1] && !strchr(slash + 1, '/') &&
         !s[strspn(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-")] &&
         !strchr(".-", *s) && !strchr(".-", slash[-1]) && !strchr(".-", slash[1]) &&
         !strchr(".-", s[strlen(s) - 1]) && !strstr(s, "..") && !strstr(s, "--");
}

static int download_command(FILE *out, const char *repo, const char *folder) {
  char root[PATH_MAX], path[PATH_MAX];
  qd_models_root(root, sizeof root);
  if (snprintf(path, sizeof path, "%s%s/%s", root[0] == '-' ? "./" : "", root, folder) >=
      (int)sizeof path) {
    fputs("Model directory path is too long.\n", stderr);
    return 1;
  }
  const char *args[] = {"hf", "download", repo, "--local-dir", path, NULL};
  cli_print_command(out, args);
  return 0;
}

static void print_download(FILE *out, const char *arg) {
  if (arg && repo_id(arg))
    fputs("To download it:\n  ", out);
  else {
    arg = "mlx-community/Qwen3.5-4B-4bit";
    fputs("Download one first. This one is 3 GB and runs on most Macs:\n  ", out);
  }
  download_command(out, arg, strchr(arg, '/') + 1);
}

// The model's folder, without a trailing slash. 0 when it exists; otherwise
// 1 after a message with what is installed.
int cli_find_model(const char *arg, char *dir, size_t size) {
  struct stat st;
  qd_model_dir(arg, dir, size);
  size_t n = strlen(dir);
  while (n > 1 && dir[n - 1] == '/')
    dir[--n] = 0;
  int missing = stat(dir, &st) || !S_ISDIR(st.st_mode);
  char where[PATH_MAX], name[PATH_MAX];
  qd_found_model *models;
  uint32_t count = qd_find_models(&models), shown = 0;
  if (!missing) {
    for (uint32_t i = 0; i < count; ++i)
      if (models[i].app && !strcmp(models[i].dir, dir) && strcmp(arg, dir))
        fprintf(stderr, "Using the copy from %s: %s\n", models[i].app,
                short_path(dir, where, sizeof where));
    free(models);
    return 0;
  }
  int path = arg[0] == '/' || arg[0] == '.';
  fprintf(stderr, path ? "No model at %s.\n" : "No model named %s on this Mac.\n", arg);
  qd_model_name(arg, name, sizeof name);
  int similar = 0;
  for (uint32_t i = 0; i < count; ++i) {
    char error[256], other[PATH_MAX];
    if (qd_detect_arch(models[i].dir, error, sizeof error) == QD_ARCH_UNKNOWN)
      continue;
    fprintf(stderr, "%s  %s\n", shown++ ? "" : "Installed models:\n", models[i].name);
    qd_model_name(models[i].name, other, sizeof other);
    similar |= !strcmp(name, other);
  }
  free(models);
  if (similar && !path)
    fprintf(stderr, "To use the installed %s, leave out the publisher.\n", name);
  if (!shown || (!path && strchr(arg, '/')))
    print_download(stderr, arg);
  return 1;
}

// ---- quench list ----

uint64_t cli_folder_bytes(const char *dir) {
  uint64_t bytes = 0;
  DIR *d = opendir(dir);
  for (struct dirent *e; d && (e = readdir(d));) {
    char path[PATH_MAX];
    struct stat st;
    if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) < (int)sizeof path &&
        !stat(path, &st) && S_ISREG(st.st_mode))
      bytes += (uint64_t)st.st_size;
  }
  if (d)
    closedir(d);
  return bytes;
}

static int contains_text(const char *s, const char *query) {
  size_t n = strlen(query);
  for (; *s; ++s)
    if (!strncasecmp(s, query, n))
      return 1;
  return 0;
}

static int list_main(int argc, char **argv) {
  const char *query = NULL;
  if (!strcmp(argv[1], "search")) {
    if (argc != 3 || !*argv[2] || argv[2][0] == '-') {
      int help = argc == 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"));
      fputs("usage: quench search TEXT\nSearch installed chat models by name or family.\n",
            help ? stdout : stderr);
      return help ? 0 : 2;
    }
    query = argv[2];
  } else if (argc > 2) {
    int help = argc == 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"));
    fputs("usage: quench list\n\n"
          "Shows the chat models in ~/.quench/models ($QUENCH_MODELS overrides that folder)\n"
          "and those that other apps have downloaded, and whether each fits this Mac at\n"
          "the server's default context.\n",
          help ? stdout : stderr);
    return help ? 0 : 2;
  }
  qd_found_model *models;
  uint32_t count = qd_find_models(&models), shown = 0, drafts = 0, rest = 0;
  qd_hardware hw;
  int known = !qd_hardware_probe(&hw);
  int width = 5, others = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if ((int)strlen(models[i].name) > width)
      width = (int)strlen(models[i].name);
    others |= models[i].app != NULL;
  }
  for (uint32_t i = 0; i < count; ++i) {
    const char *dir = models[i].dir;
    char error[1024], fits[64] = "unknown";
    qd_arch arch = qd_detect_arch(dir, error, sizeof error);
    if (query && !contains_text(models[i].name, query) &&
        (arch == QD_ARCH_UNKNOWN || !contains_text(qd_provider_policy_for_arch(arch)->display_name, query))) {
      models[i].dir[0] = 0;
      continue;
    }
    qd_plan_context *plan = arch == QD_ARCH_UNKNOWN ? NULL : qd_plan_open(dir, error, sizeof error);
    if (!plan) {
      if (is_draft(dir))
        ++drafts;
      else if (!models[i].app)
        ++rest;
      models[i].dir[0] = 0; // not shown
      continue;
    }
    qd_plan_options o = {.kv_nvfp4 = -1, .mtp_depth = -1, .hardware = known ? &hw : NULL};
    qd_memory_plan p;
    if (known && !qd_plan_eval(plan, &o, &p, error, sizeof error)) {
      qd_fit fit = qd_plan_fit(&p, &hw);
      uint32_t most = fit == QD_FIT_NO ? qd_plan_max_capacity(plan, &o, &hw, QD_FIT_TIGHT) : 0;
      if (fit != QD_FIT_NO)
        snprintf(fits, sizeof fits, "%s", p.experts            ? "with the SSD"
                                           : fit == QD_FIT_YES ? "yes"
                                                               : "tightly");
      else if (most >= MIN_CONTEXT)
        snprintf(fits, sizeof fits, "up to %u tokens", most);
      else
        snprintf(fits, sizeof fits, "no");
    }
    qd_plan_close(plan);
    if (!shown++)
      printf("%-*s  %-20s %9s  %-*s%s\n", width, "MODEL", "FAMILY", "SIZE", others ? 21 : 0,
             "FITS THIS MAC", others ? "FROM" : "");
    printf("%-*s  %-20s %6.1f GB  %-*s%s\n", width, models[i].name,
           qd_provider_policy_for_arch(arch)->display_name, (double)cli_folder_bytes(dir) / 1e9,
           models[i].app ? 21 : 0, fits, models[i].app ? models[i].app : "");
  }
  for (uint32_t i = 0; i < count; ++i) {
    char a[PATH_MAX], b[PATH_MAX], name[PATH_MAX];
    const qd_found_model *first = models[i].copy ? &models[models[i].copy - 1] : NULL;
    if (!first || !first->dir[0] || !models[i].dir[0])
      continue;
    qd_model_name(models[i].name, name, sizeof name);
    printf("\nTwo folders are named %s. Quench uses the first:\n  %s\n  %s\n", name,
           short_path(first->dir, a, sizeof a), short_path(models[i].dir, b, sizeof b));
  }
  free(models);
  if (query && !shown) {
    puts("No matching installed chat models.");
    return 0;
  }
  if (!shown) {
    char root[PATH_MAX], where[PATH_MAX];
    qd_models_root(root, sizeof root);
    printf("No chat models in %s or in other apps' folders.\n", short_path(root, where, sizeof where));
    print_download(stdout, NULL);
    return 0;
  }
  if (drafts)
    printf("\n%u draft model%s found. quench run and quench serve use a matching one.\n", drafts,
           drafts == 1 ? "" : "s");
  if (rest)
    printf("%s%u other folder%s not supported for chat.\n", drafts ? "" : "\n", rest,
           rest == 1 ? " is" : "s are");
  return 0;
}

// ---- Starting the server ----

// Prints what was chosen and appends it to args. Returns the new count.
static int add_settings(const settings *s, const char **args, int n, char *capacity, size_t size) {
  if (s->draft[0]) {
    char name[PATH_MAX];
    qd_model_name(s->draft, name, sizeof name);
    fprintf(stderr, "Draft model: %s", strcmp(name, "companions") ? name : "in the model's companions folder");
    if (s->others)
      fprintf(stderr, " (%s of %u; choose with --dflash)",
              s->measured ? "the one we measured" : "newest", s->others + 1);
    fputc('\n', stderr);
    args[n++] = "--dflash";
    args[n++] = s->draft;
  }
  if (s->capacity) {
    fprintf(stderr, "Context: %u tokens, the most that fits this Mac\n", s->capacity);
    snprintf(capacity, size, "%u", s->capacity);
    args[n++] = "--capacity";
    args[n++] = capacity;
  }
  return n;
}

static unsigned long decimal(const char *s) {
  return *s && !s[strspn(s, "0123456789")] ? strtoul(s, NULL, 10) : 0;
}

int cli_memory_budget(qd_hardware *hw, qd_hardware *available) {
  if (qd_hardware_probe(hw) || !hw->memory) {
    fputs("Cannot determine this machine's memory.\n", stderr);
    return -1;
  }
#ifdef __APPLE__
  uint64_t elsewhere;
  if (!hw->working_set || !hw->max_buffer || qd_memory_elsewhere_checked(&elsewhere)) {
    fputs("Cannot measure Metal limits or memory held by other apps.\n", stderr);
    return -1;
  }
#else
  uint64_t elsewhere = qd_memory_elsewhere(); // Model-free portable checks use estimated limits.
#endif
  *available = *hw;
  qd_hardware_beside(available, elsewhere);
  return 0;
}

void cli_print_memory(FILE *out, const qd_memory_plan *p, const qd_hardware *available) {
  const double gib = 1ull << 30;
  uint64_t budget = qd_hardware_gpu_limit(available);
  fprintf(out, "Planned GiB for weights %.2f, drafts %.2f, state %.2f, KV %.2f, scratch %.2f",
          p->weights / gib, p->draft_weights / gib, p->state / gib, p->kv / gib, p->scratch / gib);
  if (p->experts)
    fprintf(out, ", resident experts %.2f", p->experts / gib);
  if (p->media)
    fprintf(out, ", media %.2f", p->media / gib);
  fprintf(out, ".\n%.2f GiB total, %.2f GiB GPU budget beside other apps (%.2f GiB with headroom).\n",
          p->total / gib, budget / gib, (budget - budget / 8) / gib);
}

static int fits_exactly(qd_plan_context *plan, const qd_plan_options *o, const qd_hardware *available) {
  char error[512];
  qd_memory_plan p;
  return !qd_plan_eval(plan, o, &p, error, sizeof error) && p.capacity == o->capacity &&
         qd_plan_fit(&p, available) == QD_FIT_YES;
}

void cli_fit_advice(qd_plan_context *plan, qd_plan_options o, const qd_hardware *available) {
  if (o.dflash_dir) {
    qd_plan_options base = o;
    base.dflash_dir = NULL;
    if (fits_exactly(plan, &base, available)) {
      fprintf(stderr, "Try %u positions without the external draft. That plan fits with headroom.\n",
              o.capacity);
      return;
    }
  }
  uint32_t fits = qd_plan_max_capacity(plan, &o, available, QD_FIT_YES);
  if (fits >= MIN_CONTEXT && fits < o.capacity) {
    o.capacity = fits;
    // Recheck with the server's hardware and expert residency defaults.
    if (fits_exactly(plan, &o, available)) {
      fprintf(stderr, "Try --capacity %u to fit with headroom.\n", fits);
      return;
    }
  }
  fputs("Free memory in other apps, try a lower-bit quantization or choose a smaller model.\n", stderr);
}

static int recommend(uint32_t capacity) {
  qd_hardware hw, available;
  if (cli_memory_budget(&hw, &available))
    return 1;
  qd_plan_options o = k_defaults;
  o.kv_nvfp4 = QD_KV_BF16;
  o.capacity = capacity;
  o.hardware = &hw;
  qd_found_model *models;
  uint32_t count = qd_find_models(&models), best = count;
  qd_memory_plan smallest = {.total = UINT64_MAX};
  for (uint32_t i = 0; i < count; ++i) {
    char error[512];
    qd_plan_context *plan = qd_plan_open(models[i].dir, error, sizeof error);
    if (!plan)
      continue;
    qd_memory_plan p;
    if (!qd_plan_eval(plan, &o, &p, error, sizeof error) && p.capacity == capacity &&
        p.total < smallest.total && qd_plan_fit(&p, &available) == QD_FIT_YES) {
      smallest = p;
      best = i;
    }
    qd_plan_close(plan);
  }
  if (best == count)
    fprintf(stderr, "No installed model fits with headroom at %u positions. "
                    "Try a shorter context or a lower-bit quantization. See quench list.\n", capacity);
  else {
    printf("%s: %.2f GiB at %u positions (BF16 KV, no external draft)\n  %s\n",
           models[best].name, (double)smallest.total / (1ull << 30), capacity, models[best].dir);
    cli_print_memory(stdout, &smallest, &available);
  }
  free(models);
  return best == count;
}

static int doctor(void) {
  qd_hardware hw;
  if (qd_hardware_probe(&hw)) {
    fputs("Cannot read hardware information.\n", stderr);
    return 1;
  }
  qd_gpu_support gpu;
  qd_hardware_support(&hw, &gpu);
  qd_hardware_beside(&hw, qd_memory_elsewhere());
  printf("%s\nGPU budget beside other apps: %.2f GiB\n", gpu.summary,
         (double)qd_hardware_gpu_limit(&hw) / (1ull << 30));
  int failed = !qd_hardware_runs_engine(&hw);
  const char *files[] = {"quench-server", "stages.metallib"};
  for (int i = 0; i < 2; ++i) {
    char path[PATH_MAX];
    struct stat st;
    int ok = !qd_beside_program(files[i], path, sizeof path) && !stat(path, &st) &&
             S_ISREG(st.st_mode) && st.st_size && !access(path, i ? R_OK : X_OK);
    printf("%s: %s\n", files[i], ok ? "ok" : "missing or unusable");
    failed |= !ok;
  }
  return failed;
}

// How a workload plan was asked for: with a model, or by quench optimize or
// recommend without one. A recommendation prints its details on stdout.
enum { NAMED, OPTIMIZE, RECOMMEND };

static int optimize(const char *dir, const char *work, const char *reasoning, uint32_t budget,
                    qd_plan_options o, const char *port, int launch, int unnamed);
static int coding_plan(uint32_t capacity, int unnamed, int launch, const char *port);

static int optimize_main(int argc, char **argv) {
  const char *work = NULL, *port = NULL, *reasoning = NULL;
  uint32_t budget = 0, rows = 0;
  int launch = 0, calibrate = 0;
  const char *draft = NULL;
  qd_plan_options o = {.kv_nvfp4 = QD_KV_BF16, .mtp_depth = -1};
  if (argc == 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h")))
    return optimize_usage(stdout, 0);
  int implicit = argc < 3 || argv[2][0] == '-';
  for (int i = implicit ? 2 : 3; i < argc; ++i) {
    const char *a = argv[i];
    if (!strcmp(a, "--help") || !strcmp(a, "-h"))
      return optimize_usage(stdout, 0);
    if (!strcmp(a, "--calibration-plan") && !calibrate) {
      calibrate = 1;
      continue;
    }
    if (!strcmp(a, "--serve") && !launch) {
      launch = 1;
      continue;
    }
    if (++i == argc)
      return optimize_usage(stderr, 2);
    const char *v = argv[i];
    unsigned long n = decimal(v);
    if (!strcmp(a, "--dflash") && !draft && *v)
      draft = v;
    else if (!strcmp(a, "--dflash-max-rows") && !rows && n && n <= UINT32_MAX)
      rows = (uint32_t)n;
    else if (!strcmp(a, "--workload") && !work)
      work = v;
    else if (!strcmp(a, "--reasoning-budget") && !reasoning && !qd_parse_reasoning_budget(v, &budget))
      reasoning = v;
    else if (!strcmp(a, "--port") && !port && n && n <= UINT16_MAX)
      port = v;
    else if (!strcmp(a, "--capacity") && !o.capacity && n >= MIN_CONTEXT && n < UINT32_MAX)
      o.capacity = (uint32_t)n;
    else
      return optimize_usage(stderr, 2);
  }
  if (!work || (!calibrate && (draft || rows)))
    return optimize_usage(stderr, 2);
  if (implicit) {
    if (strcmp(work, "coding") || reasoning || calibrate)
      return optimize_usage(stderr, 2);
    return coding_plan(o.capacity, OPTIMIZE, launch, port);
  }
  if (calibrate) {
    if (strcmp(work, "coding") || !o.capacity || launch || port || (rows && !draft) ||
        (budget && budget != QD_REASONING_AUTO))
      return optimize_usage(stderr, 2);
    return qd_coding_calibration(argv[2], o.capacity, reasoning ? reasoning : "unlimited", draft, rows);
  }
  if (strcmp(work, "coding") && strcmp(work, "lean") && strcmp(work, "chat") &&
      strcmp(work, "long-context"))
    return optimize_usage(stderr, 2);
  char dir[PATH_MAX];
  if (cli_find_model(argv[2], dir, sizeof dir))
    return 1;
  return optimize(dir, work, reasoning, budget, o, port, launch, NAMED);
}

static int optimize(const char *dir, const char *work, const char *reasoning, uint32_t budget,
                    qd_plan_options o, const char *port, int launch, int unnamed) {
  int lean = !strcmp(work, "lean"), coding = lean || !strcmp(work, "coding");
  int longest = !strcmp(work, "long-context");
  if (lean && !reasoning) {
    reasoning = "auto";
    budget = QD_REASONING_AUTO;
  }
  if (coding && !lean && budget == QD_REASONING_AUTO) {
    reasoning = "coding";
    budget = QD_REASONING_CODING;
  }
  char server[PATH_MAX], error[1024], capacity[16];
  qd_hardware hw, available;
  if (cli_memory_budget(&hw, &available))
    return 1;
  if (qd_beside_program("quench-server", server, sizeof server) || access(server, X_OK)) {
    fputs("Cannot find an executable quench-server beside quench. Build it with make all.\n", stderr);
    return 1;
  }
  qd_plan_context *plan = qd_plan_open(dir, error, sizeof error);
  if (!plan) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  o.hardware = &hw;
  qd_memory_plan p;
  if (qd_plan_eval(plan, &o, &p, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    if (o.capacity > qd_plan_position_limit(plan, NULL))
      cli_fit_advice(plan, o, &available);
    qd_plan_close(plan);
    return 1;
  }
  if (!o.capacity) {
    uint32_t fits = qd_plan_max_capacity(plan, &o, &available, QD_FIT_YES);
    o.capacity = fits;
    if (coding)
      o.capacity = qd_plan_recommended(p.arch, fits, 0, &hw);
    else if (!longest && p.capacity < fits)
      o.capacity = p.capacity;
    if (o.capacity < MIN_CONTEXT) {
      fprintf(stderr, "Not enough memory with headroom. Up to %u positions fit beside other apps.\n", fits);
      cli_print_memory(stderr, &p, &available);
      fputs("Free memory in other apps, try a lower-bit quantization or choose a smaller model.\n", stderr);
      qd_plan_close(plan);
      return 1;
    }
  }
  settings s = {.arch = p.arch};
  if (!longest && (p.arch == QD_ARCH_QWEN4 || unnamed)) {
    find_draft(dir, plan, &o, &s);
    if (s.measured) {
      o.dflash_dir = s.draft;
      if (qd_plan_eval(plan, &o, &p, error, sizeof error) || p.capacity != o.capacity ||
          qd_plan_fit(&p, &available) != QD_FIT_YES)
        o.dflash_dir = NULL;
    }
  }
  int failed = qd_plan_eval(plan, &o, &p, error, sizeof error);
  if (failed || p.capacity != o.capacity || qd_plan_fit(&p, &available) != QD_FIT_YES) {
    fprintf(stderr, "%s\n", failed ? error : "The selected context does not fit with headroom.");
    if (!failed) {
      cli_print_memory(stderr, &p, &available);
      cli_fit_advice(plan, o, &available);
    }
    qd_plan_close(plan);
    return 1;
  }
  qd_plan_close(plan);
  snprintf(capacity, sizeof capacity, "%u", p.capacity);
  qd_reasoning_profile profile = qd_reasoning_for(p.arch, budget);
  if (budget && !qd_reasoning_by_model(budget) && !profile.limit) {
    fputs("A numeric --reasoning-budget requires Qwen4. Use auto for other models.\n", stderr);
    return 2;
  }
  const char *args[20] = {server, dir, "--capacity", capacity, "--kv-cache", "bf16", "--explain"};
  int n = 7;
  if (port) {
    args[n++] = "--port";
    args[n++] = port;
  }
  if (o.dflash_dir) {
    args[n++] = "--dflash";
    args[n++] = o.dflash_dir;
  }
  FILE *out = unnamed == RECOMMEND ? stdout : stderr;
  if (budget) {
    args[n++] = "--reasoning-budget";
    args[n++] = reasoning;
    if (profile.limit)
      fprintf(out, "Reasoning: %s effort, target %u reasoning tokens.\n",
              profile.effort, profile.limit);
    else if (profile.otherwise)
      fprintf(out, "Reasoning: %s where supported, else %s, no numeric cutoff.\n",
              profile.effort, profile.otherwise);
    else if (profile.effort)
      fprintf(out, "Reasoning: %s where supported, no numeric cutoff.\n", profile.effort);
    else
      fputs("Reasoning: keeping this model's native settings.\n", out);
  }
  if (coding)
    n = qd_coding_flags(p.arch, args, n);
  fprintf(out, "%s: %u positions, BF16 KV, %s drafts, %.2f GiB planned. "
                  "Server calibration remains automatic.\n", work, p.capacity, p.drafts,
          (double)p.total / (1ull << 30));
  cli_print_memory(out, &p, &available);
  if (!launch) {
    cli_print_command(stdout, args);
    return 0;
  }
  execv(server, (char *const *)(uintptr_t)args);
  fprintf(stderr, "cannot start %s: %s\n", server, strerror(errno));
  return 1;
}

// Models that ran the 25 graded repairs with low reasoning and their draft
// (docs/experiments.md#graded-repairs-on-larger-models), best first.
static const struct {
  const char *name;
  int passed;
} k_repaired[] = {{"Muse-Glimmer-1.5-30B-Quench4", 25},
                  {"Qwen4-35B-A3B-abliterated-oQ4-mtp", 20},
                  {"Qwen3.8-27B-4bit", 18}};
enum { REPAIRED = sizeof k_repaired / sizeof *k_repaired, REPAIR_CONTEXT = 16384 };

// The installed model to code with when nothing was calibrated here: the best
// of k_repaired that fits, else the largest that calls tools. 0 or 1.
static int coding_model(uint32_t capacity, char *dir, size_t size) {
  qd_hardware hw, available;
  if (cli_memory_budget(&hw, &available))
    return 1;
  uint32_t least = capacity ? capacity : REPAIR_CONTEXT;
  qd_plan_options o = {.kv_nvfp4 = QD_KV_BF16, .mtp_depth = -1, .hardware = &hw,
                       .capacity = least, .expert_bytes = QD_EXPERTS_ALL};
  qd_found_model *models;
  uint32_t count = qd_find_models(&models), best = count;
  int best_rank = REPAIRED;
  uint64_t largest = 0;
  for (uint32_t i = 0; i < count; ++i) {
    char name[PATH_MAX], error[512];
    qd_model_name(models[i].dir, name, sizeof name);
    int rank = 0;
    while (rank < REPAIRED && strcmp(k_repaired[rank].name, name))
      ++rank;
    if (rank > best_rank || (rank < REPAIRED && rank == best_rank))
      continue;
    qd_plan_context *plan = qd_plan_open(models[i].dir, error, sizeof error);
    if (!plan)
      continue;
    qd_memory_plan p;
    if (!qd_plan_eval(plan, &o, &p, error, sizeof error) && p.capacity == least &&
        qd_plan_fit(&p, &available) == QD_FIT_YES && (rank < best_rank || p.weights > largest) &&
        qd_policy_has(qd_provider_policy_for_arch(p.arch), QD_CAP_TOOLS)) {
      best = i;
      best_rank = rank;
      largest = p.weights;
    }
    qd_plan_close(plan);
  }
  if (best < count)
    snprintf(dir, size, "%s", models[best].dir);
  free(models);
  if (best == count) {
    fprintf(stderr, "No installed model that calls tools fits with headroom at %u positions.\n"
                    "Free memory in other apps, set a shorter --capacity, or download one we tested:\n",
            least);
    for (int i = 0; i < REPAIRED; ++i)
      fprintf(stderr, "  %s\n", k_repaired[i].name);
    return 1;
  }
  if (best_rank < REPAIRED)
    fprintf(stderr, "Using %s, which fixed %d of 25 test repairs on a 48 GiB M5 Max.\n",
            k_repaired[best_rank].name, k_repaired[best_rank].passed);
  else
    fputs("None of the models we tested on repairs is installed and fits. Using the largest one\n"
          "that calls tools and fits. We have not tested how well it codes.\n", stderr);
  return 0;
}

// The calibrated plan, or else a default that was not measured on this Mac.
static int coding_plan(uint32_t capacity, int unnamed, int launch, const char *port) {
  int rc = qd_coding_select(capacity, unnamed == RECOMMEND, launch, port);
  if (rc >= 0)
    return rc;
  char dir[PATH_MAX];
  if (coding_model(capacity, dir, sizeof dir))
    return 1;
  fputs("To choose by speed and repairs on this Mac, run tools/calibrate_coding.py MODEL --capacity N.\n",
        stderr);
  qd_plan_options o = {.kv_nvfp4 = QD_KV_BF16, .mtp_depth = -1, .capacity = capacity};
  return optimize(dir, "coding", "auto", QD_REASONING_AUTO, o, port, launch, unnamed);
}

// The value of a [NAME=]VALUE option when it applies to the model called name.
static const char *value_for(const char *value, const char *name) {
  const char *eq = strchr(value, '=');
  if (!eq)
    return value;
  return strlen(name) == (size_t)(eq - value) && !memcmp(value, name, (size_t)(eq - value)) ? eq + 1
                                                                                            : NULL;
}

static int serve_main(int argc, char **argv) {
  if (argc < 3)
    return serve_usage(stderr, 2);
  int want_draft = 1, dry = 0, disk_budget = 0, manual_store = 0;
  const char *workspace = NULL;
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h"))
      return serve_usage(stdout, 0);
    if (!strcmp(argv[i], "--no-draft") || !strcmp(argv[i], "--kv-profile"))
      want_draft = 0;
    if (!strcmp(argv[i], "--dry-run"))
      dry = 1;
    if (!strcmp(argv[i], "--park-disk-gib"))
      disk_budget = 1;
    if (!strcmp(argv[i], "--park-dir") || !strcmp(argv[i], "--glimmer-prefix-dir") ||
        !strcmp(argv[i], "--glimmer-prefix-gib") || !strcmp(argv[i], "--no-reuse"))
      manual_store = 1;
    if (!strcmp(argv[i], "--workspace-cache")) {
      if (workspace || i + 1 >= argc || argv[i + 1][0] != '/' || !argv[i + 1][1]) {
        fputs("--workspace-cache needs one absolute directory path.\n", stderr);
        return 2;
      }
      workspace = argv[++i];
    }
  }
  if (workspace && manual_store) {
    fputs("--workspace-cache requires reuse and cannot be combined with another cache directory.\n",
          stderr);
    return 2;
  }
  if (argv[2][0] == '-') {
    fputs("Name the model first.\n\n", stderr);
    return serve_usage(stderr, 2);
  }
  char dir[PATH_MAX], server[PATH_MAX], capacity[16];
  settings s;
  if (cli_find_model(argv[2], dir, sizeof dir))
    return 1;
  // Plan with the options that change memory, as the server will read them. It
  // reports a bad value itself.
  qd_plan_options given = k_defaults;
  char draft[PATH_MAX];
  int asked = 0; // --capacity given: a number, or max for the server to work out
  char own[PATH_MAX];
  qd_model_name(dir, own, sizeof own);
  const char *name = own;
  for (int i = 3; i + 1 < argc; ++i)
    if (!strcmp(argv[i], "--model-name"))
      name = argv[i + 1];
  // A value naming the model wins over a plain one, whatever the order.
  for (int named = 0; named < 2; ++named)
    for (int i = 3; i < argc; ++i) {
      const char *v = i + 1 < argc ? value_for(argv[i + 1], name) : NULL;
      if (!strcmp(argv[i], "--no-dspark"))
        given.no_dspark = 1;
      else if (v && !strcmp(argv[i], "--dflash"))
        given.dflash_dir = qd_model_dir(argv[i + 1], draft, sizeof draft);
      else if (!v || (v != argv[i + 1]) != named)
        continue;
      else if (!strcmp(argv[i], "--capacity"))
        given.capacity = (uint32_t)strtoul(v, NULL, 10), asked = 1;
      else if (!strcmp(argv[i], "--chunk"))
        given.chunk = (uint32_t)strtoul(v, NULL, 10);
      else if (!strcmp(argv[i], "--kv-cache")) {
        int kv;
        if (!qd_kv_parse(v, &kv))
          given.kv_nvfp4 = kv;
      }
      else if (!strcmp(argv[i], "--prefill")) {
        qd_prefill prefill;
        if (!qd_prefill_parse(v, &prefill)) // the server reports a bad value
          given.prefill = prefill;
      } else if (!strcmp(argv[i], "--expert-memory"))
        (void)qd_expert_memory_parse(v, &given.expert_bytes);
      else if (!strcmp(argv[i], "--nemo-mtp")) {
        long depth = strtol(v, NULL, 10);
        if (depth >= 1 && depth <= 3) // the server reports a bad value
          given.mtp_depth = (int)depth;
      }
    }
  int status = choose(dir, given, want_draft, &s);
  if (status)
    return status;
  if (asked)
    s.capacity = 0;
  if (qd_beside_program("quench-server", server, sizeof server)) {
    fputs("cannot locate quench-server\n", stderr);
    return 1;
  }
  const char **args = calloc((size_t)argc + 11, sizeof *args);
  if (!args)
    return 1;
  int n = 0;
  args[n++] = server;
  args[n++] = dir;
  n = add_settings(&s, args, n, capacity, sizeof capacity);
  if (workspace) {
    fprintf(stderr, "Workspace cache: unencrypted prompt data in %s\n", workspace);
    args[n++] = "--early-prefix-mark";
    args[n++] = "--park-dir";
    args[n++] = workspace;
    if (!disk_budget) {
      args[n++] = "--park-disk-gib";
      args[n++] = "4";
    }
  }
  for (int i = 3; i < argc; ++i)
    if (!strcmp(argv[i], "--workspace-cache"))
      ++i;
    else if (strcmp(argv[i], "--no-draft") && strcmp(argv[i], "--dry-run") &&
             !(workspace && !strcmp(argv[i], "--early-prefix-mark")))
      args[n++] = argv[i];
  if (dry) {
    for (int i = 0; i < n; ++i)
      printf("%s%s", i ? " " : "", args[i]);
    putchar('\n');
    free(args);
    return 0;
  }
  execv(server, (char *const *)(uintptr_t)args);
  fprintf(stderr, "cannot start %s: %s (build it with make all)\n", server, strerror(errno));
  free(args);
  return 1;
}

// ---- quench run ----

typedef struct {
  int fd;
  char data[16384];
  size_t at, size;
} reader;

static int dial(int port) {
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port),
                          .sin_addr = {.s_addr = htonl(INADDR_LOOPBACK)}};
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0)
    return -1;
  fcntl(fd, F_SETFD, FD_CLOEXEC);
  if (connect(fd, (struct sockaddr *)&a, sizeof a)) {
    close(fd);
    return -1;
  }
  return fd;
}

int cli_port_in_use(int port) {
  int fd = dial(port);
  if (fd >= 0)
    close(fd);
  return fd >= 0;
}

static int next_byte(reader *r) {
  if (r->at == r->size) {
    ssize_t n;
    do
      n = recv(r->fd, r->data, sizeof r->data, 0);
    while (n < 0 && errno == EINTR);
    if (n <= 0)
      return -1;
    r->at = 0;
    r->size = (size_t)n;
  }
  return (unsigned char)r->data[r->at++];
}

// One line without its line break, in a buffer the caller frees; NULL at the end.
static char *next_line(reader *r) {
  size_t n = 0, room = 256;
  char *line = malloc(room);
  for (int c; line;) {
    c = next_byte(r);
    if (c < 0 && !n) {
      free(line);
      return NULL;
    }
    if (c < 0 || c == '\n') {
      line[n - (n && line[n - 1] == '\r')] = 0;
      return line;
    }
    line[n++] = (char)c;
    if (n == room) {
      char *more = realloc(line, room *= 2);
      if (!more)
        free(line);
      line = more;
    }
  }
  return NULL;
}

// Sends a request and reads past the response head. The HTTP status, or -1.
// Quench closes each connection after its response, so a body ends at EOF.
static int request(reader *r, int port, const char *path, const char *body, int seconds) {
  const char *key = getenv("QUENCH_API_KEY");
  char head[2048];
  *r = (reader){.fd = dial(port)};
  if (r->fd < 0)
    return -1;
  struct timeval limit = {.tv_sec = seconds};
  if (seconds)
    setsockopt(r->fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
  int n = snprintf(head, sizeof head,
                   "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n%s%s%s"
                   "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n",
                   body ? "POST" : "GET", path, port, key ? "Authorization: Bearer " : "",
                   key ? key : "", key ? "\r\n" : "", body ? strlen(body) : 0);
  const char *parts[] = {head, body};
  size_t sizes[] = {(size_t)n, body ? strlen(body) : 0};
  int status = n > 0 && n < (int)sizeof head ? 0 : -1;
  for (int i = 0; i < 2 && !status; ++i)
    for (size_t sent = 0; sent < sizes[i] && !status;) {
      ssize_t w = send(r->fd, parts[i] + sent, sizes[i] - sent, 0);
      if (w > 0)
        sent += (size_t)w;
      else if (errno != EINTR)
        status = -1;
    }
  char *line = status ? NULL : next_line(r);
  if (!line || sscanf(line, "HTTP/1.%*d %d", &status) != 1)
    status = -1;
  while (line && line[0]) {
    free(line);
    line = next_line(r);
  }
  free(line);
  if (status <= 0) {
    close(r->fd);
    return -1;
  }
  return status;
}

static json_t *read_json(reader *r) {
  char *text = NULL;
  size_t n = 0, room = 0;
  for (int c; (c = next_byte(r)) >= 0;) {
    if (n + 1 >= room) {
      char *more = realloc(text, room = room ? room * 2 : 4096);
      if (!more)
        break;
      text = more;
    }
    text[n++] = (char)c;
  }
  json_t *v = text ? json_loadb(text, n, 0, NULL) : NULL;
  free(text);
  return v;
}

static json_t *get_status(int port, const char *path) {
  reader r;
  int status = request(&r, port, path, NULL, 5);
  json_t *result = status == 200 ? read_json(&r) : NULL;
  if (status >= 0)
    close(r.fd);
  if (status < 0)
    fprintf(stderr, "No response from Quench on port %d.\n", port);
  else if (!result)
    fprintf(stderr, "Cannot read %s (HTTP %d).%s\n", path, status,
            status == 401 ? " Set QUENCH_API_KEY." : "");
  return result;
}

static int top(int port) {
  signal(SIGPIPE, SIG_IGN);
  json_t *queue = get_status(port, "/v1/quench/queue");
  if (!queue)
    return 1;
  int running, waiting, paused;
  json_int_t served, rejected;
  int invalid = json_unpack(queue, "{s:b,s:i,s:i,s:I,s:I}", "running", &running,
                            "waiting", &waiting, "paused", &paused, "served", &served,
                            "rejected", &rejected);
  json_decref(queue);
  if (invalid) {
    fputs("Invalid Quench queue response.\n", stderr);
    return 1;
  }
  json_t *catalog = get_status(port, "/v1/models");
  if (!catalog)
    return 1;
  json_t *models = json_object_get(catalog, "data"), *model;
  if (!json_is_array(models)) {
    fputs("Invalid Quench model catalog.\n", stderr);
    json_decref(catalog);
    return 1;
  }
  printf("Queue: %s, %d waiting, %d paused, %lld served, %lld rejected\n",
         running ? "running" : "idle", waiting, paused, (long long)served, (long long)rejected);
  size_t i;
  json_array_foreach(models, i, model) {
    const char *id, *lane, *kv;
    int capacity, active;
    if (!json_unpack(model, "{s:s,s:i,s:{s:s,s:b,s:s}}", "id", &id, "context_length", &capacity,
                     "quench", "lane", &lane, "active", &active, "kv_cache", &kv) &&
        active && !strcmp(lane, "llm"))
      printf("Active: %s, %d positions, KV %s\n", id, capacity, kv);
  }
  json_decref(catalog);
  return 0;
}

static volatile sig_atomic_t child;

void cli_stop_server(void) {
  pid_t pid = (pid_t)child;
  if (pid <= 0)
    return;
  child = 0;
  kill(pid, SIGTERM);
  waitpid(pid, NULL, 0);
}

static void on_signal(int number) {
  if (child > 0)
    kill((pid_t)child, SIGTERM);
  _exit(128 + number);
}

static void print_tail(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f)
    return;
  if (!fseek(f, 0, SEEK_END) && ftell(f) > 2000)
    fseek(f, -2000, SEEK_END);
  else
    rewind(f);
  for (int c; (c = fgetc(f)) != EOF;)
    fputc(c, stderr);
  fclose(f);
}

int cli_free_port(void) {
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr = {.s_addr = htonl(INADDR_LOOPBACK)}};
  socklen_t size = sizeof a;
  int probe = socket(AF_INET, SOCK_STREAM, 0);
  int bound = probe >= 0 && !bind(probe, (struct sockaddr *)&a, sizeof a) &&
              !getsockname(probe, (struct sockaddr *)&a, &size);
  if (probe >= 0)
    close(probe);
  return bound ? ntohs(a.sin_port) : -1;
}

int cli_start_server(const char *const *args, int port, const char *folder, long *started) {
  char log[PATH_MAX];
  const char *temp = getenv("TMPDIR");
  snprintf(log, sizeof log, "%s/quench-run-XXXXXX", temp && temp[0] ? temp : "/tmp");
  int out = mkstemp(log);
  if (out < 0) {
    fprintf(stderr, "cannot create %s: %s\n", log, strerror(errno));
    return -1;
  }
  char name[PATH_MAX];
  qd_model_name(args[1], name, sizeof name);
  fprintf(stderr, "Loading %s...\n", name);
  struct sigaction stop = {.sa_handler = on_signal};
  sigemptyset(&stop.sa_mask);
  sigset_t held, before;
  sigemptyset(&held);
  static const int k_signals[] = {SIGINT, SIGTERM, SIGHUP};
  for (int i = 0; i < 3; ++i)
    sigaddset(&held, k_signals[i]);
  // Held until child is set, so a Ctrl-C here cannot leave the server behind.
  sigprocmask(SIG_BLOCK, &held, &before);
  pid_t pid = fork();
  if (!pid) {
    sigprocmask(SIG_SETMASK, &before, NULL);
    int in = open("/dev/null", O_RDONLY);
    dup2(in, 0);
    dup2(out, 1);
    dup2(out, 2);
    if (folder && chdir(folder))
      dprintf(2, "cannot use the folder %s: %s\n", folder, strerror(errno));
    execv(args[0], (char *const *)(uintptr_t)args);
    dprintf(2, "cannot start %s: %s (build it with make all)\n", args[0], strerror(errno));
    _exit(127);
  }
  if (pid > 0) {
    child = pid;
    if (started)
      *started = (long)pid;
    atexit(cli_stop_server);
    for (int i = 0; i < 3; ++i)
      sigaction(k_signals[i], &stop, NULL);
  }
  sigprocmask(SIG_SETMASK, &before, NULL);
  close(out);
  int ready = 0;
  while (pid > 0 && !ready) {
    reader r;
    if (waitpid(pid, NULL, WNOHANG) == pid) {
      child = 0;
      break;
    }
    if (request(&r, port, "/health", NULL, 2) == 200) {
      close(r.fd);
      ready = 1;
    } else {
      nanosleep(&(struct timespec){.tv_nsec = 100000000}, NULL);
    }
  }
  if (!ready) {
    fputs("The server stopped before it was ready:\n", stderr);
    print_tail(log);
  }
  unlink(log);
  return ready ? 0 : -1;
}

// Starts a private server for a model. The port, or -1 after a message.
static int start_server(const char *dir, const settings *s) {
  char server[PATH_MAX], capacity[16], number[16];
  int port = cli_free_port();
  if (port < 0 || qd_beside_program("quench-server", server, sizeof server)) {
    fputs("cannot start quench-server\n", stderr);
    return -1;
  }
  snprintf(number, sizeof number, "%d", port);
  const char *args[16] = {server, dir, "--port", number};
  args[add_settings(s, args, 4, capacity, sizeof capacity)] = NULL;
  return cli_start_server(args, port, NULL, NULL) ? -1 : port;
}

int cli_post(int port, const char *path, const json_t *body, char *why, size_t size) {
  char *data = json_dumps(body, JSON_COMPACT);
  reader r;
  int status = data ? request(&r, port, path, data, 0) : -1;
  free(data);
  if (status < 0)
    return -1;
  json_t *answer = read_json(&r); // to the end, when the server is done with it
  const char *message =
      json_string_value(json_object_get(json_object_get(answer, "error"), "message"));
  if (message)
    snprintf(why, size, "%s", message);
  json_decref(answer);
  close(r.fd);
  return status;
}

typedef struct {
  const char *model, *system;
  double temperature; // negative keeps the server's default
  long max_tokens;    // 0 keeps the server's default
  int think, port;    // think: -1 the model's default (hidden), 0 off, 1 on and shown
} chat;

typedef struct {
  char *text;
  size_t used, room;
} buffer;

static int append(buffer *b, const char *text) {
  size_t n = strlen(text);
  if (b->used + n + 1 > b->room) {
    char *more = realloc(b->text, (b->used + n + 1) * 2);
    if (!more)
      return -1;
    b->text = more;
    b->room = (b->used + n + 1) * 2;
  }
  memcpy(b->text + b->used, text, n + 1);
  b->used += n;
  return 0;
}

// Sends the conversation and prints the reply as it arrives. Returns the
// assistant message for the history, with its reasoning, which some chat
// templates render again on later turns. NULL after a message.
static json_t *ask(const chat *c, const json_t *messages) {
  json_t *body = json_pack("{s:s,s:O,s:b,s:{s:b}}", "model", c->model, "messages", messages,
                           "stream", 1, "stream_options", "include_usage", 1);
  if (c->think >= 0)
    json_object_set_new(body, "enable_thinking", json_boolean(c->think));
  if (c->temperature >= 0)
    json_object_set_new(body, "temperature", json_real(c->temperature));
  if (c->max_tokens)
    json_object_set_new(body, "max_tokens", json_integer(c->max_tokens));
  char *text = json_dumps(body, JSON_COMPACT);
  json_decref(body);
  if (!text)
    return NULL;
  reader r;
  int status = request(&r, c->port, "/v1/chat/completions", text, 0);
  free(text);
  if (status != 200) {
    json_t *e = status > 0 ? read_json(&r) : NULL;
    const char *why = json_string_value(json_object_get(json_object_get(e, "error"), "message"));
    fprintf(stderr, "%s\n", why ? why : "The server did not answer.");
    json_decref(e);
    if (status > 0)
      close(r.fd);
    return NULL;
  }
  int color = isatty(2), thinking = 0, done = 0, failed = 0;
  json_int_t tokens = 0;
  double first = 0;
  buffer reply = {0}, reasoning = {0};
  for (char *line; !done && !failed && (line = next_line(&r)); free(line)) {
    if (strncmp(line, "data: ", 6))
      continue;
    if (!strcmp(line + 6, "[DONE]")) {
      done = 1;
      continue;
    }
    json_t *event = json_loads(line + 6, 0, NULL);
    json_t *error = json_object_get(event, "error");
    json_t *delta = json_object_get(
        json_array_get(json_object_get(event, "choices"), 0), "delta");
    json_t *usage = json_object_get(event, "usage");
    const char *thought = json_string_value(json_object_get(delta, "reasoning_content"));
    const char *piece = json_string_value(json_object_get(delta, "content"));
    if (error) {
      const char *why = json_string_value(json_object_get(error, "message"));
      fprintf(stderr, "\n%s\n", why ? why : "The server stopped with an error.");
      failed = 1;
    }
    if (json_is_object(usage))
      tokens = json_integer_value(json_object_get(usage, "completion_tokens"));
    if (((thought && *thought) || (piece && *piece)) && first == 0)
      first = cli_now();
    if (thought && *thought) {
      int shown = c->think == 1;
      if (append(&reasoning, thought))
        failed = 1;
      if (!thinking && color)
        fputs(shown ? "\033[2m" : "\033[2m(thinking)", stderr);
      if (shown)
        fputs(thought, stderr);
      if (shown || color)
        thinking = 1;
    }
    if (piece && *piece) {
      if (thinking == 1) {
        fputs(color ? "\033[0m\n\n" : "\n\n", stderr);
        thinking = 2;
      }
      fputs(piece, stdout);
      fflush(stdout);
      if (append(&reply, piece))
        failed = 1;
    }
    json_decref(event);
  }
  close(r.fd);
  if (thinking == 1)
    fputs(color ? "\033[0m\n" : "\n", stderr);
  if (reply.used && reply.text[reply.used - 1] != '\n')
    putchar('\n');
  fflush(stdout);
  double seconds = cli_now() - first;
  if (!done && !failed) {
    fputs("The server closed the connection early.\n", stderr);
    failed = 1;
  }
  if (!failed && tokens > 1 && color && first > 0 && seconds > 0)
    fprintf(stderr, "\033[2m%lld tokens, %.0f per second\033[0m\n", (long long)tokens,
            (double)(tokens - 1) / seconds);
  json_t *answer = failed ? NULL : json_pack("{s:s,s:s}", "role", "assistant", "content",
                                             reply.used ? reply.text : "");
  if (answer && reasoning.used)
    json_object_set_new(answer, "reasoning_content", json_string(reasoning.text));
  free(reply.text);
  free(reasoning.text);
  return answer;
}

static void add_message(json_t *messages, const char *role, const char *text) {
  json_array_append_new(messages, json_pack("{s:s,s:s}", "role", role, "content", text));
}

static json_t *new_conversation(const chat *c) {
  json_t *messages = json_array();
  if (c->system)
    add_message(messages, "system", c->system);
  return messages;
}

static int converse(const chat *c) {
  fputs("Type a message. /new starts over and /exit leaves.\n", stderr);
  json_t *messages = new_conversation(c);
  char *line = NULL;
  size_t room = 0;
  for (;;) {
    fputs("\n> ", stderr);
    ssize_t n = getline(&line, &room, stdin);
    if (n < 0)
      break;
    while (n && (line[n - 1] == '\n' || line[n - 1] == '\r'))
      line[--n] = 0;
    if (!n)
      continue;
    if (!strcmp(line, "/exit") || !strcmp(line, "/quit"))
      break;
    if (!strcmp(line, "/new")) {
      json_decref(messages);
      messages = new_conversation(c);
      fputs("New conversation.\n", stderr);
      continue;
    }
    json_t *question = json_pack("{s:s,s:s}", "role", "user", "content", line);
    if (!question) {
      fputs("That line is not valid UTF-8 text.\n", stderr);
      continue;
    }
    json_array_append_new(messages, question);
    json_t *answer = ask(c, messages);
    if (answer)
      json_array_append_new(messages, answer);
    else
      json_array_remove(messages, json_array_size(messages) - 1);
  }
  fputc('\n', stderr);
  free(line);
  json_decref(messages);
  return 0;
}

// The model's ID on a Quench server at port: 1 found, 0 no server there, -1
// after a message when a server is there without the model.
static int on_server(int port, const char *name, const char *arg) {
  reader r;
  int status = request(&r, port, "/v1/models", NULL, 10);
  if (status < 0) {
    int fd = dial(port);
    if (fd < 0)
      return 0;
    close(fd);
    fprintf(stderr, "Port %d is in use, but it did not answer as a Quench server.\n"
                    "Choose another with --port.\n", port);
    return -1;
  }
  if (status == 401) {
    close(r.fd);
    fprintf(stderr, "The server on port %d needs a key. Set QUENCH_API_KEY.\n", port);
    return -1;
  }
  json_t *list = read_json(&r), *entry;
  close(r.fd);
  json_t *data = json_object_get(list, "data");
  size_t i;
  int found = 0;
  json_array_foreach(data, i, entry) {
    const char *id = json_string_value(json_object_get(entry, "id"));
    found |= id && !strcmp(id, name);
  }
  if (!found) {
    // A second engine rarely fits beside the first, so do not start one.
    fprintf(stderr, "A server is already running on port %d without %s.\n", port, name);
    char dir[PATH_MAX], where[PATH_MAX];
    struct stat st;
    int here = !stat(qd_model_dir(arg, dir, sizeof dir), &st) && S_ISDIR(st.st_mode);
    if (json_array_size(data)) {
      fputs("It has:\n", stderr);
      json_array_foreach(data, i, entry) {
        const char *id = json_string_value(json_object_get(entry, "id"));
        fprintf(stderr, "  %s\n", id ? id : "?");
      }
    }
    if (here) {
      fprintf(stderr, "The model is on this Mac, in %s,\nbut that server does not offer it. "
                      "Use one of those, or stop that server and try again.\n",
              short_path(dir, where, sizeof where));
    } else {
      fputs("Use one of those. The model is not on this Mac.\n", stderr);
      if (strchr(arg, '/'))
        print_download(stderr, arg);
    }
  }
  json_decref(list);
  return found ? 1 : -1;
}

static char *read_stdin(void) {
  char *text = NULL;
  size_t n = 0, room = 0, got;
  do {
    if (room - n < 4096) {
      char *more = realloc(text, room = room ? room * 2 : 8192);
      if (!more) {
        free(text);
        return NULL;
      }
      text = more;
    }
    n += got = fread(text + n, 1, room - n - 1, stdin);
  } while (got);
  while (n && (text[n - 1] == '\n' || text[n - 1] == '\r'))
    --n;
  text[n] = 0;
  return text;
}

static int run_main(int argc, char **argv) {
  if (argc < 3)
    return run_usage(stderr, 2);
  chat c = {.temperature = -1, .think = -1, .port = DEFAULT_PORT};
  const char *model = NULL, *prompt = NULL, *dflash = NULL;
  int want_draft = 1;
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    char *end = NULL;
    int bad = 0;
    if (!strcmp(a, "--help") || !strcmp(a, "-h"))
      return run_usage(stdout, 0);
    if (!strcmp(a, "--think")) {
      c.think = 1;
    } else if (!strcmp(a, "--no-think")) {
      c.think = 0;
    } else if (!strcmp(a, "--no-draft")) {
      want_draft = 0;
    } else if (!strcmp(a, "--system") && v) {
      c.system = v;
      ++i;
    } else if (!strcmp(a, "--dflash") && v) {
      dflash = v;
      ++i;
    } else if (!strcmp(a, "--max-tokens") && v) {
      c.max_tokens = strtol(v, &end, 10);
      bad = !*v || *end || c.max_tokens < 1;
      ++i;
    } else if (!strcmp(a, "--port") && v) {
      long port = strtol(v, &end, 10);
      bad = !*v || *end || port < 1 || port > 65535;
      c.port = (int)port;
      ++i;
    } else if (!strcmp(a, "--temperature") && v) {
      c.temperature = strtod(v, &end);
      bad = !*v || *end || !(c.temperature >= 0 && c.temperature <= 100);
      ++i;
    } else if (a[0] == '-' && a[1]) {
      fprintf(stderr, "Unknown option or missing value: %s\n\n", a);
      return run_usage(stderr, 2);
    } else if (!model) {
      model = a;
    } else if (!prompt) {
      prompt = a;
    } else {
      fputs("Put the prompt in quotes.\n\n", stderr);
      return run_usage(stderr, 2);
    }
    if (bad) {
      fprintf(stderr, "Invalid value for %s: %s\n\n", a, v);
      return run_usage(stderr, 2);
    }
  }
  if (!model)
    return run_usage(stderr, 2);
  char *piped = NULL;
  if (prompt ? !strcmp(prompt, "-") : !isatty(0)) {
    prompt = piped = read_stdin();
    if (!prompt || !*prompt) {
      free(piped);
      fputs("The prompt is empty.\n", stderr);
      return 2;
    }
  }
  signal(SIGPIPE, SIG_IGN);
  char dir[PATH_MAX];
  int status = 1;
  // Tab completion ends a folder with a slash, which is not part of its name.
  char arg[PATH_MAX], name[PATH_MAX];
  snprintf(arg, sizeof arg, "%s", model);
  for (size_t n = strlen(arg); n > 1 && arg[n - 1] == '/';)
    arg[--n] = 0;
  model = arg;
  qd_model_name(model, name, sizeof name);
  // A running server may know the model by a name that is not a folder here.
  int found = on_server(c.port, name, model);
  c.model = name;
  if (!found && !cli_find_model(model, dir, sizeof dir)) {
    settings s;
    char draft[PATH_MAX];
    qd_plan_options given = k_defaults;
    if (dflash)
      given.dflash_dir = qd_model_dir(dflash, draft, sizeof draft);
    if (!choose(dir, given, want_draft, &s)) {
      if (dflash)
        snprintf(s.draft, sizeof s.draft, "%s", draft);
      qd_model_name(dir, name, sizeof name);
      c.port = start_server(dir, &s);
      found = c.port > 0;
    }
  }
  if (found > 0 && prompt) {
    json_t *messages = new_conversation(&c);
    json_t *question = json_pack("{s:s,s:s}", "role", "user", "content", prompt);
    if (question) {
      json_array_append_new(messages, question);
      json_t *answer = ask(&c, messages);
      status = !answer;
      json_decref(answer);
    } else {
      fputs("The prompt is not valid UTF-8 text.\n", stderr);
    }
    json_decref(messages);
  } else if (found > 0) {
    status = converse(&c);
  }
  free(piped);
  cli_stop_server();
  return status;
}

int quench_cli_main(int argc, char **argv) {
  if (argc < 2)
    return -1;
  if (!strcmp(argv[1], "list") || !strcmp(argv[1], "search"))
    return list_main(argc, argv);
  int help = argc == 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"));
  if (!strcmp(argv[1], "pull")) {
    if (argc == 3 && repo_id(argv[2]))
      return download_command(stdout, argv[2], argv[2]);
    fputs("usage: quench pull PUBLISHER/MODEL\nPrint an hf download command only.\n",
          help ? stdout : stderr);
    return help ? 0 : 2;
  }
  if (!strcmp(argv[1], "recommend")) {
    unsigned long n = 0;
    int coding = 0, valid = argc % 2 == 0;
    for (int i = 2; valid && i < argc; i += 2) {
      if (!strcmp(argv[i], "--capacity") && !n) {
        n = decimal(argv[i + 1]);
        valid = n >= MIN_CONTEXT && n < UINT32_MAX;
      } else if (!strcmp(argv[i], "--workload") && !coding && !strcmp(argv[i + 1], "coding"))
        coding = 1;
      else
        valid = 0;
    }
    if (valid)
      return coding ? coding_plan((uint32_t)n, RECOMMEND, 0, NULL) : recommend(n ? (uint32_t)n : 8192);
    fputs("usage: quench recommend [--capacity N] [--workload coding]\n"
          "Least planned memory at N positions (default 8192, minimum 4096).\n"
          "For coding, use the fastest calibrated plan, or else the model we tested best.\n",
          help ? stdout : stderr);
    return help ? 0 : 2;
  }
  if (!strcmp(argv[1], "doctor")) {
    if (argc == 2)
      return doctor();
    fputs("usage: quench doctor\nCheck GPU support and the local server and shader files.\n",
          help ? stdout : stderr);
    return help ? 0 : 2;
  }
  if (!strcmp(argv[1], "top")) {
    unsigned long port = argc == 2 ? DEFAULT_PORT : 0;
    if (argc == 4 && !strcmp(argv[2], "--port"))
      port = decimal(argv[3]);
    if (port && port <= UINT16_MAX)
      return top((int)port);
    fputs("usage: quench top [--port N]\nRead a local server snapshot (default port 8090).\n",
          help ? stdout : stderr);
    return help ? 0 : 2;
  }
  if (!strcmp(argv[1], "serve"))
    return serve_main(argc, argv);
  if (!strcmp(argv[1], "optimize"))
    return optimize_main(argc, argv);
  if (!strcmp(argv[1], "run"))
    return run_main(argc, argv);
  if (!strcmp(argv[1], "qualify")) {
    if (argc == 3 && !strcmp(argv[2], "--report"))
      return quench_qualify();
    fputs("usage: quench qualify --report\n", stderr);
    return 2;
  }
  if (!strcmp(argv[1], "diagnose")) {
    if (argc == 4 && !strcmp(argv[3], "--report") && argv[2][0] != '-')
      return quench_diagnose(argv[2]);
    int help = argc == 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"));
    fputs("usage: quench diagnose MODEL --report\n"
          "Stop Quench and other GPU work first. Writes a local JSON report to stdout.\n",
          help ? stdout : stderr);
    return help ? 0 : 2;
  }
  if (!strcmp(argv[1], "bench"))
    return quench_bench_main(argc, argv);
  if (!strcmp(argv[1], "replay"))
    return quench_replay_main(argc, argv);
  return -1;
}
