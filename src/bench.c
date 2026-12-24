// quench bench: how fast a model runs on this Mac and whether its output is
// right, ending with a report to paste.
//
// Each prompt is a made-up ledger, a request to write its last entries again
// and the start of that answer, in the model's own chat format. A model that
// runs correctly goes on with the answer, so the expected reply is known for
// a model without a reference run, and no chip's rounding comes near to
// changing it. NemoChonk is the exception (docs/commands.md). Each length runs
// in its own quench-generate process: a GPU error ends that length, and the
// report still appears.
#include "bench.h"

#include "bench_host.h"
#include "chat.h"
#include "cli.h"
#include "engine.h"
#include "hardware.h"
#include "model_family.h"
#include "model_plan.h"
#include "park_store.h"
#include "program_path.h"
#include "tokenizer.h"
#include "version.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <limits.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
  REPLY = 128, // reply tokens in each round
  LEAD = 40,   // least of the answer that the prompt holds
  TAIL = 3,    // last tokens of the answer, which a chat format may change
  MIN_PROMPT = 512,
  MAX_PROMPT = QD_ENGINE_MAX_CAPACITY - REPLY,
  MAX_LENGTHS = 8,
  MAX_ROUNDS = 20,
  MAX_STEP = 2048, // the engine's largest prompt step
  SAMPLE_SECONDS = 10, // for one kernel profile, once its model is loaded
  SERVER_PORT = 8090
};

static const uint32_t k_lengths[] = {512, 2048, 8192, 32768};
static const char *const k_thermal[] = {"nominal", "fair", "serious", "critical"};
// Switches that change how a model runs. No others are reported: one may hold a key or a path.
static const char *const k_switches[] = {"QUENCH_QWEN35_PREFILL", "QUENCH_QWEN4_VERIFY", "QUENCH_LOOP_DEPTH",
                                         "QUENCH_PICKED_PARTS"};
enum { SWITCHES = sizeof k_switches / sizeof *k_switches };
#define GiB (1024.0 * 1024.0 * 1024.0)

static int bench_usage(FILE *out, int status) {
  fputs("usage: quench bench MODEL [options]\n\n"
        "Measures how fast MODEL runs on this Mac, checks its output, and prints a\n"
        "report to paste. Nothing is sent anywhere. Stop other programs that use the\n"
        "GPU first, including quench serve.\n\n"
        "  --json               Print the report as JSON\n"
        "  --lengths N,N,...    Up to 8 prompt lengths in tokens (512,2048,8192,32768)\n"
        "  --rounds N           Times to run each length (3)\n"
        "  --minutes N          Time to spend; longer prompts are left out (2)\n"
        "  --kv-cache bf16|nvfp4  Context precision\n"
        "  --chunk N            Prompt tokens per step (2048)\n"
        "  --metallib PATH      Metal shader library\n",
        out);
  return status;
}

// ---- The prompts ----

static uint32_t pick(uint32_t *state, uint32_t count) {
  *state = (*state * 1103515245u + 12345u) & 0x7fffffffu;
  return (*state >> 16) % count;
}

// One made-up delivery.
static int write_entry(uint32_t *state, uint32_t number, char *out, size_t size) {
  static const char *const months[12] = {"January", "February", "March", "April", "May", "June",
                                         "July", "August", "September", "October", "November",
                                         "December"};
  static const char *const towns[16] = {"Bergen", "Halden", "Ystad", "Tartu", "Visby", "Turku",
                                        "Skagen", "Narvik", "Riga", "Lund", "Vaasa", "Kiruna",
                                        "Odense", "Molde", "Umea", "Gdansk"};
  static const char *const units[8] = {"crates", "pallets", "barrels", "sacks", "boxes", "drums",
                                       "bundles", "cartons"};
  static const char *const goods[16] = {"copper wire", "winter boots", "glass jars", "roof tiles",
                                        "dried fish", "oak planks", "wool blankets", "engine parts",
                                        "printing paper", "clay pots", "sea salt", "bicycle chains",
                                        "candle wax", "steel bolts", "apple juice", "garden seeds"};
  static const char *const first[16] = {"Ines", "Tomas", "Greta", "Omar", "Lucia", "Henrik",
                                        "Amara", "Pavel", "Nadia", "Oscar", "Freya", "Mateo",
                                        "Signe", "Rahul", "Elsa", "Jonas"};
  static const char *const last[16] = {"Okafor", "Lindqvist", "Moreau", "Tanaka", "Berg", "Novak",
                                       "Silva", "Haddad", "Keller", "Rossi", "Dahl", "Petrov",
                                       "Nguyen", "Walsh", "Costa", "Holm"};
  // Drawn one at a time: C leaves the order of a call's arguments open.
  uint32_t from = pick(state, 16), to = (from + 1 + pick(state, 15)) % 16;
  uint32_t day = pick(state, 28) + 1, month = pick(state, 12);
  uint32_t amount = pick(state, 90) + 10, unit = pick(state, 8), good = pick(state, 16);
  uint32_t given = pick(state, 16), family = pick(state, 16);
  uint32_t letter = pick(state, 16), seal = pick(state, 900) + 100;
  return snprintf(out, size,
                  "%u. On %u %s the %s depot sent %u %s of %s to %s. Driver: %s %s. Seal %c%u.\n",
                  number, day, months[month], towns[from], amount, units[unit], goods[good],
                  towns[to], first[given], last[family], "ABCDEFGHKLMNPRST"[letter], seal);
}

// Entries as text and as tokens. Each is encoded on its own, so an entry has
// the same tokens wherever it appears.
typedef struct {
  const qt_tokenizer *t;
  int effort; // QC_EFFORT_*: reasoning off where the model allows that
  qc_buf text;
  qt_ids ids, text_ends, id_ends; // where each entry ends in text and in ids
  uint32_t widest;                // most tokens in one entry
} ledger;

static void free_ledger(ledger *l) {
  qc_buf_free(&l->text);
  qt_ids_free(&l->ids);
  qt_ids_free(&l->text_ends);
  qt_ids_free(&l->id_ends);
}

// The tokens, or the bytes, of the first count entries.
static size_t size_of(const qt_ids *ends, size_t count) { return count ? ends->ids[count - 1] : 0; }

// Writes entries until they alone fill the longest prompt.
static int build_ledger(ledger *l, uint32_t longest, char *error, size_t size) {
  if (qc_effort_for(l->t, 0, NULL, &l->effort, error, size) &&
      qc_effort_for(l->t, -1, "low", &l->effort, error, size) &&
      qc_effort_for(l->t, -1, NULL, &l->effort, error, size))
    return -1;
  snprintf(error, size, "out of memory");
  uint32_t state = 2026;
  while (l->ids.count < longest) {
    char line[256];
    size_t before = l->ids.count;
    int n = write_entry(&state, (uint32_t)l->id_ends.count + 1, line, sizeof line);
    if (n <= 0 || n >= (int)sizeof line || qc_buf_put(&l->text, line, (size_t)n) ||
        qt_encode(l->t, line, (size_t)n, 0, &l->ids) || l->ids.count == before ||
        qt_ids_push(&l->text_ends, (uint32_t)l->text.len) ||
        qt_ids_push(&l->id_ends, (uint32_t)l->ids.count))
      return -1;
    if (l->ids.count - before > l->widest)
      l->widest = (uint32_t)(l->ids.count - before);
  }
  return 0;
}

// The model's own chat format around the first count entries, a request to
// write those after from again, and that answer in full. Sets at to where the
// answer starts in out.
static int render(const ledger *l, size_t from, size_t count, qt_ids *out, size_t *at,
                  char *error, size_t size) {
  size_t text_from = size_of(&l->text_ends, from), text_end = size_of(&l->text_ends, count);
  const uint32_t *answer = l->ids.ids + size_of(&l->id_ends, from);
  size_t answer_ids = size_of(&l->id_ends, count) - size_of(&l->id_ends, from);
  char request[128];
  snprintf(request, sizeof request, "\nWrite out entries %zu to %zu again, exactly as above.",
           from + 1, count);
  qc_buf user = {0};
  int status = qc_buf_puts(&user, "Here is a delivery ledger.\n\n") ||
               qc_buf_put(&user, l->text.data, text_end) || qc_buf_puts(&user, request);
  json_t *asked = status ? NULL : json_pack("[{s:s,s:s%}]", "role", "user", "content", user.data, user.len);
  json_t *answered = json_deep_copy(asked);
  // Without its last newline, which some formats drop.
  json_array_append_new(answered, json_pack("{s:s,s:s%}", "role", "assistant", "content",
                                            l->text.data + text_from, text_end - text_from - 1));
  qc_options o = {.effort = l->effort};
  *at = SIZE_MAX;
  out->count = 0;
  if (asked && !qc_render(l->t, answered, NULL, &o, out, NULL, error, size)) {
    size_t same = answer_ids - TAIL;
    for (size_t i = out->count >= same ? out->count - same + 1 : 0; i-- && *at == SIZE_MAX;)
      if (!memcmp(out->ids + i, answer, same * sizeof *answer))
        *at = i;
  }
  // Write into an opened reply where the format takes no finished answer, and
  // where the opening holds more than a finished answer keeps: without Gemma's
  // empty thought block, its models drift off the text.
  qt_ids opened = {0};
  o.generation_prompt = 1;
  status = !asked || qc_render(l->t, asked, NULL, &o, &opened, NULL, error, size);
  if (*at == SIZE_MAX || (l->effort == QC_EFFORT_OFF && opened.count > *at &&
                          !memcmp(opened.ids, out->ids, *at * sizeof *out->ids))) {
    qt_ids finished = *out;
    *out = opened;
    opened = finished;
    *at = out->count;
    for (size_t i = 0; i < answer_ids && !status; ++i)
      status = qt_ids_push(out, answer[i]);
  }
  qt_ids_free(&opened);
  json_decref(asked);
  json_decref(answered);
  qc_buf_free(&user);
  return status ? -1 : 0;
}

// A prompt of length tokens, which ends inside the answer, then the REPLY
// tokens that continue it. NULL with a message, or the caller frees it.
static uint32_t *make_prompt(const ledger *l, uint32_t length, char *error, size_t size) {
  size_t count = 0, need = REPLY + LEAD + TAIL + l->widest;
  snprintf(error, size, "cannot prepare a prompt of this length");
  while (count < l->id_ends.count && l->id_ends.ids[count] < length)
    ++count;
  uint32_t *ids = NULL;
  qt_ids full = {0};
  for (int tries = 0; tries < 100 && !ids; ++tries) {
    size_t from = count, at = 0;
    while (from && size_of(&l->id_ends, count) - size_of(&l->id_ends, from) < need)
      --from;
    size_t begin = size_of(&l->id_ends, from), answer = size_of(&l->id_ends, count) - begin;
    if (answer < need) {
      snprintf(error, size, "too short for this model's chat format");
      break;
    }
    if (render(l, from, count, &full, &at, error, size))
      break;
    if (length < at + LEAD) {
      --count;
    } else if (length - at + REPLY + TAIL > answer) {
      if (++count > l->id_ends.count)
        break;
    } else if ((ids = malloc(((size_t)length + REPLY) * sizeof *ids))) {
      memcpy(ids, full.ids, length * sizeof *ids);
      memcpy(ids + length, l->ids.ids + begin + (length - at), REPLY * sizeof *ids);
    }
  }
  qt_ids_free(&full);
  return ids;
}

// ---- What the report says about the model ----

// Keeps a name from a file to letters, digits and simple punctuation.
static void plain(char *text) {
  for (char *c = text; *c; ++c)
    if (!isalnum((unsigned char)*c) && !strchr("-_./+ ", *c))
      *c = '?';
}

// Never a path: the name given for an installed model, the repository for a
// folder in the Hugging Face cache, else the folder's own name.
static void model_name(const char *arg, const char *dir, char *out, size_t size) {
  char full[PATH_MAX];
  const char *path = realpath(dir, full) ? full : dir, *cached = strstr(path, "/models--");
  size_t n = strlen(arg);
  while (n > 1 && arg[n - 1] == '/')
    --n;
  if ((strlen(dir) != n || memcmp(dir, arg, n)) && arg[0] != '/' && !strstr(arg, "..")) {
    snprintf(out, size, "%.*s", (int)n, arg);
  } else if (cached) {
    cached += sizeof "/models--" - 1;
    snprintf(out, size, "%.*s", (int)strcspn(cached, "/"), cached);
    char *gap = strstr(out, "--");
    if (gap) {
      *gap = '/';
      memmove(gap + 1, gap + 2, strlen(gap + 2) + 1);
    }
  } else {
    const char *slash = strrchr(path, '/');
    snprintf(out, size, "%s", slash && slash[1] ? slash + 1 : path);
  }
  plain(out);
}

// "4-bit", "4-bit mixed", "4-bit nvfp4 mixed" or "bfloat16"; empty when the
// checkpoint does not say.
static void model_format(const char *dir, char *out, size_t size) {
  char path[PATH_MAX];
  out[0] = 0;
  if (snprintf(path, sizeof path, "%s/config.json", dir) >= (int)sizeof path)
    return;
  json_t *config = json_load_file(path, 0, NULL), *text = json_object_get(config, "text_config");
  json_t *quant = json_object_get(config, "quantization");
  if (!json_is_object(quant))
    quant = json_object_get(config, "quantization_config");
  if (!json_is_object(quant))
    quant = json_object_get(text, "quantization_config");
  json_int_t bits = json_integer_value(json_object_get(quant, "bits"));
  if (bits > 0) {
    const char *mode = json_string_value(json_object_get(quant, "mode")), *key;
    if (!mode)
      mode = json_string_value(json_object_get(quant, "quant_method"));
    int mixed = 0;
    json_t *value;
    json_object_foreach(quant, key, value) {
      const json_t *own = json_object_get(value, "bits");
      mixed |= own && json_integer_value(own) != bits;
    }
    snprintf(out, size, "%d-bit%s%.24s%s", (int)bits, mode && strcmp(mode, "affine") ? " " : "",
             mode && strcmp(mode, "affine") ? mode : "", mixed ? " mixed" : "");
  } else if (!json_is_object(quant)) {
    const char *const keys[] = {"dtype", "torch_dtype"};
    const char *type = NULL;
    for (int i = 0; i < 4 && !type; ++i)
      type = json_string_value(json_object_get(i < 2 ? config : text, keys[i % 2]));
    snprintf(out, size, "%.24s", type ? type : "");
  }
  plain(out);
  json_decref(config);
}

static int model_file(const struct dirent *entry) {
  const char *name = entry->d_name, *end = strrchr(name, '.');
  return name[0] != '.' && ((end && !strcmp(end, ".safetensors")) || !strcmp(name, "config.json") ||
                            !strcmp(name, "tokenizer.json"));
}

// Tells one copy of a model from another, wherever it is stored: a digest of
// the sizes of its config, tokenizer and weight files and of 256 blocks from
// across each. Reading 35 GB whole would take longer than the run. Empty when
// a file cannot be read.
static void fingerprint(const char *dir, char out[13]) {
  enum { BLOCK = 4096, BLOCKS = 256 };
  uint8_t state[32 + BLOCK] = {0}, digest[32]; // each digest covers the one before
  struct dirent **names = NULL;
  int count = scandir(dir, &names, model_file, alphasort), read_all = count > 0;
  for (int i = 0; i < count; ++i) {
    char path[PATH_MAX];
    struct stat st;
    int fits = snprintf(path, sizeof path, "%s/%s", dir, names[i]->d_name) < (int)sizeof path;
    int fd = fits ? open(path, O_RDONLY | O_CLOEXEC) : -1;
    free(names[i]);
    if (fd < 0 || fstat(fd, &st)) {
      read_all = 0;
      st.st_size = 0;
    }
    off_t step = st.st_size / BLOCKS > BLOCK ? st.st_size / BLOCKS : BLOCK;
    for (off_t at = 0; at < st.st_size && read_all; at += step) {
      ssize_t n = pread(fd, state + 32, BLOCK, at);
      read_all = n > 0;
      qp_sha256(state, 32 + (size_t)(n > 0 ? n : 0), digest);
      memcpy(state, digest, 32);
    }
    int n = snprintf((char *)state + 32, BLOCK, "%lld", (long long)st.st_size);
    qp_sha256(state, 32 + (size_t)n, digest);
    memcpy(state, digest, 32);
    if (fd >= 0)
      close(fd);
  }
  free(names);
  out[0] = 0;
  for (int i = 0; i < 6 && read_all; ++i)
    snprintf(out + 2 * i, 3, "%02x", state[i]);
}

// The value of a switch, or NULL when it is not set.
static const char *switch_value(int which, char out[24]) {
  const char *value = getenv(k_switches[which]);
  if (!value || !value[0])
    return NULL;
  snprintf(out, 24, "%s", value);
  plain(out);
  return out;
}

// ---- Running one length ----

typedef enum { NOT_RUN = 0, RAN, FAILED } run_status;

typedef struct {
  uint32_t requested;
  uint32_t length, step; // prompt tokens, and how many of them the GPU read at once
  run_status status;
  uint32_t planned, rounds, matching; // rounds that finished; fewest reply tokens as expected in one
  double first[MAX_ROUNDS], reply[MAX_ROUNDS]; // seconds to the first token; tokens a second
  uint64_t gpu_bytes, process_bytes;
  char note[320]; // why it did not run, or what went wrong
} outcome;

typedef struct {
  const char *dir, *kv, *library; // the model, --kv-cache and --metallib
  uint32_t step;                  // --chunk, or 0
  char name[256], format[64], mark[13], generator[PATH_MAX];
  // As quench-generate reports them.
  char opened[PATH_MAX], precision[16];
  int thermal_start, thermal_worst; // -1 until a round finishes
  double overhead;                  // seconds a process spends outside its rounds
} bench;

static volatile sig_atomic_t child, interrupted, timed_out;

// Ctrl-C ends the run but not the report. Anything else ends both.
static void on_signal(int number) {
  if (number == SIGALRM)
    timed_out = 1;
  else
    interrupted = 1;
  if (child > 0)
    kill((pid_t)child, number == SIGALRM ? SIGKILL : SIGTERM);
  if (number != SIGINT && number != SIGALRM)
    _exit(128 + number);
}

static void replace_all(char *text, size_t size, const char *from, const char *to) {
  size_t a = strlen(from), b = strlen(to);
  for (char *at = text; a && (at = strstr(at, from)); at += b) {
    size_t rest = strlen(at + a) + 1;
    if ((size_t)(at - text) + b + rest > size)
      return;
    memmove(at + b, at + a, rest);
    memcpy(at, to, b);
  }
}

// Cuts every file path in text to its last part. A folder's name may hold
// spaces, so a path counts as running to its closing quote, the next ": " or
// the end of the text.
static void hide_folders(char *text) {
  char *out = text;
  for (const char *c = text; *c;) {
    char before = c > text ? c[-1] : ' ';
    int start = !strncmp(c, "/", 1) || !strncmp(c, "~/", 2) || !strncmp(c, "./", 2) ||
                !strncmp(c, "../", 3);
    if (start && !isalnum((unsigned char)before) && !strchr("/.~_-", before)) {
      const char *end = before == '\'' || before == '"' ? strchr(c, before) : strstr(c, ": ");
      const char *part = end ? end : c + strlen(c);
      while (part[-1] != '/')
        --part;
      c = part;
      while (*c && c != end)
        *out++ = *c++;
    } else {
      *out++ = *c++;
    }
  }
  *out = 0;
}

// The last line a program wrote to err, for the report. The model keeps its
// name and other files their own, so it does not say whose Mac this is.
static void last_message(FILE *err, const bench *b, char *out, size_t size) {
  char line[2048], last[2048] = "", folder[PATH_MAX + 2];
  rewind(err);
  while (fgets(line, sizeof line, err)) {
    line[strcspn(line, "\r\n")] = 0;
    if (line[0])
      memcpy(last, line, sizeof last);
  }
  // Control characters hold the model's place, since its name has a slash.
  snprintf(folder, sizeof folder, "%s/", b->dir);
  replace_all(last, sizeof last, folder, "\1\2");
  replace_all(last, sizeof last, b->dir, "\1");
  const char *home = getenv("HOME");
  if (home && home[0] && home[1]) {
    snprintf(folder, sizeof folder, "%s/", home);
    replace_all(last, sizeof last, folder, "/");
    replace_all(last, sizeof last, home, "~");
  }
  hide_folders(last);
  replace_all(last, sizeof last, "\2", "/");
  replace_all(last, sizeof last, "\1", b->name);
  snprintf(out, size, "%s", last);
}

static void copy_text(char *out, size_t size, const json_t *value) {
  if (json_is_string(value))
    snprintf(out, size, "%s", json_string_value(value));
}

// Adds one line of quench-generate's output to o. 0, or -1 when it is not a
// finished request.
static int add_round(bench *b, const char *line, const uint32_t *expected, outcome *o) {
  json_t *r = json_loads(line, 0, NULL), *ids = json_object_get(r, "generated_ids");
  double first = json_number_value(json_object_get(r, "first_id_s"));
  double reply = json_number_value(json_object_get(r, "decode_tokens_s"));
  if (json_array_size(ids) != REPLY || !(first > 0) || !(reply > 0) || o->rounds == MAX_ROUNDS) {
    json_decref(r);
    return -1;
  }
  uint32_t same = 0;
  while (same < REPLY && json_integer_value(json_array_get(ids, same)) == (json_int_t)expected[same])
    ++same;
  if (!o->rounds || same < o->matching)
    o->matching = same;
  o->first[o->rounds] = first;
  o->reply[o->rounds++] = reply;
  uint64_t gpu = (uint64_t)json_integer_value(json_object_get(r, "metal_allocated_bytes"));
  uint64_t process = (uint64_t)json_integer_value(json_object_get(r, "peak_process_bytes"));
  o->gpu_bytes = gpu > o->gpu_bytes ? gpu : o->gpu_bytes;
  o->process_bytes = process > o->process_bytes ? process : o->process_bytes;
  copy_text(b->opened, sizeof b->opened, json_object_get(r, "shader_library"));
  copy_text(b->precision, sizeof b->precision, json_object_get(r, "kv_cache"));
  o->step = (uint32_t)json_integer_value(json_object_get(r, "chunk"));
  size_t i;
  json_t *v;
  json_array_foreach(json_object_get(r, "thermal"), i, v) {
    int state = (int)json_integer_value(v);
    if (state < 0 || state > 3)
      continue;
    if (b->thermal_start < 0)
      b->thermal_start = state;
    if (state > b->thermal_worst)
      b->thermal_worst = state;
  }
  json_decref(r);
  return 0;
}

// Only forward kernel identifiers and bounded numeric aggregates.
static json_t *read_samples(const char *line, uint32_t chunk) {
  json_t *root = json_loads(line, JSON_REJECT_DUPLICATES, NULL);
  json_t *rows = json_object_get(root, "dispatch_us"), *entry;
  const char *key;
  json_t *result = NULL;
  if (!json_object_size(rows) || json_object_size(rows) > 256 ||
      json_integer_value(json_object_get(root, "chunk")) != chunk)
    goto done;
  json_object_foreach(rows, key, entry) {
    json_int_t n = json_integer_value(json_object_get(entry, "calls"));
    double us = json_number_value(json_object_get(entry, "us"));
    if (!*key || strlen(key) >= 47 || n <= 0 || n > 10000000 ||
        json_object_size(entry) != 2 || !json_is_number(json_object_get(entry, "us")) ||
        !(us >= 0 && us < 120000000))
      goto done;
    for (const char *c = key; *c; ++c)
      if (!isalnum((unsigned char)*c) && *c != '_')
        goto done;
  }
  result = json_pack("{s:i,s:i,s:b,s:O}", "chunk", (int)chunk, "prompt", 128,
                     "partial", !json_is_false(json_object_get(root, "partial")), "dispatch_us", rows);
done:
  json_decref(root);
  return result;
}

// ids holds the prompt and then the expected reply, except for a profile. That
// runs under the caller's alarm, which is cut to SAMPLE_SECONDS after loading.
static void run_length(bench *b, const uint32_t *ids, uint32_t rounds, outcome *o,
                       json_t *profiles) {
  char repeat[16], reply[16], step[16];
  snprintf(repeat, sizeof repeat, "%u", rounds);
  snprintf(reply, sizeof reply, "%d", profiles ? 1 : REPLY);
  snprintf(step, sizeof step, "%u", b->step);
  const char *args[18] = {b->generator, b->dir, "--ids-stdin", "--tokens", reply,
                          "--mtp", "0", "--repeat", repeat};
  int n = 9, out[2] = {-1, -1};
  if (profiles)
    args[n++] = "--profile-prefill";
  if (b->kv) {
    args[n++] = "--kv-cache";
    args[n++] = b->kv;
  }
  if (b->library) {
    args[n++] = "--metallib";
    args[n++] = b->library;
  }
  if (b->step) {
    args[n++] = "--chunk";
    args[n++] = step;
  }
  o->status = FAILED;
  double started = cli_now();
  FILE *in = tmpfile(), *err = tmpfile(), *lines = NULL;
  if (!in || !err || pipe(out) || !(lines = fdopen(out[0], "r"))) {
    snprintf(o->note, sizeof o->note, "%s", profiles ? "generation failed" : strerror(errno));
    if (in)
      fclose(in);
    if (err)
      fclose(err);
    if (out[0] >= 0) {
      close(out[0]);
      close(out[1]);
    }
    return;
  }
  for (uint32_t i = 0; i < o->length; ++i)
    fprintf(in, "%c%u", i ? ',' : '[', ids[i]);
  fputs("]\n", in);
  int ready = !fflush(in);
  rewind(in);
  // Held until child is set, so a Ctrl-C here cannot leave the process behind.
  sigset_t held, before;
  sigemptyset(&held);
  sigaddset(&held, SIGALRM);
  sigaddset(&held, SIGINT);
  sigaddset(&held, SIGTERM);
  sigaddset(&held, SIGHUP);
  sigprocmask(SIG_BLOCK, &held, &before);
  pid_t pid = ready && !interrupted && !timed_out ? fork() : -1;
  if (!pid) {
    sigprocmask(SIG_SETMASK, &before, NULL);
    dup2(fileno(in), 0);
    dup2(out[1], 1);
    dup2(fileno(err), 2);
    close(out[0]);
    close(out[1]);
    execv(b->generator, (char *const *)(uintptr_t)args);
    dprintf(2, "cannot start quench-generate: %s (build it with make all)\n", strerror(errno));
    _exit(127);
  }
  child = pid;
  sigprocmask(SIG_SETMASK, &before, NULL);
  close(out[1]);
  char *line = NULL;
  size_t room = 0;
  json_t *sample = NULL;
  while (pid > 0 && getline(&line, &room, lines) > 0) {
    if (!profiles) {
      add_round(b, line, ids + o->length, o);
    } else if (!strncmp(line, "{\"loaded\"", 9)) {
      unsigned left = alarm(SAMPLE_SECONDS);
      if (left && left < SAMPLE_SECONDS)
        alarm(left);
    } else if (!sample) {
      sample = read_samples(line, b->step);
    }
  }
  free(line);
  fclose(lines);
  fclose(in);
  int status = -1;
  while (pid > 0 && waitpid(pid, &status, 0) < 0 && errno == EINTR)
    ;
  child = 0;
  if (profiles) {
    int finished = pid > 0 && WIFEXITED(status) && !WEXITSTATUS(status);
    if (sample && !timed_out && finished)
      json_array_append(profiles, sample);
    else
      snprintf(o->note, sizeof o->note, "%s", timed_out  ? "timed out"
                                              : finished ? "no usable counters"
                                                         : "generation failed");
    json_decref(sample);
    fclose(err);
    return;
  }
  double spent = cli_now() - started;
  for (uint32_t i = 0; i < o->rounds; ++i)
    spent -= o->first[i] + REPLY / o->reply[i];
  b->overhead = spent > 0 ? spent : 0;
  if (pid > 0 && WIFEXITED(status) && !WEXITSTATUS(status) && o->rounds == rounds) {
    o->status = RAN;
  } else if (interrupted) {
    snprintf(o->note, sizeof o->note, "stopped early");
  } else {
    last_message(err, b, o->note, sizeof o->note);
    if (!o->note[0] && pid > 0 && WIFSIGNALED(status))
      snprintf(o->note, sizeof o->note, "quench-generate ended with signal %d", WTERMSIG(status));
    else if (!o->note[0])
      snprintf(o->note, sizeof o->note, "quench-generate did not finish");
  }
  fclose(err);
}

static int by_value(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static double median(const double *values, uint32_t count) {
  double sorted[MAX_ROUNDS];
  if (!count)
    return 0;
  memcpy(sorted, values, count * sizeof *sorted);
  qsort(sorted, count, sizeof *sorted, by_value);
  return (sorted[(count - 1) / 2] + sorted[count / 2]) / 2;
}

// ---- The report ----

typedef struct {
  json_t *tiles, *profiles;
  const bench *b;
  const outcome *runs;
  uint32_t count, rounds;
  qd_hardware hardware;
  qd_gpu_support support;
  qb_host host;
  qb_load before, after;
  const char *family;
  uint32_t arch;
  uint64_t model_bytes;
  int server; // something, most likely a Quench server, held its port
  char library[24], digest[13];
} report;

// Names the shader library that ran and digests its bytes, which tells one
// build of it from another.
static void read_library(const bench *b, report *r) {
  char beside[PATH_MAX];
  size_t n = strlen(b->opened), tail = sizeof "/metal41/stages.metallib" - 1;
  int found = !qd_beside_program("stages.metallib", beside, sizeof beside);
  if (!n)
    return;
  if (n >= tail && !strcmp(b->opened + n - tail, "/metal41/stages.metallib"))
    snprintf(r->library, sizeof r->library, "Metal 4.1");
  else
    snprintf(r->library, sizeof r->library, "%s",
             found && !strcmp(b->opened, beside) ? "Metal 4.0" : "custom");
  FILE *f = fopen(b->opened, "rb");
  uint8_t *bytes = NULL, digest[32];
  long size = f && !fseek(f, 0, SEEK_END) ? ftell(f) : -1;
  if (size > 0 && !fseek(f, 0, SEEK_SET) && (bytes = malloc((size_t)size)) &&
      fread(bytes, 1, (size_t)size, f) == (size_t)size) {
    qp_sha256(bytes, (size_t)size, digest);
    for (int i = 0; i < 6; ++i)
      snprintf(r->digest + 2 * i, 3, "%02x", digest[i]);
  }
  free(bytes);
  if (f)
    fclose(f);
}

static int as_expected(const report *r) {
  int ran = 0;
  for (uint32_t i = 0; i < r->count; ++i) {
    const outcome *o = &r->runs[i];
    if ((r->tiles && o->status != RAN) || o->status == FAILED || (o->status == RAN && o->matching < REPLY))
      return 0;
    ran |= o->status == RAN;
  }
  return ran;
}

static json_t *text_or_null(const char *text) {
  return text && text[0] ? json_string(text) : json_null();
}

static json_t *number_or_null(uint64_t value) {
  return value ? json_integer((json_int_t)value) : json_null();
}

static int print_json(const report *r) {
  const bench *b = r->b;
  json_t *lengths = json_array();
  for (uint32_t i = 0; i < r->count; ++i) {
    const outcome *o = &r->runs[i];
    json_t *one = json_object(), *rounds = json_array();
    json_object_set_new(one, "prompt_tokens", json_integer(o->length));
    json_object_set_new(one, "status", json_string(o->status == RAN      ? "ran"
                                                   : o->status == FAILED ? "failed"
                                                                         : "not run"));
    if (r->tiles) {
      json_object_set_new(one, "requested_chunk", number_or_null(o->requested));
      json_object_set_new(one, "planned_rounds", json_integer(o->planned));
    }
    if (o->note[0])
      json_object_set_new(one, "reason", json_string(!r->tiles ? o->note :
          strstr(o->note, "timed out") ? "timed out" :
          strstr(o->note, "nonfinite") ? "nonfinite" :
          o->status == NOT_RUN ? "skipped" : "generation failed"));
    if (o->rounds) {
      double first = median(o->first, o->rounds);
      json_object_set_new(one, "prompt_step", number_or_null(o->step));
      json_object_set_new(one, "first_token_s", json_real(first));
      json_object_set_new(one, "prompt_tokens_s", json_real(o->length / first));
      json_object_set_new(one, "reply_tokens_s", json_real(median(o->reply, o->rounds)));
      json_object_set_new(one, "gpu_bytes", json_integer((json_int_t)o->gpu_bytes));
      json_object_set_new(one, "process_bytes", json_integer((json_int_t)o->process_bytes));
      json_object_set_new(one, "matching_reply_tokens", json_integer(o->matching));
      for (uint32_t k = 0; k < o->rounds; ++k)
        json_array_append_new(rounds, json_pack("{s:f,s:f}", "first_token_s", o->first[k],
                                                "reply_tokens_s", o->reply[k]));
    }
    json_object_set_new(one, "rounds", rounds);
    json_array_append_new(lengths, one);
  }
  json_t *switches = json_object();
  char value[24];
  for (int i = 0; i < SWITCHES; ++i)
    if (switch_value(i, value))
      json_object_set_new(switches, k_switches[i], json_string(value));
  const qd_hardware *h = &r->hardware;
  json_t *out = json_pack(
      "{s:{s:s,s:o}, s:{s:o,s:o,s:o,s:b,s:s,s:o,s:o,s:o}, s:{s:s,s:s,s:o,s:I,s:o}, s:{s:o,s:o},"
      " s:{s:o,s:i,s:i,s:n,s:o}, s:o, s:b, s:{s:o,s:o}, s:b, s:{s:I,s:I,s:I}, s:b}",
      "quench", "version", QUENCH_VERSION, "commit", text_or_null(QUENCH_GIT_SHA),
      "mac", "chip", text_or_null(h->gpu), "gpu_cores", number_or_null(r->host.gpu_cores),
      "gpu_family", number_or_null(h->apple_family), "gpu_family_simulated", h->simulated,
      "gpu_support", qd_gpu_status_name(r->support.status), "memory_bytes", number_or_null(h->memory),
      "macos", text_or_null(r->host.version), "macos_build", text_or_null(r->host.build),
      "model", "name", b->name, "family", r->family, "format", text_or_null(b->format),
      "bytes", (json_int_t)r->model_bytes, "fingerprint", text_or_null(b->mark),
      "shaders", "library", text_or_null(r->library), "sha256_start", text_or_null(r->digest),
      "settings", "kv_cache", text_or_null(b->precision), "reply_tokens", REPLY, "rounds", (int)r->rounds, "draft_model", "switches", switches,
      "lengths", lengths, "output_as_expected", as_expected(r),
      "thermal", "start", text_or_null(b->thermal_start < 0 ? NULL : k_thermal[b->thermal_start]),
      "worst", text_or_null(b->thermal_worst < 0 ? NULL : k_thermal[b->thermal_worst]),
      "low_power_mode", r->before.low_power || r->after.low_power,
      "swap", "used_before_bytes", (json_int_t)r->before.swap_used, "used_after_bytes",
      (json_int_t)r->after.swap_used, "written_bytes",
      (json_int_t)(r->after.swapped_out - r->before.swapped_out),
      "server_running", r->server);
  if (out && r->tiles) {
    json_object_del(json_object_get(out, "model"), "name");
    json_object_del(json_object_get(out, "model"), "format");
    json_object_del(json_object_get(out, "settings"), "switches");
    json_object_set(out, "kernels", r->tiles);
    json_object_set(out, "prefill_samples", r->profiles);
    double best = 0;
    uint32_t chunk = 0;
    for (uint32_t i = 0; i < r->count; ++i) {
      const outcome *o = &r->runs[i];
      if (o->length != 512 || o->status != RAN || o->matching != REPLY ||
          o->rounds < 2 || o->step != o->requested)
        continue;
      double cost = median(o->first, o->rounds) + (REPLY-1) / median(o->reply, o->rounds);
      if (!best || cost < best) {
        best = cost;
        chunk = o->step;
      }
    }
    json_object_set_new(out, "recommended_chunk_512", number_or_null(chunk));
    json_object_set_new(out, "interrupted", json_boolean(interrupted));
  }
  int bad = !out || json_dumpf(out, stdout, JSON_INDENT(2) | JSON_REAL_PRECISION(6)) || puts("") < 0;
  json_decref(out);
  if (bad)
    fputs("quench bench: cannot write the report\n", stderr);
  return bad;
}

// 32768 as "32,768".
static const char *grouped(double value, char out[32]) {
  char digits[24];
  int n = snprintf(digits, sizeof digits, "%.0f", value), at = 0;
  for (int i = 0; i < n; ++i) {
    if (i && (n - i) % 3 == 0)
      out[at++] = ',';
    out[at++] = digits[i];
  }
  out[at] = 0;
  return out;
}

// The widest gap between rounds of one length, as a share of their median.
static double spread(const double *values, uint32_t count) {
  double low = values[0], high = values[0];
  for (uint32_t i = 1; i < count; ++i) {
    low = values[i] < low ? values[i] : low;
    high = values[i] > high ? values[i] : high;
  }
  return (high - low) / median(values, count);
}

static void print_text(const report *r) {
  const bench *b = r->b;
  const qd_hardware *h = &r->hardware;
  char a[32], c[32];
  printf("```\nQuench %s%s%s%s bench report\n", QUENCH_VERSION, QUENCH_GIT_SHA[0] ? " (" : "",
         QUENCH_GIT_SHA, QUENCH_GIT_SHA[0] ? ")" : "");
  printf("Mac: %s", h->gpu[0] ? h->gpu : "no Metal GPU");
  if (r->host.gpu_cores)
    printf(", %u GPU cores", r->host.gpu_cores);
  if (h->apple_family)
    printf(", GPU family %u%s", h->apple_family, h->simulated ? " (simulated)" : "");
  if (h->memory)
    printf(", %.0f GiB memory", (double)h->memory / GiB);
  if (r->host.version[0])
    printf(", macOS %s (%s)", r->host.version, r->host.build);
  printf("\nModel: %s (%s%s%s, %.1f GB)%s%s\n", b->name, r->family, b->format[0] ? ", " : "",
         b->format, (double)r->model_bytes / 1e9, b->mark[0] ? ", fingerprint " : "", b->mark);
  if (r->library[0])
    printf("Shaders: %s library%s%s\n", r->library, r->digest[0] ? ", SHA-256 " : "", r->digest);
  printf("Settings: %sno draft model, %d-token replies, %s%u round%s",
         !strcmp(b->precision, "nvfp4")  ? "NVFP4 context, "
         : !strcmp(b->precision, "bf16") ? "BF16 context, "
                                         : "",
         REPLY, r->rounds == 1 ? "" : "median of ", r->rounds, r->rounds == 1 ? "" : "s");
  for (int i = 0; i < SWITCHES; ++i) {
    char value[24];
    if (switch_value(i, value))
      printf(", %s=%s", k_switches[i], value);
  }
  printf("\n\n%8s  %11s  %12s  %11s  %10s  %s\n", "Prompt", "First token", "Prompt tok/s",
         "Reply tok/s", "GPU memory", "Output");
  double first_spread = 0, reply_spread = 0;
  int wrong = 0;
  for (uint32_t i = 0; i < r->count; ++i) {
    const outcome *o = &r->runs[i];
    printf("%8s", grouped(o->length, a));
    if (!o->rounds) {
      printf("  %s: %s\n", o->status == FAILED ? "failed" : "not run", o->note);
      continue;
    }
    double first = median(o->first, o->rounds);
    printf("  %9.3f s  %12s  %11.1f  %6.2f GiB  ", first, grouped(o->length / first, c),
           median(o->reply, o->rounds), (double)o->gpu_bytes / GiB);
    if (o->matching == REPLY)
      fputs("as expected", stdout);
    else
      wrong = printf("wrong from token %u", o->matching + 1);
    if (o->step < o->length && o->step < MAX_STEP)
      printf("; prompt in steps of %u", o->step);
    if (o->rounds != r->rounds)
      printf(" (%u round%s)", o->rounds, o->rounds == 1 ? "" : "s");
    if (o->status == FAILED)
      printf(", then failed: %s", o->note);
    putchar('\n');
    first_spread = spread(o->first, o->rounds) > first_spread ? spread(o->first, o->rounds) : first_spread;
    reply_spread = spread(o->reply, o->rounds) > reply_spread ? spread(o->reply, o->rounds) : reply_spread;
  }
  putchar('\n');
  if (wrong && r->arch == QD_ARCH_MISTRAL5)
    puts("NemoChonk also goes wrong on an M5 Max: from token 33 at 512, from token 54 at 2,048.\n"
         "The same numbers here do not point to this Mac.");
  if (r->rounds > 1)
    printf("Rounds differ by up to %.1f%% (first token) and %.1f%% (reply)\n", 100 * first_spread,
           100 * reply_spread);
  if (b->thermal_start >= 0) {
    printf("Thermal state: %s at the start, %s at worst%s\n", k_thermal[b->thermal_start],
           k_thermal[b->thermal_worst],
           r->before.low_power || r->after.low_power ? "; Low Power Mode was on" : "");
  }
  if (r->host.version[0])
    printf("Swap: %.1f GiB in use before, %.1f GiB after, %.0f MiB written during the run\n",
           (double)r->before.swap_used / GiB, (double)r->after.swap_used / GiB,
           (double)(r->after.swapped_out - r->before.swapped_out) / (1024.0 * 1024.0));
  if (r->server)
    printf("Another server was running on port %d\n", SERVER_PORT);
  puts("```");
}

// ---- The command ----

static int number(const char *text, uint32_t low, uint32_t high, uint32_t *out) {
  char *end;
  errno = 0;
  unsigned long v = strtoul(text, &end, 10);
  if (!isdigit((unsigned char)*text) || *end || errno || v < low || v > high)
    return -1;
  *out = (uint32_t)v;
  return 0;
}

// "512,2048" in rising order. The count, or 0 when it is not a list of lengths.
static uint32_t read_lengths(const char *text, uint32_t out[MAX_LENGTHS]) {
  char copy[256], *rest = copy, *part;
  uint32_t count = 0;
  if (snprintf(copy, sizeof copy, "%s", text) >= (int)sizeof copy)
    return 0;
  while ((part = strsep(&rest, ","))) {
    uint32_t v, at = count;
    if (count == MAX_LENGTHS || number(part, MIN_PROMPT, MAX_PROMPT, &v))
      return 0;
    for (; at && out[at - 1] > v; --at)
      out[at] = out[at - 1];
    out[at] = v;
    ++count;
  }
  return count;
}

// Whether the memory plan says this length does not fit, with the reason.
static int too_large(qd_plan_context *plan, const qd_hardware *hw, const bench *b, outcome *o) {
  qd_plan_options want = {.kv_nvfp4 = b->kv ? !strcmp(b->kv, "nvfp4") : -1, .mtp_depth = 0,
                          .plain = 1, .hardware = hw, .prompt = o->length, .tokens = REPLY,
                          .capacity = o->length + REPLY - 1, .chunk = b->step};
  qd_memory_plan p;
  char error[512];
  if (!plan || qd_plan_eval(plan, &want, &p, error, sizeof error) || qd_plan_fit(&p, hw) != QD_FIT_NO)
    return 0;
  snprintf(o->note, sizeof o->note, "needs %.1f GiB of GPU memory and this Mac allows %.1f",
           (double)p.total / GiB, (double)qd_hardware_gpu_limit(hw) / GiB);
  return 1;
}

// Isolate Metal from the CLI. A failed or timed-out helper cannot leave an
// open stage behind. Only structured results go into the shareable report.
static json_t *diagnose_tiles(void) {
  char helper[PATH_MAX];
  if (qd_beside_program("quench-tune", helper, sizeof helper))
    return NULL;
  FILE *file = tmpfile();
  if (!file)
    return NULL;
  sigset_t held, before;
  sigfillset(&held);
  sigprocmask(SIG_BLOCK, &held, &before);
  pid_t pid = interrupted ? -1 : fork();
  if (!pid) {
    sigprocmask(SIG_SETMASK, &before, NULL);
    if (dup2(fileno(file), 1) >= 0)
      execl(helper, helper, "tile-report", (char *)NULL);
    _exit(127);
  }
  child = pid;
  sigprocmask(SIG_SETMASK, &before, NULL);
  int status = -1;
  while (pid > 0 && waitpid(pid, &status, 0) < 0 && errno == EINTR)
    ;
  child = 0;
  long size = fseek(file, 0, SEEK_END) ? -1 : ftell(file);
  rewind(file);
  json_t *result = size > 0 && size < 16384 ? json_loadf(file, JSON_REJECT_DUPLICATES, NULL) : NULL;
  fclose(file);
  if (!json_is_object(result) || !json_is_object(json_object_get(result, "operations"))) {
    json_decref(result);
    return NULL;
  }
  if (status != 0)
    json_object_set_new(result, "qualified", json_false());
  return result;
}

int quench_qualify(void) {
  if (cli_port_in_use(SERVER_PORT)) {
    fprintf(stderr, "Stop the server on port %d before qualifying.\n", SERVER_PORT);
    return 1;
  }
  struct sigaction stop = {.sa_handler = on_signal};
  sigemptyset(&stop.sa_mask);
  sigaction(SIGALRM, &stop, NULL);
  sigaction(SIGINT, &stop, NULL);
  sigaction(SIGTERM, &stop, NULL);
  alarm(120);
  json_t *report = diagnose_tiles();
  alarm(0);
  if (!report) {
    fputs("Metal qualification failed. Check quench-tune and the shader libraries.\n", stderr);
    return 1;
  }
  json_object_set_new(report, "version", json_string(QUENCH_VERSION));
  int ok = json_is_true(json_object_get(report, "qualified"));
  json_dumpf(report, stdout, JSON_INDENT(2));
  putchar('\n');
  json_decref(report);
  return !ok;
}

static int measure_model(int argc, char **argv, int diagnose) {
  uint32_t lengths[MAX_LENGTHS], count = sizeof k_lengths / sizeof *k_lengths;
  uint32_t rounds = 3, minutes = 2;
  int json = 0;
  const char *model = NULL;
  bench b = {.thermal_start = -1, .thermal_worst = -1};
  memcpy(lengths, k_lengths, sizeof k_lengths);
  for (int i = 2; i < argc; ++i) {
    const char *arg = argv[i], *value = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(arg, "--help") || !strcmp(arg, "-h"))
      return bench_usage(stdout, 0);
    if (!strcmp(arg, "--json")) {
      json = 1;
    } else if (arg[0] != '-' && !model) {
      model = arg;
    } else if (!strcmp(arg, "--lengths") && value && (count = read_lengths(value, lengths))) {
      ++i;
    } else if (!strcmp(arg, "--rounds") && value && !number(value, 1, MAX_ROUNDS, &rounds)) {
      ++i;
    } else if (!strcmp(arg, "--minutes") && value && !number(value, 1, 1440, &minutes)) {
      ++i;
    } else if (!strcmp(arg, "--kv-cache") && value &&
               (!strcmp(value, "bf16") || !strcmp(value, "nvfp4"))) {
      b.kv = argv[++i];
    } else if (!strcmp(arg, "--metallib") && value) {
      b.library = argv[++i];
    } else if (!strcmp(arg, "--chunk") && value && !number(value, 1, MAX_STEP, &b.step)) {
      ++i;
    } else {
      fprintf(stderr, "invalid argument: %s\n\n", arg);
      return bench_usage(stderr, 2);
    }
  }
  if (!model) {
    fputs("Name the model to measure.\n\n", stderr);
    return bench_usage(stderr, 2);
  }
  static const uint32_t steps[] = {4, 5, 9, 512, 0};
  if (diagnose) {
    if (cli_port_in_use(SERVER_PORT)) {
      fprintf(stderr, "Stop the server on port %d before running diagnostics.\n", SERVER_PORT);
      return 1;
    }
    count = sizeof steps / sizeof *steps;
    for (uint32_t i = 0; i < count; ++i)
      lengths[i] = steps[i] ? 512 : 2048;
    minutes = 8;
    json = 1;
  }
  char dir[PATH_MAX], error[1024];
  if (cli_find_model(model, dir, sizeof dir))
    return 1;
  b.dir = dir;
  qd_arch arch = qd_detect_arch(dir, error, sizeof error);
  if (arch == QD_ARCH_UNKNOWN) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  if (lengths[count - 1] > qd_family_positions(arch) - REPLY) {
    fprintf(stderr, "%s runs prompts of up to %u tokens here\n", qd_family(arch)->display_name,
            qd_family_positions(arch) - REPLY);
    return 2;
  }
  if (qd_beside_program("quench-generate", b.generator, sizeof b.generator)) {
    fputs("cannot locate quench-generate\n", stderr);
    return 1;
  }
  model_name(model, dir, b.name, sizeof b.name);
  model_format(dir, b.format, sizeof b.format);
  fingerprint(dir, b.mark);
  qt_tokenizer *t = qt_open(dir, error, sizeof error);
  ledger text = {.t = t};
  if (!t || build_ledger(&text, lengths[count - 1], error, sizeof error)) {
    fprintf(stderr, "cannot prepare the prompts: %s\n", error);
    free_ledger(&text);
    qt_free(t);
    return 1;
  }

  outcome runs[MAX_LENGTHS] = {0};
  report r = {.b = &b, .runs = runs, .count = count, .rounds = rounds,
              .family = qd_family(arch)->display_name, .arch = arch,
              .model_bytes = cli_folder_bytes(dir),
              .server = cli_port_in_use(SERVER_PORT)};
  int known = !qd_hardware_probe(&r.hardware);
  qd_hardware_support(&r.hardware, &r.support);
  qb_host_read(&r.host);
  if (r.server)
    fprintf(stderr, "A server is running on port %d. If it is Quench, stop it first: it shares the\n"
                    "GPU and its memory.\n", SERVER_PORT);
  if (known && r.support.status == QD_GPU_UNVERIFIED)
    fprintf(stderr, "%s\n", r.support.summary);
  struct sigaction stop = {.sa_handler = on_signal, .sa_flags = SA_RESETHAND};
  sigemptyset(&stop.sa_mask);
  sigaction(SIGINT, &stop, NULL);
  sigaction(SIGTERM, &stop, NULL);
  sigaction(SIGHUP, &stop, NULL);
  double deadline = cli_now() + minutes * 60.0;
  if (diagnose) {
    stop.sa_flags = 0;
    sigaction(SIGALRM, &stop, NULL);
    alarm(120);
    r.tiles = diagnose_tiles();
    alarm(0);
    if (!r.tiles)
      r.tiles = json_pack("{s:b}", "qualified", 0);
    if (!json_is_true(json_object_get(r.tiles, "qualified")))
      interrupted = 1;
  }
  fprintf(stderr, "Measuring %s. Leave the Mac idle; this takes about %u minute%s.\n", b.name,
          minutes, minutes == 1 ? "" : "s");

  qd_plan_context *plan = known && r.hardware.gpu[0] ? qd_plan_open(dir, error, sizeof error) : NULL;
  double started = cli_now(), prompt_speed = 0, reply_speed = 0;
  qb_load_read(&r.before);
  for (uint32_t i = 0; i < count; ++i) {
    outcome *o = &runs[i];
    char shown[32];
    o->length = lengths[i];
    if (diagnose)
      b.step = o->requested = steps[i];
    if (interrupted) {
      snprintf(o->note, sizeof o->note, "stopped early");
      continue;
    }
    if (too_large(plan, &r.hardware, &b, o))
      continue;
    // The last length that ran says how long this one takes.
    double spent = cli_now() - started, left = minutes * 60.0 - spent;
    double one = prompt_speed > 0 ? o->length / prompt_speed + REPLY / reply_speed : 0;
    uint32_t fit = rounds;
    while (!diagnose && one > 0 && fit > 1 && b.overhead + fit * one > left)
      --fit;
    if (!diagnose && one > 0 && b.overhead + fit * one > left) {
      snprintf(o->note, sizeof o->note, "would take too long; add --minutes %.0f",
               (spent + b.overhead + rounds * one) * 1.2 / 60 + 1);
      continue;
    }
    uint32_t *ids = make_prompt(&text, o->length, error, sizeof error);
    if (!ids) {
      o->status = FAILED;
      snprintf(o->note, sizeof o->note, "%s", error);
      continue;
    }
    if (diagnose) {
      // Reserve an equal share of the remaining budget for every later case.
      double share = (deadline - cli_now()) / (count - i);
      json_t *ops = json_object_get(r.tiles, "operations");
      int fallback = json_is_false(json_object_get(json_object_get(ops, "layout"), "native_pass"));
      // A change in dispatch shape can cost far more than linear scaling.
      // Preserve a budget for automatic selection even after a slow nine.
      if (fallback && o->requested == 9 && share > 45)
        share = 45;
      if (fallback && (one >= 12 || (i && runs[i-1].status != RAN)) &&
          (o->requested == 9 || o->requested == 512 || !o->requested))
        fit = 1;
      while (fit > 1 && one > 0 && b.overhead + 1.2 * fit * one > share)
        --fit;
      if (share < 1) {
        snprintf(o->note, sizeof o->note, "diagnostic budget exhausted");
        free(ids);
        continue;
      }
      timed_out = 0;
      alarm((unsigned)share);
    }
    o->planned = fit;
    fprintf(stderr, "  %s-token prompt, %u round%s\n", grouped(o->length, shown), fit,
            fit == 1 ? "" : "s");
    run_length(&b, ids, fit, o, NULL);
    if (diagnose) {
      alarm(0);
      if (timed_out) {
        o->status = FAILED;
        snprintf(o->note, sizeof o->note, "chunk %u timed out", o->requested);
      }
    }
    free(ids);
    if (o->status == RAN) {
      prompt_speed = o->length / median(o->first, o->rounds);
      reply_speed = median(o->reply, o->rounds);
    }
  }
  if (diagnose)
    alarm(0);
  qb_load_read(&r.after);
  if (diagnose) {
    r.profiles = json_array();
    uint32_t *prefix = make_prompt(&text, 512, error, sizeof error);
    bench probe = b;
    for (unsigned i = 0; prefix && i < 4 && !interrupted; ++i) {
      double left = deadline - cli_now();
      probe.step = i == 3 ? 128 : steps[i];
      outcome sample = {.length = 128};
      if (runs[i].status != RAN) {
        snprintf(sample.note, sizeof sample.note, "skipped");
      } else if (left < 1) {
        snprintf(sample.note, sizeof sample.note, "diagnostic budget exhausted");
      } else {
        timed_out = 0;
        alarm((unsigned)left);
        run_length(&probe, prefix, 1, &sample, r.profiles);
        alarm(0);
      }
      if (!sample.note[0] || interrupted)
        continue;
      fprintf(stderr, "  no kernel times for chunk %u: %s\n", probe.step, sample.note);
      json_array_append_new(r.profiles, json_pack("{s:i,s:i,s:s}", "chunk", (int)probe.step,
                                                  "prompt", 128, "reason", sample.note));
    }
    free(prefix);
  }
  qd_plan_close(plan);
  free_ledger(&text);
  qt_free(t);
  read_library(&b, &r);
  int bad = 0;
  if (b.thermal_start > 0)
    fputs("\nThe Mac was already warm, which slows it down. For steadier numbers, let it cool for\n"
          "a few minutes and run this again.\n", stderr);
  if (json) {
    bad = print_json(&r);
  } else {
    fputs("\nTo share this result, copy everything from here on.\n\n", stderr);
    print_text(&r);
  }
  int ok = !bad && as_expected(&r);
  json_decref(r.profiles);
  json_decref(r.tiles);
  return ok ? 0 : 1;
}

int quench_bench_main(int argc, char **argv) {
  return measure_model(argc, argv, 0);
}

int quench_diagnose(char *model) {
  char *args[] = {"quench", "bench", model, "--kv-cache", "bf16", NULL};
  return measure_model(5, args, 1);
}
