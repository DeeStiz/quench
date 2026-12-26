// Assemble a routed projection in expert ID order without expanding its codes.
// Safetensors order is arbitrary. Each expert also has its own bit rate.
#include "exl3_banks.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TILES, INPUT, OUTPUT, META, FIELDS };
static const char *const fields[] = {"trellis", "suh", "svh", "offsets"};

typedef struct {
  char stem[160];
  uint32_t K, N, experts, book;
  qd_tensor *parts[FIELDS][Q4_EXPERTS];
} bank;

static int compare(const void *a, const void *b) {
  return strcmp(((const qd_tensor *)a)->name, ((const qd_tensor *)b)->name);
}

static int collect(bank **banks, uint32_t *count, qd_tensor *t, const char *at,
                   qd_exl3_layout layout) {
  uint32_t experts = layout == QD_EXL3_Q3 ? 128 : Q4_EXPERTS;
  uint32_t width = layout == QD_EXL3_Q3 ? 768 : Q4_EXPERT_WIDTH;
  uint32_t book = layout == QD_EXL3_Q3 ? 0 : layout == QD_EXL3_Q35 ? 1 : 2;
  const char *id = at + strlen(".mlp.experts.");
  char *end;
  unsigned long e = strtoul(id, &end, 10);
  if (*id < '0' || *id > '9' || e >= experts || *end != '.' || at - t->name > 100)
    return -1;
  const char *part = end + 1, *dot = strchr(part, '.');
  if (!dot || dot - part > 12)
    return -1;
  uint32_t field = 0;
  while (field < META && strcmp(dot + 1, fields[field]))
    ++field;
  if (field == META && (!book || strcmp(dot + 1, book == 1 ? "mcg" : "mul1")))
    return -1;
  char proj[16], stem[160];
  snprintf(proj, sizeof proj, "%.*s", (int)(dot - part), part);
  int down = !strcmp(proj, "down_proj");
  if (!down && strcmp(proj, "gate_proj") && strcmp(proj, "up_proj"))
    return -1;
  snprintf(stem, sizeof stem, "%.*s.mlp.switch_mlp.%s", (int)(at - t->name), t->name, proj);
  uint32_t b = 0;
  while (b < *count && strcmp((*banks)[b].stem, stem))
    ++b;
  if (b == *count) {
    // Bound metadata even for a malformed index full of incomplete layers.
    if (b >= 3 * 257)
      return -1;
    bank *all = realloc(*banks, (b + 1) * sizeof *all);
    if (!all)
      return -1;
    *banks = all;
    ++*count;
    all[b] = (bank){.K = down ? width : Q4_HIDDEN, .experts = experts,
                    .N = down ? Q4_HIDDEN : width, .book = book};
    strcpy(all[b].stem, stem);
  }
  if ((*banks)[b].parts[field][e])
    return -1;
  (*banks)[b].parts[field][e] = t;
  return 0;
}

static int collapse(bank *b) {
  uint32_t K = b->K, N = b->N;
  uint32_t offsets[Q4_EXPERTS], rates[Q4_EXPERTS], words = 0;
  for (uint32_t e = 0; e < b->experts; ++e) {
    qd_tensor *t = b->parts[TILES][e], *u = b->parts[INPUT][e],
              *v = b->parts[OUTPUT][e], *m = b->parts[META][e];
    if (!t || !u || !v || t->dtype != QD_TYPE_I16 || t->rank != 3 ||
        t->rows != K / 16 || t->columns != N / 16 ||
        u->dtype != QD_TYPE_F16 || u->rank != 1 || u->rows != K ||
        v->dtype != QD_TYPE_F16 || v->rank != 1 || v->rows != N ||
        (b->book && (!m || m->dtype != QD_TYPE_I32 || m->rank > 1 || m->bytes != 4)))
      return -1;
    uint64_t unit = (uint64_t)K * N / 16;
    if (t->bytes % unit || t->bytes / unit < 2 || t->bytes / unit > 16)
      return -1;
    offsets[e] = words;
    rates[e] = (uint32_t)(t->bytes / unit);
    if (b->book != 2 && rates[e] % 2)
      return -1;
    words += (uint32_t)(t->bytes / 4);
  }
  // Reuse the first entry of each field for the virtual tensor. Its stored
  // record lists the pieces for one batched qd_weight_read per file.
  for (uint32_t f = 0; f < FIELDS; ++f) {
    // 3inst exports have no multipliers. Reuse a tile entry that was
    // folded into the first virtual tensor for the generated offsets.
    int generated = f == META && !b->book;
    qd_tensor *t = generated ? b->parts[TILES][1] : b->parts[f][0];
    qd_exl3_bank *data = calloc(1, sizeof *data);
    if (!data)
      return -1;
    data->stored.change = QD_EXL3_BANK;
    data->experts = b->experts;
    data->book = b->book;
    t->stored = &data->stored;
    for (uint32_t e = 0; e < b->experts; ++e) {
      if (f == META) {
        data->word[e] = offsets[e];
        data->bits2[e] = rates[e];
      }
      if (generated)
        continue;
      qd_tensor *p = b->parts[f][e];
      if (p->shard != t->shard)
        return -1;
      data->file[e] = p->offset;
      data->size[e] = (uint32_t)p->bytes;
      free(p->name);
      p->name = NULL;
    }
    char name[192];
    snprintf(name, sizeof name, "%s.%s", b->stem, fields[f]);
    if (!(t->name = strdup(name)))
      return -1;
    t->dtype = f == TILES ? QD_TYPE_I16 : f == META ? QD_TYPE_U32 : QD_TYPE_F16;
    t->rank = f == TILES ? 1 : 2;
    t->rows = f == TILES ? words * 2 : b->experts;
    t->columns = f == TILES ? 0 : f == META ? 3 : f == INPUT ? K : N;
    t->bytes = f == TILES ? words * 4 : t->rows * t->columns * (f == META ? 4 : 2);
  }
  return 0;
}

int qd_exl3_banks(qd_tensor *tensors, uint32_t *count, qd_exl3_layout layout,
                  char *error, size_t size) {
  bank *banks = NULL;
  uint32_t n = 0;
  const char *problem = "invalid EXL3 expert tensor";
  for (uint32_t i = 0; i < *count; ++i) {
    qd_tensor *t = &tensors[i];
    if (layout == QD_EXL3_Q4 && !strncmp(t->name, "model.language_model.", 21))
      memcpy(t->name, "language_model.model.", 21);
    else if (layout == QD_EXL3_Q4 && !strncmp(t->name, "lm_head.", 8)) {
      char *name = malloc(strlen(t->name) + sizeof "language_model.");
      if (!name)
        goto fail;
      strcpy(name, "language_model.");
      strcat(name, t->name);
      free(t->name);
      t->name = name;
    }
    // Bank offsets are generated exclusively from checked tensor ranges.
    if (strstr(t->name, ".mlp.switch_mlp."))
      goto fail;
    const char *at = strstr(t->name, ".mlp.experts.");
    if (at && collect(&banks, &n, t, at, layout))
      goto fail;
  }
  for (uint32_t i = 0; i < n; ++i)
    if (collapse(&banks[i])) {
      problem = banks[i].stem;
      goto fail;
    }
  uint32_t kept = 0;
  for (uint32_t i = 0; i < *count; ++i)
    if (tensors[i].name)
      tensors[kept++] = tensors[i];
  *count = kept;
  qsort(tensors, kept, sizeof *tensors, compare);
  for (uint32_t i = 1; i < kept; ++i)
    if (!compare(&tensors[i - 1], &tensors[i])) {
      problem = tensors[i].name;
      goto fail;
    }
  free(banks);
  return 0;
fail:
  if (size)
    snprintf(error, size, "invalid, duplicate or incomplete Qwen EXL3 weights: %s", problem);
  free(banks);
  return -1;
}
