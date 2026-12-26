// See expert_store.h.
#include "expert_store.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

// Eight threads with 512 KiB each read an M5 Max's SSD at full speed from two
// experts on.
enum { THREADS = 8, PIECE = 512 << 10, NONE = -1 };

typedef struct {
  int32_t cell; // layer * experts + expert, or NONE
  uint8_t passing; // brought in by a prompt over an expert that was in use
  uint8_t ahead;   // read before a load asked for it
  uint64_t used, load; // when it was last used, and the last load that needs it
} slot;

typedef struct {
  uint32_t first[QD_STORE_SIZES], count[QD_STORE_SIZES]; // slots of each size
  uint64_t at[QD_STORE_SIZES][QD_STORE_PARTS];           // where they start
  uint32_t handle[QD_STORE_PARTS];
  uint8_t *data[QD_STORE_PARTS];
  slot *slots;
} pool;

typedef struct {
  int fd;
  uint64_t offset, bytes;
  uint8_t *to;
} piece;

struct qd_expert_store {
  qd_expert_files f;
  qd_expert_host host;
  int *fd;          // [layers][parts]
  uint64_t *offset; // [layers][experts][parts]
  uint64_t *layer_bytes; // optional [layers][parts] read lengths
  uint8_t *size;    // [layers][experts]
  int32_t *where;   // [layers][experts] slot in the layer's pool, or NONE
  pool *pools;
  uint32_t pool_count;
  uint64_t tick, loads;
  uint8_t *likely; // [layers][experts] used by the layer's last long chunk
  uint32_t most, sent; // experts to read ahead at a time, and those of the last time
  qd_expert_use *use; // of its kind
  qd_expert_stats stats;

  int32_t *reading; // [layers * experts] cells since the last wait
  uint32_t reading_count;
  piece *pieces;
  uint32_t count, cap;
  pthread_t thread[THREADS];
  uint32_t started;
  pthread_mutex_t lock;
  pthread_cond_t work, done;
  uint32_t next, left; // pieces to hand out, and pieces not finished
  int error, stop;
};

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static uint64_t expert_bytes(const qd_expert_files *f, uint32_t size) {
  uint64_t n = 0;
  for (uint32_t p = 0; p < f->parts; ++p)
    n += f->bytes[size][p];
  return n;
}

// ---- Sizes ------------------------------------------------------------------

// Experts of each size in the layers of pool i of n, and the most in one layer.
static void tally(const qd_expert_files *f, uint32_t i, uint32_t n, uint64_t *all, uint64_t *most) {
  memset(all, 0, QD_STORE_SIZES * sizeof *all);
  memset(most, 0, QD_STORE_SIZES * sizeof *most);
  for (uint32_t l = i; l < f->layers; l += n) {
    uint64_t here[QD_STORE_SIZES] = {0};
    for (uint32_t e = 0; e < f->experts; ++e)
      ++here[f->size[(size_t)l * f->experts + e]];
    for (uint32_t k = 0; k < f->sizes; ++k) {
      all[k] += here[k];
      most[k] = here[k] > most[k] ? here[k] : most[k];
    }
  }
}

static uint64_t least(const qd_expert_files *f, uint32_t pools) {
  uint64_t n = 0;
  for (uint32_t i = 0; i < pools; ++i) {
    uint64_t all[QD_STORE_SIZES], most[QD_STORE_SIZES];
    tally(f, i, pools, all, most);
    for (uint32_t k = 0; k < f->sizes; ++k)
      n += most[k] * expert_bytes(f, k);
  }
  return n;
}
uint64_t qd_expert_store_least(const qd_expert_files *f) { return least(f, 1); }
static uint64_t all_slots(const qd_expert_files *f) {
  uint64_t n = 0;
  for (size_t i = 0; i < (size_t)f->layers * f->experts; ++i)
    n += expert_bytes(f, f->size[i]);
  return n;
}

uint64_t qd_expert_store_all(const qd_expert_files *f) {
  if (!f->layer_bytes)
    return all_slots(f);
  uint64_t bytes = 0;
  for (size_t i = 0; i < (size_t)f->layers * f->parts; ++i)
    bytes += f->layer_bytes[i];
  return bytes * f->experts;
}

// Slots of each size: the most one layer has, and an equal share of the rest.
static int make_pool(qd_expert_store *s, uint32_t i, uint64_t budget) {
  const qd_expert_files *f = &s->f;
  pool *p = &s->pools[i];
  uint64_t all[QD_STORE_SIZES], most[QD_STORE_SIZES], fixed = 0, rest = 0;
  tally(f, i, s->pool_count, all, most);
  for (uint32_t k = 0; k < f->sizes; ++k) {
    fixed += most[k] * expert_bytes(f, k);
    rest += (all[k] - most[k]) * expert_bytes(f, k);
  }
  if (budget < fixed)
    return -1;
  double share = rest ? (double)(budget - fixed) / (double)rest : 1;
  uint64_t bytes[QD_STORE_PARTS] = {0};
  uint32_t slots = 0;
  for (uint32_t k = 0; k < f->sizes; ++k) {
    uint64_t more = all[k] - most[k];
    p->first[k] = slots;
    p->count[k] = (uint32_t)(most[k] + (share < 1 ? (uint64_t)((double)more * share) : more));
    slots += p->count[k];
    for (uint32_t part = 0; part < f->parts; ++part) {
      p->at[k][part] = bytes[part];
      bytes[part] += p->count[k] * f->bytes[k][part];
    }
  }
  p->slots = calloc(slots ? slots : 1, sizeof *p->slots);
  if (!p->slots)
    return -1;
  for (uint32_t j = 0; j < slots; ++j)
    p->slots[j].cell = NONE;
  for (uint32_t part = 0; part < f->parts; ++part) {
    void *data = NULL;
    if (s->host.buffer(s->host.context, bytes[part], &p->handle[part], &data))
      return -1;
    p->data[part] = data;
    s->stats.bytes += bytes[part];
  }
  s->stats.slots += slots;
  return 0;
}

// ---- Reading ------------------------------------------------------------------

// Whole pages into a side buffer, then the bytes that were asked for. A read that
// does not start and end on a page would stay in the file cache.
static int read_piece(const piece *p, uint8_t *side, uint64_t page) {
  uint64_t start = p->offset / page * page, skip = p->offset - start, need = skip + p->bytes;
  uint64_t size = (need + page - 1) / page * page;
  for (uint64_t got = 0; got < need;) {
    ssize_t n = pread(p->fd, side + got, size - got, (off_t)(start + got));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return n ? errno : EIO;
    got += (uint64_t)n;
  }
  memcpy(p->to, side + skip, p->bytes);
  return 0;
}

static void *serve(void *context) {
  qd_expert_store *s = context;
  uint64_t page = (uint64_t)getpagesize();
  void *side = NULL;
  int broken = posix_memalign(&side, page, PIECE + 2 * page);
#ifdef __APPLE__
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  pthread_mutex_lock(&s->lock);
  while (!s->stop) {
    if (s->next == s->count) {
      pthread_cond_wait(&s->work, &s->lock);
      continue;
    }
    piece p = s->pieces[s->next++];
    int error = s->error; // after a failure the rest is not worth reading
    pthread_mutex_unlock(&s->lock);
    if (!error)
      error = broken ? broken : read_piece(&p, side, page);
    pthread_mutex_lock(&s->lock);
    if (error && !s->error)
      s->error = error;
    if (!--s->left)
      pthread_cond_signal(&s->done);
  }
  pthread_mutex_unlock(&s->lock);
  free(side);
  return NULL;
}

static int add_pieces(qd_expert_store *s, int fd, uint64_t offset, uint64_t bytes, uint8_t *to) {
  for (uint64_t done = 0; done < bytes;) {
    if (s->count == s->cap) {
      uint32_t cap = s->cap ? 2 * s->cap : 1024;
      piece *grown = realloc(s->pieces, cap * sizeof *grown);
      if (!grown)
        return -1;
      s->pieces = grown;
      s->cap = cap;
    }
    uint64_t n = PIECE - (offset + done) % PIECE; // later pieces start on a page
    n = bytes - done < n ? bytes - done : n;
    s->pieces[s->count++] = (piece){fd, offset + done, n, to + done};
    done += n;
  }
  return 0;
}

// ---- Slots ----------------------------------------------------------------------

// The slot to use for an expert of this size, sparing those of load oldest and
// later. NULL when there is none.
static slot *find_room(pool *p, uint32_t size, uint64_t oldest) {
  slot *best = NULL;
  for (uint32_t i = 0; i < p->count[size]; ++i) {
    slot *c = &p->slots[p->first[size] + i];
    if (c->cell == NONE)
      return c;
    if (c->load >= oldest)
      continue;
    if (!best || c->passing > best->passing || (c->passing == best->passing && c->used < best->used))
      best = c;
  }
  return best;
}

uint64_t qd_expert_store_at(const qd_expert_store *s, uint32_t layer, uint32_t expert,
                            uint32_t part) {
  size_t cell = (size_t)layer * s->f.experts + expert;
  const pool *p = &s->pools[layer % s->pool_count];
  uint32_t k = s->size[cell];
  return p->at[k][part] + ((uint32_t)s->where[cell] - p->first[k]) * s->f.bytes[k][part];
}
uint32_t qd_expert_store_buffer(const qd_expert_store *s, uint32_t layer, uint32_t part) {
  return s->pools[layer % s->pool_count].handle[part];
}

static void forget(qd_expert_store *s, uint32_t cell) {
  uint32_t layer = cell / s->f.experts;
  s->pools[layer % s->pool_count].slots[s->where[cell]].cell = NONE;
  s->where[cell] = NONE;
  if (s->host.placed)
    s->host.placed(s->host.context, layer, cell % s->f.experts, NULL);
}

// Give an expert a slot and start reading it. 0, 1 when there is no room, or -1
// without memory.
static int fetch(qd_expert_store *s, uint32_t layer, uint32_t expert, int prompt,
                 uint64_t oldest) {
  size_t cell = (size_t)layer * s->f.experts + expert;
  uint32_t size = s->size[cell];
  pool *p = &s->pools[layer % s->pool_count];
  slot *c = find_room(p, size, oldest);
  if (!c)
    return 1;
  int full = c->cell != NONE, failed = 0;
  if (full)
    forget(s, (uint32_t)c->cell);
  *c = (slot){.cell = (int32_t)cell, .passing = prompt && full, .used = prompt ? 0 : ++s->tick,
              .load = s->loads};
  s->where[cell] = (int32_t)(c - p->slots);
  s->reading[s->reading_count++] = (int32_t)cell;
  uint64_t at[QD_STORE_PARTS];
  pthread_mutex_lock(&s->lock); // the threads must not see the list while it grows
  if (!s->left)
    s->count = s->next = 0;
  uint32_t shown = s->count;
  for (uint32_t part = 0; part < s->f.parts && !failed; ++part) {
    at[part] = qd_expert_store_at(s, layer, expert, part);
    size_t i = (size_t)layer * s->f.parts + part;
    uint64_t bytes = s->layer_bytes ? s->layer_bytes[i] : s->f.bytes[size][part];
    failed = add_pieces(s, s->fd[i], s->offset[cell * s->f.parts + part], bytes,
                        p->data[part] + at[part]);
    s->use->read_bytes += bytes;
  }
  s->left += s->count - shown;
  if (failed)
    s->error = ENOMEM; // the next wait forgets what was being read
  pthread_cond_broadcast(&s->work);
  pthread_mutex_unlock(&s->lock);
  ++s->use->read;
  if (s->host.placed)
    s->host.placed(s->host.context, layer, expert, at);
  return failed;
}

int qd_expert_store_load(qd_expert_store *s, uint32_t layer, const uint32_t *ids, uint32_t count,
                         int prompt) {
  for (uint32_t i = 0; i < count; ++i)
    if (layer >= s->f.layers || ids[i] >= s->f.experts) {
      errno = EINVAL;
      return -1;
    }
  pool *p = &s->pools[layer % s->pool_count];
  int32_t *where = s->where + (size_t)layer * s->f.experts;
  ++s->loads;
  s->use = &s->stats.use[prompt != 0];
  uint64_t before = s->use->used;
  if (s->sent == s->most) { // as many as the SSD reads until the routing is known
    pthread_mutex_lock(&s->lock);
    int late = s->left > 0;
    pthread_mutex_unlock(&s->lock);
    s->most = late ? s->most - s->most / 4 : s->most + s->most / 4;
  }
  s->sent = 0;
  // What is in memory first, so that nothing else takes its place.
  for (uint32_t i = 0; i < count; ++i) {
    if (where[ids[i]] == NONE)
      continue;
    slot *c = &p->slots[where[ids[i]]];
    s->use->used += c->load != s->loads || c->ahead;
    c->ahead = 0;
    c->load = s->loads;
    if (!prompt) {
      c->used = ++s->tick;
      c->passing = 0;
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (where[ids[i]] != NONE)
      continue;
    ++s->use->used;
    int st = fetch(s, layer, ids[i], prompt, s->loads);
    if (st > 0) { // open left room for a whole layer: another one was read ahead
      if (qd_expert_store_wait(s))
        return -1;
      for (uint32_t k = 0; k < s->f.sizes; ++k)
        for (uint32_t j = 0; j < p->count[k]; ++j)
          if (p->slots[p->first[k] + j].ahead)
            p->slots[p->first[k] + j].load = 0;
      st = fetch(s, layer, ids[i], prompt, s->loads);
    }
    if (st) {
      (void)qd_expert_store_wait(s);
      errno = ENOMEM;
      return -1;
    }
  }
  if (prompt && s->use->used - before > s->f.experts / 4) {
    uint8_t *likely = s->likely + (size_t)layer * s->f.experts;
    memset(likely, 0, s->f.experts);
    for (uint32_t i = 0; i < count; ++i)
      likely[ids[i]] = 1;
  }
  return 0;
}

int qd_expert_store_ahead(qd_expert_store *s, uint32_t layer) {
  if (layer >= s->f.layers) {
    errno = EINVAL;
    return -1;
  }
  size_t first = (size_t)layer * s->f.experts;
  pool *p = &s->pools[layer % s->pool_count];
  int st = 0;
  s->use = &s->stats.use[1];
  // These belong to the load that comes next, which keeps them until it is done.
  ++s->loads;
  for (uint32_t e = 0; e < s->f.experts; ++e)
    if (s->likely[first + e] && s->where[first + e] != NONE) {
      slot *c = &p->slots[s->where[first + e]];
      c->load = s->loads;
      c->ahead = 1;
    }
  for (uint32_t e = 0; e < s->f.experts && s->sent < s->most && !st; ++e)
    if (s->likely[first + e] && s->where[first + e] == NONE &&
        !(st = fetch(s, layer, e, 1, s->loads - 1))) {
      p->slots[s->where[first + e]].ahead = 1;
      ++s->sent;
    }
  --s->loads;
  if (st < 0)
    errno = ENOMEM;
  return st < 0 ? -1 : 0;
}

int qd_expert_store_wait(qd_expert_store *s) {
  pthread_mutex_lock(&s->lock);
  if (s->left) {
    double start = now();
    while (s->left)
      pthread_cond_wait(&s->done, &s->lock);
    s->use->wait_s += now() - start;
  }
  int error = s->error;
  s->error = 0;
  pthread_mutex_unlock(&s->lock);
  for (uint32_t i = 0; error && i < s->reading_count; ++i)
    if (s->where[s->reading[i]] != NONE)
      forget(s, (uint32_t)s->reading[i]);
  s->reading_count = 0;
  if (error)
    errno = error;
  return error ? -1 : 0;
}

void qd_expert_store_stats(const qd_expert_store *s, qd_expert_stats *out) { *out = s->stats; }

// ---- Opening ----------------------------------------------------------------------

static int open_files(qd_expert_store *s, char *error, size_t size) {
  const qd_expert_files *f = &s->f;
  size_t n = (size_t)f->layers * f->parts;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i > 2 * f->parts ? i - 2 * f->parts : 0; j < i && s->fd[i] < 0; ++j)
      if (!strcmp(f->path[i], f->path[j]))
        s->fd[i] = s->fd[j];
    if (s->fd[i] >= 0)
      continue;
    s->fd[i] = openat(f->directory, f->path[i], O_RDONLY | O_CLOEXEC);
    if (s->fd[i] < 0) {
      snprintf(error, size, "%s: %s", f->path[i], strerror(errno));
      return -1;
    }
#ifdef F_NOCACHE
    (void)fcntl(s->fd[i], F_NOCACHE, 1);
#endif
  }
  return 0;
}

qd_expert_store *qd_expert_store_open(const qd_expert_files *f, uint64_t budget,
                                      const qd_expert_host *host, char *error, size_t size) {
  size_t cells = (size_t)f->layers * f->experts;
  if (!cells || cells > INT32_MAX || !f->parts || f->parts > QD_STORE_PARTS || !f->sizes ||
      f->sizes > QD_STORE_SIZES) {
    snprintf(error, size, "unsupported expert layout");
    return NULL;
  }
  for (size_t i = 0; i < cells; ++i)
    if (f->size[i] >= f->sizes) {
      snprintf(error, size, "unsupported expert layout");
      return NULL;
    }
  size_t files = (size_t)f->layers * f->parts;
  for (size_t i = 0; f->layer_bytes && i < files; ++i)
    if (f->sizes != 1 || !f->layer_bytes[i] || f->layer_bytes[i] > f->bytes[0][i % f->parts]) {
      snprintf(error, size, "invalid expert read length");
      return NULL;
    }
  qd_expert_store *s = calloc(1, sizeof *s);
  if (!s) {
    snprintf(error, size, "out of memory");
    return NULL;
  }
  s->f = *f;
  s->host = *host;
  s->stats.experts = cells;
  pthread_mutex_init(&s->lock, NULL);
  pthread_cond_init(&s->work, NULL);
  pthread_cond_init(&s->done, NULL);
  uint64_t all = all_slots(f);
  budget = budget < all ? budget : all;
  s->pool_count = (uint32_t)((budget + QD_STORE_BUFFER - 1) / QD_STORE_BUFFER);
  s->pool_count = s->pool_count > f->layers ? f->layers : s->pool_count ? s->pool_count : 1;
  if (f->layer_bytes) {
    s->layer_bytes = malloc(files * sizeof *s->layer_bytes);
    if (!s->layer_bytes) {
      snprintf(error, size, "out of memory");
      qd_expert_store_close(s);
      return NULL;
    }
    memcpy(s->layer_bytes, f->layer_bytes, files * sizeof *s->layer_bytes);
    s->f.layer_bytes = s->layer_bytes;
  }
  s->fd = malloc(files * sizeof *s->fd);
  for (size_t i = 0; s->fd && i < files; ++i)
    s->fd[i] = -1; // before anything can fail: close closes the others
  s->offset = malloc(cells * f->parts * sizeof *s->offset);
  s->size = malloc(cells);
  s->where = malloc(cells * sizeof *s->where);
  s->reading = malloc(cells * sizeof *s->reading);
  s->likely = calloc(cells, 1);
  s->pools = calloc(s->pool_count, sizeof *s->pools);
  if (!s->fd || !s->offset || !s->size || !s->where || !s->reading ||
      !s->likely || !s->pools) {
    snprintf(error, size, "out of memory");
    qd_expert_store_close(s);
    return NULL;
  }
  memcpy(s->offset, f->offset, cells * f->parts * sizeof *s->offset);
  memcpy(s->size, f->size, cells);
  s->most = 32;
  s->f.size = s->size;
  s->f.offset = s->offset;
  for (size_t i = 0; i < cells; ++i)
    s->where[i] = NONE;
  int st = open_files(s, error, size);
  s->f.path = NULL;
  if (!st && budget < least(f, s->pool_count)) {
    snprintf(error, size, "%.1f GiB for experts is too little; this model needs %.1f GiB",
             (double)budget / (1 << 30), (double)least(f, s->pool_count) / (1 << 30));
    st = -1;
  }
  // Each pool gets the share its layers have of all experts.
  uint64_t given = 0, seen = 0;
  for (uint32_t i = 0; !st && i < s->pool_count; ++i) {
    uint64_t count[QD_STORE_SIZES], most[QD_STORE_SIZES];
    tally(&s->f, i, s->pool_count, count, most);
    for (uint32_t k = 0; k < f->sizes; ++k)
      seen += count[k] * expert_bytes(f, k);
    uint64_t upto = seen == all ? budget : (uint64_t)((double)budget * ((double)seen / (double)all));
    st = make_pool(s, i, upto - given);
    given = upto;
    if (st)
      snprintf(error, size, "cannot allocate memory for the experts");
  }
  while (!st && s->started < THREADS) {
    st = pthread_create(&s->thread[s->started], NULL, serve, s);
    if (st)
      snprintf(error, size, "cannot start the threads that read experts");
    else
      ++s->started;
  }
  if (st) {
    qd_expert_store_close(s);
    return NULL;
  }
  return s;
}

void qd_expert_store_close(qd_expert_store *s) {
  if (!s)
    return;
  pthread_mutex_lock(&s->lock);
  s->stop = 1;
  pthread_cond_broadcast(&s->work);
  pthread_mutex_unlock(&s->lock);
  while (s->started)
    pthread_join(s->thread[--s->started], NULL);
  size_t files = (size_t)s->f.layers * s->f.parts;
  for (size_t i = 0; s->fd && i < files; ++i) {
    int fd = s->fd[i];
    for (size_t j = i; j < files; ++j) // layers share files
      if (s->fd[j] == fd)
        s->fd[j] = -1;
    if (fd >= 0)
      close(fd);
  }
  for (uint32_t i = 0; s->pools && i < s->pool_count; ++i)
    free(s->pools[i].slots);
  pthread_mutex_destroy(&s->lock);
  pthread_cond_destroy(&s->work);
  pthread_cond_destroy(&s->done);
  free(s->pools);
  free(s->fd);
  free(s->offset);
  free(s->layer_bytes);
  free(s->size);
  free(s->where);
  free(s->reading);
  free(s->likely);
  free(s->pieces);
  free(s);
}
