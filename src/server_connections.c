// Connection threads and their limit (server_connections.h).
#include "server_connections.h"

#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

static long long milliseconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

int sc_init(sc_pool *pool) {
  pool->busy = 0;
  pool->arriving = NULL;
  return pthread_mutex_init(&pool->lock, NULL) ? -1 : 0;
}

unsigned sc_busy(sc_pool *pool) {
  pthread_mutex_lock(&pool->lock);
  unsigned busy = pool->busy;
  pthread_mutex_unlock(&pool->lock);
  return busy;
}

void sc_heard(sc_place *place) { atomic_store(&place->heard, milliseconds()); }

// The next three run with the lock held.
static void enter(sc_place *p) {
  p->link = &p->pool->arriving;
  p->next = p->pool->arriving;
  if (p->next)
    p->next->link = &p->next;
  p->pool->arriving = p;
}

static void leave(sc_place *p) {
  if (!p->link)
    return;
  *p->link = p->next;
  if (p->next)
    p->next->link = p->link;
  p->link = NULL;
}

// Gives up the place of the request that has been silent longest. Its thread
// reads the end of the stream and stops; it closes the socket only after
// leaving the list, so the descriptor is still its own here.
static int drop_quietest(sc_pool *pool) {
  sc_place *quiet = pool->arriving;
  for (sc_place *p = quiet; p; p = p->next)
    if (atomic_load(&p->heard) < atomic_load(&quiet->heard))
      quiet = p;
  if (!quiet)
    return -1;
  leave(quiet);
  quiet->dropped = 1;
  shutdown(quiet->fd, SHUT_RDWR);
  --pool->busy;
  return 0;
}

int sc_arrived(sc_place *place) {
  pthread_mutex_lock(&place->pool->lock);
  leave(place);
  int dropped = place->dropped;
  pthread_mutex_unlock(&place->pool->lock);
  return dropped ? -1 : 0;
}

static void finish(sc_place *place) {
  pthread_mutex_lock(&place->pool->lock);
  leave(place);
  if (!place->dropped)
    --place->pool->busy;
  pthread_mutex_unlock(&place->pool->lock);
}

static void *serve_connection(void *context) {
  sc_place *place = context;
  place->pool->serve(place->pool->context, place->fd, place);
  finish(place);
  close(place->fd);
  free(place);
  return NULL;
}

static int start(sc_pool *pool, int fd) {
  sc_place *place = calloc(1, sizeof *place);
  pthread_attr_t attr;
  if (!place || pthread_attr_init(&attr)) {
    free(place);
    return -1;
  }
  place->pool = pool;
  place->fd = fd;
  sc_heard(place);
  pthread_mutex_lock(&pool->lock);
  int full = pool->busy >= pool->limit && drop_quietest(pool);
  if (!full) {
    ++pool->busy;
    enter(place);
  }
  pthread_mutex_unlock(&pool->lock);
  int failed = full;
  if (!full) {
    // The main thread's stack size: it served every request of a one-worker
    // server, and the engine runs on whichever thread holds the lane.
    failed = pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) ||
             pthread_attr_setstacksize(&attr, 8u << 20);
#ifdef __APPLE__
    // Darwin threads start at QOS_CLASS_DEFAULT whatever their creator's
    // class; the engine runs here, so ask for performance cores.
    if (!failed)
      failed = pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
    pthread_t thread;
    failed = failed || pthread_create(&thread, &attr, serve_connection, place);
    if (failed)
      finish(place);
  }
  pthread_attr_destroy(&attr);
  if (failed)
    free(place);
  return failed ? -1 : 0;
}

void sc_accept(sc_pool *pool, int listener) {
  for (;;) {
    int fd = accept(listener, NULL, NULL);
    if (fd < 0) {
      if (errno == EINTR || errno == ECONNABORTED)
        continue;
      if (errno == EMFILE || errno == ENFILE) {
        // Every descriptor is in use: wait for a connection to finish.
        pthread_mutex_lock(&pool->lock);
        drop_quietest(pool);
        pthread_mutex_unlock(&pool->lock);
        nanosleep(&(struct timespec){.tv_nsec = 50000000}, NULL);
        continue;
      }
      return;
    }
    int one = 1;
    struct timeval wait = {.tv_sec = 60};
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof wait);
    if (start(pool, fd)) {
      pool->serve(pool->context, fd, NULL);
      close(fd);
    }
  }
}
