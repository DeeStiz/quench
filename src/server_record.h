// quench-server --record: the chats of one server run, written so that quench
// replay (src/replay.c) can send them again and compare the replies.
//
// The file is JSON Lines. The first line has the server's options, a "model"
// line follows whenever another engine answers, and each "turn" line has one
// request, with its sampling seed, and the token IDs of its reply. Prompts and
// replies are stored as they are, in a file only this account can read.
#ifndef QUENCH_SERVER_RECORD_H
#define QUENCH_SERVER_RECORD_H

#include <jansson.h>
#include <stddef.h>

typedef struct sr_recorder sr_recorder;

// Creates dir when it is missing. The file itself is created with the first
// turn, so a server that answers nothing leaves none. args are the server's,
// from the model on. Keys and addresses are left out of the recording.
sr_recorder *sr_open(const char *dir, int count, char *const *args, const char *resolved_kv,
                     char *error, size_t size);
// Both take over the reference, and do nothing with a NULL recorder. A failed
// write ends the recording with a message; the server keeps answering.
void sr_model(sr_recorder *r, json_t *settings);
void sr_turn(sr_recorder *r, json_t *turn);
void sr_close(sr_recorder *r);

#endif
