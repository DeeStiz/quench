#include "ace_timeline.h"

int ace_next_window(uint64_t previous, uint64_t available, bool closed,
                    bool fixed_window, bool retake, unsigned redo, ace_window *out) {
  if (!out || (redo != 12 && redo != 16 && redo != 32))
    return -1;
  if (available <= previous)
    return 0;
  if (available > UINT64_MAX / ACE_SAMPLES_PER_FRAME)
    return -1;
  uint64_t overlap = previous < ACE_CONTEXT ? previous : ACE_CONTEXT;
  uint64_t target = fixed_window ? previous - overlap + ACE_WINDOW
                  : previous || retake ? previous + ACE_HOP : ACE_CONTEXT;
  if (!closed && available < target)
    return 0;
  uint64_t end = available < target ? available : target;
  uint64_t editable = retake ? 0 : overlap < redo ? overlap : redo;
  bool final = closed && end == available;
  uint64_t stable_frames = final ? end : end > ACE_CONTEXT ? end - ACE_CONTEXT : 0;
  *out = (ace_window){previous - overlap, end, overlap, editable, overlap - editable,
                     stable_frames * ACE_SAMPLES_PER_FRAME, final};
  return 1;
}
