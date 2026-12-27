// Build the pre-tokenizer's Unicode 17 classification table from the pinned
// ranges. Keep identical 256-code-point pages only once.
#include "../src/tokenizer_internal.h"
#include "../src/unicode_case.h"
#include <stdio.h>
#include <string.h>

static int in(const qt_range *r, size_t n, uint32_t c) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (c < r[mid].first)
      hi = mid;
    else if (c > r[mid].last)
      lo = mid + 1;
    else
      return 1;
  }
  return 0;
}
#define IN(table, c) in(table, sizeof table / sizeof *table, c)


static unsigned classify(uint32_t c) {
  if (c < 128) {
    if (c >= 'a' && c <= 'z')
      return QT_LETTER | QT_LOWER;
    if (c >= 'A' && c <= 'Z')
      return QT_LETTER | QT_UPPER;
    if (c >= '0' && c <= '9')
      return QT_NUMBER;
    if (c == '\r' || c == '\n')
      return QT_SPACE | QT_NEWLINE;
    if (c == ' ' || (c >= 9 && c <= 13))
      return QT_SPACE;
    return 0;
  }
  unsigned k = 0;
  if (IN(qt_letters, c)) {
    k |= QT_LETTER;
    if (IN(qt_upper, c))
      k |= QT_UPPER;
    else if (IN(qt_lower, c))
      k |= QT_LOWER;
    else
      k |= QT_OTHER_L;
  } else if (IN(qt_marks, c))
    k |= QT_MARK;
  else if (IN(qt_numbers, c))
    k |= QT_NUMBER;
  if (IN(qt_white_space, c))
    k |= QT_SPACE;
  return k;
}

enum { PAGE = 256, PAGES = 0x110000 / PAGE };

int main(void) {
  static uint8_t pages[PAGES][PAGE];
  size_t count = 0;
  puts("static const uint16_t qt_page[] = {");
  for (unsigned p = 0; p < PAGES; ++p) {
    for (unsigned i = 0; i < PAGE; ++i)
      pages[count][i] = (uint8_t)classify(p * PAGE + i);
    size_t index = 0;
    while (index < count && memcmp(pages[index], pages[count], PAGE))
      ++index;
    if (index == count)
      ++count;
    printf("%zu,%s", index, p % 32 == 31 ? "\n" : "");
  }
  puts("};\nstatic const uint8_t qt_classes[][256] = {");
  for (size_t p = 0; p < count; ++p) {
    putchar('{');
    for (unsigned i = 0; i < PAGE; ++i)
      printf("%u,", (unsigned)pages[p][i]);
    puts("},");
  }
  puts("};");
  return fflush(stdout) || ferror(stdout);
}
