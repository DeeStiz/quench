/*
 * Checks include/stdbit.h against a bit-by-bit reference.
 *
 *   mkdir -p build && clang -std=c23 -Wall -Wextra -Wconversion -Iinclude \
 *       tests/stdbit_test.c -o build/stdbit_test && build/stdbit_test
 *
 * Every unsigned char and unsigned short value is checked. The wider types
 * use boundary values, each single bit, and a fixed pseudo-random sequence.
 */
#include <stdbit.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>

static_assert(__STDC_VERSION_STDBIT_H__ >= 202311L);
static_assert(__STDC_ENDIAN_NATIVE__ == __STDC_ENDIAN_LITTLE__ ||
              __STDC_ENDIAN_NATIVE__ == __STDC_ENDIAN_BIG__);

static unsigned long long failures;

static void expect(bool ok, const char *what, unsigned width,
                   unsigned long long value)
{
    if (!ok) {
        failures++;
        if (failures <= 20) {
            fprintf(stderr, "FAIL %s width=%u value=0x%llx\n", what, width,
                    value);
        }
    }
}

struct reference {
    unsigned leading_zeros, leading_ones, trailing_zeros, trailing_ones;
    unsigned first_leading_zero, first_leading_one;
    unsigned first_trailing_zero, first_trailing_one;
    unsigned count_zeros, count_ones, bit_width;
    bool has_single_bit;
    unsigned long long bit_floor, bit_ceil;
};

static bool bit_at(unsigned long long value, unsigned index)
{
    return ((value >> index) & 1u) != 0;
}

/* `value` holds a `width`-bit quantity in its low bits. */
static struct reference reference_for(unsigned long long value, unsigned width)
{
    struct reference r = {0};
    unsigned i;

    for (i = 0; i < width && !bit_at(value, width - 1 - i); i++) {
    }
    r.leading_zeros = i;
    for (i = 0; i < width && bit_at(value, width - 1 - i); i++) {
    }
    r.leading_ones = i;
    for (i = 0; i < width && !bit_at(value, i); i++) {
    }
    r.trailing_zeros = i;
    for (i = 0; i < width && bit_at(value, i); i++) {
    }
    r.trailing_ones = i;
    for (i = 0; i < width; i++) {
        if (bit_at(value, i)) {
            r.count_ones++;
        } else {
            r.count_zeros++;
        }
    }
    r.first_leading_zero = r.leading_ones == width ? 0 : r.leading_ones + 1;
    r.first_leading_one = r.leading_zeros == width ? 0 : r.leading_zeros + 1;
    r.first_trailing_zero = r.trailing_ones == width ? 0 : r.trailing_ones + 1;
    r.first_trailing_one = r.trailing_zeros == width ? 0 : r.trailing_zeros + 1;
    r.bit_width = width - r.leading_zeros;
    r.has_single_bit = r.count_ones == 1;
    r.bit_floor = r.bit_width == 0 ? 0 : 1ull << (r.bit_width - 1);
    if (value <= 1) {
        r.bit_ceil = 1;
    } else if (r.has_single_bit) {
        r.bit_ceil = value;
    } else if (r.bit_width == width) {
        r.bit_ceil = 0;
    } else {
        r.bit_ceil = 1ull << r.bit_width;
    }
    return r;
}

/*
 * Checks the suffixed functions and the type-generic macros for one value,
 * and that each macro result has the type the standard specifies.
 */
#define CHECK_TYPE(sfx, T)                                                    \
    static void check_##sfx(T v)                                              \
    {                                                                         \
        unsigned w = (unsigned)(sizeof(T) * CHAR_BIT);                        \
        struct reference r = reference_for(v, w);                             \
        static_assert(_Generic(stdc_leading_zeros(v), unsigned int: 1,        \
                               default: 0));                                  \
        static_assert(_Generic(stdc_has_single_bit(v), bool: 1, default: 0)); \
        static_assert(_Generic(stdc_bit_floor(v), T: 1, default: 0));         \
        static_assert(_Generic(stdc_bit_ceil(v), T: 1, default: 0));          \
        expect(stdc_leading_zeros_##sfx(v) == r.leading_zeros &&              \
                   stdc_leading_zeros(v) == r.leading_zeros,                  \
               "leading_zeros", w, v);                                        \
        expect(stdc_leading_ones_##sfx(v) == r.leading_ones &&                \
                   stdc_leading_ones(v) == r.leading_ones,                    \
               "leading_ones", w, v);                                         \
        expect(stdc_trailing_zeros_##sfx(v) == r.trailing_zeros &&            \
                   stdc_trailing_zeros(v) == r.trailing_zeros,                \
               "trailing_zeros", w, v);                                       \
        expect(stdc_trailing_ones_##sfx(v) == r.trailing_ones &&              \
                   stdc_trailing_ones(v) == r.trailing_ones,                  \
               "trailing_ones", w, v);                                        \
        expect(stdc_first_leading_zero_##sfx(v) == r.first_leading_zero &&    \
                   stdc_first_leading_zero(v) == r.first_leading_zero,        \
               "first_leading_zero", w, v);                                   \
        expect(stdc_first_leading_one_##sfx(v) == r.first_leading_one &&      \
                   stdc_first_leading_one(v) == r.first_leading_one,          \
               "first_leading_one", w, v);                                    \
        expect(stdc_first_trailing_zero_##sfx(v) == r.first_trailing_zero &&  \
                   stdc_first_trailing_zero(v) == r.first_trailing_zero,      \
               "first_trailing_zero", w, v);                                  \
        expect(stdc_first_trailing_one_##sfx(v) == r.first_trailing_one &&    \
                   stdc_first_trailing_one(v) == r.first_trailing_one,        \
               "first_trailing_one", w, v);                                   \
        expect(stdc_count_zeros_##sfx(v) == r.count_zeros &&                  \
                   stdc_count_zeros(v) == r.count_zeros,                      \
               "count_zeros", w, v);                                          \
        expect(stdc_count_ones_##sfx(v) == r.count_ones &&                    \
                   stdc_count_ones(v) == r.count_ones,                        \
               "count_ones", w, v);                                           \
        expect(stdc_has_single_bit_##sfx(v) == r.has_single_bit &&            \
                   stdc_has_single_bit(v) == r.has_single_bit,                \
               "has_single_bit", w, v);                                       \
        expect(stdc_bit_width_##sfx(v) == r.bit_width &&                      \
                   stdc_bit_width(v) == r.bit_width,                          \
               "bit_width", w, v);                                            \
        expect(stdc_bit_floor_##sfx(v) == r.bit_floor &&                      \
                   stdc_bit_floor(v) == r.bit_floor,                          \
               "bit_floor", w, v);                                            \
        expect(stdc_bit_ceil_##sfx(v) == r.bit_ceil &&                        \
                   stdc_bit_ceil(v) == r.bit_ceil,                            \
               "bit_ceil", w, v);                                             \
    }

CHECK_TYPE(uc, unsigned char)
CHECK_TYPE(us, unsigned short)
CHECK_TYPE(ui, unsigned int)
CHECK_TYPE(ul, unsigned long)
CHECK_TYPE(ull, unsigned long long)

static uint64_t next_random(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

#define CHECK_WIDE(sfx, T)                                                    \
    static void check_wide_##sfx(void)                                        \
    {                                                                         \
        unsigned w = (unsigned)(sizeof(T) * CHAR_BIT);                        \
        T ones = (T)~(T)0;                                                    \
        uint64_t state = w;                                                   \
        check_##sfx((T)0);                                                    \
        check_##sfx(ones);                                                    \
        for (unsigned i = 0; i < w; i++) {                                    \
            T bit = (T)((T)1 << i);                                           \
            check_##sfx(bit);                                                 \
            check_##sfx((T)(bit - 1u));                                       \
            check_##sfx((T)(bit + 1u));                                       \
            check_##sfx((T)~bit);                                             \
            check_##sfx((T)(ones << i));                                      \
            check_##sfx((T)(ones >> i));                                      \
        }                                                                     \
        for (unsigned i = 0; i < 200000; i++) {                               \
            uint64_t r = next_random(&state);                                 \
            check_##sfx((T)r);                                                \
            check_##sfx((T)(r >> (r % w)));                                   \
        }                                                                     \
    }

CHECK_WIDE(ui, unsigned int)
CHECK_WIDE(ul, unsigned long)
CHECK_WIDE(ull, unsigned long long)

int main(void)
{
    /* A few literal cases, so the reference is not the only authority. */
    expect(stdc_leading_zeros((unsigned char)1) == 7, "literal", 8, 1);
    expect(stdc_leading_zeros((unsigned char)0) == 8, "literal", 8, 0);
    expect(stdc_leading_ones((unsigned short)0xff00) == 8, "literal", 16,
           0xff00);
    expect(stdc_count_zeros((unsigned char)0) == 8, "literal", 8, 0);
    expect(stdc_trailing_zeros(0u) == 32, "literal", 32, 0);
    expect(stdc_first_leading_one(0ul) == 0, "literal", 64, 0);
    expect(stdc_first_trailing_one(8u) == 4, "literal", 32, 8);
    expect(stdc_bit_width(0ull) == 0, "literal", 64, 0);
    expect(stdc_bit_width(255u) == 8, "literal", 32, 255);
    expect(stdc_bit_floor(0u) == 0, "literal", 32, 0);
    expect(stdc_bit_floor(100u) == 64, "literal", 32, 100);
    expect(stdc_bit_ceil(0u) == 1, "literal", 32, 0);
    expect(stdc_bit_ceil(65u) == 128, "literal", 32, 65);
    expect(stdc_bit_ceil((unsigned char)128) == 128, "literal", 8, 128);
    expect(stdc_bit_ceil((unsigned char)129) == 0, "literal", 8, 129);
    expect(stdc_bit_ceil(1ull << 63) == 1ull << 63, "literal", 64, 1ull << 63);
    expect(stdc_bit_ceil((1ull << 63) + 1) == 0, "literal", 64,
           (1ull << 63) + 1);
    expect(stdc_has_single_bit((size_t)4096), "literal", 64, 4096);
    expect(stdc_count_ones(UINT64_MAX) == 64, "literal", 64, UINT64_MAX);

    for (unsigned v = 0; v <= UCHAR_MAX; v++) {
        check_uc((unsigned char)v);
    }
    for (unsigned v = 0; v <= USHRT_MAX; v++) {
        check_us((unsigned short)v);
    }
    check_wide_ui();
    check_wide_ul();
    check_wide_ull();

    if (failures != 0) {
        fprintf(stderr, "%llu checks failed\n", failures);
        return 1;
    }
    puts("stdbit: all checks passed");
    return 0;
}
