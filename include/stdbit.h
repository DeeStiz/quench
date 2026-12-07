/*
 * C23 <stdbit.h> for toolchains whose C library does not provide one.
 *
 * The macOS 27.2 SDK has no <stdbit.h>. Put this directory on the include
 * path and write `#include <stdbit.h>` as usual. When a later header of the
 * same name exists, this file forwards to it and defines nothing itself.
 *
 * Written for this project against the C23 interface (ISO/IEC 9899:2024,
 * section 7.18) using Clang's type-generic bit builtins.
 *
 * Differences from a library implementation: the functions are `static
 * inline`, and the type-generic macros accept the five standard unsigned
 * integer types. `bool` and `unsigned _BitInt(N)` arguments are rejected at
 * compile time.
 */
#ifndef MAC_INFERENCE_STDBIT_H
#define MAC_INFERENCE_STDBIT_H

#if defined(__has_include_next) && __has_include_next(<stdbit.h>)
#include_next <stdbit.h>
#else

#include <limits.h>

#define __STDC_VERSION_STDBIT_H__ 202311L

#define __STDC_ENDIAN_LITTLE__ 1234
#define __STDC_ENDIAN_BIG__ 4321
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define __STDC_ENDIAN_NATIVE__ __STDC_ENDIAN_LITTLE__
#elif __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define __STDC_ENDIAN_NATIVE__ __STDC_ENDIAN_BIG__
#else
#define __STDC_ENDIAN_NATIVE__ 3412
#endif

/*
 * One set of functions per type. `sfx` is the standard suffix, `T` the
 * type, and `W` its width in bits. Complements are cast back to `T` so
 * that integer promotion cannot add high bits to the narrow types.
 */
#define STDBIT_DEFINE_(sfx, T, W)                                            \
    static inline unsigned int stdc_leading_zeros_##sfx(T value)             \
    {                                                                        \
        return (unsigned int)__builtin_clzg(value, (int)(W));                \
    }                                                                        \
    static inline unsigned int stdc_leading_ones_##sfx(T value)              \
    {                                                                        \
        return stdc_leading_zeros_##sfx((T)~value);                          \
    }                                                                        \
    static inline unsigned int stdc_trailing_zeros_##sfx(T value)            \
    {                                                                        \
        return (unsigned int)__builtin_ctzg(value, (int)(W));                \
    }                                                                        \
    static inline unsigned int stdc_trailing_ones_##sfx(T value)             \
    {                                                                        \
        return stdc_trailing_zeros_##sfx((T)~value);                         \
    }                                                                        \
    static inline unsigned int stdc_first_leading_zero_##sfx(T value)        \
    {                                                                        \
        unsigned int ones = stdc_leading_ones_##sfx(value);                  \
        return ones == (W) ? 0u : ones + 1u;                                 \
    }                                                                        \
    static inline unsigned int stdc_first_leading_one_##sfx(T value)         \
    {                                                                        \
        unsigned int zeros = stdc_leading_zeros_##sfx(value);                \
        return zeros == (W) ? 0u : zeros + 1u;                               \
    }                                                                        \
    static inline unsigned int stdc_first_trailing_zero_##sfx(T value)       \
    {                                                                        \
        unsigned int ones = stdc_trailing_ones_##sfx(value);                 \
        return ones == (W) ? 0u : ones + 1u;                                 \
    }                                                                        \
    static inline unsigned int stdc_first_trailing_one_##sfx(T value)        \
    {                                                                        \
        unsigned int zeros = stdc_trailing_zeros_##sfx(value);               \
        return zeros == (W) ? 0u : zeros + 1u;                               \
    }                                                                        \
    static inline unsigned int stdc_count_ones_##sfx(T value)                \
    {                                                                        \
        return (unsigned int)__builtin_popcountg(value);                     \
    }                                                                        \
    static inline unsigned int stdc_count_zeros_##sfx(T value)               \
    {                                                                        \
        return stdc_count_ones_##sfx((T)~value);                             \
    }                                                                        \
    static inline bool stdc_has_single_bit_##sfx(T value)                    \
    {                                                                        \
        return stdc_count_ones_##sfx(value) == 1u;                           \
    }                                                                        \
    static inline unsigned int stdc_bit_width_##sfx(T value)                 \
    {                                                                        \
        return (unsigned int)(W) - stdc_leading_zeros_##sfx(value);          \
    }                                                                        \
    static inline T stdc_bit_floor_##sfx(T value)                            \
    {                                                                        \
        unsigned int width = stdc_bit_width_##sfx(value);                    \
        return width == 0u ? (T)0 : (T)(1ull << (width - 1u));               \
    }                                                                        \
    /* Returns 0 when the next power of two does not fit in T. */            \
    static inline T stdc_bit_ceil_##sfx(T value)                             \
    {                                                                        \
        if (value <= 1u) {                                                   \
            return (T)1;                                                     \
        }                                                                    \
        unsigned int width = stdc_bit_width_##sfx((T)(value - 1u));          \
        return width == (W) ? (T)0 : (T)(1ull << width);                     \
    }

STDBIT_DEFINE_(uc, unsigned char, CHAR_BIT)
STDBIT_DEFINE_(us, unsigned short, sizeof(unsigned short) * CHAR_BIT)
STDBIT_DEFINE_(ui, unsigned int, sizeof(unsigned int) * CHAR_BIT)
STDBIT_DEFINE_(ul, unsigned long, sizeof(unsigned long) * CHAR_BIT)
STDBIT_DEFINE_(ull, unsigned long long, sizeof(unsigned long long) * CHAR_BIT)

#undef STDBIT_DEFINE_

/* Selects by the argument's own type, before integer promotion. */
#define STDBIT_GENERIC_(name, value)                                         \
    _Generic((value),                                                        \
        unsigned char: name##_uc,                                            \
        unsigned short: name##_us,                                           \
        unsigned int: name##_ui,                                             \
        unsigned long: name##_ul,                                            \
        unsigned long long: name##_ull)(value)

#define stdc_leading_zeros(value) STDBIT_GENERIC_(stdc_leading_zeros, value)
#define stdc_leading_ones(value) STDBIT_GENERIC_(stdc_leading_ones, value)
#define stdc_trailing_zeros(value) STDBIT_GENERIC_(stdc_trailing_zeros, value)
#define stdc_trailing_ones(value) STDBIT_GENERIC_(stdc_trailing_ones, value)
#define stdc_first_leading_zero(value)                                       \
    STDBIT_GENERIC_(stdc_first_leading_zero, value)
#define stdc_first_leading_one(value)                                        \
    STDBIT_GENERIC_(stdc_first_leading_one, value)
#define stdc_first_trailing_zero(value)                                      \
    STDBIT_GENERIC_(stdc_first_trailing_zero, value)
#define stdc_first_trailing_one(value)                                       \
    STDBIT_GENERIC_(stdc_first_trailing_one, value)
#define stdc_count_zeros(value) STDBIT_GENERIC_(stdc_count_zeros, value)
#define stdc_count_ones(value) STDBIT_GENERIC_(stdc_count_ones, value)
#define stdc_has_single_bit(value) STDBIT_GENERIC_(stdc_has_single_bit, value)
#define stdc_bit_width(value) STDBIT_GENERIC_(stdc_bit_width, value)
#define stdc_bit_floor(value) STDBIT_GENERIC_(stdc_bit_floor, value)
#define stdc_bit_ceil(value) STDBIT_GENERIC_(stdc_bit_ceil, value)

#endif /* no system <stdbit.h> */

#endif /* MAC_INFERENCE_STDBIT_H */
