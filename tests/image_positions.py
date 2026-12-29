"""Prompt rows of images, and their packed positions (src/image_positions.h)."""

import numpy as np


def image_rows(rng, count, below):
    """t, height and width of count rows, half of them taller than wide."""
    long = rng.integers(32, 128, count)
    short = rng.integers(0, 512 // (long + 1))  # an image has at most 512 patches
    tall = np.arange(count) % 2
    t = rng.integers(0, below, count)
    return t, t + np.where(tall, long, short), t + np.where(tall, short, long)


def pack(t, height, width):
    h, w = height - t, width - t
    long, short = np.maximum(h, w), np.minimum(h, w)
    rest = (h > w) << 9 | short << 6 | (np.maximum(long, 64) - 64)
    far = long > 63
    word = t | np.where(far, 32 | rest >> 5, h) << 20 | np.where(far, 32 | rest & 31, w) << 26
    return word.astype(np.uint32)
