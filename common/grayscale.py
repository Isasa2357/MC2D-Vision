"""BT.601 luma on 8-bit RGB, rounded half up."""

import numpy as np


def grayscale(rgb):
    r, g, b = rgb.astype(np.uint32).transpose(2, 0, 1)
    return ((299 * r + 587 * g + 114 * b + 500) // 1000).astype(np.uint8)
