"""Geometry shared by RGB frames and annotations."""

import cv2
import numpy as np


def letterbox(rgb, size, fill=114):
    """Return the square RGB image, actual (x,y) scale and top-left offset."""
    h, w = rgb.shape[:2]
    factor = size / max(w, h)
    nw, nh = round(w * factor), round(h * factor)
    x, y = (size - nw) // 2, (size - nh) // 2
    image = np.full((size, size, 3), fill, dtype=rgb.dtype)
    image[y:y+nh, x:x+nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return image, np.array([nw / w, nh / h]), np.array([x, y])
