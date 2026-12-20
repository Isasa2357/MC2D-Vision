"""Sample one channel at each pixel of an RGB image."""


def rggb(rgb):
    plane = rgb[:, :, 1].copy()
    plane[::2, ::2] = rgb[::2, ::2, 0]
    plane[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return plane
