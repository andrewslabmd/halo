import numpy as np


def rle_mask(encoded, width, height):
    flat = np.zeros(width * height, dtype=np.uint8)
    runs = [int(x) for x in encoded.split()]
    if len(runs) % 2:
        raise ValueError("Invalid RLE")
    for start, length in zip(runs[::2], runs[1::2], strict=False):
        if start < 1 or length < 1 or start + length - 1 > len(flat):
            raise ValueError("RLE exceeds image")
        flat[start - 1 : start - 1 + length] = 1
    return flat.reshape((height, width), order="F")
