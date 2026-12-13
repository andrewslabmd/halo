from __future__ import annotations

import numpy as np


def unrle(value):
    mask = np.zeros(int(np.prod(value["shape"])), bool)
    for start, length in value["runs"]:
        mask[start : start + length] = True
    return mask.reshape(value["shape"])
