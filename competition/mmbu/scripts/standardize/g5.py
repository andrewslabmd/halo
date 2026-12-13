import numpy as np
from scipy import ndimage


def label_equal_value_components(array, value):
    """Match the publisher's full-connectivity decoder for one nonzero value."""
    return ndimage.label(array == value, structure=np.ones((3, 3)))
