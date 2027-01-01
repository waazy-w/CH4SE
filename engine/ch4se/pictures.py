"""The methane signal as a colour picture that can be saved as a PNG."""

import matplotlib
import numpy as np

from ch4se.methane import _median3

FULL_SCALE = 0.08  # a signal of -0.08 or lower is the brightest colour


def methane_picture(signal):
    """The signal as colours, each 20 m pixel drawn 2x2. Masked pixels are black."""
    smooth = _median3(signal)
    valid = np.isfinite(smooth)
    level = np.clip(-np.where(valid, smooth, 0) / FULL_SCALE, 0, 1)
    colours = (matplotlib.colormaps["inferno"](level)[..., :3] * 255).round().astype("uint8")
    colours[~valid] = 0
    return colours.repeat(2, axis=0).repeat(2, axis=1)
