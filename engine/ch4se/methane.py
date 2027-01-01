"""Methane signal from a leak-day and a clean-day Sentinel-2 scene."""

import numpy as np

MIN_REFLECTANCE = 0.02  # darker than this in either band: bad pixel


def _mbsp(scene):
    """Multi-band single-pass: (c*B12 - B11)/B11, NaN on bad or too dark pixels."""
    b11, b12 = np.asarray(scene.b11, float), np.asarray(scene.b12, float)
    good = (~np.asarray(scene.bad, bool) & np.isfinite(b11) & np.isfinite(b12)
            & (b11 > MIN_REFLECTANCE) & (b12 > MIN_REFLECTANCE))
    out = np.full(b11.shape, np.nan)
    power = np.sum(b12[good] ** 2)
    if power > 0:
        c = np.sum(b11[good] * b12[good]) / power
        out[good] = (c * b12[good] - b11[good]) / b11[good]
    return out


def methane_signal(day, clean) -> np.ndarray:
    """Multi-band multi-pass signal (Varon et al. 2021,
    https://amt.copernicus.org/articles/14/2771/2021/).

    Negative can mean extra methane, but ground that changed between the two
    days looks the same. NaN where either scene is bad or too dark.
    Both scenes must cover the same area, pixel by pixel.
    """
    shapes = {np.shape(a) for s in (day, clean) for a in (s.b11, s.b12, s.bad)}
    if len(shapes) != 1:
        raise ValueError(f"scene arrays differ in shape: {sorted(shapes)}")
    return _mbsp(day) - _mbsp(clean)
