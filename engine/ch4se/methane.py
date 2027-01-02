"""Methane signal from a leak-day and a clean-day Sentinel-2 scene, and the plume at a source.

A weak leak can be missed. So can a real one that is hidden by ground that
changed between the two days or by a small cloud or data gap, or one that starts
more than about 100 m from the listed position. Changed ground can also look
like a leak, and beside a small patch at the source it can be counted with it.
The limits were set for 20 m pixels. A person must look at the pictures before
anyone says there is a leak or that one is fixed.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

# These limits were set by hand, most of them on images of a single site. They
# are not an accuracy claim. The pixel counts below and the 3x3 filter were set
# for 20 m pixels and do not scale with pixel_m.
MIN_REFLECTANCE = 0.02         # darker than this in either band: bad pixel
MAX_MASKED_NEAR_SOURCE = 0.30  # above this share unseen near or at the source: "unclear"
MAX_MASKED_MAP = 0.50          # above this share masked in the whole map: "unclear"
MAX_PLUME_MAP = 0.10           # more than this share of the map is no plume: "unclear"
LEAK_MIN_PIXELS = 200          # a plume this large: "leaking"

# "no_leak_seen" needs all of these. They catch days on which little could be
# seen. They do not prove that there is no leak.
NO_LEAK_SEEN_MAX_PIXELS = 20      # a plume smaller than this ...
NO_LEAK_SEEN_MIN_STRENGTH = -3.0  # ... and weaker than this (closer to zero) ...
NO_LEAK_SEEN_MAX_HIDDEN = 0.015   # ... and a hidden_drop of at most this. Leaks deeper
                                  # than this can still be missed.
NO_LEAK_SEEN_MIN_SHOWING = 0.70   # share of the ground near the source that sets hidden_drop

THRESHOLD_NOISE = 2.0          # plume pixels are this many noise units below the median
SOURCE_REACH_M = 100           # a plume must come this close to the source
MAX_GAP_M = 60                 # patches this close to the one at the source count too, if
                               # both have NO_LEAK_SEEN_MAX_PIXELS. Set by hand on one day
                               # of one site. Without that minimum, specks of 1 to 4 pixels
                               # were joined and broke two length tests.
NEAR_SOURCE_M = 500            # radius for masked_near_source and hidden_drop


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


@dataclass
class Plume:
    pixels: int
    length_m: float
    strength: float        # (mean signal - map median) / noise, negative for methane
    bearing: float | None  # degrees clockwise from north, source to plume centre
    noise: float
    mask: np.ndarray
    masked_fraction: float      # share of pixels that are NaN
    masked_near_source: float   # share of ground within 500 m that is NaN or off the map
    masked_at_source: float     # same, within 100 m, where a plume must start
    hidden_drop: float     # rough guide: an even drop this deep would show on 70% of the
                           # ground seen near the source. A deeper one can still be hidden.


def _median3(a):
    """3x3 median that skips NaN neighbours. NaN pixels stay NaN.

    Filling gaps with 0 instead could invent a plume (if the map's median is above zero)
    or erase one beside a masked area.
    """
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(a, 1, mode="symmetric"), (3, 3))
    ordered = np.sort(windows.reshape(*a.shape, 9), axis=-1)  # NaN sorts last
    count = np.isfinite(ordered).sum(axis=-1, keepdims=True)
    low = np.take_along_axis(ordered, np.maximum(count - 1, 0) // 2, axis=-1)
    high = np.take_along_axis(ordered, count // 2, axis=-1)
    return np.where(np.isfinite(a), (low + high)[..., 0] / 2, np.nan)


def _unseen(valid, row, col, radius):
    """Share of the ground within radius pixels of the source that is NaN or off the map."""
    yy, xx = np.mgrid[int(np.floor(row - radius)):int(np.ceil(row + radius)) + 1,
                      int(np.floor(col - radius)):int(np.ceil(col + radius)) + 1]
    total = np.count_nonzero(np.hypot(yy - row, xx - col) <= radius)
    yy, xx = np.indices(valid.shape)
    seen = np.count_nonzero(valid & (np.hypot(yy - row, xx - col) <= radius))
    return (total - seen) / total if total else 1.0


def find_plume(signal, pixel_m=20, source=None) -> Plume:
    """The largest patch of low signal that reaches the source, and those close to it.

    If that patch has at least 20 pixels, every other patch of at least 20
    pixels within 60 m of it is counted too, but not patches that are only close
    to an added one. So changed ground beside a small patch at the source can be
    counted as well.

    source is (row, col), by default the centre of the map. pixel_m is the
    width of a pixel in metres. The 3x3 filter and judge's pixel counts do not
    scale with it. They were set for 20 m, and at 60 m a real leak has read
    "no_leak_seen".
    """
    if not (np.isfinite(pixel_m) and pixel_m > 0):
        raise ValueError(f"pixel_m must be a positive number of metres: {pixel_m}")
    signal = np.asarray(signal, float)
    if signal.ndim != 2 or signal.size == 0:
        raise ValueError(f"signal must be a non-empty 2D array, got shape {signal.shape}")
    signal = np.where(np.isfinite(signal), signal, np.nan)
    valid = np.isfinite(signal)
    if not valid.any():
        raise ValueError("signal has no valid pixels")
    height, width = signal.shape
    row, col = source if source is not None else ((height - 1) / 2, (width - 1) / 2)
    if not (0 <= row <= height - 1 and 0 <= col <= width - 1):
        raise ValueError(f"source {(row, col)} is outside the map")

    filtered = _median3(signal)
    med = np.median(filtered[valid])
    noise = float(1.4826 * np.median(np.abs(filtered[valid] - med)))
    if noise == 0:
        raise ValueError("signal has no variation, so its noise cannot be measured")

    yy, xx = np.mgrid[:height, :width]
    dist = np.hypot(yy - row, xx - col)
    at_source = dist <= SOURCE_REACH_M / pixel_m
    near_source = dist <= NEAR_SOURCE_M / pixel_m
    threshold = med - THRESHOLD_NOISE * noise
    labels, _ = ndi.label(filtered < threshold, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    reaching = np.unique(labels[at_source & (labels > 0)])

    mask = np.zeros(signal.shape, bool)
    pixels, length, strength, bearing = 0, 0.0, 0.0, None
    if reaching.size:
        mask = labels == reaching[np.argmax(sizes[reaching])]
        if mask.sum() >= NO_LEAK_SEEN_MAX_PIXELS:
            close = ndi.distance_transform_edt(~mask) <= MAX_GAP_M / pixel_m
            near = np.unique(labels[close & (labels > 0)])
            mask = np.isin(labels, near[sizes[near] >= NO_LEAK_SEEN_MAX_PIXELS])
        pixels = int(mask.sum())
        length = float(dist[mask].max() * pixel_m)
        strength = float((signal[mask].mean() - med) / noise)
        east, north = xx[mask].mean() - col, row - yy[mask].mean()
        bearing = float(np.degrees(np.arctan2(east, north)) % 360)

    # Noise lowers the threshold, and ground that changed between the two days can lift the
    # area around the source away from it. Both can hide a plume. This looks at the ground
    # as a whole, so a change under the plume alone goes unnoticed.
    ground = filtered[near_source & valid]
    hidden = np.inf
    if ground.size:
        hidden = float(np.quantile(ground, NO_LEAK_SEEN_MIN_SHOWING) - threshold)

    return Plume(pixels, length, strength, bearing, noise, mask,
                 masked_fraction=float((~valid).mean()),
                 masked_near_source=_unseen(valid, row, col, NEAR_SOURCE_M / pixel_m),
                 masked_at_source=_unseen(valid, row, col, SOURCE_REACH_M / pixel_m),
                 hidden_drop=hidden)


def judge(plume) -> str:
    """"leaking", "no_leak_seen" or "unclear".

    "no_leak_seen" means we looked and saw no leak. It does not prove there is
    none: a weak leak, one hidden by changed ground, or one starting more than
    about 100 m from the listed position can be missed. So can a strong one
    under a small cloud or data gap: up to 30% of the ground near the source may
    be missing, even if that is exactly where the plume is. The pixel limits fit
    20 m pixels only. Ground that changed between the two days can also read
    "leaking". A person must look at the pictures before anyone says there is a
    leak or that one is fixed.
    """
    if (plume.masked_near_source > MAX_MASKED_NEAR_SOURCE
            or plume.masked_at_source > MAX_MASKED_NEAR_SOURCE
            or plume.masked_fraction > MAX_MASKED_MAP
            or plume.mask.mean() > MAX_PLUME_MAP):
        return "unclear"
    if plume.pixels >= LEAK_MIN_PIXELS:
        return "leaking"
    if (plume.pixels < NO_LEAK_SEEN_MAX_PIXELS
            and plume.strength > NO_LEAK_SEEN_MIN_STRENGTH
            and plume.hidden_drop <= NO_LEAK_SEEN_MAX_HIDDEN):
        return "no_leak_seen"
    return "unclear"
