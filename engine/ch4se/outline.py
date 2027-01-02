"""Where in the picture the methane signal is: its outline, a circle around it
and a dark photo on which it glows.

An outline means that the signal there looks like methane. It is not proof.
Ground that changed since the clear days can look the same, so a person must
look at the plain photo and the picture before anyone calls it a leak.
"""

import math
from dataclasses import dataclass

import matplotlib
import numpy as np
from scipy import ndimage as ndi

from .methane import (MAX_MASKED_NEAR_SOURCE, MIN_REFLECTANCE, NEAR_SOURCE_M,
                      SOURCE_REACH_M, _unseen)

# The limits below were set by hand on images of three places. They are not an
# accuracy claim. The README has the count of wrong circles.
PIXEL_M = 20
CLEAR_DAYS = 6         # the clear days nearest in time make the normal ground. With 3
                       # instead of 6 a Texas leak lost two thirds of its outline.
MAX_HIDDEN_CLEAR = 0.02  # a clear day has less than this share hidden around the source
AROUND_M = 1500        # the ground this far to each side sets what is normal
SMOOTH_PIXELS = 1.2
THRESHOLD_NOISE = 2.2  # the signal is this many noise units below normal
WIND_ANGLE = 40        # degrees to each side of where the wind blows ...
ANY_SIDE_M = 600       # ... but on every side this close to the source
CALM_WIND = 0.5        # m/s. Below this the direction means nothing.
MAX_REACH_M = 2400     # we look no further than this from the source
MIN_PIXELS = 30        # a smaller patch is noise
MAX_HIDDEN_PATCH = 0.10  # share of the patch that may be marked as cloud. Bright
                         # sand is often marked too, so not zero.
MAX_B11_CHANGE = 0.02  # methane darkens band B12 and hardly touches B11. If B11 changed
                       # by more than 2 % inside the patch, the ground itself did.
CIRCLE_MARGIN = 1.18   # the circle is this much wider than the patch needs

GLOW_NOISE = 6         # a signal of this many noise units glows brightest


@dataclass(frozen=True)
class Outline:
    """Numbers are None if there is no outline, and then why says the reason.

    centre is (row, col) and radius is in pixels of the 20 m map, where a whole
    number is the middle of a pixel. On the 10 m photo, measured from its top
    left corner, the circle is at x = 2 * (col + 0.5), y = 2 * (row + 0.5) with
    the radius 2 * radius.
    """
    why: str = ""
    mask: np.ndarray | None = None      # True where the signal looks like methane
    strength: np.ndarray | None = None  # noise units below normal, for every pixel
    centre: tuple[float, float] | None = None
    radius: float | None = None
    pixels: int | None = None
    length_m: float | None = None       # across the patch at its longest
    distance_m: float | None = None     # from the source to the patch
    mean_strength: float | None = None  # strength inside the mask
    cut_off: bool | None = None         # it reaches MAX_REACH_M or missing ground,
                                        # so it may be longer than length_m


def find_outline(day, clear_days, wind, source=None) -> Outline:
    """The patch nearest the source where the signal looks like methane.

    day is the Scene to look at and clear_days are Scenes of the same place on
    other days. The CLEAR_DAYS nearest in time without clouds around the source
    are used. wind is the Wind of the day, or None if it is not known. source is
    (row, col), by default the centre of the map.

    ValueError means the input is broken. An Outline without numbers means
    that there is nothing to circle or that it cannot be told.
    """
    shape = _check(day, clear_days)
    row, col = source if source is not None else ((shape[0] - 1) / 2, (shape[1] - 1) / 2)
    if not (0 <= row <= shape[0] - 1 and 0 <= col <= shape[1] - 1):
        raise ValueError(f"source {(row, col)} is outside the map")
    if wind is None:
        return Outline("the wind of the day is not known")
    if not (0 <= wind.speed < math.inf and 0 <= wind.bearing <= 360):
        raise ValueError(f"this wind is not possible: {wind}")
    if wind.speed < CALM_WIND:
        return Outline("the wind is calm, so a plume has no direction to look in")

    yy, xx = np.indices(shape)
    around = np.maximum(abs(yy - row), abs(xx - col)) <= AROUND_M / PIXEL_M
    b11, ratio = _logs(day)
    hidden = np.asarray(day.bad, bool) | np.isnan(ratio)
    for radius in (NEAR_SOURCE_M, AROUND_M):
        if _unseen(~hidden, row, col, radius / PIXEL_M) > MAX_MASKED_NEAR_SOURCE:
            return Outline("too much of the ground near the source is hidden or "
                           "off the map")

    clear = []
    for scene in sorted(clear_days, key=lambda s: abs(_date(s) - _date(day))):
        logs = _logs(scene)
        if (np.asarray(scene.bad, bool) | np.isnan(logs[0]))[around].mean() < MAX_HIDDEN_CLEAR:
            clear.append(logs)
    if len(clear) < CLEAR_DAYS:
        return Outline(f"only {len(clear)} clear days to compare with, and it "
                       f"takes {CLEAR_DAYS}")
    change = np.array([b11, ratio]) - np.median(clear[:CLEAR_DAYS], axis=0)
    b11, signal = (c - np.nanmedian(c[around]) for c in change)
    missing = np.isnan(signal)
    signal = ndi.gaussian_filter(np.where(missing, 0, signal), SMOOTH_PIXELS)
    noise = 1.4826 * np.median(abs(signal[around] - np.median(signal[around])))
    if noise == 0:
        raise ValueError("the scenes have no variation, so the noise cannot be measured")
    strength = -signal / noise

    distance = np.hypot(yy - row, xx - col) * PIXEL_M
    direction = np.degrees(np.arctan2(xx - col, row - yy))
    off_wind = abs((direction - wind.bearing + 180) % 360 - 180)
    look = (distance < MAX_REACH_M) & ((off_wind < WIND_ANGLE) | (distance < ANY_SIDE_M))
    labels, count = ndi.label((strength > THRESHOLD_NOISE) & look, np.ones((3, 3)))
    patches = [labels == k for k in range(1, count + 1)]
    patches = [p for p in patches if p.sum() >= MIN_PIXELS
               and distance[p].min() <= SOURCE_REACH_M]
    if not patches:
        return Outline("no signal at the source that looks like methane")
    mask = min(patches, key=lambda p: distance[p].min())
    if hidden[mask].mean() > MAX_HIDDEN_PATCH:
        return Outline("too much of the signal is under cloud or missing")
    if abs(np.nanmean(b11[mask])) > MAX_B11_CHANGE:
        return Outline("the ground itself changed there, so the signal says nothing")
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return Outline("the signal runs off the map")

    cut_off = (distance[mask].max() >= MAX_REACH_M - 1.5 * PIXEL_M
               or missing[ndi.binary_dilation(mask, np.ones((3, 3)))].any())
    centre, radius = _circle(np.argwhere(mask))
    return Outline(
        mask=mask, strength=strength, centre=centre, radius=radius * CIRCLE_MARGIN,
        pixels=int(mask.sum()), length_m=2 * radius * PIXEL_M,
        distance_m=float(distance[mask].min()),
        mean_strength=float(strength[mask].mean()),
        cut_off=bool(cut_off))


def leak_picture(rgb, outline) -> np.ndarray:
    """The day's 10 m photo gone dark, with the signal inside the outline glowing.

    uint8, same size as the photo. The circle is not drawn: see Outline.
    """
    if outline.mask is None:
        raise ValueError(f"there is no outline to show: {outline.why}")
    rgb = np.asarray(rgb)
    rows, cols = outline.mask.shape
    if rgb.dtype != np.uint8 or rgb.shape != (2 * rows, 2 * cols, 3):
        raise ValueError("the photo must be uint8 and twice as large as the outline: "
                         f"{rgb.dtype} {rgb.shape}, outline {outline.mask.shape}")
    photo = rgb / 255
    dark = (0.45 * photo + 0.55 * photo.mean(axis=2, keepdims=True)) * 0.5
    soft = ndi.gaussian_filter(outline.mask.astype(float), 0.9)
    glow = ndi.zoom(np.clip(outline.strength / GLOW_NOISE, 0, 1) * soft, 2, order=1,
                    mode="nearest", grid_mode=True)
    colour = matplotlib.colormaps["inferno"](0.35 + 0.63 * glow)[..., :3]
    cover = np.clip(1.9 * glow, 0, 1)[..., None]
    return np.round(255 * (dark * (1 - cover) + colour * cover)).astype(np.uint8)


def _check(day, clear_days):
    """The shape all scenes share, or ValueError if they do not belong together."""
    scenes = [day, *clear_days]
    shapes = {np.shape(a) for s in scenes for a in (s.b11, s.b12, s.bad)}
    if len(shapes) != 1 or len(shape := shapes.pop()) != 2:
        raise ValueError("all bands of all scenes must be 2D maps of one shape")
    if len({s.tile for s in scenes}) != 1:
        raise ValueError("the scenes are from different tiles")
    if len({_date(s) for s in scenes}) != len(scenes):
        raise ValueError("every scene must be from another day, and the day itself "
                         "must not be among the clear days")
    return shape


def _date(scene):
    return np.datetime64(scene.day, "D")


def _logs(scene):
    """log(B11) and log(B12/B11), NaN where missing or too dark.

    Methane lowers the second and leaves the first as it is.
    """
    b11, b12 = np.asarray(scene.b11, float), np.asarray(scene.b12, float)
    good = (b11 > MIN_REFLECTANCE) & (b12 > MIN_REFLECTANCE) & np.isfinite(b11 * b12)
    b11, b12 = np.log(np.where(good, b11, np.nan)), np.log(np.where(good, b12, np.nan))
    return b11, b12 - b11


def _circle(points):
    """Centre and radius of the smallest circle around points, to about 0.2 %.

    The centre keeps stepping towards the point that is furthest from it.
    """
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    for _ in range(4000):
        furthest = points[np.argmax(((points - centre) ** 2).sum(axis=1))]
        centre = centre + (furthest - centre) * 0.002
    radius = math.sqrt(((points - centre) ** 2).sum(axis=1).max())
    return (float(centre[0]), float(centre[1])), radius
