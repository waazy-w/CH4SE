"""Leak size in tonnes of methane per hour, always as a low-to-high range.

The integrated mass enhancement method of Varon et al. 2021, equations 7 and 8
(https://amt.copernicus.org/articles/14/2771/2021/):

    Q = Ueff * IME / L        Ueff = 0.33 * U10 + 0.45  (m/s)

IME is the methane mass in the plume (kg), L the square root of the plume area
(m) and U10 the wind 10 m above the ground (m/s).

The range is one standard error to each side, about 68 % if the errors are
bell shaped. The README lists every assumption.

Dark ground can look like methane, and the range does NOT cover that mistake.
So every size carries a caution: a person must check the picture first.
"""

import math
from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy import ndimage

PIXEL_M = 20
# One standard error of weather-model wind for a plume 5 minutes old (Varon et
# al. 2018, section 7, https://amt.copernicus.org/articles/11/5673/2018/). They
# give 2.0 for one an hour old. Our test plumes are 5 to 10 minutes old.
WIND_ERROR = 2.5  # m/s
# The same section gives the error this wind causes for 2 to 7 m/s only. Below
# 2 m/s wind errors tend to lean to one side, which our range cannot show.
LIGHT_WIND = 2.0  # m/s
# Hurricane force (Beaufort 12). More likely km/h than a day with a plume.
STRONG_WIND = 32.7  # m/s
# marss2l's table ends at this light path, 1/cos(sun) + 1/cos(view): a sun 70
# degrees from straight up. Beyond it marss2l silently uses the table's end.
LONGEST_PATH = 3.92
# Doubtful pixels may be this share of the plume. The method and the clean day
# alone make an error of at least 23 %, so 5 % more hardly changes the range.
SMALL_SHARE = 0.05
# Too few samples cannot tell how noisy the map is. Our own choice.
MIN_PLACES = 10

# kg of methane per m2 for each ppb in a column of air at sea level pressure:
# ppb * pressure / (gravity * molar mass of air) * molar mass of methane.
KG_PER_M2_PER_PPB = 1e-9 * 101325 / (9.80665 * 0.0289647) * 0.016043

NEIGHBOURS = np.ones((3, 3), dtype=bool)

CAUTION = ("A dark patch of ground can look like methane, and the low-to-high "
           "range does not cover that mistake. A person must check the picture "
           "before this number is used.")


@dataclass(frozen=True)
class Size:
    tonnes_per_hour: float | None
    tonnes_low: float | None
    tonnes_high: float | None
    why: str = ""              # why there is no reliable size
    errors: dict | None = None  # one standard error of each source, t/h
    # Comes with every number. It cannot be passed in, so not left out either.
    caution: str = field(init=False)

    def __post_init__(self):
        numbers = self.tonnes_per_hour, self.tonnes_low, self.tonnes_high
        sized = any(number is not None for number in numbers)
        object.__setattr__(self, "caution", CAUTION if sized else "")


def leak_size(signal, mask, wind_speed, satellite, sun_zenith,
              view_zenith) -> Size:
    """Size of the leak inside mask.

    signal is methane_signal()'s map: leak day minus clean day, negative means
    methane, NaN means unseen, 20 m pixels. mask is True on the plume.
    wind_speed is in m/s at 10 m, satellite is "S2A", "S2B" or "S2C" and the
    angles of the sun and the view are degrees from straight up.

    Dark ground can look like methane, and the range does not cover that. A
    person must check the picture before the size is used: see its caution.
    """
    if np.ma.isMaskedArray(signal) or np.ma.isMaskedArray(mask):
        raise ValueError("no masked arrays: set unseen pixels to NaN")
    signal = np.asarray(signal, dtype=float)
    mask = np.asarray(mask)
    if signal.ndim != 2 or mask.shape != signal.shape or mask.dtype != bool:
        raise ValueError(
            "signal and mask must be 2D maps of one shape, the mask of "
            f"True/False: {signal.shape}, {mask.shape} {mask.dtype}")
    if satellite not in ("S2A", "S2B", "S2C"):
        raise ValueError(f"satellite must be S2A, S2B or S2C: {satellite}")
    for name, value, limit in (("wind_speed", wind_speed, math.inf),
                               ("sun_zenith", sun_zenith, 90),
                               ("view_zenith", view_zenith, 90)):
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not 0 <= value < limit):
            raise ValueError(
                f"{name} must be a number from 0 to below {limit}: {value!r}")
    convert, strongest = _converter(satellite, sun_zenith, view_zenith)

    seen = np.isfinite(signal)
    if not mask.any():
        return _no_size("the plume mask is empty")
    if not seen[mask].all():
        return _no_size("part of the plume is unseen")
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return _no_size("the plume reaches the edge of the map, so part of it "
                        "may be missing")
    if _hidden_beside(mask, seen) > SMALL_SHARE * mask.sum():
        return _no_size("unseen ground touches the plume, so part of it may "
                        "be missing")
    if wind_speed < LIGHT_WIND:
        return _no_size(f"the wind is too light: below {LIGHT_WIND} m/s")
    if wind_speed >= STRONG_WIND:
        return _no_size(f"the wind is too strong: {STRONG_WIND} m/s or more")
    if (1 / math.cos(math.radians(sun_zenith))
            + 1 / math.cos(math.radians(view_zenith))) > LONGEST_PATH:
        return _no_size("the sun is too low, or the view too slanted, for the "
                        "methane table")

    # The converter wants (B12/B11 on the day) / (B12/B11 on the clean day).
    # 1 + signal is close to that where the clean day's signal is near 0.
    # Its table stops at the strongest signal, so a stronger one counts as that.
    # It hardly covers bright pixels, so they count as the methane of an equally
    # dark pixel, but negative. That keeps the noise even on both sides.
    depth = np.minimum(np.abs(np.where(seen, signal, 0.0)), -strongest)
    ppb = -np.sign(signal) * np.asarray(convert(1 - depth), dtype=float)
    mass = ppb * KG_PER_M2_PER_PPB * PIXEL_M**2
    mass[~seen] = np.nan

    ueff = 0.33 * wind_speed + 0.45

    def rate(pixels):
        length = math.sqrt(pixels.sum() * PIXEL_M**2)
        return ueff * mass[pixels].sum() / length * 3600 / 1000  # t/h

    q = rate(mask)
    if not q > 0:
        return _no_size("there is no extra methane inside the mask")
    too_strong = mass[mask & (signal < strongest)].sum() / mass[mask].sum()
    if too_strong > SMALL_SHARE:
        return _no_size(
            f"{too_strong:.0%} of the methane is in pixels too dark for the "
            "methane table, which may be dark ground")

    # The 3x3 filter that draws a plume can move its edge by a pixel.
    smaller = ndimage.binary_erosion(mask, NEIGHBOURS)
    if not smaller.any():
        return _no_size("the plume is too thin to test its edge")
    larger = ndimage.binary_dilation(mask, NEIGHBOURS) & seen
    edge = max(abs(rate(larger) - q), abs(rate(smaller) - q))

    places = _elsewhere(mask, mass)
    if len(places) < MIN_PLACES:
        return _no_size(f"only {len(places)} places to measure the map noise, "
                        f"{MIN_PLACES} are needed")
    # Spread around 0, not around their mean, so a tilted map counts too.
    noise = q * np.sqrt(np.mean(np.square(places))) / mass[mask].sum()

    errors = {
        "wind": q * 0.33 * WIND_ERROR / ueff,
        "map noise": noise,
        "plume edge": edge,
        "method": 0.17 + 0.12 * q,  # Varon et al. 2018, table 1
        "clean day": 0.20 * q,      # Varon et al. 2021, section 4
    }
    errors = {name: float(error) for name, error in errors.items()}
    total = math.hypot(*errors.values())
    low, middle, high = (round(float(x), 1)
                         for x in (q - total, q, q + total))
    if not low > 0:
        return _no_size("the error is as large as the leak", errors)
    return Size(middle, low, high, errors=errors)


def _converter(satellite, sun_zenith, view_zenith):
    """marss2l's ratio to methane (ppb above normal), and the strongest signal
    its table covers. Past that it makes numbers up. Optional: LGPL-3.0."""
    needs = ("leak size needs marss2l (Python 3.12 or newer): "
             "pip install -r requirements-size.txt")
    try:
        from marss2l.mars_sentinel2 import transmittance_to_ch4
        table = transmittance_to_ch4.TransmittanceCH4InterpolationFromDict()
    except ImportError as e:
        raise ImportError(f"{needs} ({e})") from e
    except Exception:  # a damaged install can raise anything, with local paths in its text
        raise ImportError(needs) from None
    path = table.air_mass_factor(sun_zenith, view_zenith)
    most = table.f_ch4_mr(path).max() - table.background_concentration
    b12, b11 = table.transmittance_B12_B11(
        satellite, sun_zenith, view_zenith, np.array([most]))

    def convert(ratio):
        return table.deltach4_from_ratio_transmittance(
            satellite, sun_zenith, view_zenith, ratio)
    return convert, float(b12[0] / b11[0]) - 1


def _hidden_beside(mask, seen):
    """Number of pixels in the unseen patches that touch the plume."""
    patches, _ = ndimage.label(~seen, NEIGHBOURS)
    touching = np.unique(patches[ndimage.binary_dilation(mask, NEIGHBOURS)])
    return np.isin(patches, touching[touching > 0]).sum()


def _elsewhere(mask, mass):
    """Methane found by the plume's own shape in other parts of the map."""
    rows, cols = np.nonzero(mask)
    shape = mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    height, width = shape.shape
    found = []
    # Places do not overlap each other, so each one is a separate sample.
    for top in range(0, mask.shape[0] - height + 1, height):
        for left in range(0, mask.shape[1] - width + 1, width):
            window = slice(top, top + height), slice(left, left + width)
            values = mass[window][shape]
            if not mask[window][shape].any() and np.isfinite(values).all():
                found.append(values.sum())
    return found


def _no_size(why, errors=None):
    return Size(None, None, None, why, errors)
