"""Look for a methane plume with the UN's pretrained neural network.

The network is MARS-S2L by the UN's International Methane Emissions
Observatory (IMEO). The packages in requirements-ai.txt are only needed, and
only imported, when a check is run.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ch4se.bands import Bands

WEIGHTS = "UNEP-IMEO/MARS-S2L"  # public Hugging Face dataset, CC BY-NC-SA 4.0
REVISION = "c26b1d7e31a0c5241fa37c9140802622c215eb32"
SIZE = 200          # pixels of 10 m: the 2 km squares the network learned from
MAX_HIDDEN = 0.5    # share of the square; the UN's limit for a usable image
MAX_HIDDEN_REFERENCE = 0.35  # the UN's limit for a reference image
MAX_HIDDEN_FOR_NO = 0.1      # our own: a bigger cloud can cover a whole plume
MIDDLE = slice(75, 125)      # the 500 m around the place, where a leak starts


class UnusableImageError(Exception):
    """Cloud or missing data hides too much to say "leak" or "no leak"."""


@dataclass
class Detection:
    day: str
    reference_day: str
    score: float        # 0 to 1, for the whole square
    prob: np.ndarray    # float32 (200, 200), 0 to 1, NaN where hidden
    mask: np.ndarray    # bool (200, 200): the plume
    hidden: np.ndarray  # bool (200, 200): cloudy or missing on either day
    alarm: bool         # the UN's rule: more than 100 plume pixels


def detect(day: Bands, reference: Bands, u, v) -> Detection:
    """Compare a day with a day known to be clean, same place and same tile.

    u and v are the wind in m/s at the time of the image, blowing towards the
    east and the north. A person must check every alarm. Raises
    UnusableImageError when clouds hide too much. Less is enough for that when
    no plume is seen, because the plume may be under the cloud.
    """
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError(f"The wind must be two numbers, not {u}, {v}")
    for b in (day, reference):
        if b.values.shape != (6, SIZE, SIZE):
            raise ValueError("The network needs images read with size_km=2")
    if (day.lat, day.lon, day.tile) != (reference.lat, reference.lon, reference.tile):
        raise ValueError("The two images must show the same place and tile")
    if day.item_id == reference.item_id:
        raise ValueError("The reference must be another image than the day")

    hidden = day.bad | reference.bad
    area = f"of the area on {day.day} or {reference.day}"
    _limit(reference.bad, MAX_HIDDEN_REFERENCE, f"of the reference {reference.day}")
    _limit(hidden, MAX_HIDDEN, area)
    prob, mask, score, alarm = load_network()(
        _network_units(day), _network_units(reference), (u, v), ~hidden)
    if not alarm:
        _limit(hidden, MAX_HIDDEN_FOR_NO, area)
        _limit(hidden[MIDDLE, MIDDLE], MAX_HIDDEN_FOR_NO, "of the middle " + area)
    return Detection(
        day=day.day,
        reference_day=reference.day,
        score=score,
        prob=np.where(hidden, np.nan, prob).astype("float32"),
        mask=mask,
        hidden=hidden,
        alarm=alarm,
    )


def _limit(hidden, limit, where):
    if hidden.mean() > limit:
        raise UnusableImageError(
            f"Cloud or missing data hides {hidden.mean():.0%} {where}: "
            "this is neither a leak nor a no")


def _network_units(b):
    """Reflectance x 10000, and 0 where missing, as in the network's training."""
    return np.nan_to_num(b.values * 10000, nan=0).astype("float32")


@lru_cache(maxsize=1)
def load_network():
    """The network as a function of plain arrays. Loaded once, then reused.

    The first call ever downloads the weights (163 MB, no account needed).
    """
    try:
        from georeader.geotensor import GeoTensor
        from huggingface_hub import hf_hub_download
        from marss2l.mars_sentinel2.plume_detection_model import MODELS, MARSS2LModel
    except ImportError as e:
        raise ImportError("The AI detector needs more packages: "
                          "pip install -r requirements-ai.txt") from e
    from rasterio.transform import from_origin

    # The package's own loader always takes the newest weights, so fetch the
    # pinned ones here and hand them over with the package's own settings.
    settings = dict(MODELS["MARS-S2L"])
    path = hf_hub_download(WEIGHTS, settings["weights"], repo_type="dataset",
                           revision=REVISION, token=False)
    names = ("bands", "multipass", "wind", "cloud_mask", "cat_mbmp", "norm_wind",
             "norm_data", "threshold_prediction", "threshold_pixels")
    model = MARSS2LModel(weights=path, **{n: settings[n] for n in names})

    def on_map(a):
        # Both images share one pixel grid, so any map position will do.
        return GeoTensor(a, transform=from_origin(0, 0, 10, 10),
                         crs="EPSG:32631", fill_value_default=0)

    def run(day, reference, wind, clear):
        # validmask is 1 where clear and 0 where cloudy or missing. The network
        # gets the opposite as its cloud channel and answers 0 there.
        mask, score, alarm, prob = model.predict(
            on_map(day), on_map(reference), np.array(wind, "float32"),
            validmask=on_map(clear.astype("uint8")))
        return (np.asarray(prob.values), np.asarray(mask.values) > 0,
                float(score), bool(alarm))

    return run
