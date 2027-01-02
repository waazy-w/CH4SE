"""Look for a methane plume with the UN's pretrained neural network.

The network is MARS-S2L by the UN's International Methane Emissions
Observatory (IMEO). The packages in requirements-ai.txt are only needed, and
only imported, when a check is run.

Two limits to know about. The network learned from light measured at the top of
the atmosphere (L1C images), while we give it light corrected to the ground
(L2A), so its published accuracy may not hold here. And Hassi Messaoud, our
first site, was in its training data, so a hit there proves little.
"""

import contextlib
import logging
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ch4se.bands import Bands

WEIGHTS = "UNEP-IMEO/MARS-S2L"  # public Hugging Face dataset, CC BY-NC-SA 4.0
REVISION = "c26b1d7e31a0c5241fa37c9140802622c215eb32"
SIZE = 200          # pixels of 10 m: the 2 km squares the network learned from
MAX_HIDDEN = 0.5    # share of the square; the UN's limit for a usable image
MAX_HIDDEN_REFERENCE = 0.35  # the UN's limit for a reference image


class UnusableImageError(Exception):
    """Can't tell: a leak could be under the cloud or missing pixels."""


class WeightsError(RuntimeError):
    """The network's weights could not be downloaded or read."""


@dataclass
class Detection:
    day: str
    reference_day: str
    score: float        # 0 to 1, for the whole square
    prob: np.ndarray    # float32 (200, 200), 0 to 1, NaN where hidden
    mask: np.ndarray    # bool (200, 200): the plume
    hidden: np.ndarray  # bool (200, 200): cloudy, missing or broken on either day
    alarm: bool         # the UN's rule: more than 100 plume pixels


def detect(day: Bands, reference: Bands, u, v) -> Detection:
    """Compare a day with a day known to be clean, same place and same tile.

    u and v are the wind in m/s at the time of the image, blowing towards the
    east and the north. A person must check every alarm.

    There are three outcomes: a Detection with alarm True is an alarm, one with
    alarm False is "no alarm", and UnusableImageError means "can't tell".
    "No alarm" needs all pixels clear on both days, because even a small cloud
    can cover a whole plume.

    "No alarm" is not proof that there is no leak. Hidden pixels are only the
    ones that the satellite's own cloud mask flags or that are missing or
    broken. A leak under a cloud the mask misses can still be "no alarm".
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

    day_values, day_hidden = _network_input(day)
    reference_values, reference_hidden = _network_input(reference)
    hidden = day_hidden | reference_hidden
    days = f"{day.day} or {reference.day}"
    if reference_hidden.mean() > MAX_HIDDEN_REFERENCE:
        raise _cannot_tell(reference_hidden, f"the reference {reference.day}")
    if hidden.mean() > MAX_HIDDEN:
        raise _cannot_tell(hidden, days)
    prob, mask, score, alarm = load_network()(
        day_values, reference_values, (u, v), ~hidden)
    if not alarm and hidden.any():
        raise _cannot_tell(hidden, days)
    return Detection(
        day=day.day,
        reference_day=reference.day,
        score=score,
        prob=np.where(hidden, np.nan, prob).astype("float32"),
        mask=mask,
        hidden=hidden,
        alarm=alarm,
    )


def _cannot_tell(hidden, days):
    return UnusableImageError(
        f"Cloud or missing data hides {hidden.sum()} of {hidden.size} pixels "
        f"on {days}: can't tell if there is a leak")


def _network_input(b):
    """Reflectance x 10000 as in the network's training, and the hidden pixels.

    NaN and infinity become 0. One such band is enough to hide a pixel.
    """
    values = (b.values * 10000).astype("float32")
    usable = np.isfinite(values)
    return np.where(usable, values, np.float32(0)), b.bad | ~usable.all(axis=0)


@contextlib.contextmanager
def _inside_the_packages():
    """Keep the AI packages' warnings and log lines quiet, and mark what they raise.

    An error that comes out of here gets `from_network = True`, so a caller can
    tell damaged packages from a mistake in our own code. Only Ctrl-C is not
    marked. The packages can raise more than Exception: a crash in their Rust
    code is a BaseException.
    """
    logs_off = logging.root.manager.disable
    with warnings.catch_warnings(record=True):  # even if a package resets the filters
        warnings.simplefilter("ignore")
        logging.disable()
        try:
            yield
        except KeyboardInterrupt:
            raise
        except BaseException as e:
            e.from_network = True
            raise
        finally:
            logging.disable(logs_off)


@lru_cache(maxsize=1)
def load_network():
    """The network as a function of plain arrays. Loaded once, then reused.

    The first call ever downloads the weights (163 MB, no account needed).
    """
    from rasterio.transform import from_origin

    with _inside_the_packages():
        GeoTensor, model = _load_packages()
    # Both images share one pixel grid, so any map position will do.
    on_map = {"transform": from_origin(0, 0, 10, 10), "crs": "EPSG:32631",
              "fill_value_default": 0}

    def run(day, reference, wind, clear):
        # validmask is 1 where clear and 0 where cloudy or missing. The network
        # gets the opposite as its cloud channel and answers 0 there.
        wind, clear = np.array(wind, "float32"), clear.astype("uint8")
        with _inside_the_packages():
            mask, score, alarm, prob = model.predict(
                GeoTensor(day, **on_map), GeoTensor(reference, **on_map), wind,
                validmask=GeoTensor(clear, **on_map))
            return (np.asarray(prob.values), np.asarray(mask.values) > 0,
                    float(score), bool(alarm))

    return run


def _load_packages():
    """The packages' map array and their model with the pinned weights."""
    needs = "The AI detector needs more packages: pip install -r requirements-ai.txt"
    try:
        from georeader.geotensor import GeoTensor
        from huggingface_hub import hf_hub_download
        from marss2l.mars_sentinel2.plume_detection_model import MODELS, MARSS2LModel
    except ImportError as e:
        raise ImportError(needs) from e
    except KeyboardInterrupt:
        raise
    except BaseException:  # a damaged install can raise anything, with local paths in its text
        raise ImportError(needs) from None

    # The package's own loader always takes the newest weights, so fetch the
    # pinned ones here and hand them over with the package's own settings.
    settings = dict(MODELS["MARS-S2L"])
    weights = settings["weights"]
    names = ("bands", "multipass", "wind", "cloud_mask", "cat_mbmp", "norm_wind",
             "norm_data", "threshold_prediction", "threshold_pixels")
    options = {n: settings[n] for n in names}
    try:
        path = hf_hub_download(WEIGHTS, weights, repo_type="dataset",
                               revision=REVISION, token=False)
        model = MARSS2LModel(weights=path, **options)
    except (ImportError, TypeError, NameError, AttributeError):  # not a bad file
        raise
    except Exception as e:  # the download and the file reader have many kinds of errors
        raise WeightsError("the network's weights could not be loaded") from e
    return GeoTensor, model
