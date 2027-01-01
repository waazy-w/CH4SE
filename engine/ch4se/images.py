"""Sentinel-2 images from the public Earth Search catalogue (no login)."""

import datetime as dt
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import rasterio
import requests
from rasterio.warp import transform
from rasterio.windows import Window

API = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"
USER_AGENT = "ch4se"
TIMEOUT = 30  # seconds per request
TRIES = 3
PAGE = 100
LAUNCH = dt.date(2015, 6, 23)  # of the first Sentinel-2 satellite
MAX_KM = 220  # twice the width of a tile; nothing more to see beyond that
# Scene classes: missing, defective, cloud shadow, clouds, thin cirrus, snow.
BAD_SCL = (0, 1, 3, 8, 9, 10, 11)
GDAL = dict(
    GDAL_HTTP_TIMEOUT=TIMEOUT,
    GDAL_HTTP_USERAGENT=USER_AGENT,
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    # Without this GDAL remembers a failed file and never asks for it again.
    CPL_VSIL_CURL_NON_CACHED="/vsicurl/",
)


class NoImageError(Exception):
    """The catalogue has no image of the day, or the place is outside it."""


@dataclass
class Scene:
    day: str            # "2019-11-20"
    time: str           # ISO time of the image
    item_id: str
    tile: str           # MGRS tile such as "31SGR"
    orbit: int | None   # relative orbit if it can be known, else None
    b11: np.ndarray     # float32 reflectance, 20 m, NaN where missing
    b12: np.ndarray     # same
    bad: np.ndarray     # bool: cloud, shadow, snow, missing
    rgb: np.ndarray     # uint8 (H, W, 3), 10 m, contrast stretched true colour
    # Degrees from straight overhead, None if the catalogue does not say.
    sun_zenith: float | None = None   # of the sun
    view_zenith: float | None = None  # of the satellite


def find_days(lat, lon, start, end) -> list[dict]:
    """Images of a place from start to end ("YYYY-MM-DD", both included).

    One dict (day, item_id, tile, cloud) per day and tile, sorted by day.
    A place where tiles overlap has more than one entry for a day.
    """
    best = {}
    for item in sorted(_search(lat, lon, start, end), key=_preference):
        best.setdefault((_day(item), _tile(item)), item)
    return [
        {"day": day, "item_id": item["id"], "tile": tile,
         "cloud": item["properties"].get("eo:cloud_cover")}
        for (day, tile), item in sorted(best.items())
    ]


def load_scene(lat, lon, day, tile=None, size_km=10, item_ids=None) -> Scene:
    """The square of side size_km around a place, as seen on one day.

    With item_ids, only these images of the catalogue are considered.
    """
    if not 0.02 <= size_km <= MAX_KM:
        raise ValueError(f"size_km must be 0.02 to {MAX_KM}: {size_km}")
    size = round(size_km * 1000 / 20)  # pixels at 20 m
    tile = tile and tile.upper()
    found = _search(lat, lon, day, day)
    items = [i for i in found if tile in (None, _tile(i))
             and (item_ids is None or i["id"] in item_ids)]
    if not items:
        where = f" in tile {tile}" if tile else ""
        raise NoImageError(
            f"this catalogue has no Sentinel-2 image of {lat}, {lon} on {day}"
            f"{where}; {_why_no_image(day, found)}")

    def read(item, name):
        return _read(item["assets"][name]["href"], lat, lon, size)

    with ThreadPoolExecutor(max_workers=5) as pool:
        # The scene classes show how much of the window each image covers.
        classes = list(pool.map(lambda i: read(i, "scl"), items))
        covering = [(i, s) for i, s in zip(items, classes)
                    if s[s.shape[0] // 2, s.shape[1] // 2] != 0]
        if not covering:
            raise NoImageError(f"{lat}, {lon} is outside the image of {day}")
        item, scl = min(
            covering,
            key=lambda c: (np.count_nonzero(c[1] == 0), _preference(c[0])),
        )
        names = ("swir16", "swir22", "red", "green", "blue")
        raw = dict(zip(names, pool.map(lambda n: read(item, n), names)))

    b11 = _reflectance(raw["swir16"], item["assets"]["swir16"])
    b12 = _reflectance(raw["swir22"], item["assets"]["swir22"])
    colours = ("red", "green", "blue")
    rgb = _stretch(np.dstack(
        [_reflectance(raw[n], item["assets"][n]) for n in colours]))
    orbit = re.search(r"_R(\d{3})_", item["properties"].get("s2:product_uri", ""))
    return Scene(
        day=_day(item),
        time=item["properties"]["datetime"],
        item_id=item["id"],
        tile=_tile(item),
        orbit=int(orbit.group(1)) if orbit else None,
        b11=b11,
        b12=b12,
        bad=np.isin(scl, BAD_SCL) | np.isnan(b11) | np.isnan(b12),
        rgb=rgb,
        sun_zenith=_zenith(
            item["properties"].get("view:sun_elevation"), above_horizon=True),
        view_zenith=_zenith(item["properties"].get("view:incidence_angle")),
    )


def _why_no_image(day, found):
    """The reason to show; found holds the images of that day in other tiles."""
    if found:
        return "tiles with an image: " + ", ".join(sorted({_tile(i) for i in found}))
    date = dt.date.fromisoformat(day)
    if date < LAUNCH:
        return f"the first Sentinel-2 satellite was launched on {LAUNCH}"
    if date > dt.datetime.now(dt.timezone.utc).date():
        return "that day is in the future"
    return ("one may still exist, because the catalogue has gaps, mostly before"
            " April 2019 and in 2022")


def _zenith(value, above_horizon=False):
    """An angle of the catalogue as a zenith angle from 0 to under 90, or None."""
    if type(value) not in (int, float):
        return None
    angle = 90 - value if above_horizon else value
    return float(angle) if 0 <= angle < 90 else None


def _day(item):
    return item["properties"]["datetime"][:10]


def _tile(item):
    return item["properties"]["grid:code"].removeprefix("MGRS-")


def _preference(item):
    """Sort key: newest processing version first, then a fixed order."""
    p = item["properties"]
    return (-float(p.get("s2:processing_baseline", 0)), _tile(item),
            p["datetime"], item["id"])


def _search(lat, lon, start, end):
    if not -90 <= lat <= 90:
        raise ValueError(f"lat must be -90 to 90: {lat}")
    if not -180 <= lon <= 180:
        raise ValueError(f"lon must be -180 to 180: {lon}")
    first, last = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    if first > last:
        raise ValueError(f"start is after end: {start}, {end}")
    body = {
        "collections": [COLLECTION],
        "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "datetime": f"{first}T00:00:00Z/{last}T23:59:59Z",
        "limit": PAGE,
    }
    url, items = API, []
    while True:
        page = _post(url, body)
        items += page["features"]
        following = [l for l in page.get("links", []) if l.get("rel") == "next"]
        if not following or not page["features"]:
            return items
        url = following[0]["href"]
        more = following[0].get("body", {})
        body = {**body, **more} if following[0].get("merge") else more


def _post(url, body):
    for attempt in range(1, TRIES + 1):
        try:
            r = requests.post(url, json=body, timeout=TIMEOUT,
                              headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            final = status is not None and status < 500 and status != 429
            if final or attempt == TRIES:
                raise RuntimeError(f"satellite catalogue search failed: {e}") from e
            time.sleep(attempt)


def _read(href, lat, lon, size):
    """Raw pixels of the window around a place; 0 where the file has none.

    size is in 20 m pixels. The window is snapped to the 20 m grid, so the
    10 m bands cover exactly the same ground as the 20 m ones.
    """
    for attempt in range(1, TRIES + 1):
        try:
            with rasterio.Env(**GDAL), rasterio.open(href) as d:
                xs, ys = transform("EPSG:4326", d.crs, [lon], [lat])
                res = d.res[0]
                scale = round(20 / res)
                col = int((xs[0] - d.transform.c) // 20) - size // 2
                row = int((d.transform.f - ys[0]) // 20) - size // 2
                col, row, n = col * scale, row * scale, size * scale
                out = np.zeros((n, n), d.dtypes[0])
                top, left = max(row, 0), max(col, 0)
                bottom = min(row + n, d.height)
                right = min(col + n, d.width)
                if bottom > top and right > left:
                    window = Window(left, top, right - left, bottom - top)
                    out[top - row:bottom - row, left - col:right - col] = d.read(
                        1, window=window)
                return out
        except rasterio.errors.RasterioIOError as e:
            if attempt == TRIES:
                raise RuntimeError(f"could not read {href}: {e}") from e
            time.sleep(attempt)


def _reflectance(raw, asset):
    band = asset["raster:bands"][0]
    values = raw.astype("float32") * band["scale"] + band["offset"]
    return np.where(raw > 0, values, np.nan).astype("float32")


def _stretch(rgb):
    """One shared 0.5-99.5 percentile stretch; missing pixels are black."""
    valid = np.isfinite(rgb).all(axis=2)
    if not valid.any():
        return np.zeros(rgb.shape, "uint8")
    low, high = np.percentile(rgb[valid], [0.5, 99.5])
    out = np.clip((rgb - low) / max(high - low, 1e-6), 0, 1) * 255
    out[~valid] = 0
    return out.round().astype("uint8")
