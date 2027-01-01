"""Read the six Sentinel-2 bands that the methane network looks at."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ch4se import images

# In the order the network expects: B02, B03, B04, B08, B11, B12.
NAMES = ("blue", "green", "red", "nir", "swir16", "swir22")


@dataclass
class Bands:
    lat: float
    lon: float
    day: str            # "2019-11-20"
    time: str           # ISO time of the image
    item_id: str
    tile: str           # MGRS tile such as "31SGR"
    values: np.ndarray  # float32 reflectance (6, H, W), 10 m, NaN where missing
    bad: np.ndarray     # bool (H, W): cloud, shadow, snow, or any band missing


def load_bands(lat, lon, day, tile=None, size_km=2, item_ids=None) -> Bands:
    """The six bands of the same image and ground that load_scene picks.

    B11 and B12 only exist at 20 m; they are enlarged without moving them.
    """
    scene = images.load_scene(lat, lon, day, tile, size_km, item_ids)
    items = {i["id"]: i for i in images._search(lat, lon, day, day)}
    assets = items[scene.item_id]["assets"]
    size = len(scene.b11)  # pixels at 20 m

    def read(name):
        asset = assets[name]
        if not name.startswith("swir"):
            raw = images._read(asset["href"], lat, lon, size)
            return images._reflectance(raw, asset)
        raw = images._read(asset["href"], lat, lon, size + 2)
        return _double(images._reflectance(raw, asset))

    with ThreadPoolExecutor(max_workers=len(NAMES)) as pool:
        values = np.stack(list(pool.map(read, NAMES)))
    bad = scene.bad.repeat(2, axis=0).repeat(2, axis=1)
    return Bands(
        lat=lat,
        lon=lon,
        day=scene.day,
        time=scene.time,
        item_id=scene.item_id,
        tile=scene.tile,
        values=values,
        bad=bad | np.isnan(values).any(axis=0),
    )


def _double(a):
    """Bilinear enlargement to half the pixel size.

    The input has one extra pixel on every side, which is used up here. New
    pixels that touch a missing one are missing too.
    """
    for _ in range(2):  # rows first, then columns
        before, here, after = a[:-2], a[1:-1], a[2:]
        pair = np.stack([0.75 * here + 0.25 * before,
                         0.75 * here + 0.25 * after], axis=1)
        a = pair.reshape(-1, a.shape[1]).T
    return a
