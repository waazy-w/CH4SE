"""Sentinel-2 images from the public Earth Search catalogue (no login)."""

import datetime as dt
import time

import requests

API = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"
USER_AGENT = "ch4se"
TIMEOUT = 30  # seconds per request
TRIES = 3
PAGE = 100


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
