"""Find the spots that leak methane again and again.

Another satellite, TROPOMI, sees big methane plumes but only knows to several km
where they start.
"""
import csv
import datetime as dt
import io
import math
import re
from typing import NamedTuple

import numpy as np

SPOT_KM = 12  # about two TROPOMI pixels (5.5 x 7 km), as positions are good to several km
MIN_DAYS = 6  # fewer days can be chance: two years of plumes, seen on most clear days if constant
RECENT_DAYS = 183  # half a year: long enough to outlast a cloudy season
# Spots with an oil or gas site near, but where the methane comes from something else. These
# are the spots where the CAMS Methane Hotspot Explorer puts at least 85% of its plumes
# within 12 km down to coal or landfill (read on 2027-01-01).
OTHER_SOURCES = (
    (35.619, 112.410, "coal, Jincheng, China"),
    (36.624, 109.802, "coal, Yan'an, China"),
    (37.406, 110.833, "coal, Liulin, China"),
    (39.869, -80.400, "coal, Pennsylvania, USA"),
    (39.844, -80.198, "coal, Pennsylvania, USA"),
    (40.001, -80.302, "coal, Pennsylvania, USA"),
    (39.647, -80.437, "coal, West Virginia, USA"),
    (39.173, -80.251, "coal, West Virginia, USA"),
    (37.120, -82.340, "coal, Virginia, USA"),
    (-16.130, 33.717, "coal, Moatize, Mozambique"),
    (-32.477, 151.048, "coal, Hunter Valley, Australia"),
    (24.653, 46.888, "landfill, Riyadh, Saudi Arabia"),
    (24.792, 67.008, "landfill, Karachi, Pakistan"),
    (24.987, 67.074, "landfill, Karachi, Pakistan"),
)
EARTH_KM = 6371.0


class Plume(NamedTuple):
    day: str  # YYYY-MM-DD
    time: str
    lat: float
    lon: float
    rate: float  # tonnes of methane per hour


class Spot(NamedTuple):
    lat: float
    lon: float
    days: int  # different days with a plume
    last: str  # day of the last plume
    rate: float  # median, tonnes per hour


def _position(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):  # also false for NaN
        raise ValueError(f"position is out of range: {lat}, {lon}")
    return lat, lon


def _week_rows(text):
    """Rows of one weekly CSV file. A file with damage that can hide rows is an error."""
    rows = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    try:
        missing = {"date", "time_UTC", "lat", "lon", "source_rate_t/h"} - set(rows.fieldnames or ())
        if missing:
            raise ValueError(f"not a weekly plume file, no column {', '.join(sorted(missing))}")
        rows = list(rows)
    except csv.Error as e:
        raise ValueError(f"damaged plume file, {e}") from e
    if '"' in text:  # the real files have none, and a stray one swallows the rows after it
        raise ValueError("damaged plume file, it has a quote mark")
    if not text.endswith("\n"):
        raise ValueError("plume file is cut off, its last line has no end")
    return rows


def check_week(name, content):
    """The text of a weekly CSV file. Raises ValueError with its name if it is not usable."""
    try:
        text = content.decode("utf-8")
        if not read_plumes([text])[0]:
            raise ValueError("no plumes in this file")
    except ValueError as e:
        raise ValueError(f"{name}: {e}") from e
    return text


def read_plumes(texts):
    """Plumes in the texts of weekly CSV files. Returns (plumes, number of damaged rows).

    Columns are found by name, as their number differs between weeks. A plume that is
    in two files counts once.
    """
    found, damaged = {}, 0
    for text in texts:
        for row in _week_rows(text):
            try:
                if None in row:  # more values than columns, like two rows in one line
                    raise ValueError
                if not re.fullmatch(r"\d{8}", row["date"], re.ASCII):
                    raise ValueError
                day = dt.datetime.strptime(row["date"], "%Y%m%d").date().isoformat()
                time = (row["time_UTC"] or "").strip()
                # The real files always have it, and a wrong one would count as another plume.
                if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d", time, re.ASCII):
                    raise ValueError
                lat, lon = _position(row["lat"], row["lon"])
                rate = float(row["source_rate_t/h"])
                if not 0 < rate < math.inf:
                    raise ValueError
            except (TypeError, ValueError):
                damaged += 1
                continue
            key = day, time, lat, lon
            # If two files disagree on the rate, the lower one wins, whatever the order.
            found[key] = min(rate, found.get(key, rate))
    return sorted(Plume(*key, rate) for key, rate in found.items()), damaged


def _vectors(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _km(a, b):
    """Distance along the ground. Rounded to a metre, so that computers agree on it."""
    chord = np.sqrt(((a - b) ** 2).sum(axis=-1))
    return np.round(2 * EARTH_KM * np.arcsin(np.minimum(chord / 2, 1)), 3)


def find_spots(plumes, min_days=MIN_DAYS):
    """Group plumes into spots that leak again and again, most days first.

    The plume with the most different days within SPOT_KM becomes a spot and takes
    those plumes with it. This repeats with the rest, until no plume has min_days.
    """
    plumes = sorted(set(plumes))
    if not plumes:
        return []
    days = [p.day for p in plumes]
    at = _vectors([p.lat for p in plumes], [p.lon for p in plumes])
    near = [np.flatnonzero(_km(at, v) <= SPOT_KM) for v in at]
    free = np.ones(len(plumes), bool)

    def count(i):
        return len({days[j] for j in near[i] if free[j]}) if free[i] else 0

    counts = np.array([count(i) for i in range(len(plumes))])
    spots = []
    while counts.max() >= max(min_days, 1):
        best = int(counts.argmax())  # the first of equals, and plumes are sorted
        members = near[best][free[near[best]]]
        x, y, z = at[members].mean(axis=0)
        spots.append(Spot(round(math.degrees(math.atan2(z, math.hypot(x, y))), 3),
                          round(math.degrees(math.atan2(y, x)), 3),
                          int(counts[best]),
                          max(days[j] for j in members),
                          round(float(np.median([plumes[j].rate for j in members])), 1)))
        free[members] = False
        for i in set(np.concatenate([near[j] for j in members]).tolist()):
            counts[i] = count(i)
    return sorted(spots, key=lambda s: (-s.days, -s.rate, s))


def recent(spots, newest):
    """Spots with a plume in the last RECENT_DAYS before newest, the last day of the input."""
    first = (dt.date.fromisoformat(newest) - dt.timedelta(days=RECENT_DAYS)).isoformat()
    return [s for s in spots if s.last >= first]


def other_source(spot):
    """What makes the methane at a spot in OTHER_SOURCES, or None."""
    at = _vectors(spot.lat, spot.lon)
    for lat, lon, what in OTHER_SOURCES:
        if _km(at, _vectors(lat, lon)) <= SPOT_KM:
            return what
    return None
