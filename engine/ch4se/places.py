"""Make the list of places worth checking for new leaks (engine/places.csv).

Another satellite, TROPOMI, sees big methane plumes but only knows to several km
where they start. An open map of oil and gas sites says which exact spots are near.
"""
import argparse
import csv
import datetime as dt
import io
import math
import re
import sys
import time as clock
import unicodedata
from pathlib import Path
from typing import NamedTuple

import numpy as np
import requests

SPOT_KM = 12  # about two TROPOMI pixels (5.5 x 7 km), as positions are good to several km
MIN_DAYS = 6  # fewer days can be chance: two years of plumes, seen on most clear days if constant
RECENT_DAYS = 183  # half a year: long enough to outlast a cloudy season
SEARCH_KM = 12  # same reason as SPOT_KM
HALF_SIDE_KM = 1  # a check scans the 2 km square around a place
PER_SPOT = 3  # so that one big field cannot fill the list
MAX_PLACES = 60  # the longest the list can get

PLUMES_PAGE = "https://www.sron.nl/en/pillars/science/earth/methane/methane-plume-maps/"
SITES = "https://zenodo.org/records/24505991/files/OGIM_v3.1.gpkg"  # 3.8 GB, read in parts
# Layer of the site map: what we call it, best first. Wells and well sites are left out:
# millions of them, too slow to read from far away. Refineries and terminals are left out
# because most near a spot stand in a city, where landfills make the methane.
KINDS = {
    "Natural_Gas_Compressor_Stations": "compressor station",
    "Gathering_and_Processing": "processing plant",
    "Natural_Gas_Flaring_Detections": "gas flare",
}
NOT_RUNNING = {"ABANDONED", "INACTIVE", "PERMITTING", "UNDER CONSTRUCTION"}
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
OUT = Path(__file__).resolve().parents[1] / "places.csv"
COLUMNS = ("id", "name", "lat", "lon", "kind", "distance_km", "plume_days", "last_plume",
           "median_rate_t_h", "ogim_id")
USER_AGENT = "ch4se"
TIMEOUT = 30  # seconds per request
TRIES = 3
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


class Site(NamedTuple):
    ogim_id: int
    kind: str
    name: str
    lat: float
    lon: float


class Place(NamedTuple):
    site: Site
    spot: Spot
    distance_km: float


def _position(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):  # also false for NaN
        raise ValueError(f"position is out of range: {lat}, {lon}")
    return lat, lon


def _number(text):
    """A number in a weekly file. float() alone also takes 2_1, as 21."""
    if not re.fullmatch(r"[\d.eE+-]+", text.strip(), re.ASCII):
        raise ValueError(f"not a plain number: {text}")
    return float(text)


def _week_rows(text):
    """Rows of one weekly CSV file. A file with damage that can hide rows is an error."""
    rows = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    try:
        header = rows.fieldnames or ()
        missing = {"date", "time_UTC", "lat", "lon", "source_rate_t/h"} - set(header)
        if missing:
            raise ValueError(f"not a weekly plume file, no column {', '.join(sorted(missing))}")
        rows = list(rows)
    except csv.Error as e:
        raise ValueError(f"damaged plume file, {e}") from e
    if '"' in text:  # the real files have none, and a stray one swallows the rows after it
        raise ValueError("damaged plume file, it has a quote mark")
    if "\0" in text:
        raise ValueError("damaged plume file, it has empty (NUL) bytes")
    if not text.endswith("\n"):
        raise ValueError("plume file is cut off, its last line has no end")
    # A lost line break gives a row with too many values, or a header that goes on with a number.
    if any(None in row for row in rows):  # one comma too many does this too
        raise ValueError("damaged plume file, it has a row with more values than columns")
    if any(name[:1].isdigit() for name in header):
        raise ValueError("damaged plume file, it has two rows in one line")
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
                if None in row.values():  # fewer values than columns, so the last one can be cut
                    raise ValueError
                if not re.fullmatch(r"\d{8}", row["date"], re.ASCII):
                    raise ValueError
                day = dt.datetime.strptime(row["date"], "%Y%m%d").date().isoformat()
                time = (row["time_UTC"] or "").strip()
                # The real files always have it, and a wrong one would count as another plume.
                if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d", time, re.ASCII):
                    raise ValueError
                lat, lon = _position(_number(row["lat"]), _number(row["lon"]))
                rate = _number(row["source_rate_t/h"])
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


def _offsets(lat, lon, at):
    """Steps in km to the east, north and up from one point to others, good near that point."""
    a, o = math.radians(lat), math.radians(lon)
    east = np.array([-math.sin(o), math.cos(o), 0])
    north = np.array([-math.sin(a) * math.cos(o), -math.sin(a) * math.sin(o), math.cos(a)])
    up = np.array([math.cos(a) * math.cos(o), math.cos(a) * math.sin(o), math.sin(a)])
    return tuple(np.round((at * axis).sum(axis=-1) * EARTH_KM, 3) for axis in (east, north, up))


def _same_square(lat, lon, at):
    east, north, up = _offsets(lat, lon, at)
    # up > 0 leaves out the far side of the Earth.
    return (abs(east) <= HALF_SIDE_KM) & (abs(north) <= HALF_SIDE_KM) & (up > 0)


def sites_near(spot, sites):
    """(site, distance) for sites within SEARCH_KM, best first.

    Best is the kind that comes first in KINDS, then most sites in the same 2 km square,
    then nearest.
    """
    sites = sorted(set(sites))
    if not sites:
        return []
    at = _vectors([s.lat for s in sites], [s.lon for s in sites])
    km = _km(at, _vectors(spot.lat, spot.lon))
    order, kinds = [], list(KINDS.values())
    for i in np.flatnonzero(km <= SEARCH_KM):
        crowd = int(_same_square(sites[i].lat, sites[i].lon, at).sum())
        order.append((kinds.index(sites[i].kind), -crowd, float(km[i]), sites[i]))
    return [(site, distance) for _, _, distance, site in sorted(order)]


def _covered(site, places):
    """Whether a site is in the 2 km square of one of the places."""
    at = _vectors(site.lat, site.lon)
    return any(_same_square(p.site.lat, p.site.lon, at) for p in places)


def choose_places(spots, sites_of, per_spot=PER_SPOT, limit=MAX_PLACES):
    """Places to check, best first. Returns (places, number that did not fit the limit).

    sites_of maps a spot to its sites. Every spot gets its best place before any spot
    gets a second one. A site in the 2 km square of a listed place is left out, because
    checking that place looks at it too.
    """
    ranked = sorted(set(spots), key=lambda s: (-s.days, -s.rate, s))
    waiting = {spot: sites_near(spot, sites_of.get(spot, ())) for spot in ranked}
    places = []
    for _ in range(per_spot):
        for spot in ranked:
            while waiting[spot]:
                site, distance = waiting[spot].pop(0)
                if not _covered(site, places):
                    places.append(Place(site, spot, distance))
                    break
    return places[:limit], len(places[limit:])


def _slug(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def _title(text):
    words = " ".join(text.split()).title()
    words = re.sub(r" (Of|And|The)\b", lambda m: m.group().lower(), words)
    return re.sub(r"\(\w{2,3}\)", lambda m: m.group().upper(), words)  # (UGS), gas storage


def make_site(ogim_id, kind, name, country, status, lat, lon):
    """A Site from one row of the site map, or None if it is not running or has no position or id."""
    if status in NOT_RUNNING:
        return None
    try:
        ogim_id, (lat, lon) = int(ogim_id), _position(lat, lon)
    except (OverflowError, TypeError, ValueError):  # an endless number is an OverflowError
        return None
    missing = (None, "", "N/A")
    # A spreadsheet would run a name that starts with one of these signs as a formula.
    name = "" if name in missing else _title(name).lstrip("=+-@ ")
    country = "unknown country" if country in missing else _title(country)
    return Site(ogim_id, kind, f"{name or f'Unnamed {kind}'}, {country}",
                round(lat, 5), round(lon, 5))


def read_sites(source=SITES):
    """All sites of the wanted kinds from the site map, a URL or a file. Needs pyogrio."""
    try:
        import pyogrio
    except ImportError:
        raise RuntimeError("the site map needs: pip install -r requirements-places.txt") from None
    pyogrio.set_gdal_config_options({
        "GDAL_HTTP_USERAGENT": USER_AGENT,
        "GDAL_HTTP_MAX_RETRY": 6,
        "GDAL_HTTP_RETRY_DELAY": 10,
        # Not 404: GDAL also asks for side files that do not exist.
        "GDAL_HTTP_RETRY_CODES": "403,429,500,502,503,504",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        # Big parts, kept in memory: Zenodo allows few requests a minute.
        "CPL_VSIL_CURL_CHUNK_SIZE": 2**20,
        "CPL_VSIL_CURL_CACHE_SIZE": 400 * 2**20,
    })
    if str(source).startswith("https://"):
        source = f"/vsicurl/{source}"
    wanted = ["OGIM_ID", "FAC_NAME", "COUNTRY", "OGIM_STATUS", "LATITUDE", "LONGITUDE"]
    sites = []
    for layer, kind in KINDS.items():
        print(f"reading {layer}", file=sys.stderr)
        try:
            meta, _, _, values = pyogrio.raw.read(source, layer=layer, columns=wanted,
                                                  read_geometry=False)
        except RuntimeError as e:  # all pyogrio errors are this kind
            raise RuntimeError(f"could not read all of {layer}, try again later: {e}") from e
        rows = dict(zip(meta["fields"], values))
        missing = [w for w in wanted if w not in rows]
        if missing:
            raise RuntimeError(f"{layer} in the site map has no column {', '.join(missing)}")
        before = len(sites)
        for ogim_id, name, country, status, lat, lon in zip(*(rows[w] for w in wanted)):
            site = make_site(ogim_id, kind, name, country, status, lat, lon)
            if site:
                sites.append(site)
        if len(sites) == before:
            raise RuntimeError(f"{layer} in the site map has no usable sites")
    return sites


def places_csv(places):
    """The list as CSV text."""
    text = io.StringIO()
    rows = csv.writer(text, lineterminator="\n")
    rows.writerow(COLUMNS)
    for site, spot, distance in places:
        country = site.name.rpartition(", ")[2]
        rows.writerow([f"{_slug(country)}-{site.ogim_id}", site.name, f"{site.lat:.5f}",
                       f"{site.lon:.5f}", site.kind, f"{distance:.1f}", spot.days, spot.last,
                       f"{spot.rate:.1f}", site.ogim_id])
    return text.getvalue()


def other_source(spot):
    """What makes the methane at a spot in OTHER_SOURCES, or None."""
    at = _vectors(spot.lat, spot.lon)
    for lat, lon, what in OTHER_SOURCES:
        if _km(at, _vectors(lat, lon)) <= SPOT_KM:
            return what
    return None


def _get(url):
    for attempt in range(1, TRIES + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            content, length = r.content, r.headers.get("Content-Length", "")
            # Older versions of requests accept a short answer. tell() counts the bytes as sent,
            # like Content-Length, so before unpacking. It does not count chunked answers.
            if length.isdecimal() and "Transfer-Encoding" not in r.headers \
                    and r.raw.tell() != int(length):
                raise requests.ConnectionError(f"{url}: got {r.raw.tell()} of {length} bytes")
            return content
        except requests.RequestException as e:
            if attempt == TRIES:
                raise RuntimeError(f"download failed: {e}") from e
            clock.sleep(attempt)


def download_plumes(folder):
    """Save the weekly plume files that are not in the folder yet."""
    page = _get(PLUMES_PAGE).decode("utf-8", "replace")
    links = sorted(set(re.findall(
        r'href="(https://www\.sron\.nl/[\w./-]*/(?i:sron_weekly_methane_plumes)_[\w.-]+\.csv)"', page)))
    if not links:
        raise RuntimeError(f"no weekly plume files found on {PLUMES_PAGE}")
    folder.mkdir(parents=True, exist_ok=True)
    for link in links:
        path = folder / link.rpartition("/")[2]
        if not path.exists():
            content = _get(link)
            check_week(path.name, content)
            _write(path, content)


def _write(path, content):
    """Replace a file in one step. If that fails, the old one is still there and nothing new."""
    part = path.with_name(path.name + ".tmp")
    try:
        part.write_bytes(content)
        part.replace(path)
    except BaseException:  # Ctrl-C too
        part.unlink(missing_ok=True)
        raise


def _read_week(path):
    try:
        return check_week(path.name, path.read_bytes())
    except ValueError as e:  # --download skips files that are there, so a bad one has to go first
        raise ValueError(f"{e}. Delete this file and run again with --download") from e


def _show(title, lines):
    print(f"{len(lines)} {title}" + (":" if lines else ""))
    for line in lines:
        print("  " + line)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ch4se.places", description=__doc__)
    parser.add_argument("--plumes", required=True, type=Path, help="folder with weekly plume files")
    parser.add_argument("--download", action="store_true", help="first add the missing weekly files")
    parser.add_argument("--sites", default=SITES, help="site map, a file or URL (default: Zenodo)")
    parser.add_argument("--out", default=OUT, type=Path, help="default: engine/places.csv")
    args = parser.parse_args(argv)
    try:
        if args.download:
            download_plumes(args.plumes)
        files = sorted(args.plumes.glob("*.csv"))
        plumes, damaged = read_plumes(_read_week(f) for f in files)
        if not plumes:
            raise ValueError(f"no plumes in {args.plumes}, try --download")
        newest = max(p.day for p in plumes)
        print(f"{len(files)} files, {len(plumes)} plumes up to {newest}, {damaged} damaged rows")
        every = find_spots(plumes)
        spots = recent(every, newest)
        print(f"{len(every)} spots with plumes on {MIN_DAYS} or more days, {len(spots)} still active")
        others = {s: other_source(s) for s in spots}
        sites = read_sites(args.sites)
        sites_of = {s: sites for s in spots if not others[s]}
        places, cut = choose_places(sites_of, sites_of, limit=MAX_PLACES)
        _show("spots skipped, known to be something else",
              [f"{s.lat:.3f}, {s.lon:.3f}: {s.days} days, {what}" for s, what in others.items() if what])
        listed = {p.spot for p in places}
        near = {s: sites_near(s, sites) for s in sites_of if s not in listed}
        no_room = [s for s in near if not all(_covered(site, places) for site, _ in near[s])]
        for why, skipped in (
            (f"no oil or gas site within {SEARCH_KM} km", [s for s in near if not near[s]]),
            ("places of other spots cover all their sites",
             [s for s in near if near[s] and s not in no_room]),
            (f"their places did not fit the limit of {MAX_PLACES}", no_room),
        ):
            _show(f"spots skipped, {why}",
                  [f"{s.lat:.3f}, {s.lon:.3f}: {s.days} days" for s in skipped])
        if not places:
            raise ValueError("no places found, nothing saved")
        _write(args.out, places_csv(places).encode("utf-8"))
    except (RuntimeError, ValueError, OSError) as e:
        sys.exit("error: " + " ".join(str(e).split()))
    print(f"{len(places)} places at {len(listed)} spots saved, "
          f"{cut} more did not fit the limit of {MAX_PLACES}")


if __name__ == "__main__":
    main()
