"""Find the coal mines whose point may be far from the mine.

Climate TRACE takes its coal mines from Global Energy Monitor (GEM). GEM knows some points only
roughly and says so on its web pages, but not in its map file, and Climate TRACE does not say it
either. So we look for signs in the data: a point in the wrong region, a point that two mines
share, or a point far from the one in the mine register of the USA.

A mine without a sign can still have a wrong point. The README says how often.
"""
import csv
import io
import json
import re
import unicodedata
import zipfile
from typing import NamedTuple

import numpy as np

BORDER_KM = 5  # the borders are drawn coarsely, and a mine can lie across one
REGISTER_KM = 10  # a big mine is many km wide, and each list can pick another end of it
KM_PER_DEGREE = 111.195
# Borders go by another code for these two: Kosovo, and Svalbard, which belongs to Norway.
BORDER_CODES = {"XKX": "KOS", "SJM": "NOR"}
# What signs() finds, and what it means.
SIGNS = {
    "shared": "at the same point as another mine",
    "register": f"over {REGISTER_KM} km from their place in the mine register of the USA",
    "region": "outside the region they should be in",
    "gone": "at a point that Global Energy Monitor does not have any more",
}
# Words that one list has in a name and another one leaves out.
REGION_WORDS = {"of", "the", "republic", "autonomous", "province", "state", "region", "oblast",
                "krai", "aimag", "voivodeship"}
MINE_WORDS = {"coal", "mine", "mines", "the", "no", "number", "inc", "llc"}
COMPANY_WORDS = {"the", "co", "company", "corp", "corporation", "inc", "llc", "lp", "ltd"}


class Region(NamedTuple):
    names: frozenset
    state: str  # the two letters of a state of the USA
    rings: tuple  # its borders and the borders of its holes, each an array of lon, lat


class Mine(NamedTuple):
    """A mine in the map file of GEM."""
    name: str
    region: str
    owners: frozenset


def _words(text):
    text = unicodedata.normalize("NFKD", text.casefold().replace("'", ""))
    return re.findall(r"[^\W\d_]+|\d+", "".join(c for c in text if not unicodedata.combining(c)))


def _region_name(text):
    return "".join(w for w in _words(text) if w not in REGION_WORDS)


def _mine_name(text):
    text = re.sub(r"\([A-Z]{2}\)", "", text)  # GEM adds the state to some: "#1 Mine (KY)"
    return " ".join(w for w in _words(text) if w not in MINE_WORDS)


def _company_name(text):
    return " ".join(w for w in _words(text) if w not in COMPANY_WORDS)


def _point(lat, lon):
    """As many digits as our list has, 11 m."""
    return round(float(lat), 4), round(float(lon), 4)


def read_gem(content):
    """{point: mines} from the map file of GEM."""
    points = {}
    for mine in json.loads(content)["features"]:
        mine = mine["properties"]
        # Each owner has its share behind it: "Ramaco Resources [50.0%]; Other Co [50.0%]".
        owners = re.sub(r"\[[^]]*\]", "", mine["owner"] or "").split(";")
        points.setdefault(_point(mine["Latitude"], mine["Longitude"]), set()).add(
            Mine(mine["name"], mine["subnational"] or "",
                 frozenset(_company_name(owner) for owner in owners) - {""}))
    return points


def read_borders(content):
    """{country: regions} from the map of Natural Earth."""
    countries = {}
    for region in json.loads(content)["features"]:
        about, shape = region["properties"], region["geometry"]
        names = [about[key] for key in ("name", "name_alt", "name_local", "name_en", "gn_name",
                                        "gns_name", "woe_name", "abbrev", "region", "geonunit")]
        parts = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        countries.setdefault(about["adm0_a3"], []).append(Region(
            frozenset(_region_name(n) for name in names if name for n in name.split("|")) - {""},
            about["postal"] or "", tuple(np.array(ring)[:, :2] for part in parts for ring in part)))
    return countries


def read_register(content):
    """{(state, name): (lat, lon, operator) of each} of the coal mines in the register of the USA."""
    mines = {}
    with zipfile.ZipFile(io.BytesIO(content)) as z, z.open("Mines.txt") as packed:
        for row in csv.DictReader(io.TextIOWrapper(packed, "latin-1", newline=""), delimiter="|"):
            if row["COAL_METAL_IND"] == "C" and row["LATITUDE"] and row["LONGITUDE"]:
                # Some have lost the minus sign, but all of the USA is west.
                mines.setdefault((row["STATE"], _mine_name(row["CURRENT_MINE_NAME"])), set()).add(
                    (float(row["LATITUDE"]), -abs(float(row["LONGITUDE"])),
                     _company_name(row["CURRENT_OPERATOR_NAME"])))
    return mines


def _km_outside(mine, region):
    """How far the point of a mine is from a region. 0 if it is inside."""
    inside, nearest = False, np.inf
    east = np.cos(np.radians(mine.lat))
    for ring in region.rings:
        x, y = (ring - (mine.lon, mine.lat)).T
        x = x * east
        x1, y1, x2, y2 = x[:-1], y[:-1], x[1:], y[1:]
        # A line from the point to the east crosses the border an odd number of times if inside.
        up = (y1 > 0) != (y2 > 0)
        inside ^= bool(np.sum((x1[up] * y2[up] - x2[up] * y1[up]) / (y2[up] - y1[up]) > 0) % 2)
        dx, dy = x2 - x1, y2 - y1
        length = dx**2 + dy**2
        along = np.clip(-(x1 * dx + y1 * dy) / np.where(length > 0, length, 1), 0, 1)
        nearest = min(nearest, np.hypot(x1 + along * dx, y1 + along * dy).min())
    return 0.0 if inside else float(nearest) * KM_PER_DEGREE


def _km(mine, lat, lon):
    """Good enough for short distances, and for telling them from long ones."""
    east = np.cos(np.radians((mine.lat + lat) / 2))
    return KM_PER_DEGREE * np.hypot(lat - mine.lat, (lon - mine.lon) * east)


def signs(mines, gem, borders, register):
    """{mine: what speaks against its point}, some of SIGNS or nothing. Each mine is a Source."""
    ours = {}
    for mine in mines:
        ours.setdefault(_point(mine.lat, mine.lon), set()).add(mine)
    return {mine: _signs(mine, ours, gem, borders, register) for mine in mines}


def _signs(mine, ours, gem, borders, register):
    found = set()
    point = _point(mine.lat, mine.lon)
    here = gem.get(point, set())
    if not here:
        found.add("gone")
    # The lists are not equally old. Each is looked at alone, as a mine can have a new name.
    if any(len({_mine_name(other.name) for other in there}) > 1 for there in (here, ours[point])):
        found.add("shared")
    same = {other for other in here if _mine_name(other.name) == _mine_name(mine.name)} or here
    country = borders.get(BORDER_CODES.get(mine.country, mine.country))
    if not country:
        raise ValueError(f"no borders for the country {mine.country}")
    wanted = {_region_name(other.region) for other in same}
    regions = [region for region in country if region.names & wanted]
    # If the map has no such region we can still look at the whole country.
    if all(_km_outside(mine, region) > BORDER_KM for region in regions or country):
        found.add("region")
    # Other countries have regions with the same two letters: SC is in Brazil too.
    places = {place for region in regions if mine.country == "USA"
              for place in register.get((region.state, _mine_name(mine.name)), ())}
    # Hundreds of mines are called No. 1, and the nearest one is often of another company. But the
    # lists do not always name the same one, so a mine of another operator is better than none.
    owners = frozenset().union(*(other.owners for other in same))
    places = {place for place in places if place[2] in owners} or places
    if places and min(_km(mine, lat, lon) for lat, lon, _ in places) > REGISTER_KM:
        found.add("register")
    return found
