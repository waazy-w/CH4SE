"""Find the coal mines and landfills whose point may be far from the site.

Climate TRACE takes its coal mines from Global Energy Monitor (GEM). GEM knows some points only
roughly and says so on its web pages, but not in its map file, and Climate TRACE does not say it
either. So we look for signs in the data: a point in the wrong region, a point that two mines
share, or a point far from the one in the mine register of the USA.

Climate TRACE takes its landfills from many lists. Two official ones name an area for each id: the
EPA a county of the USA, and the E-PRTR of Europe a country. So we look how far outside that area
the point is. For all other landfills nobody can look.

A site without a sign can still have a wrong point. The README says how often.
"""
import csv
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ElementTree
import zipfile
from typing import NamedTuple

import numpy as np

BORDER_KM = 5  # the borders are drawn coarsely, and a mine can lie across one
REGISTER_KM = 10  # a big mine is many km wide, and each list can pick another end of it
# No landfill in the USA is 15 to 60 km outside its county, and none in Europe 3 to 180 km outside
# its country. So any limit between 15 and 60 km finds the same ones.
LANDFILL_KM = 20
KM_PER_DEGREE = 111.195
# Borders go by another code for these two: Kosovo, and Svalbard, which belongs to Norway.
BORDER_CODES = {"XKX": "KOS", "SJM": "NOR"}
# An id of the E-PRTR starts with two letters for the country. They are not all ISO codes: Greece
# and the United Kingdom have two each. The overseas parts of France are FR, as on our map.
E_PRTR_COUNTRIES = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CH": "CHE", "CY": "CYP", "CZ": "CZE", "DE": "DEU",
    "DK": "DNK", "EE": "EST", "EL": "GRC", "ES": "ESP", "FI": "FIN", "FR": "FRA", "GB": "GBR",
    "GR": "GRC", "HU": "HUN", "IE": "IRL", "IS": "ISL", "IT": "ITA", "LT": "LTU", "LU": "LUX",
    "NL": "NLD", "PL": "POL", "PT": "PRT", "RO": "ROU", "SE": "SWE", "SI": "SVN", "UK": "GBR"}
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


def read_lmop(content):
    """{id: (state, county) of each} from the landfill list of the EPA, an Excel file."""
    space = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        texts = ["".join(part.text or "" for part in text.iter(f"{space}t"))
                 for text in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{space}si")]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet2.xml"))  # the first one only explains
    rows = []
    for row in sheet.iter(f"{space}row"):
        cells = {}
        for cell in row.iter(f"{space}c"):
            value = cell.findtext(f"{space}v")
            if value:
                column = cell.get("r").rstrip("0123456789")
                cells[column] = texts[int(value)] if cell.get("t") == "s" else value
        rows.append(cells)
    column = {name: letters for letters, name in rows[0].items()}
    landfills = {}
    for row in rows[1:]:
        # Two lists of the EPA, each with its own id. The long ids can not be mixed up with the others.
        for key in ("Landfill ID", "GHGRP ID"):
            if column[key] in row and column["County"] in row:
                landfills.setdefault(row[column[key]], set()).add(
                    (row[column["State"]], row[column["County"]]))
    return landfills


def read_counties(content):
    """{state: counties} from the map of the US Census Bureau."""
    space = "{http://www.opengis.net/kml/2.2}"
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        name, = (name for name in z.namelist() if name.endswith(".kml"))
        places = ElementTree.fromstring(z.read(name)).iter(f"{space}Placemark")
    states = {}
    for place in places:
        about = {value.get("name"): value.text for value in place.iter(f"{space}SimpleData")}
        rings = tuple(np.array([point.split(",")[:2] for point in ring.text.split()], float)
                      for ring in place.iter(f"{space}coordinates"))
        states.setdefault(about["STUSPS"], []).append(Region(
            frozenset("".join(_words(about[key])) for key in ("NAME", "NAMELSAD")), about["STUSPS"], rings))
    return states


def _km_outside(mine, region):
    """How far the point of a mine or a landfill is from a region. 0 if it is inside."""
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


def km_outside(landfills, borders, lmop, counties):
    """{landfill: how far outside its official area it is, or None if no list names one}."""
    return {landfill: min((_km_outside(landfill, area)
                           for area in _areas(landfill.official_id, borders, lmop, counties)), default=None)
            for landfill in landfills}


def _areas(official_id, borders, lmop, counties):
    """The county or the regions of the country that an official list names for this id."""
    register, _, key = official_id.partition(" ")
    found = []
    if register == "EPA":
        for state, county in lmop.get(key, ()):
            same = [area for area in counties.get(state, ()) if "".join(_words(county)) in area.names]
            if not same:
                raise ValueError(f"no borders for the county {county}, {state}")
            found += same
    elif register == "E-PRTR" and (country := re.match(r"([A-Z]{2})\.", key)):
        if country[1] not in E_PRTR_COUNTRIES:
            raise ValueError(f"unknown country in the id {official_id}")
        found = borders[E_PRTR_COUNTRIES[country[1]]]
    return found
