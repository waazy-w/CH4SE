"""Write data/finds.json: the possible leaks that the search of the whole Earth found.

make() joins what the search saw with the source, the size class, the effect and the
fix-first order. save() writes that for the website and read() reads it back. All three
refuse damaged or contradicting data with a ValueError that names the find and the field.

A find is a possible leak until a person has looked. Only a person sets checked_by_person
to true, by hand in the file.
"""
import datetime as dt
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, fields
from numbers import Integral
from pathlib import Path

from ch4se import categories, effect, places
from ch4se.past_leaks import TwiceError, no_twice
from ch4se.watch import day, days_between, is_number

VERSION = 1
NEW = ".new"  # the end of the name of a new picture, until save() puts it in its place
SIZES = "tonnes_low", "tonnes_per_hour", "tonnes_high"
KEYS = ("id", "name", "lat", "lon", "radius_km", "days", "days_with_view", "extra_ppb",
        "tonnes_per_hour", "tonnes_low", "tonnes_high", "size_note", "size_class", "pattern",
        "source", "effect", "effect_note", "tonnes_per_day", "fix_first", "listed_by",
        "listed_words", "doubts", "picture", "close_up", "checked_by_person")
WHY_LOWER = {"landfill": "On our lists only landfills are near it.",
             categories.UNKNOWN: "No site on our lists is near it.",
             categories.SEVERAL: "Several types of site are near it, a landfill too."}
LOWER = ("So the methane is counted as landfill gas, with the lower warming figures. From oil, "
         "gas or coal it would warm more.")


@dataclass(frozen=True, kw_only=True)
class Searched:
    """The searched period. Every day in this module is text like 2026-12-30."""
    first_day: str
    last_day: str
    updated: str


@dataclass(frozen=True, kw_only=True)
class CheckedList:
    """A list of known leaks that the finds were compared with, and the days it covers."""
    name: str
    first_day: str
    last_day: str
    read_on: str


@dataclass(frozen=True, kw_only=True)
class Place:
    """One place where the search saw methane. make() checks it."""
    lat: float  # make() rounds the position to 0.01 degree, about 1 km
    lon: float
    radius_km: float  # how far away the gas can come from
    days: list  # the days it was seen, oldest first
    days_with_view: int  # all clear days, the seen days too
    extra_ppb: float
    tonnes_low: float | None  # all three sizes or none
    tonnes_per_hour: float | None
    tonnes_high: float | None
    size_note: str | None  # without a size it says why
    doubts: list  # texts: why it could be something else
    listed_by: list  # names of the checked lists that have it
    picture: str | None  # such as images/finds/38.50n-54.20e.png, see save()
    name: str | None = None  # None: the position is the name
    close_up: str | None = None  # the id in leaks.json after a close-up check


LOOKED_AT = [field.name for field in fields(Place) if field.name != "close_up"]


@contextmanager
def _about(what):
    """Every error inside becomes a ValueError that starts with what it is about."""
    try:
        yield
    except (AttributeError, LookupError, OverflowError, TypeError, ValueError) as e:
        raise ValueError(f"{what}: {e}") from e


def _point(lat, lon):
    """Rounded, and the same for every way to write a point: no -0.0, no -180, and a pole is
    at 0 east.
    """
    lat, lon = places._position(categories._number(lat, "lat"), categories._number(lon, "lon"))
    lat, lon = round(lat, 2) + 0.0, round(lon, 2) + 0.0
    return lat, 0.0 if abs(lat) == 90 else 180.0 if lon == -180 else lon


def _point_name(lat, lon):
    return f"{abs(lat):.2f} {'NS'[lat < 0]}, {abs(lon):.2f} {'EW'[lon < 0]}"


def find_id(lat, lon):
    """Such as 38.50n-54.20e."""
    return _point_name(*_point(lat, lon)).lower().replace(", ", "-").replace(" ", "")


def make(places_seen, searched, lists, known):
    """The whole document for save(). known is a categories.Known.

    The same input in another order gives the same document.
    """
    document = {"version": VERSION, "searched": _plain(searched, Searched),
                "lists_checked": [_plain(checked, CheckedList)
                                  for checked in categories._list(lists, "lists")]}
    with _about("lists_checked"):
        document["lists_checked"].sort(key=lambda checked: checked["name"])
    _check_head(document)
    finds = {}
    for place in categories._list(places_seen, "places"):
        at = [effect._show(getattr(place, name, None)) for name in ("lat", "lon")]
        with _about(f"find at {', '.join(at)}"):
            find = _seen(place)
            _check_seen(find, document)
            if find["id"] in finds:
                raise ValueError(f"id {find['id']} is there twice")
            find["source"] = _source(find, known)
            finds[find["id"]] = find | _worked_out(find, document["lists_checked"])
    document["finds"] = [{key: (finds[id] | {"fix_first": number})[key] for key in KEYS}
                         for number, id in enumerate(_order(finds.values()), 1)]
    _check(document)
    return document


def _plain(given, kind):
    if not isinstance(given, kind):
        raise ValueError(f"this must be a {kind.__name__}: {effect._show(given)}")
    return dict(vars(given))


def _seen(place):
    """The fields of a find that come from the search."""
    find = _plain(place, Place)
    for name in ("days", "doubts", "listed_by"):
        find[name] = list(categories._list(find[name], name))
    for name in ("doubts", "listed_by"):
        with _about(name):
            find[name].sort()
    for name in ("radius_km", "days_with_view", "extra_ppb", *SIZES):
        if find[name] is not None:
            number = categories._number(find[name], name)
            find[name] = int(find[name]) if isinstance(find[name], Integral) else number
    lat, lon = _point(find["lat"], find["lon"])
    name = _point_name(lat, lon) if find["name"] is None else find["name"]
    return find | {"id": find_id(lat, lon), "name": name, "lat": lat, "lon": lon,
                   "checked_by_person": False}


def _source(find, known):
    found = categories.source_type(
        categories.nearby(find["lat"], find["lon"], known, find["radius_km"]))
    # Only "site" is the real place. Any other position has no distance to show or to sort by.
    sites = sorted(found.sites, key=lambda s: (s.position != "site",
                                               s.distance_km if s.position == "site" else 0,
                                               s.kind, s.name, s.position))
    return {"type": found.type, "words": _clean(found.words), "sites": [
        {"kind": s.kind, "name": _clean(s.name),
         "distance_km": _whole_km(s.distance_km, find["radius_km"]) if s.position == "site"
         else None,
         "position": s.position} for s in sites]}


def _whole_km(km, radius_km):
    """As in the words of categories.py. 0 is "less than 1 km away"."""
    return 0 if km < 1 else min(round(km), int(radius_km))


def _clean(text):
    """A few names on the outside lists hold broken letters."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def _types(source):
    return {categories.TYPE_OF[site["kind"]] for site in source["sites"]}


def _worked_out(find, lists):
    """The fields that follow from the others."""
    low, middle, high = (find[size] for size in SIZES)
    seen, looked = len(find["days"]), find["days_with_view"]
    types = _types(find["source"])
    fossil = bool(types) and "landfill" not in types
    with _about(", ".join(SIZES)):
        does = effect.leak_effect(low, middle, high, fossil=fossil, days_seen=seen,
                                  days_with_view=looked, size_note=find["size_note"])
    per_day = categories.tonnes_per_day(middle, seen, looked)
    if per_day is not None:
        per_day = effect.round_for_people(effect.Range(per_day, per_day, per_day)).middle
    return {"size_class": categories.size_class(low, middle, high),
            "pattern": categories.pattern(seen, looked),
            "effect": effect.to_dict(does, rounded=True),
            "effect_note": None if fossil or middle is None
            else f"{WHY_LOWER[find['source']['type']]} {LOWER}",
            "tonnes_per_day": per_day,
            "listed_words": _listed_words(find["days"], find["listed_by"], lists)}


def _listed_words(days, listed_by, lists):
    on, off, open_ = [], [], []
    for checked in lists:
        early, late = checked["last_day"] < days[-1], checked["first_day"] > days[0]
        words = (f"{checked['name']} (read on {checked['read_on']}"
                 + (f", begins on {checked['first_day']}" if late else "")
                 + (f", ends on {checked['last_day']}" if early else "") + ")")
        (on if checked["name"] in listed_by else open_ if early or late else off).append(words)
    parts = (("On these lists", on), ("Not on these lists we checked", off),
             ("No full answer from these lists, because they do not cover every day it was seen",
              open_))
    return (" ".join(f"{start}: {', '.join(names)}." for start, names in parts if names)
            or "Not compared with any list.")


def _order(finds):
    return [find.id for find, _ in categories.fix_first([
        categories.Find(f["id"], f["tonnes_per_hour"], len(f["days"]), f["days_with_view"])
        for f in finds])]


# The contract

def _is_text(value):
    return isinstance(value, str) and value.isprintable() and bool(value.strip())


def _is_day(value):
    try:
        return day(value) <= str(dt.datetime.now(dt.timezone.utc).date())
    except (TypeError, ValueError):
        return False


def _is_sorted(values, rule):
    return (isinstance(values, list) and all(map(rule, values))
            and values == sorted(set(values)))


def _period(document):
    return document["searched"]["first_day"], document["searched"]["last_day"]


# What the search gives: each field with its rule in words and in code. The sizes are missing,
# because effect.py checks them.
RULES = {
    "lat": ("from -90 to 90", lambda f, d: is_number(f["lat"], -90, 90)),
    "lon": ("from -180 to 180", lambda f, d: is_number(f["lon"], -180, 180)),
    "id": ("made from the position, and that with 2 digits",
           lambda f, d: (f["id"] == find_id(f["lat"], f["lon"])
                         and (f["lat"], f["lon"]) == _point(f["lat"], f["lon"]))),
    "name": ("plain text", lambda f, d: _is_text(f["name"])),
    "radius_km": ("above 0", lambda f, d: is_number(f["radius_km"]) and f["radius_km"] > 0),
    "days": ("days of the searched period, each once, oldest first",
             lambda f, d: (_is_sorted(f["days"], _is_day) and f["days"]
                           and _period(d)[0] <= f["days"][0]
                           and f["days"][-1] <= _period(d)[1])),
    "days_with_view": ("a whole number, from the days seen to the days of the searched period",
                       lambda f, d: (type(f["days_with_view"]) is int and len(f["days"])
                                     <= f["days_with_view"] <= days_between(*_period(d)) + 1)),
    "extra_ppb": ("above 0", lambda f, d: is_number(f["extra_ppb"]) and f["extra_ppb"] > 0),
    "size_note": ("plain text, or null if there is a size",
                  lambda f, d: (_is_text(f["size_note"]) or f["size_note"] is None
                                and any(f[size] is not None for size in SIZES))),
    "listed_by": ("names of checked lists, each once, sorted",
                  lambda f, d: _is_sorted(f["listed_by"], lambda name: name in [
                      checked["name"] for checked in d["lists_checked"]])),
    "doubts": ("plain texts, each once, sorted", lambda f, d: _is_sorted(f["doubts"], _is_text)),
    "picture": ("a small-letter .png name in images/finds/, or null",
                lambda f, d: f["picture"] is None or _is_text(f["picture"]) and re.fullmatch(
                    r"images/finds/[a-z0-9.-]+\.png", f["picture"])),
    "close_up": ("an id, or null", lambda f, d: f["close_up"] is None or _is_text(f["close_up"])),
    "checked_by_person": ("true or false", lambda f, d: type(f["checked_by_person"]) is bool),
}


def _check(document, saved=False):
    """Whether a document keeps to the contract of finds.json, and all in it fits together.

    In a saved file the words only have to be there, because older code can have used others.
    """
    _check_keys(document, ("version", "searched", "lists_checked", "finds"))
    if type(document["version"]) is not int or document["version"] != VERSION:
        raise ValueError(f"version must be {VERSION}: {effect._show(document['version'])}")
    _check_head(document)
    finds = categories._list(document["finds"], "finds")
    pictures = set()
    for find in finds:
        with _about(f"find {effect._show(find.get('id') if isinstance(find, dict) else find)}"):
            _check_keys(find, KEYS)
            _check_seen(find, document)
            with _about("source"):
                _check_source(find["source"], find["radius_km"])
            for field, value in _worked_out(find, document["lists_checked"]).items():
                if (_no_words(find[field]) != _no_words(value)
                        or not saved and find[field] != value):
                    raise ValueError(f"{field} does not fit the other fields, or the code has "
                                     "changed since it was made")
            if find["picture"] in pictures:
                raise ValueError("picture belongs to another find too")
            pictures |= {find["picture"]} - {None}
    for number, (find, id) in enumerate(zip(finds, _order(finds)), 1):
        if find["id"] != id or type(find["fix_first"]) is not int or find["fix_first"] != number:
            raise ValueError(f"find {id}: fix_first must be {number}, and the finds in this order")


def _check_keys(value, keys):
    if not isinstance(value, dict):
        raise ValueError(f"this must have fields: {effect._show(value)}")
    if wrong := value.keys() ^ set(keys):
        raise ValueError(f"missing or unknown fields: {', '.join(sorted(wrong))}")


def _check_head(document):
    with _about("searched"):
        _check_days(document["searched"], ("first_day", "last_day", "updated"))
    with _about("lists_checked"):
        lists = categories._list(document["lists_checked"], "this")
        for checked in lists:
            name = checked.get("name") if isinstance(checked, dict) else checked
            with _about(f"list {effect._show(name)}"):
                _check_days(checked, ("first_day", "last_day", "read_on"), "name")
                if not _is_text(name):
                    raise ValueError("name must be plain text")
        if not _is_sorted([checked["name"] for checked in lists], _is_text):
            raise ValueError("each name must be there once, sorted")


def _check_days(value, names, *others):
    _check_keys(value, (*names, *others))
    for name in names:
        if not _is_day(value[name]):
            raise ValueError(f"{name} must be a day like 2026-12-30, and not in the future: "
                             f"{effect._show(value[name])}")
    days = [value[name] for name in names]
    if days != sorted(days):
        raise ValueError(f"{', '.join(names)} must be in this order: {', '.join(days)}")


def _check_seen(find, document):
    for field, (words, rule) in RULES.items():
        with _about(field):
            if not rule(find, document):
                raise ValueError(f"must be {words}: {effect._show(find[field])}")


def _check_source(source, radius_km):
    _check_keys(source, ("type", "words", "sites"))
    if not _is_text(source["words"]):
        raise ValueError("words must be plain text")
    for site in categories._list(source["sites"], "sites"):
        _check_keys(site, ("kind", "name", "distance_km", "position"))
        if site["kind"] not in categories.TYPE_OF or not _is_text(site["name"]):
            raise ValueError(f"sites has an unknown kind or no name: {effect._show(site)}")
        km = site["distance_km"]
        if not _is_text(site["position"]) or not (
                type(km) is int and 0 <= km <= radius_km if site["position"] == "site"
                else km is None):
            raise ValueError(f"distance_km of {site['name']} must be whole km inside the radius, "
                             "and null if the position is not site")
    order = [(s["position"] != "site", s["distance_km"] or 0) for s in source["sites"]]
    if order != sorted(order):
        raise ValueError("sites must be nearest first, and those without a distance last")
    types = _types(source)
    expected = (categories.UNKNOWN if not types else categories.SEVERAL if len(types) > 1
                else types.pop())
    if source["type"] != expected:
        raise ValueError(f"type must be {expected}, as the sites: {effect._show(source['type'])}")


def _no_words(value):
    """The same value with "text" for every text, to compare all but the words."""
    if isinstance(value, dict):
        return {key: _no_words(inner) for key, inner in value.items()}
    if isinstance(value, bool):  # for Python true is 1
        return "true" if value else "false"
    return "text" if _is_text(value) else value


# The file

def read(path):
    """The document of a saved file, checked."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_twice)
        _check(document, saved=True)
    except TwiceError as e:
        raise ValueError(f'{path} is damaged, so it was left alone: "{e}" is there twice') from None
    except (RecursionError, ValueError) as e:
        raise ValueError(f"{path} is damaged, so it was left alone: {e}") from e
    return document


def save(document, path):
    """Write the document to path, data/finds.json, and give it back as it was saved.

    The search gives each new picture the name in the document with ".new" behind it. So the
    picture that the person saw is still there to compare, and the new one only moves in its
    place after the file is saved. A picture without a ".new" cannot be compared, so its find
    counts as not checked.
    """
    path = Path(path)
    _check(document)
    # A symlink that leads nowhere is not a first run, so read() gives the error.
    old = {f["id"]: f for f in read(path)["finds"]} if os.path.lexists(path) else {}
    finds, pictures = [], []
    for find in document["finds"]:
        same = find["picture"] is None
        if not same:
            picture = path.parent / find["picture"]
            new = picture.with_name(picture.name + NEW)
            if new.exists():
                pictures.append((new, picture))
                same = picture.exists() and picture.read_bytes() == new.read_bytes()
            elif not picture.exists():
                raise ValueError(f"find {find['id']}: picture is not there: {find['picture']}")
        finds.append(find | {"checked_by_person": same and _looked_at(find, old)})
    document = document | {"finds": finds}
    text = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())  # on the disk before the old file goes
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    for new, picture in pictures:
        new.replace(picture)
    return document


def _looked_at(find, old):
    """Whether a person checked this find before, and all but its picture is as it was."""
    before = old.get(find["id"])
    return (before is not None and before["checked_by_person"]
            and all(before[name] == find[name] for name in LOOKED_AT)
            and all(before["source"][name] == find["source"][name] for name in ("type", "sites")))
