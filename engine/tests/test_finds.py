import copy
import datetime as dt
import errno
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from ch4se import categories, effect, finds
from ch4se.finds import CheckedList, Place, Searched, find_id, make, read, save
from ch4se.places import Site
from ch4se.sources import Source

NAN, INF = float("nan"), float("inf")
TODAY = dt.datetime.now(dt.timezone.utc).date()
TOMORROW = str(TODAY + dt.timedelta(1))
SEARCHED = Searched(first_day="2026-11-30", last_day="2026-12-29", updated="2026-12-30")  # 30 days
LISTS = [CheckedList(name="Weekly plumes", first_day="2024-01-01", last_day="2026-12-29",
                     read_on="2026-12-30"),
         CheckedList(name="Alerts", first_day="2024-01-01", last_day="2026-12-29",
                     read_on="2026-12-31")]
# On the equator 0.01 degree is 1.11 km.
SITES = [Site(1, "gas flare", "Flare F", 0.0, 10.03), Site(2, "gas flare", "Flare G", 0.0, 10.005),
         Source(3, "landfill", "Dump D", "XXX", 0.0, 20.03),
         Source(4, "landfill", "Dump T", "XXX", 0.0, 20.01, "town"),
         Source(5, "coal mine", "Mine M", "XXX", 0.0, 30.05),
         Source(6, "landfill", "Dump E", "XXX", 0.0, 30.06)]
KNOWN = categories.Known(SITES)
GAS, DUMP, SEVERAL, NOTHING = (dict(lat=0.0, lon=lon) for lon in (10.0, 20.0, 30.0, 40.0))
NO_SIZE = dict(tonnes_low=None, tonnes_per_hour=None, tonnes_high=None, size_note="No wind data.")
PICTURE = "images/finds/0.00n-10.00e.png"


def place(**changes):
    return Place(**{**dict(
        lat=0.0, lon=10.0, radius_km=12, days=["2026-12-04", "2026-12-11"], days_with_view=14,
        extra_ppb=45, tonnes_low=10.0, tonnes_per_hour=20.0, tonnes_high=31.0, size_note=None,
        doubts=["Only 2 days.", "Near the coast."], listed_by=[], picture=None), **changes})


def made(*places_seen, searched=SEARCHED, lists=LISTS, known=KNOWN):
    return make(list(places_seen), searched, lists, known)


def find(**changes):
    return made(place(**changes))["finds"][0]


def draw(folder, content, picture=PICTURE, end=".new"):
    path = folder / (picture + end)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


# What a find holds

def test_a_find_has_every_field_of_the_contract():
    document = made(place(size_note="From 2 days."))
    found = document["finds"][0]
    assert list(document) == ["version", "searched", "lists_checked", "finds"]
    assert document["version"] == 1
    assert document["searched"] == {"first_day": "2026-11-30", "last_day": "2026-12-29",
                                    "updated": "2026-12-30"}
    assert document["lists_checked"][0] == {"name": "Alerts", "first_day": "2024-01-01",
                                            "last_day": "2026-12-29", "read_on": "2026-12-31"}
    assert found.pop("effect") == effect.to_dict(effect.leak_effect(
        10, 20, 31, fossil=True, days_seen=2, days_with_view=14, size_note="From 2 days."),
        rounded=True)
    assert found.pop("source") == {
        "type": "oil and gas",
        "words": categories.source_type(categories.nearby(0, 10, KNOWN, 12)).words,
        "sites": [{"kind": "gas flare", "name": "Flare G", "distance_km": 0, "position": "site"},
                  {"kind": "gas flare", "name": "Flare F", "distance_km": 3, "position": "site"}]}
    assert found == {
        "id": "0.00n-10.00e", "name": "0.00 N, 10.00 E", "lat": 0.0, "lon": 10.0, "radius_km": 12,
        "days": ["2026-12-04", "2026-12-11"], "days_with_view": 14, "extra_ppb": 45,
        "tonnes_per_hour": 20.0, "tonnes_low": 10.0, "tonnes_high": 31.0,
        "size_note": "From 2 days.",
        "size_class": "super-emitter size (0.1 t/h or more), maybe ultra-emitter size "
                      "(above 25 t/h)",
        "pattern": "seen on some clear days", "effect_note": None,
        "tonnes_per_day": 69.0,  # 20 x 24 x 2 / 14 = 68.57
        "fix_first": 1, "listed_by": [],
        "listed_words": "Not on these lists we checked: Alerts (read on 2026-12-31), "
                        "Weekly plumes (read on 2026-12-30).",
        "doubts": ["Near the coast.", "Only 2 days."], "picture": None, "close_up": None,
        "checked_by_person": False}


def test_what_the_search_knows_comes_through():
    found = find(name="Field X", picture=PICTURE, close_up="field-x")
    assert (found["name"], found["picture"], found["close_up"]) == ("Field X", PICTURE, "field-x")
    assert found["id"] == "0.00n-10.00e"


def test_without_a_size():
    found = find(**NO_SIZE)
    assert [found[field] for field in ("tonnes_low", "tonnes_per_hour", "tonnes_high",
                                       "size_class", "tonnes_per_day", "effect_note")] == [None] * 6
    assert found["size_note"] == "No wind data."
    assert found["effect"].pop("why") == "there is no size, so no effect: No wind data."
    assert found["effect"].pop("fossil") is True and not any(found["effect"].values())
    assert found["pattern"] == "seen on some clear days"
    assert find(**NO_SIZE, **NOTHING)["effect_note"] is None  # no figures to explain


def test_the_most_methane_first_and_without_a_size_last():
    document = made(place(**NO_SIZE, **NOTHING), place(**GAS),
                    place(**DUMP, days_with_view=7),  # twice the share of days
                    place(**SEVERAL, **NO_SIZE))
    assert [(f["id"], f["fix_first"], f["tonnes_per_day"]) for f in document["finds"]] == [
        ("0.00n-20.00e", 1, 140.0),  # 20 x 24 x 2 / 7 = 137.1
        ("0.00n-10.00e", 2, 69.0), ("0.00n-30.00e", 3, None), ("0.00n-40.00e", 4, None)]


@pytest.mark.parametrize("where, type_, fossil, note", [
    (GAS, "oil and gas", True, None),
    (DUMP, "landfill", False, "On our lists only landfills are near it. So the methane"),
    (SEVERAL, "several possible", False, "Several types of site are near it, a landfill too. So"),
    (NOTHING, "unknown", False, "No site on our lists is near it. So the methane is counted"),
    (dict(SEVERAL, radius_km=6), "coal mine", True, None)])
def test_a_landfill_or_nothing_near_it_gives_the_lower_figures(where, type_, fossil, note):
    found = find(**where)
    assert (found["source"]["type"], found["effect"]["fossil"]) == (type_, fossil)
    assert found["effect_note"] is None if note is None else found["effect_note"].startswith(note)
    # 20 t/h x 77.4 or x 74.7 (IPCC, 20 years) = 1548 or 1494 t of CO2 in an hour.
    hour = found["effect"]["if_it_keeps_leaking"]["hour"]
    assert hour["over_20_years"]["co2_tonnes"]["middle"] == 1500
    # Over a year, 100 years: 20 x 8760 x 28.1 or 25.3 = 4.92 or 4.43 million t.
    year = found["effect"]["if_it_keeps_leaking"]["year"]["over_100_years"]["co2_tonnes"]
    assert year["middle"] == (4.9e6 if fossil else 4.4e6)


def test_several_types_without_a_landfill_are_fossil():
    known = categories.Known(SITES + [Source(7, "coal mine", "Mine N", "XXX", 0.0, 10.01)])
    found = made(place(), known=known)["finds"][0]
    assert found["source"]["type"] == "several possible"
    assert found["effect"]["fossil"] and found["effect_note"] is None


# Places near it

def test_only_a_real_place_has_a_distance():
    sites = find(**DUMP)["source"]["sites"]
    assert sites == [
        {"kind": "landfill", "name": "Dump D", "distance_km": 3, "position": "site"},
        {"kind": "landfill", "name": "Dump T", "distance_km": None, "position": "town"}]


def test_a_new_position_value_passes_through_without_a_distance(monkeypatch):
    monkeypatch.setattr(categories, "_known", lambda *site: site)
    known = categories.Known(SITES + [
        Source(8, "landfill", "Dump Z", "XXX", 0.0, 20.0, "made up"),  # the nearest of all
        Source(9, "landfill", "Dump A", "XXX", 0.0, 20.09, "made up")])
    found = made(place(**DUMP), known=known)["finds"][0]
    assert [(s["name"], s["distance_km"], s["position"]) for s in found["source"]["sites"]] == [
        ("Dump D", 3, "site"), ("Dump A", None, "made up"), ("Dump T", None, "town"),
        ("Dump Z", None, "made up")]


@pytest.mark.parametrize("radius", [0.6, 1, 3.3, 3.4, 6.67, 6.7, 12])
def test_the_distances_are_those_in_the_words(radius):
    source = find(**SEVERAL if radius > 5 else GAS, radius_km=radius)["source"]
    in_words = re.findall(r"less than 1 km|\d+ km(?= away)", source["words"])
    shown = [f"{s['distance_km']} km" if s["distance_km"] else "less than 1 km"
             for s in source["sites"]]
    assert in_words and set(in_words) <= set(shown)
    assert all(s["distance_km"] <= radius for s in source["sites"])


def test_broken_letters_in_outside_names_are_cleaned():
    known = categories.Known(SITES + [Site(7, "gas flare", "Ca\xe3\x91Ad\n\u202e  on", 0, 40)])
    source = made(place(**NOTHING), known=known)["finds"][0]["source"]
    assert source["sites"][0]["name"] == "Ca\xe3 Ad on"
    assert "Ca\xe3 Ad on" in source["words"] and source["words"].isprintable()


# The lists

@pytest.mark.parametrize("dates, listed, words", [
    (("2024-01-01", "2026-12-11"), False, "Not on these lists we checked: L (read on 2026-12-30)."),
    (("2024-01-01", "2026-12-10"), False, "No full answer from these lists, because they do not "
     "cover every day it was seen: L (read on 2026-12-30, ends on 2026-12-10)."),
    (("2026-12-04", "2026-12-29"), False, "Not on these lists we checked: L (read on 2026-12-30)."),
    (("2026-12-05", "2026-12-29"), False, "No full answer from these lists, because they do not "
     "cover every day it was seen: L (read on 2026-12-30, begins on 2026-12-05)."),
    (("2024-01-01", "2026-12-29"), True, "On these lists: L (read on 2026-12-30)."),
    (("2024-01-01", "2026-12-10"), True, "On these lists: L (read on 2026-12-30, ends on "
     "2026-12-10).")])
def test_a_list_only_answers_for_its_own_days(dates, listed, words):
    checked = CheckedList(name="L", first_day=dates[0], last_day=dates[1], read_on="2026-12-30")
    document = made(place(listed_by=["L"] if listed else []), lists=[checked])
    assert document["finds"][0]["listed_words"] == words


def test_several_lists_and_none():
    old = CheckedList(name="Old", first_day="2024-01-01", last_day="2025-12-31",
                      read_on="2026-12-30")
    found = made(place(listed_by=["Alerts"]), lists=[*LISTS, old])["finds"][0]
    assert found["listed_by"] == ["Alerts"]
    assert found["listed_words"] == (
        "On these lists: Alerts (read on 2026-12-31). "
        "Not on these lists we checked: Weekly plumes (read on 2026-12-30). "
        "No full answer from these lists, because they do not cover every day it was seen: "
        "Old (read on 2026-12-30, ends on 2025-12-31).")
    assert made(place(), lists=[])["finds"][0]["listed_words"] == "Not compared with any list."


def test_no_words_say_too_much():
    document = made(*(place(**where, **size) for where, size in zip(
        (GAS, DUMP, SEVERAL, NOTHING), ({}, {}, {}, NO_SIZE))))
    text = json.dumps(document).lower()
    for words in ("nobody", "no one", "unknown leak", "guilty", "to blame", "certain", "proven",
                  "confirmed", "undiscovered"):
        assert words not in text
    assert text.count("not proof of who leaks") == 3  # with nothing near there is nobody to name


# Ids

@pytest.mark.parametrize("lat, lon, id, name", [
    (38.5, 54.2, "38.50n-54.20e", "38.50 N, 54.20 E"),
    (-7.7792, -39.9382, "7.78s-39.94w", "7.78 S, 39.94 W"),
    (-0.0, -0.0, "0.00n-0.00e", "0.00 N, 0.00 E"),
    (-0.004, -0.004, "0.00n-0.00e", "0.00 N, 0.00 E"),
    (5, -180, "5.00n-180.00e", "5.00 N, 180.00 E"),
    (5, 180, "5.00n-180.00e", "5.00 N, 180.00 E"),
    (5, -179.996, "5.00n-180.00e", "5.00 N, 180.00 E"),
    (5, -179.99, "5.00n-179.99w", "5.00 N, 179.99 W"),
    (90, 77, "90.00n-0.00e", "90.00 N, 0.00 E"),
    (-89.999, -12, "90.00s-0.00e", "90.00 S, 0.00 E")])
def test_one_point_has_one_id(lat, lon, id, name):
    found = find(lat=lat, lon=lon)
    assert (found["id"], found["name"]) == (find_id(lat, lon), name) == (id, name)
    assert "-0.0" not in json.dumps([found["lat"], found["lon"]])
    assert find_id(found["lat"], found["lon"]) == id


@pytest.mark.parametrize("one, two", [
    ((38.5, 54.2), (38.504, 54.196)), ((0.0, 7), (-0.0, 7)), ((5, 180), (5, -180))])
def test_two_finds_with_the_same_id(one, two):
    with pytest.raises(ValueError, match=r"^find at .*: id \S+ is there twice"):
        made(*(place(lat=lat, lon=lon) for lat, lon in (one, two)))


# The same file

def test_the_order_of_the_input_changes_nothing():
    places_seen = [place(**GAS, listed_by=["Alerts", "Weekly plumes"]), place(**DUMP),
                   place(**SEVERAL), place(**NOTHING, **NO_SIZE)]
    first = json.dumps(made(*places_seen))
    turned = [Place(**{**vars(p), "doubts": p.doubts[::-1], "listed_by": p.listed_by[::-1]})
              for p in reversed(places_seen)]
    assert json.dumps(made(*turned, lists=LISTS[::-1],
                           known=categories.Known(SITES[::-1]))) == first


def test_the_input_is_left_alone():
    given = place(**GAS, listed_by=["Weekly plumes", "Alerts"])
    before = copy.deepcopy(given)
    made(given)["finds"][0]["days"].append("x")
    assert given == before


def test_numbers_of_numpy_become_plain():
    plain = made(place())
    assert json.dumps(made(place(
        lat=np.float64(0), lon=np.float32(10), radius_km=np.int64(12), days_with_view=np.int16(14),
        extra_ppb=np.int32(45), tonnes_low=np.float64(10), tonnes_per_hour=np.float32(20),
        tonnes_high=np.float64(31)))) == json.dumps(plain)


def test_nothing_found(tmp_path):
    save(made(), tmp_path / "finds.json")
    assert read(tmp_path / "finds.json")["finds"] == []


# Damaged input

@pytest.mark.parametrize("field, bad", [
    *((field, bad) for field in ("lat", "lon", "radius_km", "days_with_view", "extra_ppb",
                                 "tonnes_low", "tonnes_per_hour", "tonnes_high")
      for bad in (NAN, INF, -INF, True, "1", [1], 10**400)),
    *((field, None) for field in ("lat", "lon", "radius_km", "days_with_view", "extra_ppb", "days",
                                  "doubts", "listed_by", "tonnes_low", "tonnes_per_hour",
                                  "tonnes_high")),
    *((field, bad) for field in ("days", "doubts", "listed_by")
      for bad in ("2026-12-04", {"2026-12-04": 1}, iter(["2026-12-04"]), [None], [1], [["x"]])),
    *((field, bad) for field in ("name", "size_note", "close_up", "picture")
      for bad in ("", " ", "a\nb", "a\x00", "\x1b[1m", "\u202eb", "\ud800", 5, True, ["a"])),
    ("radius_km", 0), ("radius_km", -1), ("extra_ppb", 0), ("extra_ppb", -45),
    ("days", []), ("days", ["2026-12-11", "2026-12-04"]), ("days", ["2026-12-04"] * 2),
    ("days", ["2026-11-29", "2026-12-04"]), ("days", ["2026-12-04", "2026-12-30"]),
    ("days", ["2026-12-4"]), ("days", ["20261204"]), ("days", ["2026-02-30"]),
    ("days_with_view", 1), ("days_with_view", 31), ("days_with_view", 14.0),
    ("tonnes_low", 21), ("tonnes_high", 19), ("tonnes_low", 0), ("tonnes_low", -1),
    ("doubts", [""]), ("doubts", ["a\tb"]), ("doubts", ["a", "a"]),
    ("listed_by", ["Alerts", "Alerts"]), ("listed_by", ["alerts"]), ("listed_by", ["No list"]),
    *(("picture", bad) for bad in (
        "/images/finds/a.png", "../images/finds/a.png", "images/finds/../../a.png",
        "images/finds/x/a.png", "images/finds/A.png", "images/finds/a.jpg", "images/a.png",
        "images/finds/a.png\n", "images\\finds\\a.png", "https://x.org/images/finds/a.png",
        "images/finds/.png", "images/finds/a.png/b.png", "images/finds/a.png.exe")),
], ids=lambda value: ascii(value)[:30])
def test_damaged_input_names_the_find_and_the_field(field, bad):
    good = dict(GAS, listed_by=[])
    rest = rf".*\b{field}\b" if "tonnes" in field else rf"{field}:? must be "
    with pytest.raises(ValueError, match=rf"^find at [^:]*: {rest}"):
        made(place(**{**good, field: bad}))


def test_the_whole_period_counts():
    assert find(days=["2026-11-30", "2026-12-29"], days_with_view=30)["days_with_view"] == 30
    assert find(days_with_view=2)["days_with_view"] == 2


@pytest.mark.parametrize("lat, lon", [(90.1, 0), (-91, 0), (0, 180.1), (0, -181)])
def test_a_position_outside_the_earth(lat, lon):
    with pytest.raises(ValueError, match=f"^find at {lat}, {lon}: position is out of range"):
        made(place(lat=lat, lon=lon))


def test_no_size_needs_a_reason():
    with pytest.raises(ValueError, match="^find at 0.0, 10.0: size_note: must be plain text, or "):
        made(place(**{**NO_SIZE, "size_note": None}))


@pytest.mark.parametrize("bad", [None, "x", {"lat": 1, "lon": 2}, LISTS[0]])
def test_only_the_input_types(bad):
    with pytest.raises(ValueError, match="this must be a Place"):
        made(bad)
    with pytest.raises(ValueError, match="this must be a Searched"):
        made(searched=bad)
    with pytest.raises(ValueError, match="this must be a CheckedList"):
        made(lists=[SEARCHED if bad is LISTS[0] else bad])


def test_lists_must_be_lists():
    for bad in (None, place(), iter([place()])):
        with pytest.raises(ValueError, match="^places must be a list"):
            make(bad, SEARCHED, LISTS, KNOWN)
        with pytest.raises(ValueError, match="^lists must be a list"):
            make([], SEARCHED, bad, KNOWN)


def test_known_must_be_known():
    with pytest.raises(ValueError, match="^find at .*: known must be Known"):
        made(place(), known=SITES)


@pytest.mark.parametrize("field", ["first_day", "last_day", "updated"])
@pytest.mark.parametrize("bad", [None, 20261204, "2026-12-4", "today", "", TOMORROW,
                                 dt.date(2026, 12, 4)], ids=str)
def test_a_damaged_period(field, bad):
    with pytest.raises(ValueError, match=rf"^searched: {field} must be a day"):
        made(searched=Searched(**{**vars(SEARCHED), field: bad}))


@pytest.mark.parametrize("change", [
    {"first_day": "2026-12-30"}, {"updated": "2026-12-28"}, {"last_day": "2026-11-29"}])
def test_a_period_in_the_wrong_order(change):
    with pytest.raises(ValueError, match="^searched: first_day, last_day, updated must be in this"):
        made(searched=Searched(**{**vars(SEARCHED), **change}))


@pytest.mark.parametrize("change, message", [
    ({"read_on": "2026-12-28"}, "first_day, last_day, read_on must be in this order"),
    ({"first_day": "2026-12-30"}, "first_day, last_day, read_on must be in this order"),
    ({"read_on": TOMORROW}, "read_on must be a day"), ({"last_day": None}, "last_day must be a"),
    ({"name": ""}, "name must be"), ({"name": "a\nb"}, "name must be"),
    ({"name": None}, "name must be")])
def test_a_damaged_list(change, message):
    with pytest.raises(ValueError, match=f"^lists_checked: list .*: {message}"):
        made(lists=[CheckedList(**{**vars(LISTS[0]), **change})])


def test_a_list_twice():
    with pytest.raises(ValueError, match="^lists_checked: each name must be there once"):
        made(lists=[LISTS[0], LISTS[0]])


def test_a_picture_belongs_to_one_find():
    with pytest.raises(ValueError, match="^find .*: picture belongs to another find too"):
        made(place(**GAS, picture=PICTURE), place(**DUMP, picture=PICTURE))


# Damaged files

def whole():
    """A document with a find of every kind."""
    return made(place(**GAS, size_note="From 2 days.", close_up="x"), place(**DUMP),
                place(**SEVERAL, listed_by=["Alerts"]), place(**NOTHING, **NO_SIZE))


def refused(document, folder, message):
    """save() takes no such document, and if it is the old file, nothing takes its place."""
    path = folder / "finds.json"
    with pytest.raises(ValueError, match=message):
        save(document, path)
    assert files(folder) == {}
    text = json.dumps(document)
    path.write_text(text)
    for use in (lambda: read(path), lambda: save(whole(), path)):
        with pytest.raises(ValueError, match="finds.json is damaged, so it was left alone: ") as e:
            use()
        assert re.search(message.lstrip("^"), str(e.value))
    assert files(folder) == {"finds.json": text.encode()}
    path.unlink()


def leaves(value, *way):
    """The way to every single value and every dict or list."""
    for key, inner in (value.items() if isinstance(value, dict) else enumerate(value)):
        yield *way, key
        if isinstance(inner, (dict, list)):
            yield from leaves(inner, *way, key)


def test_every_field_must_be_there_and_sound(tmp_path):
    path = tmp_path / "finds.json"
    good = whole()
    for way in leaves(good):
        if "effect" in way and len(way) > 5:  # it is compared as a whole, a few numbers are enough
            continue
        for bad in ("gone", {}, NAN, INF, 10**400, "a\nb", "more"):
            document = copy.deepcopy(good)
            inner = document
            for key in way[:-1]:
                inner = inner[key]
            if bad == "gone" and isinstance(inner, dict):
                del inner[way[-1]]
            elif bad == "more" and isinstance(inner, dict):
                inner["more"] = 1
            elif bad not in ("gone", "more"):
                inner[way[-1]] = bad
            else:
                continue
            path.write_text(json.dumps(document))
            with pytest.raises(ValueError, match="is damaged, so it was left alone"):
                read(path)


@pytest.mark.parametrize("field, bad, message", [
    ("id", "0.00n-10.01e", "id: must be made from the position"),
    ("lat", 0.001, "id: must be made from the position, and that with 2 digits"),
    ("lat", 91, "lat: must be from -90 to 90"), ("lon", True, "lon: must be from -180 to 180"),
    ("lon", 11.0, "id: must be made from the position"),
    ("days", ["2026-12-04"], "pattern|effect|tonnes_per_day"),
    ("days", ["2026-11-29", "2026-12-04"], "days: must be days of the searched period"),
    ("days_with_view", 15, "effect does not fit"), ("days_with_view", 31, "days_with_view: must"),
    ("extra_ppb", "45", "extra_ppb: must be above 0"), ("radius_km", 0, "radius_km: must be"),
    ("radius_km", 2, "source: distance_km of Flare F must be whole km inside the radius"),
    ("tonnes_per_hour", 21.0, "effect does not fit"), ("tonnes_low", None, "tonnes_low"),
    ("tonnes_low", 40.0, "tonnes_low"), ("size_class", None, "size_class does not fit"),
    ("size_class", "below 0.1 t/h", "size_class does not fit"),
    ("size_note", None, "effect does not fit"), ("pattern", None, "pattern does not fit"),
    ("effect_note", "text", "effect_note does not fit"), ("effect", None, "effect does not fit"),
    ("tonnes_per_day", 68.0, "tonnes_per_day does not fit"),
    ("tonnes_per_day", None, "tonnes_per_day does not fit"),
    ("listed_by", ["No list"], "listed_by: must be names of checked lists"),
    ("listed_words", "Nobody knows it.", "listed_words does not fit"),
    ("doubts", ["b", "a"], "doubts: must be plain texts, each once, sorted"),
    ("picture", "../a.png", "picture: must be"), ("checked_by_person", 1, "checked_by_person: mu"),
    ("checked_by_person", None, "checked_by_person: must be true or false")])
def test_a_contradicting_find(field, bad, message, tmp_path):
    document = whole()
    gas = next(f for f in document["finds"] if f["id"] == "0.00n-10.00e")
    gas[field] = bad
    with pytest.raises(ValueError, match=f"^find .*({message})"):
        save(document, tmp_path / "finds.json")
    assert files(tmp_path) == {}


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(version=2), "^version must be 1: 2"),
    (lambda d: d.update(version=True), "^version must be 1: True"),
    (lambda d: d.update(more=1), "^missing or unknown fields: more"),
    (lambda d: d.update(finds=None), "^finds must be a list"),
    (lambda d: d["finds"].append("x"), "^find 'x': this must have fields"),
    (lambda d: d["finds"].reverse(), "^find 0.00n-.*: fix_first must be 1"),
    (lambda d: d["finds"][0].update(fix_first=2), "^find .*: fix_first must be 1"),
    (lambda d: d["finds"][0].update(fix_first=True), "^find .*: fix_first must be 1"),
    (lambda d: d["finds"].append(d["finds"][0]), "id is there twice"),
    (lambda d: d["finds"][0]["effect"].update(fossil=1), "^find .*: effect does not fit"),
    (lambda d: d["finds"][0]["source"].update(type="unknown"), "^find .*: source: type must be"),
    (lambda d: d["finds"][0]["source"].update(words=""), "^find .*: source: words must be"),
    (lambda d: d["finds"][0]["source"]["sites"].reverse(), "^find .*: source: sites must be near"),
    (lambda d: d["finds"][0]["source"]["sites"][0].update(kind="volcano"),
     "^find .*: source: sites has an unknown kind"),
    (lambda d: d["finds"][0]["source"]["sites"][0].update(position="made up"),
     "^find .*: source: distance_km of .* must be whole km"),
    (lambda d: d["finds"][0]["source"]["sites"][0].update(distance_km=None),
     "^find .*: source: distance_km of .* must be whole km"),
    (lambda d: d["finds"][0]["source"]["sites"][0].update(distance_km=True),
     "^find .*: source: distance_km of .* must be whole km"),
    (lambda d: d["lists_checked"].reverse(), "^lists_checked: each name must be there once"),
    (lambda d: d["lists_checked"][0].update(read_on="2026-12-01"), "^lists_checked: list 'Alerts'"),
    (lambda d: d["searched"].update(last_day="2026-12-05"), "^find .*: days: must be days of")])
def test_a_contradicting_document(change, message, tmp_path):
    document = whole()
    change(document)
    refused(document, tmp_path, message)


@pytest.mark.parametrize("change", [
    lambda text: "", lambda text: text[:-3], lambda text: text[:len(text) // 2],
    lambda text: text + "{}", lambda text: "[]", lambda text: "null", lambda text: "[" * 100_000,
    lambda text: text.replace('"lat": 0.0', '"lat": 0.0, "lat": 0.0', 1),
    lambda text: text.replace('"extra_ppb": 45', '"extra_ppb": NaN', 1),
    lambda text: text.replace('"extra_ppb": 45', '"extra_ppb": 1e999', 1),
    lambda text: text.replace('"extra_ppb": 45', '"extra_ppb": ' + "9" * 5000, 1),
    lambda text: text.encode() + b"\xff"])
def test_a_damaged_file_is_left_alone(change, tmp_path):
    draw(tmp_path, b"new")
    path = tmp_path / "finds.json"
    save(whole(), path)
    text = change(path.read_text())
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    before = files(tmp_path)
    for use in (lambda: read(path), lambda: save(made(place(picture=PICTURE)), path)):
        with pytest.raises(ValueError, match="finds.json is damaged, so it was left alone: "):
            use()
    assert files(tmp_path) == before


def test_other_words_in_an_old_file_are_no_damage(tmp_path):
    path = tmp_path / "finds.json"
    document = save(whole(), path)
    document["finds"][0] |= {"pattern": "older words", "listed_words": "older words",
                             "checked_by_person": True}
    path.write_text(json.dumps(document))
    assert read(path) == document
    with pytest.raises(ValueError, match="pattern does not fit the other fields, or the code has"):
        save(document, path)  # but a new file has the words of today
    assert save(whole(), path)["finds"][0]["checked_by_person"] is True


def test_there_is_nothing_to_read(tmp_path):
    with pytest.raises(FileNotFoundError):
        read(tmp_path / "finds.json")


# Save

def test_saved_and_read_back(tmp_path):
    path = tmp_path / "finds.json"
    document = whole()
    before = copy.deepcopy(document)
    assert save(document, str(path)) == read(path) == document == before
    first = path.read_bytes()
    save(whole(), path)
    assert files(tmp_path) == {"finds.json": first}
    assert first.endswith(b"}\n") and b"NaN" not in first and b"Infinity" not in first


def test_the_json_can_never_hold_nan(tmp_path, monkeypatch):
    monkeypatch.setattr(finds, "_check", lambda *args, **kwargs: None)
    document = whole()
    document["finds"][0]["extra_ppb"] = NAN
    with pytest.raises(ValueError, match="JSON compliant"):
        save(document, tmp_path / "finds.json")
    assert files(tmp_path) == {}


def test_new_pictures_take_their_place(tmp_path):
    path = tmp_path / "finds.json"
    draw(tmp_path, b"one")
    save(made(place(picture=PICTURE)), path)
    assert set(files(tmp_path)) == {"finds.json", PICTURE}
    draw(tmp_path, b"two")
    save(made(place(picture=PICTURE)), path)
    assert set(files(tmp_path)) == {"finds.json", PICTURE}
    assert (tmp_path / PICTURE).read_bytes() == b"two"


def test_a_picture_that_is_not_there(tmp_path):
    with pytest.raises(ValueError, match=f"^find 0.00n-10.00e: picture is not there: {PICTURE}"):
        save(made(place(picture=PICTURE)), tmp_path / "finds.json")
    assert files(tmp_path) == {}


def checked(folder, **changes):
    """A saved file with one find and its picture, and a person set the find to checked."""
    path = folder / "finds.json"
    draw(folder, b"one")
    document = save(made(place(**{"picture": PICTURE, **changes})), path)
    assert document["finds"][0]["checked_by_person"] is False
    document["finds"][0]["checked_by_person"] = True
    path.write_text(json.dumps(document))
    return path


def test_the_check_of_a_person_stays_if_all_is_the_same(tmp_path):
    path = checked(tmp_path)
    for _ in range(2):
        draw(tmp_path, b"one")
        # Another find before it, and a list that was read again, change nothing in this one.
        lists = [CheckedList(**{**vars(LISTS[0]), "read_on": "2027-01-01"}), LISTS[1]]
        document = save(made(place(picture=PICTURE), place(**DUMP, days_with_view=2), lists=lists),
                        path)
        assert [(f["fix_first"], f["checked_by_person"]) for f in document["finds"]] == [
            (1, False), (2, True)]
        assert read(path) == document


@pytest.mark.parametrize("change", [
    {"lat": 0.01}, {"lon": 10.01}, {"radius_km": 11}, {"days": ["2026-12-04", "2026-12-12"]},
    {"days_with_view": 15}, {"extra_ppb": 46}, {"tonnes_low": 10.1}, {"tonnes_per_hour": 20.1},
    {"tonnes_high": 31.1}, NO_SIZE, {"size_note": "New."}, {"doubts": ["Only 2 days."]},
    {"doubts": ["Only 2 days.", "Near the sea."]}, {"listed_by": ["Alerts"]}, {"name": "Field X"},
    {"picture": None}, {"picture": "images/finds/other.png"}], ids=str)
def test_the_check_of_a_person_ends_with_any_change(change, tmp_path):
    path = checked(tmp_path)
    draw(tmp_path, b"one")
    draw(tmp_path, b"one", "images/finds/other.png")
    document = save(made(place(**{"picture": PICTURE, **change})), path)
    assert document["finds"][0]["checked_by_person"] is False


@pytest.mark.parametrize("site", [
    Site(7, "gas flare", "Flare H", 0.0, 10.1), Source(7, "landfill", "Dump", "XXX", 0.0, 10.1)])
def test_the_check_of_a_person_ends_with_a_new_site_near_it(site, tmp_path):
    path = checked(tmp_path)
    draw(tmp_path, b"one")
    document = save(made(place(picture=PICTURE), known=categories.Known([*SITES, site])), path)
    assert document["finds"][0]["checked_by_person"] is False


def test_the_check_of_a_person_ends_with_another_picture(tmp_path):
    path = checked(tmp_path)
    draw(tmp_path, b"two")
    assert save(made(place(picture=PICTURE)), path)["finds"][0]["checked_by_person"] is False


def test_the_check_of_a_person_ends_if_the_pictures_cannot_be_compared(tmp_path):
    path = checked(tmp_path)
    draw(tmp_path, b"two", end="")  # written over the one the person saw
    assert save(made(place(picture=PICTURE)), path)["finds"][0]["checked_by_person"] is False
    path = checked(tmp_path)
    (tmp_path / PICTURE).unlink()
    draw(tmp_path, b"one")
    assert save(made(place(picture=PICTURE)), path)["finds"][0]["checked_by_person"] is False


def test_the_check_of_a_person_stays_without_a_picture(tmp_path):
    path = checked(tmp_path, picture=None)
    assert save(made(place()), path)["finds"][0]["checked_by_person"] is True


def test_a_find_that_comes_back_is_new(tmp_path):
    path = checked(tmp_path, picture=None)
    save(made(), path)
    assert save(made(place()), path)["finds"][0]["checked_by_person"] is False


def test_code_cannot_say_that_a_person_checked(tmp_path):
    path = tmp_path / "finds.json"
    document = made(place())
    document["finds"][0]["checked_by_person"] = True
    for _ in range(2):  # without an old file, and with one that says false
        assert save(document, path)["finds"][0]["checked_by_person"] is False
        assert read(path)["finds"][0]["checked_by_person"] is False


# A save that is stopped

def fail(error):
    def stop(*args, **kwargs):
        raise error
    return stop


def before_and_after(folder):
    """A file with a checked find, the next document, and the file after a save of it."""
    path = checked(folder)
    document = made(place(picture=PICTURE, extra_ppb=50), place(**DUMP))
    old = path.read_bytes()
    draw(folder, b"two")
    save(document, path)
    new = path.read_bytes()
    path.write_bytes(old)
    draw(folder, b"one", end="")
    draw(folder, b"two")
    return path, document, old, new


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "No space left"), KeyboardInterrupt()])
@pytest.mark.parametrize("where, name", [
    (Path, "open"), (json, "dumps"), (os, "fsync"), (Path, "replace")])
def test_a_save_that_fails_leaves_everything_as_it_was(where, name, error, tmp_path, monkeypatch):
    path, document, _, _ = before_and_after(tmp_path)
    before = files(tmp_path)
    with monkeypatch.context() as patch:
        if name == "open":  # only the new file
            true_open = Path.open
            patch.setattr(Path, "open", lambda self, mode="r", *args, **kwargs: (
                fail(error)() if "w" in mode else true_open(self, mode, *args, **kwargs)))
        else:
            patch.setattr(where, name, fail(error))
        with pytest.raises(type(error)):
            save(document, path)
    assert files(tmp_path) == before


def test_a_full_disk_in_the_middle_of_the_file(tmp_path, monkeypatch):
    path, document, _, _ = before_and_after(tmp_path)
    before = files(tmp_path)
    true_open = Path.open

    def small_disk(self, mode="r", *args, **kwargs):
        file = true_open(self, mode, *args, **kwargs)
        if "w" in mode:
            true_write = file.write
            file = FullFile(file, lambda text: (true_write(text[:100]), fail(
                OSError(errno.ENOSPC, "No space left"))()))
        return file

    monkeypatch.setattr(Path, "open", small_disk)
    with pytest.raises(OSError, match="No space left"):
        save(document, path)
    monkeypatch.undo()
    assert files(tmp_path) == before


class FullFile:
    def __init__(self, file, write):
        self.file, self.write = file, write

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.file.close()


def test_stopped_at_every_line(tmp_path):
    """Ctrl-C before each line that save() runs: the file is the old or the new one, whole."""
    seen = set()
    for stop_at in itertools.count(1):
        path, document, old, new = before_and_after(tmp_path)
        lines = itertools.count(1)

        def trace(frame, event, _):
            if frame.f_code is not save.__code__:
                return None
            if event == "line" and next(lines) == stop_at:
                raise KeyboardInterrupt
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            save(document, path)
            break
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(before)
        now = path.read_bytes()
        assert now in (old, new)
        seen.add(now == new)
        assert set(files(tmp_path)) <= {"finds.json", PICTURE, PICTURE + ".new"}
        # The picture only changes after the file, so a check never stands by a new picture.
        assert now == new or (tmp_path / PICTURE).read_bytes() == b"one"
        save(document, path)  # and the next save puts all right
        assert path.read_bytes() == new and (tmp_path / PICTURE).read_bytes() == b"two"
    assert seen == {False, True} and stop_at > 20


def test_a_killed_save_leaves_a_rest_that_does_no_harm(tmp_path):
    path, document, _, new = before_and_after(tmp_path)
    (tmp_path / "finds.json.tmp").write_text('{"version"')  # kill -9 in the middle of the writing
    save(document, path)
    assert path.read_bytes() == new and set(files(tmp_path)) == {"finds.json", PICTURE}
