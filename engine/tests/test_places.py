import csv
import gzip
import http.server
import random
import re
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from ch4se import places
from ch4se.places import (KINDS, Place, Plume, Site, Spot, choose_places, find_spots, make_site,
                          places_csv, read_plumes, recent, sites_near)

HEAD = ",date,time_UTC,lat,lon,source_rate_t/h,uncertainty_t/h\n"
ROW = "0,20241227,12:45:54,31.58,6.05,21,11\n"
KM = 1 / 111.19  # degrees of latitude in one km
COMPRESSOR, PLANT, FLARE = KINDS.values()


@pytest.fixture(autouse=True)
def normal_field_limit():
    """ch4se.past_leaks raises this limit for the whole process, so its tests would change ours."""
    before = csv.field_size_limit(131_072)
    yield
    csv.field_size_limit(before)


def plumes(lat, lon, days, rate=10, month="2026-11"):
    return [Plume(f"{month}-{d:02}", "10:00:00", lat, lon, rate) for d in range(1, days + 1)]


def spot(lat=0.0, lon=0.0, days=10, last="2026-12-01", rate=10.0):
    return Spot(lat, lon, days, last, rate)


def site(ogim_id, north=0.0, east=0.0, kind=FLARE, name="Field, Country"):
    return Site(ogim_id, kind, name, north * KM, east * KM)


def ids(found):
    return [(p.site if isinstance(p, Place) else p[0]).ogim_id for p in found]


# Reading the weekly files

def test_reads_a_week():
    found, damaged = read_plumes([HEAD + "0,20241227,12:45:54,31.58,6.05,21,11\n"])
    assert found == [Plume("2024-12-27", "12:45:54", 31.58, 6.05, 21.0)]
    assert damaged == 0


def test_columns_are_found_by_name():
    text = "\ufefflon,lat,id,time_UTC,date,source_rate_t/h\n6.05,31.58,x,12:45:54,20241227,21\n"
    assert read_plumes([text])[0] == [Plume("2024-12-27", "12:45:54", 31.58, 6.05, 21.0)]


def test_a_plume_in_two_files_counts_once():
    row = "0,20241227,12:45:54,31.58,6.05,{},11\n"
    a, b = HEAD + row.format(21), HEAD + row.format(19).replace("31.58", "31.580")
    assert read_plumes([a, b]) == read_plumes([b, a])
    assert [p.rate for p in read_plumes([a, b])[0]] == [19.0]


@pytest.mark.parametrize("row", [
    "0,20240230,12:45:54,31.58,6.05,21,11",
    "0,2024-12-7,12:45:54,31.58,6.05,21,11",
    "0,,12:45:54,31.58,6.05,21,11",
    "0,٢٠٢٤1227,12:45:54,31.58,6.05,21,11",
    "0,20241227,12:45:54,91,6.05,21,11",
    "0,20241227,12:45:54,31.58,-180.1,21,11",
    "0,20241227,12:45:54,nan,6.05,21,11",
    "0,20241227,12:45:54,north,6.05,21,11",
    "0,20241227,12:45:54,31.58,6.05,nan,11",
    "0,20241227,12:45:54,31.58,6.05,inf,11",
    "0,20241227,12:45:54,31.58,6.05,0,11",
    "0,20241227,12:45:54,31.58",
    "0,20241227,12:45:54,31.58,6.05,2",  # cut off, 2 was 21,11
    "0,20241227,12:45:54,31.58,6.05,21",
    "0,20241227,12:45:54,31.58,6.05,2_1,11",  # Python reads it as 21
    "0,20241227,12:45:54,3_1.58,6.05,21,11",
    "0,20241227,12:45:54,31.58,6.0_5,21,11",
    "0,20241227,12:45:54,31.58,6.05,٢١,11",
])
def test_damaged_rows_are_skipped_and_counted(row):
    good = "1,20241228,12:45:54,31.58,6.05,21,11\n"
    found, damaged = read_plumes([HEAD + row + "\n" + good])
    assert [p.day for p in found] == ["2024-12-28"]
    assert damaged == 1


@pytest.mark.parametrize("time", [
    "", ",", ", ", ",25:99:00", ",24:00:00", ",99:99:99", ",12:60:00", ",12:45:60", ",8:21:00",
    ",08:21", ",082100", ",08:21:00.5", ",08:21:00Z", ",noon", ",٠٨:٢١:٠٠",
    ",0٨:2١:0٠",
])  # "" is a short row, without a value for the time
def test_a_row_with_a_wrong_time_changes_nothing(time):
    head = "date,lat,lon,source_rate_t/h,time_UTC\n"
    good = [f"202412{d},31.58,6.05,21,12:45:54\n" for d in range(21, 27)]
    bad = [f"202412{d},31.58,6.05,1{time}\n" for d in range(21, 27)]

    found, damaged = read_plumes([head + "".join(good[:5]) + bad[5]])
    assert (len(found), damaged, find_spots(found)) == (5, 1, [])  # no sixth day

    found, damaged = read_plumes([head + "".join(good + bad)])
    assert (len(found), damaged) == (6, 6)
    assert [(s.days, s.rate) for s in find_spots(found)] == [(6, 21.0)]


@pytest.mark.parametrize("time", ["00:00:00", "08:21:00", "19:59:59", "23:59:59", " 08:21:00 "])
def test_a_real_time_is_kept(time):
    found, damaged = read_plumes([HEAD + ROW.replace("12:45:54", time)])
    assert ([p.time for p in found], damaged) == ([time.strip()], 0)


@pytest.mark.parametrize("rate", ["21", "21.0", "21.", "+21", "2.1e1", "210E-1", " 21 "])
def test_other_ways_to_write_a_number_are_kept(rate):
    assert read_plumes([HEAD + ROW.replace("21,11", f"{rate},11")]) == read_plumes([HEAD + ROW])


@pytest.mark.parametrize("text", ["", "<html>not found</html>", "date,lat,lon\n"])
def test_a_file_that_is_not_a_plume_list_is_an_error(text):
    with pytest.raises(ValueError, match="not a weekly plume file"):
        read_plumes([text])


@pytest.mark.parametrize("text, error", [
    (HEAD + '0,"20241227,12:45:54,31.58,6.05,21,11\n' + ROW * 3, "quote mark"),  # hides 3 rows
    (HEAD + ROW + '0,20241227,12:45:54,31.58,6.05,21,"11\n' + ROW * 3, "quote mark"),
    (HEAD + ROW + "0,20241228,12:45:54,31.58,6.05,2", "cut off"),  # 2 was 21
    (HEAD + ROW + "0,20241228,12:4", "cut off"),
    (HEAD + ROW + "x" * 131_073 + "\n", "field larger than field limit"),
    (HEAD + ROW[:-1] + ROW * 2, "more values than columns"),  # two rows in one line
    (HEAD + ROW[:-1] + ",\n" + ROW, "more values than columns"),  # one comma too many
    (HEAD + ROW[:-1] + "\0" + ROW * 2, "NUL"),
    (HEAD + ROW[:20] + "\0" * 30 + ROW[-10:] + ROW, "NUL"),  # the end of one, the start of the next
    (HEAD[:-1] + ROW * 2, "two rows in one line"),  # the first row is in the header
])
def test_damage_that_can_hide_rows_is_an_error(text, error):
    with pytest.raises(ValueError, match=error):
        read_plumes([text])


@pytest.mark.parametrize("name", ["ch4_x", "ch4"])
def test_a_column_name_may_have_a_digit(name):
    for head, row in ((f"{name},{HEAD[1:]}", ROW), (f"{HEAD[:-1]},{name}\n", ROW[:-1] + ",7\n")):
        assert read_plumes([head + row]) == read_plumes([HEAD + ROW])


@pytest.mark.parametrize("row", [
    "20241227,12:45:54,31.58,6.05,21,cloudy\n",
    "x,12:45:54,x,x\n", "x,x,12:45:54,x\n", "x,x,x,12:45:54\n",  # one number, at each place
    "x,31.58N,x\n",
])
def test_a_row_in_the_header_is_an_error(row):
    head = "date,time_UTC,lat,lon,source_rate_t/h,note"
    with pytest.raises(ValueError, match="two rows in one line"):
        read_plumes([head + row])


# Grouping

def test_groups_what_is_near_and_splits_what_is_far():
    near = plumes(30, 50, 4) + plumes(30 + 8 * KM, 50, 7)[4:]
    far = plumes(30 + 30 * KM, 50, 6, rate=20)
    found = find_spots(near + far, min_days=6)
    assert [(s.days, s.rate) for s in found] == [(7, 10.0), (6, 20.0)]
    assert found[0].lat == pytest.approx(30 + 8 * KM * 3 / 7, abs=0.001)


@pytest.mark.parametrize("km, groups", [(places.SPOT_KM - 0.1, 1), (places.SPOT_KM + 0.1, 2)])
def test_spot_size(km, groups):
    assert len(find_spots(plumes(30, 50, 3) + plumes(30 + km * KM, 50, 3), min_days=3)) == groups


def test_rules_of_the_list():
    """The numbers in the README, written out, so that a changed rule fails here."""
    assert len(find_spots(plumes(30, 50, 3) + plumes(30 + 11.9 * KM, 50, 6)[3:])) == 1
    assert find_spots(plumes(30, 50, 3) + plumes(30 + 12.1 * KM, 50, 6)[3:]) == []
    assert find_spots(plumes(30, 50, 5)) == []
    assert find_spots(plumes(30, 50, 6))[0].days == 6
    one = spot()
    found, cut = choose_places([one], {one: [site(i, 2.5 * i) for i in range(5)]})
    assert (len(found), cut) == (3, 0)
    many = [spot(lat) for lat in range(61)]
    found, cut = choose_places(many, {s: [Site(i, FLARE, "x", s.lat, 0)] for i, s in enumerate(many)})
    assert (len(found), cut) == (60, 1)


def test_a_spot_takes_its_plumes_from_the_neighbours():
    first, between = plumes(30, 50, 8), plumes(30 + 10 * KM, 50, 3)
    last = plumes(30 + 20 * KM, 50, 5)[3:]  # 5 days near it, but only 2 when the first spot is out
    assert [s.days for s in find_spots(first + between + last, min_days=5)] == [8]


@pytest.mark.parametrize("km, what", [(11.9, "coal"), (12.1, None)])
def test_other_source_distance(monkeypatch, km, what):
    monkeypatch.setattr(places, "OTHER_SOURCES", ((30, 50, "coal"),))
    assert places.other_source(spot(30 + km * KM, 50)) == what


def test_counts_days_and_not_plumes():
    same_day = [Plume("2026-11-01", f"10:00:{i:02}", 30, 50, 10) for i in range(20)]
    assert find_spots(same_day, min_days=2) == []
    assert find_spots(same_day + plumes(30, 50, 2), min_days=2)[0].days == 2


def test_min_days_limit():
    assert find_spots(plumes(30, 50, places.MIN_DAYS - 1)) == []
    assert find_spots(plumes(30, 50, places.MIN_DAYS))[0].days == places.MIN_DAYS


def test_last_day_and_median_rate():
    rates = [Plume(f"2026-11-0{d}", "", 30, 50, r) for d, r in [(3, 5), (1, 100), (2, 7)]]
    assert find_spots(rates, min_days=3) == [Spot(30.0, 50.0, 3, "2026-11-03", 7.0)]


def test_groups_across_the_180_line():
    found = find_spots(plumes(10, 179.97, 6)[:3] + plumes(10, -179.97, 6)[3:], min_days=6)
    assert len(found) == 1
    assert abs(found[0].lon) == pytest.approx(180, abs=0.001)


@pytest.mark.parametrize("lat", [89.97, -89.97])
def test_groups_around_a_pole(lat):
    around = [Plume(f"2026-11-0{i + 1}", "", lat, lon, 10) for i, lon in enumerate([0, 90, 180, -90])]
    found = find_spots(around, min_days=4)
    assert len(found) == 1
    assert abs(found[0].lat) == pytest.approx(90, abs=0.001)


def test_east_and_west_shrink_far_north():
    apart = 15 * KM  # 15 km on the equator, 5 km at 70 degrees north
    assert len(find_spots(plumes(70, 50, 3) + plumes(70, 50 + apart, 3), min_days=3)) == 1
    assert len(find_spots(plumes(0, 50, 3) + plumes(0, 50 + apart, 3), min_days=3)) == 2


def test_order_of_the_input_does_not_matter():
    rng = random.Random(1)
    cloud = [Plume(f"2026-11-{rng.randint(1, 28):02}", f"{i}", round(30 + rng.random() / 2, 2),
                   round(50 + rng.random() / 2, 2), rng.randint(5, 50)) for i in range(150)]
    spots = find_spots(cloud, min_days=3)
    assert len(spots) > 5
    sites = [site(i, rng.uniform(-9, 9), rng.uniform(-9, 9), rng.choice(list(KINDS.values())))
             for i in range(60)]
    at = [spot(days=9), spot(4 * KM, days=9), spot(rate=12.0)]
    expected = choose_places(at, {s: sites for s in at})
    for _ in range(10):
        for values in (cloud, sites, at):
            rng.shuffle(values)
        assert find_spots(cloud + cloud[:5], min_days=3) == spots
        assert choose_places(at, {s: sites for s in at}) == expected


def test_recent_counts_back_from_the_newest_plume():
    first = spot(last="2026-06-18")
    assert recent([first, spot(last="2026-06-17")], "2026-12-18") == [first]


# Sites and places

def test_sites_near_keeps_to_the_search_distance():
    inside, outside = places.SEARCH_KM - 0.1, places.SEARCH_KM + 0.1
    assert ids(sites_near(spot(), [site(1, inside), site(2, outside)])) == [1]


def test_sites_near_order():
    alone, crowd = site(1, 1), [site(2, 5), site(3, 5.5)]
    compressor, plant = site(4, 9, kind=COMPRESSOR), site(5, 8, kind=PLANT)
    tie = site(6, -1)
    found = sites_near(spot(), [tie, alone, *crowd, plant, compressor])
    assert ids(found) == [4, 5, 2, 3, 1, 6]
    assert [round(km) for _, km in found] == [9, 8, 5, 6, 1, 1]


def test_sites_near_across_the_180_line():
    found = sites_near(spot(0, 179.99), [Site(1, FLARE, "x", 0, -179.99), Site(2, FLARE, "x", 0, 0)])
    assert [(s.ogim_id, km) for s, km in found] == [(1, pytest.approx(2.2, abs=0.05))]


@pytest.mark.parametrize("north, east, listed", [
    (0.9, 0.9, [1]),  # in the same 2 km square
    (1.1, 0, [1, 2]),
    (0, -1.1, [1, 2]),
])
def test_sites_in_one_square_are_merged(north, east, listed):
    pair = [site(1, kind=COMPRESSOR), site(2, north, east)]
    assert ids(choose_places([spot()], {spot(): pair})[0]) == listed


def test_two_spots_do_not_list_the_same_site():
    big, small = spot(days=20), spot(3 * KM, days=8)
    found, _ = choose_places([small, big], {big: [site(1)], small: [site(1)]})
    assert [(p.site.ogim_id, p.spot) for p in found] == [(1, big)]


def test_the_far_side_of_the_earth_is_another_square():
    a, b = spot(0, 0), spot(0, 180, days=8)
    found, _ = choose_places([a, b], {a: [site(1)], b: [Site(2, FLARE, "x", 0, 180)]})
    assert ids(found) == [1, 2]


def test_every_spot_gets_one_place_before_any_gets_two():
    big, strong, weak = spot(days=20), spot(1, days=8, rate=30.0), spot(2, days=8, rate=20.0)
    sites_of = {big: [site(1), site(2, 3), site(3, 6), site(4, 9)],
                weak: [Site(5, FLARE, "x", 2, 0)], strong: [Site(6, FLARE, "x", 1, 0)]}
    found, cut = choose_places([weak, strong, big], sites_of, per_spot=3)
    assert ids(found) == [1, 6, 5, 2, 3]
    assert cut == 0
    found, cut = choose_places([weak, strong, big], sites_of, per_spot=3, limit=4)
    assert ids(found) == [1, 6, 5, 2]
    assert cut == 1


def test_nothing_found():
    assert read_plumes([HEAD]) == ([], 0)
    assert find_spots([]) == []
    assert sites_near(spot(), []) == []
    assert choose_places([], {}) == ([], 0)
    assert choose_places([spot()], {}) == ([], 0)
    assert places_csv([]) == ",".join(places.COLUMNS) + "\n"


def test_make_site():
    row = 7, FLARE, "KOTUR  TEPE", "UNITED STATES OF AMERICA", "N/A", 39.5156011, 53.7660736
    assert make_site(*row) == Site(7, FLARE, "Kotur Tepe, United States of America", 39.5156, 53.76607)
    assert make_site(7, FLARE, "GAZLI (UGS)", "A", "", 1, 2).name == "Gazli (UGS), A"
    assert make_site(7, FLARE, "N/A", None, "", 1, 2).name == "Unnamed gas flare, unknown country"


@pytest.mark.parametrize("status, lat", [
    ("ABANDONED", 1), ("INACTIVE", 1), ("PERMITTING", 1), ("UNDER CONSTRUCTION", 1),
    ("OPERATIONAL", float("nan")), ("OPERATIONAL", -999), ("OPERATIONAL", None),
])
def test_make_site_skips(status, lat):
    assert make_site(7, FLARE, "A", "B", status, lat, 2) is None


@pytest.mark.parametrize("ogim_id", [float("nan"), float("inf"), None])
def test_make_site_skips_a_site_without_id(ogim_id):
    assert make_site(ogim_id, FLARE, "A", "B", "", 1, 2) is None


@pytest.mark.parametrize("name, safe", [
    ("=1+1", "1+1"), ("+A", "A"), ("-A", "A"), ("@A", "A"), (" =-@ A-1", "A-1"), ("-", "Unnamed gas flare"),
])
def test_a_name_is_never_a_formula(name, safe):
    assert make_site(7, FLARE, name, "B", "", 1, 2).name == f"{safe}, B"


def test_places_csv():
    place = Place(Site(7, FLARE, 'A, "B", Cote D\'Ivoire', 1.5, -2), spot(rate=9.25), 3.14)
    assert places_csv([place]) == (
        "id,name,lat,lon,kind,distance_km,plume_days,last_plume,median_rate_t_h,ogim_id\n"
        'cote-d-ivoire-7,"A, ""B"", Cote D\'Ivoire",1.50000,-2.00000,gas flare,3.1,10,2026-12-01,9.2,7\n')


# The command

def weeks(folder, *rows):
    folder.mkdir(exist_ok=True)
    lines = [f"0,202611{d:02},10:00:00,{lat},{lon},10,5" for lat, lon, n in rows
             for d in range(1, n + 1)]
    (folder / "week.csv").write_text(HEAD + "\n".join(lines) + "\n0,bad,,,,,\n", encoding="utf-8")
    return folder


def test_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1, 2), Site(2, FLARE, "x", 40, 40)])
    monkeypatch.setattr(places, "OTHER_SOURCES", ((40, 40, "coal mines"),))
    folder = weeks(tmp_path / "weeks", (0, 0, 8), (40, 40, 7), (20, 20, 6))
    out = tmp_path / "places.csv"
    places.main(["--plumes", str(folder), "--out", str(out)])
    said = capsys.readouterr().out
    assert "21 plumes up to 2026-11-08, 1 damaged rows" in said
    assert "1 spots skipped, known to be something else:\n  40.000, 40.000: 7 days, coal mines" in said
    assert "1 spots skipped, no oil or gas site within 12 km:\n  20.000, 20.000: 6 days" in said
    assert "0 spots skipped, places of other spots cover all their sites\n" in said
    assert "0 spots skipped, their places did not fit the limit of 60\n" in said
    assert "1 places at 1 spots saved, 0 more" in said
    assert out.read_bytes().count(b"\n") == 2 and b"\r" not in out.read_bytes()
    assert list(tmp_path.glob("*.tmp")) == []


def test_command_names_a_spot_whose_sites_are_all_listed_for_another(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1, 6.5)])
    folder = weeks(tmp_path / "weeks", (0, 0, 8), (round(13 * KM, 4), 0, 7))
    places.main(["--plumes", str(folder), "--out", str(tmp_path / "places.csv")])
    said = capsys.readouterr().out
    assert "0 spots skipped, no oil or gas site within 12 km\n" in said
    assert "1 spots skipped, places of other spots cover all their sites:\n  0.117, 0.000: 7 days" in said
    assert "0 spots skipped, their places did not fit the limit of 60\n" in said
    assert "1 places at 1 spots saved, 0 more" in said


def test_command_names_the_spots_that_did_not_fit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(places, "MAX_PLACES", 1)
    sites = [site(1), site(2, 3), Site(3, FLARE, "x", 40, 40)]
    monkeypatch.setattr(places, "read_sites", lambda source: sites)
    folder = weeks(tmp_path / "weeks", (0, 0, 8), (40, 40, 7))
    places.main(["--plumes", str(folder), "--out", str(tmp_path / "places.csv")])
    said = capsys.readouterr().out
    assert "0 spots skipped, places of other spots cover all their sites\n" in said
    assert "1 spots skipped, their places did not fit the limit of 1:\n  40.000, 40.000: 7 days" in said
    assert "1 places at 1 spots saved, 2 more" in said


def test_command_gives_each_spot_its_own_reason(tmp_path, monkeypatch, capsys):
    """One place is listed. The other spots are around it, and differ in which sites it covers."""
    monkeypatch.setattr(places, "MAX_PLACES", 1)
    square = [site(1, kind=PLANT), site(2, 0, 0.9), site(3, 0, -0.5)]  # site 1 is the listed one
    free = [site(4, 0, -15), site(5, 15, kind=COMPRESSOR)]
    monkeypatch.setattr(places, "read_sites", lambda source: square + free)
    south, west, north, east = (-9, 0), (0, -10.5), (11, 0), (0, 12.6)
    for (up, right), best_first in ((south, [1, 3, 2]), (west, [1, 3, 2, 4]), (north, [5, 1, 3, 2]),
                                    (east, [2])):
        assert ids(sites_near(spot(up * KM, right * KM), square + free)) == best_first
    folder = weeks(tmp_path / "weeks", *((up * KM, right * KM, days) for (up, right), days in (
        (south, 9), (west, 8), (north, 7), (east, 6))))
    places.main(["--plumes", str(folder), "--out", str(tmp_path / "places.csv")])
    said = capsys.readouterr().out
    assert "0 spots skipped, no oil or gas site within 12 km\n" in said
    assert ("1 spots skipped, places of other spots cover all their sites:\n"
            "  0.000, 0.113: 6 days\n"
            "2 spots skipped, their places did not fit the limit of 1:\n"
            "  0.000, -0.094: 8 days\n"
            "  0.099, 0.000: 7 days\n"
            "1 places at 1 spots saved, 2 more") in said


def test_command_counts_a_spot_with_two_places_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1), site(2, 3)])
    folder = weeks(tmp_path / "weeks", (0, 0, 8))
    places.main(["--plumes", str(folder), "--out", str(tmp_path / "places.csv")])
    assert "2 places at 1 spots saved, 0 more" in capsys.readouterr().out


def test_command_without_plumes_keeps_the_old_list(tmp_path):
    out = tmp_path / "places.csv"
    out.write_text("old")
    with pytest.raises(SystemExit, match="error: no plumes"):
        places.main(["--plumes", str(tmp_path / "none"), "--out", str(out)])
    assert out.read_text() == "old"


OLD_WEEK = HEAD + "".join(f"0,202601{d:02},10:00:00,0,0,10,5\n" for d in range(1, 9))


def test_command_leaves_out_spots_that_stopped(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1), Site(2, FLARE, "x", 40, 40)])
    folder, out = weeks(tmp_path / "weeks", (40, 40, 7)), tmp_path / "places.csv"
    (folder / "old.csv").write_text(OLD_WEEK)
    places.main(["--plumes", str(folder), "--out", str(out)])
    assert "2 spots with plumes on 6 or more days, 1 still active" in capsys.readouterr().out
    assert [r["ogim_id"] for r in csv.DictReader(out.read_text().splitlines())] == ["2"]


@pytest.mark.parametrize("content, error", [
    (b"", "not a weekly plume file"),
    (b"<html>down for repairs</html>\n", "not a weekly plume file"),
    (HEAD.encode(), "no plumes in this file"),
    ((HEAD + ROW).encode()[:-4], "cut off"),
    ((HEAD + '0,"' + ROW[2:] + ROW).encode(), "quote mark"),
    (HEAD.encode() + b"x" * 131_073 + b"\n", "field limit"),
    (HEAD.encode() + b"\xff\n", "decode"),
])
def test_command_with_a_bad_file_names_it_and_keeps_the_old_list(tmp_path, monkeypatch, content, error):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1)])
    folder, out = weeks(tmp_path / "weeks", (0, 0, 8)), tmp_path / "places.csv"
    (folder / "bad.csv").write_bytes(content)
    out.write_bytes(b"old")
    with pytest.raises(SystemExit, match=f"error: bad.csv: .*{error}"):
        places.main(["--plumes", str(folder), "--out", str(out)])
    assert out.read_bytes() == b"old"


def test_command_says_what_to_do_with_a_bad_file(tmp_path):
    folder = weeks(tmp_path / "weeks", (0, 0, 8))
    (folder / "bad.csv").write_text(HEAD + ROW[:-4])
    with pytest.raises(SystemExit, match="bad.csv: .*Delete this file and run again with --download"):
        places.main(["--plumes", str(folder), "--out", str(tmp_path / "places.csv")])


def test_an_interrupted_write_keeps_the_old_list(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1)])
    folder, out = weeks(tmp_path / "weeks", (0, 0, 8)), tmp_path / "places.csv"
    out.write_bytes(b"old")
    write = Path.write_bytes

    def stop_halfway(path, content):
        write(path, content[:len(content) // 2])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", stop_halfway)
    with pytest.raises((SystemExit, OSError), match="disk full"):
        places.main(["--plumes", str(folder), "--out", str(out)])
    assert out.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp"))  # the half one is gone


def test_command_that_cannot_save_ends_with_a_short_error(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1)])
    folder = weeks(tmp_path / "weeks", (0, 0, 8))
    with pytest.raises(SystemExit, match="error: .*No such file"):
        places.main(["--plumes", str(folder), "--out", str(tmp_path / "none" / "places.csv")])


@pytest.mark.parametrize("days, km", [(5, 0), (8, 50)])  # no spots, and no site near the spot
def test_command_without_places_keeps_the_old_list(tmp_path, monkeypatch, days, km):
    monkeypatch.setattr(places, "read_sites", lambda source: [site(1, km)])
    folder, out = weeks(tmp_path / "weeks", (0, 0, days)), tmp_path / "places.csv"
    out.write_bytes(b"old")
    with pytest.raises(SystemExit, match="error: no places found"):
        places.main(["--plumes", str(folder), "--out", str(out)])
    assert out.read_bytes() == b"old"


@pytest.fixture
def server(monkeypatch):
    """Starts a small web server on this computer. server(...) sets the answer, returns the URL."""
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(places.clock, "sleep", lambda seconds: None)
    answer = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            answer["asked"] += 1
            self.send_response(answer["status"])
            for header in answer["headers"].items():
                self.send_header(*header)
            self.end_headers()
            self.wfile.write(answer["body"])

        def log_message(self, *args):
            pass

    def start(body, status=200, **headers):
        answer.update(body=body, status=status, asked=0,
                      headers={k.replace("_", "-"): v for k, v in headers.items()})
        return f"http://127.0.0.1:{web.server_port}/week.csv"

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as web:
        start.answer = answer
        threading.Thread(target=web.serve_forever, daemon=True).start()
        yield start
        web.shutdown()


def test_get(server):
    packed = gzip.compress(b"week" * 100)
    assert places._get(server(b"week", Content_Length="4")) == b"week"
    assert places._get(server(b"week")) == b"week"
    assert places._get(server(packed, Content_Length=str(len(packed)),
                              Content_Encoding="gzip")) == b"week" * 100
    assert server.answer["asked"] == 1


def test_get_refuses_a_short_answer(server):
    with pytest.raises(RuntimeError, match="download failed"):
        places._get(server(b"week", Content_Length="10"))
    assert server.answer["asked"] == places.TRIES


def test_get_counts_the_bytes_itself(monkeypatch):
    """Newer versions of requests refuse a short answer. This one accepts it, like older ones."""
    short = types.SimpleNamespace(content=b"week", headers={"Content-Length": "10"},
                                  raw=types.SimpleNamespace(tell=lambda: 4),
                                  raise_for_status=lambda: None)
    monkeypatch.setattr(places.requests, "get", lambda url, **options: short)
    monkeypatch.setattr(places.clock, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="got 4 of 10 bytes"):
        places._get("https://example.com/week.csv")


@pytest.mark.parametrize("status", [403, 404, 500])
def test_get_refuses_an_error_page(server, status):
    with pytest.raises(RuntimeError, match=f"download failed: {status}"):
        places._get(server(b"sorry", status=status))
    assert server.answer["asked"] == places.TRIES


def test_download_does_not_keep_a_page_that_is_not_a_week(tmp_path, monkeypatch):
    name = "sron_weekly_methane_plumes_2026_wk2.csv"
    page = f'<a href="https://www.sron.nl/uploads/{name}">'.encode()
    monkeypatch.setattr(places, "_get", lambda url: page)  # the same page for the file
    with pytest.raises(ValueError, match=f"{name}: not a weekly plume file"):
        places.download_plumes(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_skips_files_it_has(tmp_path, monkeypatch):
    base = "https://www.sron.nl/wp-content/uploads/"
    page = "".join(f'<a href="{base}{n}">' for n in (
        "2025/SRON_Weekly_Methane_Plumes_2025_wk1_v1.csv", "sron_weekly_methane_plumes_2026_wk2.csv",
        "other.csv")) + '<a href="https://example.com/sron_weekly_methane_plumes_x.csv">'
    asked = []

    def get(url):
        asked.append(url)
        return page.encode() if url == places.PLUMES_PAGE else (HEAD + ROW).encode()

    monkeypatch.setattr(places, "_get", get)
    (tmp_path / "sron_weekly_methane_plumes_2026_wk2.csv").write_text("old")
    places.download_plumes(tmp_path)
    assert asked[1:] == [base + "2025/SRON_Weekly_Methane_Plumes_2025_wk1_v1.csv"]
    assert {f.name: f.read_text() for f in tmp_path.iterdir()} == {
        "SRON_Weekly_Methane_Plumes_2025_wk1_v1.csv": HEAD + ROW,
        "sron_weekly_methane_plumes_2026_wk2.csv": "old"}


def fake_pyogrio(monkeypatch, broken=None, empty=None, without=None):
    """Returns what the fake was given: the settings, and the sources it was asked to read."""
    options, sources = {}, []
    rows = {"OGIM_ID": [1, 2], "FAC_NAME": ["A", "B"], "COUNTRY": ["C", "C"],
            "OGIM_STATUS": ["N/A", "ABANDONED"], "LATITUDE": [1.0, 2.0], "LONGITUDE": [1.0, 2.0]}

    def read(source, layer, columns, read_geometry):
        sources.append(source)
        if layer == broken:
            raise RuntimeError("database disk image is malformed")
        fields = sorted(set(columns) - {without})
        count = 0 if layer == empty else 2
        return {"fields": fields}, None, None, [np.array(rows[f][:count], object) for f in fields]

    fake = types.SimpleNamespace(
        set_gdal_config_options=options.update, raw=types.SimpleNamespace(read=read))
    monkeypatch.setitem(sys.modules, "pyogrio", fake)
    return options, sources


def test_read_sites(monkeypatch):
    fake_pyogrio(monkeypatch)
    found = places.read_sites("sites.gpkg")
    assert [(s.ogim_id, s.kind) for s in found] == [(1, kind) for kind in KINDS.values()]


def test_read_sites_reads_the_default_map_in_parts(monkeypatch):
    _, sources = fake_pyogrio(monkeypatch)
    places.read_sites()
    assert sources == [f"/vsicurl/{places.SITES}"] * len(KINDS)


def test_read_sites_tries_again_when_refused(monkeypatch):
    options, _ = fake_pyogrio(monkeypatch)
    places.read_sites()
    assert options["GDAL_HTTP_MAX_RETRY"] > 0
    assert "403" in options["GDAL_HTTP_RETRY_CODES"].split(",")  # Zenodo's answer to many requests


def test_read_sites_that_stops_halfway_is_an_error(monkeypatch):
    fake_pyogrio(monkeypatch, broken="Natural_Gas_Flaring_Detections")
    with pytest.raises(RuntimeError, match="could not read all of Natural_Gas_Flaring_Detections"):
        places.read_sites("sites.gpkg")


@pytest.mark.parametrize("fault, error", [
    *(({"empty": layer}, f"{layer} .*no usable sites") for layer in KINDS),
    ({"without": "COUNTRY"}, "no column COUNTRY"),
])
def test_command_with_a_bad_site_map_keeps_the_old_list(tmp_path, monkeypatch, fault, error):
    fake_pyogrio(monkeypatch, **fault)
    folder, out = weeks(tmp_path / "weeks", (1, 1, 8)), tmp_path / "places.csv"
    out.write_bytes(b"old")
    with pytest.raises(SystemExit, match=f"error: .*{error}"):
        places.main(["--plumes", str(folder), "--out", str(out)])
    assert out.read_bytes() == b"old"


def test_read_sites_without_pyogrio(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyogrio", None)
    with pytest.raises(RuntimeError, match="requirements-places.txt"):
        places.read_sites()


def test_the_engine_does_not_need_pyogrio():
    code = ("import sys; sys.modules['pyogrio'] = None\n"
            "import ch4se.places, ch4se.scan")
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=places.OUT.parent)


# The list in the repo

def test_committed_list_follows_the_rules():
    lines = places.OUT.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(places.COLUMNS)
    rows = list(csv.DictReader(lines))
    assert 0 < len(rows) <= places.MAX_PLACES
    assert len({r["id"] for r in rows}) == len(rows)
    listed = [Site(int(r["ogim_id"]), r["kind"], r["name"], float(r["lat"]), float(r["lon"]))
              for r in rows]
    for s in listed:
        at = places._vectors([o.lat for o in listed], [o.lon for o in listed])
        assert places._same_square(s.lat, s.lon, at).sum() == 1
        assert places.other_source(s) is None
    for r in rows:
        assert re.fullmatch(r"[a-z0-9-]+", r["id"])
        assert r["kind"] in KINDS.values()
        assert float(r["distance_km"]) <= places.SEARCH_KM
        assert int(r["plume_days"]) >= places.MIN_DAYS
        assert -90 <= float(r["lat"]) <= 90 and -180 <= float(r["lon"]) <= 180
