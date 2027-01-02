import csv
import random

import pytest

from ch4se import places
from ch4se.places import Plume, Spot, find_spots, read_plumes, recent

HEAD = ",date,time_UTC,lat,lon,source_rate_t/h,uncertainty_t/h\n"
ROW = "0,20241227,12:45:54,31.58,6.05,21,11\n"
KM = 1 / 111.19  # degrees of latitude in one km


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
    "0,20241227,12:45:54,91,6.05,21,11",
    "0,20241227,12:45:54,31.58,-180.1,21,11",
    "0,20241227,12:45:54,nan,6.05,21,11",
    "0,20241227,12:45:54,north,6.05,21,11",
    "0,20241227,12:45:54,31.58,6.05,nan,11",
    "0,20241227,12:45:54,31.58,6.05,inf,11",
    "0,20241227,12:45:54,31.58,6.05,0,11",
    "0,20241227,12:45:54,31.58",
    "0,20241227,12:45:54,31.58,6.05,21,111,20241229,12:45:54,31.58,6.05,21,11",  # two in one line
])
def test_damaged_rows_are_skipped_and_counted(row):
    good = "1,20241228,12:45:54,31.58,6.05,21,11\n"
    found, damaged = read_plumes([HEAD + row + "\n" + good])
    assert [p.day for p in found] == ["2024-12-28"]
    assert damaged == 1


@pytest.mark.parametrize("time", [
    "", ",", ", ", ",25:99:00", ",24:00:00", ",99:99:99", ",12:60:00", ",12:45:60", ",8:21:00",
    ",08:21", ",082100", ",08:21:00.5", ",08:21:00Z", ",noon", ",٠٨:٢١:٠٠",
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
])
def test_damage_that_can_hide_rows_is_an_error(text, error):
    with pytest.raises(ValueError, match=error):
        read_plumes([text])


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
    """The numbers of these rules, written out, so that a changed rule fails here."""
    assert len(find_spots(plumes(30, 50, 3) + plumes(30 + 11.9 * KM, 50, 6)[3:])) == 1
    assert find_spots(plumes(30, 50, 3) + plumes(30 + 12.1 * KM, 50, 6)[3:]) == []
    assert find_spots(plumes(30, 50, 5)) == []
    assert find_spots(plumes(30, 50, 6))[0].days == 6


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
    for _ in range(10):
        rng.shuffle(cloud)
        assert find_spots(cloud + cloud[:5], min_days=3) == spots


def test_recent_counts_back_from_the_newest_plume():
    first = spot(last="2026-06-18")
    assert recent([first, spot(last="2026-06-17")], "2026-12-18") == [first]


def test_nothing_found():
    assert read_plumes([HEAD]) == ([], 0)
    assert find_spots([]) == []
