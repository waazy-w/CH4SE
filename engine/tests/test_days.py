"""Offline tests of the day picker with a fake catalogue and fake images."""

import datetime as dt
import inspect
import re
import shlex
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ch4se import days, images, scan
from ch4se.days import NoDayError, pick_days

LAT, LON = 31.6585, 5.9053
MID = days.WIDE // 2
LOW, HIGH = MID - days.NEAR // 2, MID + days.NEAR // 2  # the 2 km square in the 10 km window


def classes(hidden=0, missing_cols=0):
    """Scene classes of the 10 km window.

    hidden: cloudy pixels in the 2 km square. missing_cols: columns without data, from the left.
    """
    out = np.full((days.WIDE, days.WIDE), 5, "uint8")
    square = np.full(days.NEAR ** 2, 5, "uint8")
    square[:hidden] = 9
    out[LOW:HIGH, LOW:HIGH] = square.reshape(days.NEAR, days.NEAR)
    out[:, :missing_cols] = 0
    return out


class Catalogue:
    """Stands in for images._search and images._read, so load_scene works on it too."""

    def __init__(self):
        self.items, self.maps, self.read = [], {}, []

    def add(self, day, hidden=0, missing_cols=0, tile="31SGR", orbit=22, name=None,
            baseline="05.00", scl=None):
        name = name or f"{day}-{tile}"
        assets = {"scl": {"href": f"{name}/scl"}}
        for band in ("swir16", "swir22", "red", "green", "blue"):
            assets[band] = {"href": f"{name}/{band}",
                            "raster:bands": [{"scale": 0.0001, "offset": 0}]}
        product = "no orbit here" if orbit is None else f"S2A_MSIL2A_X_N0500_R{orbit:03}_T{tile}_Y"
        self.items.append({"id": name, "assets": assets, "properties": {
            "datetime": f"{day}T10:22:08Z", "grid:code": f"MGRS-{tile}",
            "s2:processing_baseline": baseline, "s2:product_uri": product}})
        self.maps[name] = classes(hidden, missing_cols) if scl is None else scl

    def search(self, lat, lon, start, end):
        return [i for i in self.items if start <= images._day(i) <= end]

    def reader(self, href, lat, lon, size):
        name, band = href.split("/")
        if band in ("red", "green", "blue"):
            return np.full((2 * size, 2 * size), 3000, "uint16")
        if band != "scl":
            return np.full((size, size), 3000, "uint16")
        self.read.append(name)
        edge = (days.WIDE - size) // 2
        return self.maps[name][edge:edge + size, edge:edge + size]

    def days_read(self):
        return [name[:10] for name in self.read]


@pytest.fixture
def sky(monkeypatch):
    fake = Catalogue()
    monkeypatch.setattr(images, "_search", fake.search)
    monkeypatch.setattr(images, "_read", fake.reader)
    return fake


def pick(before="2019-11-20", **more):
    return pick_days(LAT, LON, before, **more)


def assert_load_scene_agrees(sky, found):
    """load_scene takes images with the hidden shares and the orbit that were reported."""
    for day, hidden in ((found.day, found.hidden), (found.clean, found.clean_hidden)):
        scene = images.load_scene(LAT, LON, day, tile=found.tile)
        assert scene.bad[LOW:HIGH, LOW:HIGH].mean() == pytest.approx(hidden)
        assert (scene.tile, scene.orbit) == (found.tile, found.orbit)


def test_the_result(sky):
    sky.add("2019-11-20", hidden=100)
    sky.add("2019-11-10", hidden=50)
    assert pick() == days.Days("2019-11-20", "2019-11-10", "31SGR", 22, 0.01, 0.005)
    assert_load_scene_agrees(sky, pick())


def test_a_cloudy_day_is_skipped_for_an_older_one(sky):
    limit = round(days.MAX_HIDDEN * days.NEAR ** 2)
    sky.add("2019-11-20", hidden=days.NEAR ** 2)
    sky.add("2019-11-15", hidden=limit + 1)
    sky.add("2019-11-10", hidden=limit)
    sky.add("2019-11-05")
    found = pick()
    assert (found.day, found.hidden, found.clean) == ("2019-11-10", days.MAX_HIDDEN, "2019-11-05")


@pytest.mark.parametrize("bad", images.BAD_SCL)
def test_every_bad_class_counts_as_hidden(sky, bad):
    scl = np.full((days.WIDE, days.WIDE), bad, "uint8")
    scl[MID, MID] = 5
    sky.add("2019-11-20", scl=scl)
    sky.add("2019-11-10")
    sky.add("2019-11-05")
    assert pick().day == "2019-11-10"


@pytest.mark.parametrize("missing_cols", [LOW + 1, MID + 1, days.WIDE])
def test_a_place_partly_outside_the_image_is_skipped(sky, missing_cols):
    sky.add("2019-11-20", missing_cols=missing_cols)  # LOW + 1: only 1% of the square
    sky.add("2019-11-10", missing_cols=LOW)           # the square itself is whole
    sky.add("2019-11-05")
    assert pick().day == "2019-11-10"


def test_the_last_day_counts_and_later_days_do_not(sky):
    for day in ("2019-11-21", "2019-11-20", "2019-11-10"):
        sky.add(day)
    assert pick().day == "2019-11-20"


def test_without_a_last_day_it_starts_today(sky):
    today = dt.datetime.now(dt.timezone.utc).date()
    ago = [str(today - dt.timedelta(days=n)) for n in (-2, 1, 6)]
    for day in ago:
        sky.add(day)
    found = pick_days(LAT, LON)
    assert (found.day, found.clean) == (ago[1], ago[2])


def test_how_far_back_to_look(sky):
    sky.add("2019-11-10")
    sky.add("2019-11-05")
    assert pick(look_back=10).day == "2019-11-10"
    with pytest.raises(NoDayError, match="from 2019-11-11 to 2019-11-20"):
        pick(look_back=9)
    assert pick(look_back=10 ** 12).day == "2019-11-10"


def test_two_tiles_take_the_one_load_scene_takes(sky):
    sky.add("2019-11-20", tile="31SGR", missing_cols=100)
    sky.add("2019-11-20", tile="32SKA")
    sky.add("2019-11-10", tile="31SGR")
    sky.add("2019-11-05", tile="32SKA")
    found = pick()
    assert (found.tile, found.clean) == ("32SKA", "2019-11-05")
    assert images.load_scene(LAT, LON, found.day).tile == found.tile
    assert_load_scene_agrees(sky, found)


def test_a_cloudy_tile_does_not_rule_out_the_other(sky):
    sky.add("2019-11-20", tile="31SGR", hidden=9000)
    sky.add("2019-11-20", tile="32SKA")
    sky.add("2019-11-10", tile="32SKA")
    assert pick().tile == "32SKA"
    assert_load_scene_agrees(sky, pick())


def test_two_images_on_a_day_judge_the_one_load_scene_takes(sky):
    # The newer version misses a part of the 10 km window, but not of the 2 km square.
    # Each image that load_scene leaves looks better than the one it takes.
    sky.add("2019-11-20", name="new", missing_cols=100)
    sky.add("2019-11-20", name="old", hidden=200, baseline="02.13")
    sky.add("2019-11-10", name="clean new", missing_cols=100)
    sky.add("2019-11-10", name="clean old", hidden=300, baseline="02.13")
    sky.add("2019-11-05", hidden=250)
    found = pick()
    assert (found.day, found.hidden) == ("2019-11-20", 0.02)
    assert (found.clean, found.clean_hidden) == ("2019-11-05", 0.025)
    assert images.load_scene(LAT, LON, "2019-11-20", tile="31SGR").item_id == "old"
    assert images.load_scene(LAT, LON, "2019-11-10", tile="31SGR").item_id == "clean old"
    assert_load_scene_agrees(sky, found)


def test_two_equal_images_on_a_day_take_the_newest_version(sky):
    sky.add("2019-11-20", name="a old", baseline="02.13")
    sky.add("2019-11-20", name="b new", hidden=200)
    sky.add("2019-11-10")
    assert pick().hidden == 0.02
    assert_load_scene_agrees(sky, pick())


def test_another_orbit_or_tile_is_no_day_to_compare_with(sky):
    sky.add("2019-11-20")
    sky.add("2019-11-18", orbit=65)
    sky.add("2019-11-16", orbit=None)
    sky.add("2019-11-14", tile="32SKA")
    sky.add("2019-11-10", hidden=500)
    assert pick().clean == "2019-11-10"
    assert sky.days_read() == ["2019-11-20", "2019-11-10"]


def test_a_day_on_which_load_scene_takes_the_other_orbit_is_skipped(sky):
    sky.add("2019-11-20")
    sky.add("2019-11-15", name="same orbit", baseline="02.13")
    sky.add("2019-11-15", name="other orbit", orbit=65)
    sky.add("2019-11-10", hidden=500)
    assert images.load_scene(LAT, LON, "2019-11-15", tile="31SGR").orbit == 65
    assert pick().clean == "2019-11-10"


def test_a_day_without_a_known_orbit_is_skipped(sky):
    sky.add("2019-11-20", orbit=None)
    sky.add("2019-11-10")
    sky.add("2019-11-05")
    assert pick().day == "2019-11-10"


def test_the_fewest_hidden_wins_and_a_tie_goes_to_the_nearest_day(sky):
    sky.add("2019-11-20")
    for day, hidden in (("2019-11-15", 30), ("2019-10-20", 20), ("2019-11-05", 20),
                        ("2019-10-01", 25)):
        sky.add(day, hidden=hidden)
    found = pick()
    assert (found.clean, found.clean_hidden) == ("2019-11-05", 0.002)


def test_it_stops_at_the_first_day_with_nothing_hidden(sky):
    sky.add("2019-11-20")
    sky.add("2019-11-15", hidden=1)
    sky.add("2019-11-10")
    sky.add("2019-11-05")
    assert pick().clean == "2019-11-10"
    assert sky.days_read() == ["2019-11-20", "2019-11-15", "2019-11-10"]


def test_a_single_image_reads_only_the_small_square(sky, monkeypatch):
    sky.add("2019-11-20")
    sky.add("2019-11-10")
    sizes = []
    monkeypatch.setattr(images, "_read", lambda href, lat, lon, size: (
        sizes.append(size), sky.reader(href, lat, lon, size))[1])
    pick()
    assert sizes == [days.NEAR, days.NEAR]


def test_the_wide_window_is_the_default_of_load_scene():
    size_km = inspect.signature(images.load_scene).parameters["size_km"].default
    assert days.WIDE * 20 == size_km * 1000


def test_no_usable_day(sky):
    with pytest.raises(NoDayError, match="no image .* gaps"):
        pick()
    sky.add("2019-11-20", hidden=9000)
    sky.add("2019-11-10", missing_cols=MID)
    with pytest.raises(NoDayError, match="no usable day .* 2 days"):
        pick()
    with pytest.raises(NoDayError, match="too cloudy or snowy, or cut off"):
        pick()
    with pytest.raises(NoDayError, match="launched on 2015-06-23"):
        pick("0001-01-05")


def test_no_day_to_compare_with(sky):
    sky.add("2019-11-20")
    sky.add("2019-11-10", hidden=days.NEAR ** 2)      # nothing to see
    sky.add("2019-11-05", missing_cols=days.WIDE)     # outside the image
    sky.add("2019-08-21")                             # 91 days before
    with pytest.raises(NoDayError, match="2019-11-20 is usable, but there is no day to compare"):
        pick()
    sky.add("2019-08-22")                             # 90 days before
    assert pick().clean == "2019-08-22"


def test_the_limit_of_hidden_pixels(sky):  # 30% of the 100 x 100 pixel square
    sky.add("2019-11-20", hidden=3001)
    sky.add("2019-11-10", hidden=3000)
    sky.add("2019-11-05")
    assert pick().day == "2019-11-10"


@pytest.mark.parametrize("ago, found", [(90, True), (91, False)])
def test_the_default_look_back(sky, ago, found):
    day = str(dt.date(2019, 11, 20) - dt.timedelta(days=ago))
    sky.add(day)
    sky.add("2019-08-01")
    if found:
        assert pick().day == day
    else:
        with pytest.raises(NoDayError, match="no image"):
            pick()


def test_the_day_to_compare_with_has_the_place_inside(sky):
    sky.add("2019-11-20")
    sky.add("2019-11-10", missing_cols=MID + 1)  # half the square is still in the image
    with pytest.raises(NoDayError, match="no day to compare"):
        pick()


def set_clock(monkeypatch, local_hours):
    """A clock on 2019-11-20 in UTC, whose local day is another one."""
    utc_hour = 23 if local_hours > 0 else 1
    instant = dt.datetime(2019, 11, 20, utc_hour, tzinfo=dt.timezone.utc)
    local = instant.astimezone(dt.timezone(dt.timedelta(hours=local_hours))).replace(tzinfo=None)

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz) if tz else local

        @classmethod
        def today(cls):
            return local

    class Date(dt.date):
        @classmethod
        def today(cls):
            return local.date()

    monkeypatch.setattr(days, "dt", SimpleNamespace(
        datetime=Clock, date=Date, timedelta=dt.timedelta, timezone=dt.timezone))


@pytest.mark.parametrize("local_hours", [-12, 14])
def test_today_is_the_day_in_utc(sky, monkeypatch, local_hours):
    set_clock(monkeypatch, local_hours)
    for day in ("2019-11-21", "2019-11-20", "2019-11-10"):
        sky.add(day)
    assert pick_days(LAT, LON).day == "2019-11-20"


@pytest.mark.parametrize("failing", ["2019-11-20", "2019-11-10"])  # the day, the one before
@pytest.mark.parametrize("error", [KeyError, TypeError])
def test_an_unexpected_error_is_not_swallowed(sky, monkeypatch, failing, error):
    for day in ("2019-11-20", "2019-11-10", "2019-11-05"):
        sky.add(day)

    def read(href, lat, lon, size):
        if href.startswith(failing):
            raise error("a fault in the code")
        return sky.reader(href, lat, lon, size)

    monkeypatch.setattr(images, "_read", read)
    with pytest.raises(error):
        days.main([str(LAT), str(LON), "--before", "2019-11-20"])


def test_days_in_the_future(sky):
    today = dt.datetime.now(dt.timezone.utc).date()
    with pytest.raises(NoDayError, match=f"in the future .*today is {today}"):
        pick(str(today + dt.timedelta(days=200)))
    sky.add(str(today - dt.timedelta(days=1)))
    sky.add(str(today - dt.timedelta(days=6)))
    assert pick(str(today + dt.timedelta(days=5))).day == str(today - dt.timedelta(days=1))


@pytest.mark.parametrize("local_hours", [-12, 14])
def test_the_future_starts_the_day_after_today_in_utc(sky, monkeypatch, local_hours):
    set_clock(monkeypatch, local_hours)
    with pytest.raises(NoDayError, match="catalogue has no image"):
        pick("2019-11-20", look_back=0)
    with pytest.raises(NoDayError, match=r"in the future \(today is 2019-11-20, UTC\)"):
        pick("2019-11-21", look_back=0)


@pytest.mark.parametrize("before, more, text", [
    ("2019-11-21", {}, "catalogue has no image of 31.6585, 5.9053 from 2019-08-23 to 2019-11-21;"),
    ("2019-11-21", {"look_back": 1}, "no image of 31.6585, 5.9053 from 2019-11-20 to 2019-11-21;"),
    ("2019-11-25", {"look_back": 3},
     "can exist yet: 2019-11-22 to 2019-11-25 is in the future (today is 2019-11-20, UTC)"),
])
def test_only_a_period_wholly_in_the_future_is_called_that(sky, monkeypatch, before, more, text):
    set_clock(monkeypatch, 14)
    with pytest.raises(NoDayError) as stop:
        pick(before, **more)
    assert text in str(stop.value)
    assert ("future" in str(stop.value)) == ("future" in text)


def test_a_day_with_an_image_is_not_called_the_future(sky, monkeypatch):  # the clock may be slow
    set_clock(monkeypatch, 14)
    sky.add("2019-11-23", hidden=9000)
    with pytest.raises(NoDayError) as stop:
        pick("2019-11-25", look_back=3)
    assert str(stop.value).startswith(
        "no usable day for 31.6585, 5.9053 from 2019-11-22 to 2019-11-25:")


@pytest.mark.parametrize("before", ["2019-02-30", "20191120", "yesterday", ""])
def test_a_bad_date(sky, before):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        pick(before)


def test_a_negative_look_back(sky):
    with pytest.raises(ValueError, match="look_back"):
        pick(look_back=-1)


@pytest.mark.parametrize("lat, lon", [(91, 0), (0, 181), (float("nan"), 0), (0, float("inf"))])
def test_a_bad_position(lat, lon):  # the real _search refuses it before it goes online
    with pytest.raises(ValueError, match="must be"):
        pick_days(lat, lon, "2019-11-20")


def test_the_command(sky, capsys):
    sky.add("2019-11-20", hidden=1)
    sky.add("2019-11-10")
    days.main(["-31.6585", "-5.9053", "--before", "2019-11-20"])
    out = capsys.readouterr().out
    assert "2019-11-20, 0.01% hidden" in out and "2019-11-10, 0.00% hidden" in out
    assert "tile 31SGR, orbit 22" in out and "It may hold a leak too" in out
    assert re.search(r"python -m ch4se.scan .*--lat=-31.6585 --lon=-5.9053 --date 2019-11-20 "
                     r"--clean 2019-11-10 --tile 31SGR", out)


@pytest.mark.parametrize("lat, lon", [
    ("-0.00001", "5.9053"),  # Python prints this latitude as -1e-05
    ("31.6585", "-0.00001"),
    ("31.6585", "5.9053"),
])
def test_the_printed_command_goes_into_the_scan(sky, monkeypatch, capsys, lat, lon):
    sky.add("2019-11-20")
    sky.add("2019-11-10")
    days.main([lat, lon, "--before", "2019-11-20"])
    command = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert command[:3] == ["python", "-m", "ch4se.scan"]
    calls = []

    def fake_scan(place, date, clean, data, tile):
        calls.append((place["lat"], place["lon"], date, clean, tile))
        return {"date": date, "status": "unclear"}, None, "no alarm", False

    monkeypatch.setattr(scan, "scan", fake_scan)
    scan.main(["my-id" if word == "ID" else word for word in command[3:]])
    assert calls == [(float(lat), float(lon), "2019-11-20", "2019-11-10", "31SGR")]


@pytest.mark.parametrize("lat, lon", [("-1e-05", "5"), ("5", "-1E-5"), ("-1e-05", "-.5"),
                                      ("-.5e-3", "5"), ("5", "-.5E-3")])
def test_a_small_negative_position_as_input(sky, monkeypatch, capsys, lat, lon):
    sky.add("2019-11-20")
    sky.add("2019-11-10")
    arguments = [lat, lon, "--before", "2019-11-20"]
    days.main(arguments)
    out = capsys.readouterr().out
    assert f"--lat={float(lat)} --lon={float(lon)} " in out
    monkeypatch.setattr(sys, "argv", ["days", *arguments])
    days.main()
    assert capsys.readouterr().out == out


@pytest.mark.parametrize("arguments, text", [
    (["north", "5"], "not a number"),
    (["31", "5", "--before", "2019-13-01"], "YYYY-MM-DD"),
    (["31", "5", "--before", ""], "YYYY-MM-DD"),
    (["31", "5", "--before", "2019-11-20"], "no image"),
    (["-1x", "5"], "not a number: '-1x', '5'"),
    (["31", "-5,9"], "not a number: '31', '-5,9'"),
    (["31", "5", "--before", "-2019"], "YYYY-MM-DD: '-2019'"),
])
def test_an_error_is_one_plain_line(sky, arguments, text):
    with pytest.raises(SystemExit) as stop:
        days.main(arguments)
    message = stop.value.code  # a text makes the exit code 1
    assert message.startswith("error: ") and text in message and "\n" not in message


def test_an_extra_negative_number_is_shown_as_typed(sky, capsys):
    with pytest.raises(SystemExit) as stop:
        days.main(["31", "5", "-3"])
    assert stop.value.code == 2
    assert capsys.readouterr().err.endswith("error: unrecognized arguments: -3\n")
