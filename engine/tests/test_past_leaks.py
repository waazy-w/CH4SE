"""Offline tests of the test on past days. Every list, picture and answer in here is made up."""

import csv
import datetime as dt
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ch4se import bands, images
from ch4se import past_leaks as pl
from ch4se.detector import UnusableImageError
from ch4se.images import NoImageError, Scene
from ch4se.wind import NoWindError

COLUMNS = ("isplume", "satellite", "tile", "tile_date", "id_location", "lat", "lon", "country",
           "percentage_clear", "observability", "ch4_fluxrate", "offshore")


def row(place, day, leak=False, lat=10.0, lon=20.0, satellite="S2A", tile="31SGR", orbit=8,
        kg=None, observability="clear"):
    stamp = day.replace("-", "")
    return dict(zip(COLUMNS, (
        leak, satellite, f"{satellite}_MSIL1C_{stamp}T100000_N0509_R{orbit:03}_T{tile}_{stamp}T120000",
        f"{day} 10:00:00+00:00", place, lat, lon, "Nowhere", 50, observability,
        (3000.0 if leak else 0.0) if kg is None else kg, False)))


def save_lists(folder, **lists):
    folder.mkdir(exist_ok=True)
    for name in ("train", "val", "test"):
        with open(folder / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, COLUMNS)
            writer.writeheader()
            writer.writerows(lists.get(name, []))
    return folder


def many_rows():
    return [row(f"p{p}", f"2024-{month:02}-{day:02}", leak=day % 2 == 0, lat=10 + p)
            for p in range(6) for month in (3, 4, 5) for day in range(1, 11)]


def picked(folder, **lists):
    cases, _ = pl.pick(save_lists(folder / "lists", **lists), folder / "pick.json")
    return cases


# --- pick ---------------------------------------------------------------------------------

def test_the_same_lists_and_seed_always_give_the_same_file(tmp_path):
    rows = many_rows()
    files = []
    for n in range(3):
        random.Random(n).shuffle(rows)
        lists = save_lists(tmp_path / "lists", test=rows)
        cases, sha256 = pl.pick(lists, tmp_path / f"{n}.json")
        files.append((tmp_path / f"{n}.json").read_bytes())
        assert pl.read_pick(tmp_path / f"{n}.json")[1] == sha256
    assert len(set(files)) == 1
    other, _ = pl.pick(lists, tmp_path / "other.json", seed=1)
    assert [c["day"] for c in other] != [c["day"] for c in cases]


def test_the_pick_is_known_ahead_of_time(tmp_path):
    """Fails when the way of picking changes, which would make a locked pick worthless."""
    rows = [row("a", f"2024-03-{d:02}", leak=d > 5) for d in range(1, 11)]
    days = {leak: min((r["tile_date"][:10] for r in rows if r["isplume"] == leak),
                      key=lambda day: pl.draw(2027, "a", leak, day)) for leak in (True, False)}
    assert {c["leak"]: c["day"] for c in picked(tmp_path, test=rows)} == days
    assert pl.draw(2027, "a", True, "2024-03-06").startswith("10f282cb4b12")


def test_one_leak_day_and_one_no_leak_day_of_each_place(tmp_path):
    rows = many_rows() + [row("only-leaks", "2024-03-01", leak=True, lat=40),
                          row("never-leaks", "2024-03-01", lat=50)]
    cases = picked(tmp_path, test=rows)
    got = sorted((c["place"], c["leak"]) for c in cases)
    assert got == sorted([(f"p{p}", leak) for p in range(6) for leak in (True, False)]
                         + [("only-leaks", True)])
    for c in cases:
        if c["place"] != "only-leaks":
            assert (int(c["day"][-2:]) % 2 == 0) == c["leak"]
    assert [c["case"] for c in cases] == [f"{n:03}" for n in range(1, 14)]


@pytest.mark.parametrize("seed", [2027, 1])
def test_the_order_of_the_cases_is_drawn_too(tmp_path, seed):
    cases, _ = pl.pick(save_lists(tmp_path / "lists", test=many_rows()), tmp_path / "a.json", seed)
    order = [(c["place"], c["day"]) for c in cases]
    assert order == sorted(order, key=lambda spot: pl.draw(seed, "order", *spot))
    assert len({n % 2 for n, c in enumerate(cases) if c["leak"]}) == 2  # not leak, no leak, leak


KM = 1 / 111.195  # degrees of latitude


@pytest.mark.parametrize("known, stays", [
    (dict(place="a", lat=60.0), False),                  # the same id, far away
    (dict(place="b", lat=10 + 4.99 * KM), False),
    (dict(place="b", lat=10 + 5.01 * KM), True),
    (dict(place="b", lon=20 + 4.9 * KM / np.cos(np.radians(10))), False),
    (dict(place="b", satellite="LC08"), False),          # seen by another satellite
])
@pytest.mark.parametrize("name", ["train", "val"])
def test_places_the_network_may_know_are_left_out(tmp_path, name, known, stays):
    known = {**dict(day="2020-01-01"), **known}
    if known.get("satellite") == "LC08":
        known = row(**known) | {"tile": "LC08_L1TP_164036_20200101_20200101_02_T1"}
    else:
        known = row(**known)
    cases = picked(tmp_path, test=[row("a", "2024-03-01", leak=True)], **{name: [known]})
    assert [c["place"] for c in cases] == ["a"] * stays


@pytest.mark.parametrize("km, stays", [(4.9, False), (5.1, True)])
def test_a_degree_of_longitude_is_shorter_far_from_the_equator(tmp_path, km, stays):
    known = row("b", "2020-01-01", lat=60.0, lon=20 + km * KM / np.cos(np.radians(60)))
    cases = picked(tmp_path, test=[row("a", "2024-03-01", leak=True, lat=60.0)], train=[known])
    assert [c["place"] for c in cases] == ["a"] * stays


def test_a_place_with_two_positions_is_refused(tmp_path):
    with pytest.raises(ValueError, match="two positions for place a"):
        picked(tmp_path, test=[row("a", "2024-03-01", leak=True),
                               row("a", "2024-03-02", lat=10.1)])


def test_the_size_is_in_tonnes(tmp_path):
    cases = picked(tmp_path, test=[row("a", "2024-03-01", leak=True, kg=2500.0)])
    assert cases[0]["tonnes_per_hour"] == 2.5


NO_SIZES = ["", "0", "-2500", "nan", "inf", "-inf", "1e-323"]  # the last is 0 in tonnes


@pytest.mark.parametrize("kg", NO_SIZES)
@pytest.mark.parametrize("name", ["train", "val", "test"])
def test_a_leak_without_a_usable_size_is_refused(tmp_path, name, kg):
    lists = save_lists(tmp_path / "lists", **{
        "test": [row("a", "2024-03-01", leak=True)],
        name: [row("b", "2024-03-01", lat=30), row("b", "2024-03-02", leak=True, lat=30, kg=kg)]})
    with pytest.raises(SystemExit, match=f"{name}.csv has a leak without a usable size"):
        pl.main(["pick", "--lists", str(lists), "--out", str(tmp_path / "pick.json")])
    assert not (tmp_path / "pick.json").exists()


def test_a_day_without_a_leak_needs_no_size(tmp_path):
    cases = picked(tmp_path, test=[row("a", "2024-03-01", leak=True),
                                   row("a", "2024-03-02", kg="")])
    assert {c["leak"]: c["tonnes_per_hour"] for c in cases} == {True: 3.0, False: 0.0}


def test_hard_days_stay_and_a_leak_day_is_never_a_no_leak_day(tmp_path):
    cases = picked(tmp_path, test=[
        row("a", "2024-03-01", leak=True, observability="cloudy"),
        row("a", "2024-03-01", tile="31SGS"),  # the other tile of the same day
        row("b", "2024-03-01", leak=True, lat=30),
        row("b", "2024-03-02", lat=30, observability="snow")])
    assert sorted((c["place"], c["leak"], c["day"]) for c in cases) == [
        ("a", True, "2024-03-01"), ("b", False, "2024-03-02"), ("b", True, "2024-03-01")]


def test_the_drawn_day_is_picked_not_the_one_with_the_biggest_leak(tmp_path):
    days = sorted((f"2024-03-{d:02}" for d in range(1, 11)),
                  key=lambda day: pl.draw(pl.SEED, "a", True, day))
    # The later a day is drawn, the bigger its leak.
    cases = picked(tmp_path, test=[row("a", day, leak=True, kg=1000.0 * n)
                                   for n, day in enumerate(days, 1)])
    assert [(c["day"], c["tonnes_per_hour"]) for c in cases] == [(days[0], 1.0)]


def test_practice_comes_from_train_and_stays_far_from_the_real_pick(tmp_path):
    lists = save_lists(
        tmp_path / "lists",
        test=[row("real", "2024-03-01", leak=True)],
        train=[row("near", "2020-03-01", leak=True, lat=10 + 19.9 * KM),
               row("far", "2020-03-01", leak=True, lat=10 + 20.1 * KM),
               row("further", "2020-03-01", leak=True, lat=30)])
    cases, _ = pl.pick(lists, tmp_path / "pick.json", practice=5)
    assert {c["place"] for c in cases} == {"far", "further"}
    assert json.loads((tmp_path / "pick.json").read_text())["practice"] is True
    assert len(pl.pick(lists, tmp_path / "pick.json", practice=1)[0]) == 1


def test_nothing_of_the_list_is_saved_in_the_repository(tmp_path):
    lists = save_lists(tmp_path / "lists", test=many_rows())
    inside = pl.REPO / "engine" / "pick.json"
    with pytest.raises(ValueError, match="outside the repository"):
        pl.pick(lists, inside)
    _, sha256 = pl.pick(lists, tmp_path / "pick.json")
    with pytest.raises(ValueError, match="outside the repository"):
        pl.run(tmp_path / "pick.json", sha256, inside)
    assert not inside.exists()


def other_case(path):
    """The same path in other letters, as a list: empty where that is another path (Linux)."""
    other = path.with_name(path.name.swapcase())
    return [other] if other.exists() else []


@pytest.fixture(params=["a clone", "a worktree", "this repository without .git"])
def git_folder(request, tmp_path, monkeypatch):
    folder = tmp_path / "Code"
    (folder / "engine").mkdir(parents=True)
    if request.param == "a clone":
        (folder / ".git").mkdir()
    elif request.param == "a worktree":
        (folder / ".git").write_text("gitdir: /elsewhere")
    else:
        monkeypatch.setattr(pl, "REPO", folder)
    return folder


def paths_into(folder):
    """Many ways to write a path into a folder."""
    beside = folder.parent
    (beside / "link").symlink_to(folder / "engine")
    (beside / "file.json").symlink_to(folder / "new.json")
    (beside / "out").mkdir()
    return [folder / "x.json", folder / "new" / "deep" / "x.json", beside / "link" / "x.json",
            beside / "link" / "new" / "x.json", beside / "file.json",
            beside / "out" / ".." / folder.name / "x.json",
            *(other / "new" / "x.json" for other in other_case(folder))]


def test_no_way_into_any_git_folder(git_folder, tmp_path):
    lists = save_lists(tmp_path / "lists", test=many_rows())
    before = sorted(git_folder.rglob("*"))
    for path in paths_into(git_folder):
        with pytest.raises(ValueError, match="outside the repository"):
            pl.pick(lists, path)
        assert sorted(git_folder.rglob("*")) == before
    pl.pick(lists, tmp_path / "Code-2" / "new" / "pick.json")  # only the name is alike


def test_the_command_never_replaces_another_pick(tmp_path):
    lists = save_lists(tmp_path / "lists", test=many_rows())
    command = ["pick", "--lists", str(lists), "--out", str(tmp_path / "pick.json")]
    pl.main(command)
    first = (tmp_path / "pick.json").read_bytes()
    pl.main(command)  # the same pick again is fine
    with pytest.raises(SystemExit, match="pick.json exists and has other content"):
        pl.main([*command, "--seed", "1"])
    assert (tmp_path / "pick.json").read_bytes() == first


@pytest.mark.parametrize("name", ["train.csv", "val.csv", "test.csv", "notes.txt", "empty", "raw"])
def test_the_command_never_replaces_a_file_that_is_not_its_pick(tmp_path, name):
    lists = save_lists(tmp_path / "lists", test=many_rows())
    for other, data in (("notes.txt", b"mine"), ("empty", b""), ("raw", b"\xff\x00")):
        (lists / other).write_bytes(data)
    before = {file: file.read_bytes() for file in lists.iterdir()}
    (tmp_path / "link").symlink_to(lists / name)
    for out in (lists / name, tmp_path / "link"):
        with pytest.raises(SystemExit, match="exists and has other content"):
            pl.main(["pick", "--lists", str(lists), "--out", str(out)])
    assert {file: file.read_bytes() for file in lists.iterdir()} == before


def test_a_save_touches_no_other_file(tmp_path):
    (tmp_path / "a.json.tmp").write_text("mine")
    pl.write(tmp_path / "a.json", "new")
    with pytest.raises(UnicodeEncodeError):
        pl.write(tmp_path / "a.json", "\ud800")
    assert {file.name: file.read_text() for file in tmp_path.iterdir()} == {
        "a.json": "new", "a.json.tmp": "mine"}


def test_a_save_that_fails_leaves_the_old_file(tmp_path):
    path, link = tmp_path / "a.json", tmp_path / "link.json"
    pl.write(path, "old")
    os.link(path, link)
    with pytest.raises(UnicodeEncodeError):
        pl.write(path, "new \ud800")  # cannot be saved as UTF-8
    assert path.read_text() == "old"
    pl.write(path, "new")
    assert (path.read_text(), link.read_text()) == ("new", "old")  # replaced, not written over


# --- a made-up catalogue ------------------------------------------------------------------

def item(day, tile="31SGR", orbit=8, name=None):
    name = name or f"{tile}-{day}-R{orbit}"
    return {"id": name, "assets": {"scl": {"href": name}}, "properties": {
        "datetime": f"{day}T10:00:00Z", "grid:code": f"MGRS-{tile}",
        "s2:processing_baseline": "05.09",
        "s2:product_uri": f"S2A_MSIL2A_X_N0509_R{orbit:03}_T{tile}_X.SAFE"}}


class World:
    """Stands in for everything outside the tool and records what it was asked."""

    def __init__(self, monkeypatch):
        self.items, self.hidden, self.fail, self.calls = [], {}, {}, []
        self.alarm, self.wind = True, SimpleNamespace(u=1.5, v=-2.5)
        monkeypatch.setattr(pl.images, "_search", self.search)
        monkeypatch.setattr(pl.images, "_read", self.read)
        monkeypatch.setattr(pl, "load_scene", self.scene)
        monkeypatch.setattr(pl, "load_bands", self.bands)
        monkeypatch.setattr(pl, "wind_at", self.wind_at)
        monkeypatch.setattr(pl.detector, "load_network", lambda: self.calls.append("network"))
        monkeypatch.setattr(pl.detector, "detect", self.detect)
        monkeypatch.setattr(pl.clock, "sleep", lambda s: self.calls.append(("sleep", s)))

    def search(self, lat, lon, start, end):
        self.calls.append(("search", lat, lon, start, end))
        trouble = self.fail.get(end)
        if trouble:
            raise trouble.pop(0) if isinstance(trouble, list) else trouble
        return [i for i in self.items if start <= i["properties"]["datetime"][:10] <= end]

    def read(self, href, lat, lon, size):
        self.calls.append(("read", href))
        classes = np.full((size, size), 4, "uint8")
        hidden = self.hidden.get(href, 0)
        if isinstance(hidden, np.ndarray):
            return hidden
        classes.ravel()[:size * size if hidden == "outside" else hidden] = (
            0 if hidden == "outside" else 9)
        return classes

    def first(self, day, tile, item_ids):
        """The id of the image to load: the first one that fits."""
        return next(i["id"] for i in self.items if i["properties"]["datetime"][:10] == day
                    and i["properties"]["grid:code"] == f"MGRS-{tile}"
                    and (item_ids is None or i["id"] in item_ids))

    def scene(self, lat, lon, day, tile, item_ids=None):
        self.calls.append(("scene", lat, lon, day, tile))
        found = self.first(day, tile, item_ids)
        rng = np.random.default_rng(int(day.replace("-", "")))
        b12 = (0.3 + rng.normal(0, 0.001, (50, 50))).astype("float32")
        return Scene(day, f"{day}T10:00:00Z", found, tile, 8,
                     np.full((50, 50), 0.4, "float32"), b12, np.zeros((50, 50), bool), None)

    def bands(self, lat, lon, day, tile, item_ids=None):
        self.calls.append(("bands", lat, lon, day, tile))
        return SimpleNamespace(day=day, time=f"{day}T10:00:00Z",
                               item_id=self.first(day, tile, item_ids))

    def wind_at(self, lat, lon, time):
        self.calls.append(("wind", lat, lon, time))
        if isinstance(self.wind, Exception):
            raise self.wind
        return self.wind

    def detect(self, day, reference, u, v):
        self.calls.append(("detect", day.day, reference.day, u, v))
        if isinstance(self.alarm, Exception):
            raise self.alarm
        return SimpleNamespace(alarm=self.alarm, score=0.7)


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


TARGET = pl.Target(10.0, 20.0, "2024-06-30", "31SGR", 8)


def before(days, **changes):
    return item(str(dt.date(2024, 6, 30) - dt.timedelta(days=days)), **changes)


def reference_day(world, items):
    world.items = [item("2024-06-30"), *items]
    return pl.fetch(TARGET).reference.day


@pytest.mark.parametrize("hidden, best", [
    ({10: 0, 20: 0}, 10),         # a tie: the nearest
    ({10: 5, 20: 5, 30: 9}, 10),
    ({10: 3, 20: 2, 30: 4}, 20),  # the fewest
    ({10: 1, 90: 0}, 90),         # the last day of the window
    ({10: 1, 91: 0}, 10),         # too long ago
    ({10: "outside", 20: 50}, 20),
])
def test_the_rule_for_the_reference(world, hidden, best):
    items = [before(days) for days in hidden]
    world.hidden = {i["id"]: h for i, h in zip(items, hidden.values())}
    random.Random(1).shuffle(items)
    assert reference_day(world, items) == before(best)["properties"]["datetime"][:10]


def ground(rows, columns, value):
    """The 2 km square around a place: clear, but for one patch."""
    classes = np.full((100, 100), 4, "uint8")
    classes[rows, columns] = value
    return classes


@pytest.mark.parametrize("rows, columns, reaches", [
    (slice(50, None), slice(None), False), (slice(None), slice(50, None), False), (50, 50, False),
    (slice(51, None), slice(None), True), (slice(None), slice(51, None), True),
    (slice(49), slice(None), True), (49, 49, True)])
def test_a_picture_must_reach_the_place_itself(world, rows, columns, reaches):
    edge, cloudy = before(10), before(20)
    world.hidden = {edge["id"]: ground(rows, columns, 0),  # 0: outside the picture
                    cloudy["id"]: ground(slice(60), slice(None), 9)}
    assert reference_day(world, [edge, cloudy]) == ("2024-06-20" if reaches else "2024-06-10")


@pytest.mark.parametrize("value", range(12))
def test_every_kind_of_hidden_pixel_counts(world, value):
    near, far = before(10), before(20)
    world.hidden = {near["id"]: ground(0, slice(5), value), far["id"]: ground(0, slice(3), 9)}
    hidden = value in (0, 1, 3, 8, 9, 10, 11)
    assert reference_day(world, [near, far]) == ("2024-06-10" if hidden else "2024-06-20")


@pytest.mark.parametrize("other_day", [5, 20])
@pytest.mark.parametrize("new, old, best", [
    (ground(0, slice(8), 9), ground(0, slice(0), 9), False),  # the newest version counts,
    (ground(0, slice(1), 9), ground(0, slice(9), 9), True),   # better or worse,
    (ground(0, slice(3), 0), ground(0, slice(8), 9), False),  # unless it is cut off
])
def test_of_two_pictures_of_a_day_the_one_that_is_loaded_counts(world, new, old, best, other_day):
    first, second, other = before(10, name="new"), before(10, name="old"), before(other_day)
    first["properties"]["s2:processing_baseline"] = "05.10"
    world.hidden = {"new": new, "old": old, other["id"]: ground(0, slice(5), 9)}
    for items in ([first, second, other], [second, first, other]):
        assert (reference_day(world, items) == "2024-06-20") == best


def test_the_reference_has_the_same_tile_and_orbit_and_is_earlier(world):
    right = before(50)
    world.hidden = {right["id"]: 999, "31SGR-2024-06-30-R8": 0}
    assert reference_day(world, [before(5, tile="31SGS"), before(6, orbit=9), before(-5),
                                 right]) == "2024-05-11"


def test_days_without_a_reference_or_a_picture(world):
    for items, why in (([item("2024-06-30")], "no earlier picture"),
                       ([before(5)], "lacks the picture"),
                       ([item("2024-06-30", orbit=9), before(5)], "lacks the picture"),
                       ([item("2024-06-30", tile="31SGS"), before(5)], "lacks the picture")):
        world.items = items
        with pytest.raises(NoImageError, match=why):
            pl.fetch(TARGET)


def used(pictures):
    """The ids that (our maths, the network) got, for the day and for its reference."""
    return ((pictures.day.item_id, pictures.day_bands.item_id),
            (pictures.reference.item_id, pictures.reference_bands.item_id))


@pytest.mark.parametrize("day", ["2024-06-30", "2024-06-25"])
def test_a_picture_from_another_orbit_is_not_used(world, day):
    world.items = [item(day, orbit=9), item("2024-06-30"), before(5)]  # the other one first
    assert used(pl.fetch(TARGET)) == (("31SGR-2024-06-30-R8",) * 2, ("31SGR-2024-06-25-R8",) * 2)


@pytest.fixture
def archive(world, monkeypatch):
    """The real loaders on made-up pixels. Returns a function that adds an image."""
    grounds, values = {}, {}

    def read(href, lat, lon, size):
        name, band = href.split("/")
        if band != "scl":
            return np.full((size, size) if band.startswith("swir") else (2 * size, 2 * size),
                           values[name], "uint16")
        start = 250 - size // 2
        return grounds[name][start:start + size, start:start + size]

    def add(day, name, baseline="05.09", value=3000, patches=()):
        new = item(day, name=name)
        new["properties"]["s2:processing_baseline"] = baseline
        new["assets"] = {b: {"href": f"{name}/{b}", "raster:bands": [{"scale": 1e-4, "offset": 0}]}
                         for b in ("scl", *bands.NAMES)}
        grounds[name], values[name] = np.full((500, 500), 4, "uint8"), value
        for rows, columns, kind in patches:
            grounds[name][rows, columns] = kind
        world.items.append(new)

    monkeypatch.setattr(images, "_read", read)
    monkeypatch.setattr(pl, "load_scene", images.load_scene)
    monkeypatch.setattr(pl, "load_bands", bands.load_bands)
    return add


@pytest.mark.parametrize("unusable", [False, True])
@pytest.mark.parametrize("day", ["2024-06-30", "2024-06-20"])
def test_both_checks_get_the_same_version_of_a_picture(archive, day, unusable):
    """The versions differ only in what they cover outside the 2 km square, and in cloud."""
    for other in {"2024-06-30", "2024-06-20"} - {day}:
        archive(other, other)
    archive(day, "old", "05.09", 3000, [(slice(200, 240), slice(200, 300), 9)])  # 40% cloud
    archive(day, "new", "05.10", 4000, [(slice(10), slice(None), 0)])            # no first rows
    if unusable:  # the newest version, but it lacks the place itself
        archive(day, "newest", "05.11", 5000, [(250, 250, 0)])
    archive("2024-06-10", "earlier", patches=[(200, slice(200, 300), 9)])        # 1% cloud
    pictures = pl.fetch(TARGET)
    both = {"2024-06-30": ("2024-06-30",) * 2, "2024-06-20": ("2024-06-20",) * 2,
            day: ("new", "new")}
    assert used(pictures) == (both["2024-06-30"], both["2024-06-20"])
    scene, six = ((pictures.day, pictures.day_bands) if day == TARGET.day
                  else (pictures.reference, pictures.reference_bands))
    assert np.nanmax(scene.b12) == six.values.max() == pytest.approx(0.4)  # the pixels of "new"
    assert scene.bad.sum() == 5000 and not six.bad.any()


@pytest.mark.parametrize("day", ["2024-06-30", "2024-06-20"])
def test_both_checks_get_the_older_version_if_it_shows_more_of_the_place(archive, day):
    for other in {"2024-06-30", "2024-06-20"} - {day}:
        archive(other, other)
    archive(day, "old", "05.09", patches=[(slice(10), slice(None), 0)])
    archive(day, "new", "05.10", patches=[(200, 200, 0)])  # one pixel of the 2 km square
    assert ("old", "old") in used(pl.fetch(TARGET))


@pytest.mark.parametrize("day", ["2024-06-30", "2024-06-20"])
def test_the_real_loaders_never_use_a_picture_from_another_orbit(world, archive, day):
    for own in ("2024-06-30", "2024-06-20"):
        archive(own, own)
    # A newer version, so that it is the one to load if the orbit is not looked at.
    archive(day, "other-orbit", "05.10", 4000)
    world.items[-1]["properties"]["s2:product_uri"] = item(day, orbit=9)["properties"][
        "s2:product_uri"]
    assert used(pl.fetch(TARGET)) == (("2024-06-30",) * 2, ("2024-06-20",) * 2)


def test_the_wind_is_that_of_the_day_itself(world):
    world.items = [item("2024-06-30"), before(5)]
    pictures = pl.fetch(TARGET)
    assert (pictures.day.day, pictures.day_bands.day) == ("2024-06-30", "2024-06-30")
    assert [c for c in world.calls if c[0] == "wind"] == [
        ("wind", 10.0, 20.0, "2024-06-30T10:00:00Z")]


def test_only_hidden_pixels_within_2_km_count(world, monkeypatch):
    cloudy_outside, one_cloud = before(5), before(10)
    ground = {i["id"]: np.full((500, 500), 4, "uint8") for i in (cloudy_outside, one_cloud)}
    ground[cloudy_outside["id"]][:] = 9
    ground[cloudy_outside["id"]][200:300, 200:300] = 4  # 2 km at 20 m
    ground[one_cloud["id"]][200, 299] = 9               # its corner

    def read(href, lat, lon, size):
        start = 250 - size // 2
        return ground[href][start:start + size, start:start + size]
    monkeypatch.setattr(pl.images, "_read", read)
    assert reference_day(world, [cloudy_outside, one_cloud]) == "2024-06-25"
    ground[cloudy_outside["id"]][200, 200:202] = 9
    assert reference_day(world, [cloudy_outside, one_cloud]) == "2024-06-20"


def test_every_picture_is_loaded_once(world):
    world.items = [item("2024-06-30"), before(5), before(10)]
    pl.fetch(TARGET)
    bands = [c[3] for c in world.calls if c[0] == "bands"]
    scenes = [c[3] for c in world.calls if c[0] == "scene"]
    assert bands == ["2024-06-30", "2024-06-25"] and len(scenes) == 2
    assert [c for c in world.calls if c[0] == "read"] == [("read", "31SGR-2024-06-25-R8")]


# --- the two answers ----------------------------------------------------------------------

def test_the_network_gets_the_day_the_reference_and_the_wind(world):
    world.items = [item("2024-06-30"), before(5)]
    pictures = pl.fetch(TARGET)
    assert pl.ask_network(pictures)[0] == pl.LEAK
    assert world.calls[-1] == ("detect", "2024-06-30", "2024-06-25", 1.5, -2.5)
    world.alarm = False
    assert pl.ask_network(pictures)[0] == pl.NO_LEAK
    world.alarm = UnusableImageError("cloud")
    assert pl.ask_network(pictures)[0] == pl.CANT_TELL
    world.wind, world.alarm = NoWindError("none"), True
    assert pl.ask_network(pl.fetch(TARGET))[0] == pl.CANT_TELL


@pytest.mark.parametrize("verdict, answer", [
    ("leaking", pl.LEAK), ("no_leak_seen", pl.NO_LEAK), ("unclear", pl.CANT_TELL)])
def test_the_words_of_our_maths(world, monkeypatch, verdict, answer):
    world.items = [item("2024-06-30"), before(5)]
    monkeypatch.setattr(pl, "judge", lambda plume: verdict)
    assert pl.ask_maths(pl.fetch(TARGET))[0] == answer


def test_our_maths_on_a_plume_a_swapped_pair_and_cloud(world):
    world.items = [item("2024-06-30"), before(5)]
    p = pl.fetch(TARGET)
    p.day.b12[18:33, 22:37] *= 0.9
    assert pl.ask_maths(p)[0] == pl.LEAK
    p.day, p.reference = p.reference, p.day
    assert pl.ask_maths(p)[0] != pl.LEAK
    p.day.bad[:] = True
    assert pl.ask_maths(p)[0] == pl.CANT_TELL


def test_our_maths_looks_for_a_plume_at_the_place(world, monkeypatch):
    world.items = [item("2024-06-30"), before(5)]
    p = pl.fetch(TARGET)
    for scene in (p.day, p.reference):  # not square, so that rows and columns cannot be swapped
        scene.b11, scene.b12, scene.bad = scene.b11[:40], scene.b12[:40], scene.bad[:40]
    find, asked = pl.find_plume, []
    monkeypatch.setattr(pl, "find_plume", lambda signal, pixel_m, source: (
        asked.append((signal.shape, pixel_m, source)), find(signal, pixel_m, source))[1])
    pl.ask_maths(p)
    assert asked == [((40, 50), 20, (20, 25))]


# --- run ----------------------------------------------------------------------------------

def make_pick(folder, days, **changes):
    """A pick of one case per day, every second one a leak."""
    cases = [{"case": f"{n:03}", "place": f"p{n}", "lat": 10.0 + n, "lon": 20.0, "day": day,
              "tile": "31SGR", "orbit": 8, "country": "Nowhere", "leak": n % 2 == 0,
              "tonnes_per_hour": 3.0, **changes} for n, day in enumerate(days)]
    path = folder / "pick.json"
    path.write_text(json.dumps({"practice": False, "seed": 1, "cases": cases}))
    return path, pl.read_pick(path)[1]


DAYS = ["2024-06-10", "2024-06-15", "2024-06-20", "2024-06-25"]


@pytest.fixture
def ready(world, tmp_path):
    world.items = [item(d) for d in ("2024-06-05", *DAYS)]
    return world, *make_pick(tmp_path, DAYS), tmp_path / "results.json"


def results(path):
    return json.loads(path.read_text())["results"]


def searched(world):
    return [c[4] for c in world.calls if c[0] == "search"]


def test_a_label_never_reaches_the_engine(ready, tmp_path):
    """With every label turned around, the engine is asked the same and answers the same."""
    world, path, sha256, out = ready
    asked = []
    for name, changes in (("one", {"leak": True, "tonnes_per_hour": 50.0, "country": "A"}),
                          ("two", {"leak": False, "tonnes_per_hour": 0.0, "country": "B"})):
        world.calls.clear()
        path, sha256 = make_pick(tmp_path, DAYS, **changes)
        out = tmp_path / name
        pl.run(path, sha256, out)
        asked.append((sorted(map(str, world.calls)), results(out)))
    assert asked[0] == asked[1] and len(asked[0][1]) == 4
    assert set(pl.Target.__dataclass_fields__) == {"lat", "lon", "day", "tile", "orbit"}
    assert not any(word in out.read_text() for word in ("lat", "tonnes", "country"))


def spoil(path, number, **changes):
    """Change one case of a pick, "missing" takes a name out. Returns the new SHA-256."""
    pick = json.loads(path.read_text())
    case = {**pick["cases"][number], **changes}
    pick["cases"][number] = {k: v for k, v in case.items() if v != "missing"}
    path.write_text(json.dumps(pick))
    return pl.read_pick(path)[1]


BAD_PICKS = [
    ({"case": "000"}, "the pick has a case twice"),
    *(({"tonnes_per_hour": size}, "case 002 of the pick is a leak without a usable size")
      for size in ("missing", None, "3.0", "", True, [3.0], 0, -1.5,
                   float("nan"), float("inf"), float("-inf"))),
    *(({"leak": leak}, "the leak label of case 002 in the pick is not true or false")
      for leak in (None, 1, 0, "True", "false", "")),
]


@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.parametrize("changes, message", BAD_PICKS)
def test_run_refuses_what_score_refuses_before_it_starts(ready, monkeypatch, changes, message,
                                                         answered):
    world, path, sha256, out = ready
    if answered:
        pl.run(path, sha256, out, limit=1)
    sha256 = spoil(path, 2, **changes)
    if answered:  # answers to this very pick, so that only the pick is wrong
        out.write_text(json.dumps({**json.loads(out.read_text()), "pick": sha256}))
    world.calls.clear()
    monkeypatch.setattr(pl.detector, "load_network", lambda: pytest.fail("loaded the network"))
    files = lambda: {p: p.read_bytes() for p in path.parent.iterdir() if p.is_file()}
    before = files()
    with pytest.raises(ValueError, match=message) as refused:
        pl.run(path, sha256, out)
    assert world.calls == [] and files() == before
    if answered:
        with pytest.raises(ValueError) as scored:
            pl.score(path, out)
        assert str(scored.value) == str(refused.value)


def test_a_refused_pick_makes_no_folder(ready, tmp_path):
    world, path, _, _ = ready
    sha256 = spoil(path, 2, case="000")
    with pytest.raises(SystemExit, match="error: ValueError: the pick has a case twice"):
        pl.main(["run", "--pick", str(path), "--sha256", sha256,
                 "--out", str(tmp_path / "new" / "results.json")])
    assert world.calls == [] and not (tmp_path / "new").exists()


@pytest.mark.parametrize("size", ["missing", None, 0, float("nan")])
def test_run_needs_no_size_of_a_day_without_a_leak(ready, size):
    _, path, _, out = ready
    assert pl.run(path, spoil(path, 1, tonnes_per_hour=size), out) == 0
    assert pl.score(path, out)["finished"]


def test_cases_with_other_ids_may_be_of_the_same_day(ready):
    """Only the ID says which case it is, and it counts letter for letter."""
    _, path, _, out = ready
    first = json.loads(path.read_text())["cases"][0]
    assert pl.run(path, spoil(path, 2, **{**first, "case": " 000"}), out) == 0
    assert pl.score(path, out)["finished"]


def test_only_the_locked_pick_is_run(ready):
    world, path, sha256, out = ready
    path.write_text(path.read_text().replace("2024-06-10", "2024-06-15"))
    with pytest.raises(ValueError, match="not the locked pick"):
        pl.run(path, sha256, out)
    assert not world.calls and not out.exists()


def test_a_stopped_run_goes_on_where_it_was(ready, monkeypatch):
    world, path, sha256, out = ready
    assert pl.run(path, sha256, out, limit=1) == 3
    assert searched(world) == DAYS[:1]
    first = results(out)

    save, saves = pl.write, []
    def stop_after_one(*given):
        if saves:
            raise KeyboardInterrupt
        saves.append(save(*given))
    monkeypatch.setattr(pl, "write", stop_after_one)
    with pytest.raises(KeyboardInterrupt):
        pl.run(path, sha256, out)
    assert len(results(out)) == 2 and results(out).items() >= first.items()

    monkeypatch.setattr(pl, "write", save)
    world.calls.clear()
    assert pl.run(path, sha256, out) == 0
    assert len(searched(world)) == 2 and world.calls.count("network") == 1
    assert len(results(out)) == 4 and results(out).items() >= first.items()
    world.calls.clear()
    assert pl.run(path, sha256, out) == 0 and world.calls == []


def test_saved_cant_tell_answers_are_kept_when_a_run_goes_on(ready):
    world, path, sha256, out = ready
    ids = {"day_image": "a", "reference_image": "b"}
    kept = {"000": {"maths": pl.CANT_TELL, "network": pl.LEAK, **ids},
            "001": {"maths": pl.NO_LEAK, "network": pl.CANT_TELL, **ids},
            "002": {"maths": pl.CANT_TELL, "network": pl.CANT_TELL, **ids}}
    out.write_text(json.dumps({"pick": sha256, "engine": pl.engine_version(), "results": kept}))
    assert pl.run(path, sha256, out) == 0
    assert searched(world) == DAYS[3:]
    assert results(out).items() >= kept.items() and len(results(out)) == 4
    assert pl.score(path, out)["finished"] and pl.run(path, sha256, out) == 0


def test_a_stop_starts_no_new_downloads(ready, monkeypatch):
    world, path, sha256, out = ready
    asked, stopped, fetch = [], threading.Event(), pl.fetch_patiently

    class Pool(pl.ThreadPoolExecutor):
        def shutdown(self, wait=True, **options):
            super().shutdown(wait=False, **options)
            stopped.set()
            super().shutdown(wait=wait)

    def fetch_slowly(target):
        asked.append(target.day)
        if len(asked) > 1:  # still at work when the stop comes
            assert stopped.wait(60)
        return fetch(target)

    def stop(*given):
        raise KeyboardInterrupt
    monkeypatch.setattr(pl, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(pl, "DOWNLOADS", 1)
    monkeypatch.setattr(pl, "fetch_patiently", fetch_slowly)
    monkeypatch.setattr(pl, "write", stop)
    with pytest.raises(KeyboardInterrupt):
        pl.run(path, sha256, out)
    assert asked in (DAYS[:1], DAYS[:2])


@pytest.mark.parametrize("key, word", [("pick", "another pick"), ("engine", "another version")])
def test_results_are_never_mixed(ready, key, word):
    world, path, sha256, out = ready
    pl.run(path, sha256, out, limit=1)
    saved = json.loads(out.read_text())
    out.write_text(json.dumps({**saved, key: "x"}))
    with pytest.raises(ValueError, match=word):
        pl.run(path, sha256, out)


def test_answers_are_never_saved_in_a_git_folder(ready, git_folder):
    world, path, sha256, _ = ready
    for out in paths_into(git_folder):
        with pytest.raises(ValueError, match="outside the repository"):
            pl.run(path, sha256, out)
    assert not world.calls and len(list(git_folder.rglob("*.json*"))) == 0


BAD_IDS = ("null", "5", "true", '["a"]', '{"id": "a"}', '""', '" "')
DAMAGED = ["", "{", "[]", "null", '{"results": {}}', '{"pick": P, "engine": E}',
           *(f'{{"pick": P, "engine": E, "results": {r}}}' for r in (
               "null", "[]", '{"000": null}', '{"000": []}', '{"000": {"maths": "leak"}}',
               '{"000": {"maths": [], "network": "leak"}}',
               '{"000": {"error": "download failed", "maths": "leak"}}',
               '{"000": {"error": "download failed", "network": "leak"}}',
               '{"000": {"error": "down", "maths": "leak", "network": "leak"}}',
               '{"000": {"error": null, "maths": "leak", "network": "leak"}}',
               '{"000": {"error": null}}', '{"000": {"error": ["down"]}}',
               '{"000": {"maths": "not a verdict", "network": "invalid"}}',
               '{"000": {"maths": "leak", "network": "invalid"}}',
               '{"000": {"maths": "Leak", "network": "leak"}}',
               '{"000": {"maths": "no picture", "network": "leak"}}',
               '{"000": {"maths": "can\'t tell", "network": "no picture"}}',
               '{"000": {"maths": "error", "network": "error"}}'))]
# Image IDs of a wrong type, half a pair, and IDs that do not fit the answer.
DAMAGED += [f'{{"pick": P, "engine": E, "results": {{"000": {{{r}}}}}}}' for r in (
    *(f'"maths": "leak", "network": "leak", {ids}' for ids in (
        *(f'"day_image": {bad}, "reference_image": "b"' for bad in BAD_IDS),
        *(f'"day_image": "a", "reference_image": {bad}' for bad in BAD_IDS),
        '"day_image": null, "reference_image": null',
        '"day_image": "a"', '"reference_image": "b"')),
    *(f'"maths": "no picture", "network": "no picture", {ids}' for ids in (
        '"day_image": 5, "reference_image": null', '"day_image": "a", "reference_image": "b"',
        '"day_image": null')),
    '"error": "down", "day_image": "a", "reference_image": "b"')]
# One answer names its images and another does not.
DAMAGED += ['{"pick": P, "engine": E, "results": {"000": {"maths": "leak", "network": "leak"}, '
            '"001": {"maths": "leak", "network": "leak", "day_image": "a", '
            '"reference_image": "b"}}}']


@pytest.mark.parametrize("text", DAMAGED)
def test_damaged_answers_are_an_error_and_are_kept(ready, text):
    world, path, sha256, out = ready
    text = text.replace("P", f'"{sha256}"').replace("E", f'"{pl.engine_version()}"')
    out.write_text(text)
    for command in (["run", "--sha256", sha256, "--out", str(out)],
                    ["score", "--results", str(out)]):
        with pytest.raises(SystemExit, match="results.json is damaged or is not a file of answers"):
            pl.main([*command, "--pick", str(path)])
    assert out.read_text() == text and not world.calls


ONE, TWO = ('{"maths": "leak", "network": "leak", "why": ""}',
            '{"maths": "no leak", "network": "no leak", "why": ""}')
TWICE = [(f'{{"pick": P, "engine": E, "results": {{{r}}}}}', name) for r, name in (
    (f'"000": {ONE}, "000": {TWO}', "000"), (f'"000": {ONE}, "000": {ONE}', "000"),
    (f'"000": {ONE}, "001": {ONE}, "\\u0030\\u0030\\u0030": {TWO}', "000"),
    ('"000": {"error": "down"}, "000": ' + ONE, "000"),
    ('"000": {"maths": "leak", "maths": "no leak", "network": "leak"}', "maths"))]
TWICE += [(f'{{"pick": P, "engine": E, "results": {{"000": {ONE}}}, "results": {{}}}}', "results")]


@pytest.mark.parametrize("text, name", TWICE)
def test_two_answers_to_one_case_are_an_error(ready, text, name):
    world, path, sha256, out = ready
    text = text.replace("P", f'"{sha256}"').replace("E", f'"{pl.engine_version()}"')
    out.write_text(text)
    for command in (["run", "--sha256", sha256, "--out", str(out)],
                    ["score", "--results", str(out)]):
        with pytest.raises(SystemExit, match=f'results.json has "{name}" twice'):
            pl.main([*command, "--pick", str(path)])
    assert out.read_text() == text and not world.calls


def test_a_run_never_changes_a_file_that_is_not_its_answers(ready, tmp_path):
    world, path, sha256, out = ready
    lock = out.with_name("results.json.lock")
    for other, data in ((path, path.read_bytes()), (tmp_path / "test.csv", b"a,b\n1,2\n"),
                        (tmp_path / "raw", b"\xff\x00"), (lock, b"mine")):
        other.write_bytes(data)
        with pytest.raises(SystemExit, match="is not a file of answers"):
            pl.main(["run", "--sha256", sha256, "--out", str(other), "--pick", str(path)])
        assert other.read_bytes() == data
    assert pl.run(path, sha256, out) == 0 and lock.read_bytes() == b"mine"


def test_a_second_run_at_the_same_time_is_refused(ready, monkeypatch):
    world, path, sha256, out = ready
    refused = []

    def start_another():
        if not refused:
            refused.append("no")
            with pytest.raises(ValueError, match="another run is using results.json"):
                pl.run(path, sha256, out)
            refused.append("yes")
    monkeypatch.setattr(pl.detector, "load_network", start_another)
    assert pl.run(path, sha256, out) == 0
    assert refused == ["no", "yes"] and len(searched(world)) == 4


def test_a_killed_run_does_not_lock_the_answers(ready):
    world, path, sha256, out = ready
    code = ("import pathlib, sys, time\nfrom ch4se import past_leaks as pl\n"
            "with pl.only_run(pathlib.Path(sys.argv[1])):\n"
            "    print('locked', flush=True)\n    time.sleep(60)")
    other = subprocess.Popen([sys.executable, "-B", "-c", code, str(out)], text=True,
                             stdout=subprocess.PIPE, cwd=pl.REPO / "engine")
    try:
        assert other.stdout.readline() == "locked\n"
        with pytest.raises(ValueError, match="another run"):
            pl.run(path, sha256, out)
    finally:
        other.kill()
        other.communicate()
    assert pl.run(path, sha256, out) == 0


def test_days_that_fail_do_not_hold_up_the_others(ready):
    world, path, sha256, out = ready
    world.fail = {DAYS[0]: KeyError("scl"), DAYS[1]: KeyError("scl")}
    assert [pl.run(path, sha256, out, limit=2) for _ in range(2)] == [4, 2]
    world.fail.clear()
    assert pl.run(path, sha256, out, limit=2) == 0  # and then they are tried again


def test_a_change_in_any_file_is_another_version_of_the_engine(tmp_path, monkeypatch):
    for file in Path(pl.__file__).parent.glob("*.py"):
        shutil.copy(file, tmp_path)
    monkeypatch.setattr(pl, "__file__", str(tmp_path / "past_leaks.py"))
    versions = [pl.engine_version()]
    files = sorted(tmp_path.glob("*.py"))
    for file in files:
        file.write_bytes(file.read_bytes() + b"# changed\n")
        versions.append(pl.engine_version())
    assert len(files) > 5 and len(set(versions)) == len(files) + 1


def test_internet_trouble_is_tried_again(ready):
    world, path, sha256, out = ready
    world.fail[DAYS[0]] = [RuntimeError("down"), OSError("reset")]
    assert pl.run(path, sha256, out, limit=1) == 3
    assert results(out)["000"]["network"] == pl.LEAK
    assert [c for c in world.calls if c[0] == "sleep"] == [("sleep", 5), ("sleep", 15)]


@pytest.mark.parametrize("trouble", [RuntimeError("down"), KeyError("scl"), OSError("reset")])
def test_lasting_trouble_is_an_error_and_not_an_answer(ready, trouble):
    world, path, sha256, out = ready
    world.fail[DAYS[1]] = trouble
    assert pl.run(path, sha256, out) == 1
    assert set(results(out)["001"]) == {"error"}
    total = pl.score(path, out)
    days = total["methods"]["maths"]["no_leak_days"]
    assert (days["days"], days["judged"] + days["cant_tell"], days["error"]) == (2, 1, 1)
    assert total["finished"] is False and "NOT FINISHED: 1 days" in pl.table(total)

    world.fail.clear()
    world.calls.clear()
    assert pl.run(path, sha256, out) == 0
    assert searched(world) == [DAYS[1]] and pl.score(path, out)["finished"] is True


def test_trouble_with_an_answer_is_an_error_too(ready):
    world, path, sha256, out = ready
    world.alarm = ValueError("odd picture")
    assert pl.run(path, sha256, out) == 4
    assert all(set(r) == {"error"} for r in results(out).values())


def test_a_missing_picture_is_not_an_error(ready):
    world, path, sha256, out = ready
    world.items = world.items[:-1]
    assert pl.run(path, sha256, out) == 0
    last = results(out)["003"]
    assert last["maths"] == last["network"] == pl.NO_PICTURE
    assert not any(c[0] == "sleep" for c in world.calls)
    assert pl.run(path, sha256, out) == 0  # a saved "no picture" is an answer too


def saved_images(path):
    return {case: (r["day_image"], r["reference_image"]) for case, r in results(path).items()}


def test_every_answer_names_the_images_that_were_loaded(world, archive, tmp_path):
    for day in ("2024-06-20", "2024-06-30"):  # the newest version lacks the place itself
        archive(day, f"{day}-old", "05.09")
        archive(day, f"{day}-used", "05.10")
        archive(day, f"{day}-cut", "05.11", patches=[(250, 250, 0)])
    path, sha256 = make_pick(tmp_path, ["2024-06-30"])
    assert pl.run(path, sha256, tmp_path / "results.json") == 0
    assert saved_images(tmp_path / "results.json") == {"000": ("2024-06-30-used",
                                                               "2024-06-20-used")}


def test_an_image_that_was_not_loaded_is_saved_as_null(ready, monkeypatch):
    world, path, sha256, out = ready
    world.items = [item(day) for day in DAYS[:3]]  # nothing before the first, and no last day
    load = pl.load_pair

    def load_all_but_one(target, day, item_ids):
        if (target.day, day) == (DAYS[2], DAYS[1]):
            raise NoImageError("gone")
        return load(target, day, item_ids)
    monkeypatch.setattr(pl, "load_pair", load_all_but_one)
    assert pl.run(path, sha256, out) == 0
    first, second, third = (item(day)["id"] for day in DAYS[:3])
    assert saved_images(out) == {"000": (first, None), "001": (second, first),
                                 "002": (third, None), "003": (None, None)}
    world.calls.clear()
    assert pl.run(path, sha256, out) == 0 and world.calls == []


def test_answers_without_image_ids_are_scored_but_not_continued(ready):
    world, path, sha256, out = ready
    world.items = world.items[:-1]
    pl.run(path, sha256, out)
    total, saved = pl.score(path, out), json.loads(out.read_text())
    for answer in saved["results"].values():
        del answer["day_image"], answer["reference_image"]
    old = json.dumps({**saved, "engine": "older"})
    out.write_text(old)
    assert pl.score(path, out) == {**total, "engine_sha256": "older"}
    with pytest.raises(ValueError, match="another version of the engine"):
        pl.run(path, sha256, out)
    assert out.read_text() == old


@pytest.mark.parametrize("limit, others", [
    (1, {}), (1, {"001": {"error": "down"}}), (None, {})])  # the last one has every answer
def test_answers_of_this_version_without_image_ids_are_not_continued(ready, limit, others):
    """Going on would add answers with IDs, and no step reads a file that has both kinds."""
    world, path, sha256, out = ready
    pl.run(path, sha256, out, limit)
    saved = json.loads(out.read_text())
    for answer in saved["results"].values():
        del answer["day_image"], answer["reference_image"]
    saved["results"] |= others
    out.write_text(json.dumps(saved))
    old = out.read_bytes()
    world.calls.clear()
    with pytest.raises(ValueError, match="results.json has answers without image IDs"):
        pl.run(path, sha256, out)
    assert out.read_bytes() == old and not world.calls


@pytest.mark.parametrize("row", [
    {"error": "down"},
    {"maths": "leak", "network": "leak", "day_image": "a", "reference_image": "b"}])
def test_answers_to_a_case_that_is_not_in_the_pick_are_not_continued(ready, row):
    """The score refuses them too. Cases of the pick beyond this run's limit are fine."""
    world, path, sha256, out = ready
    pl.run(path, sha256, out, limit=2)
    good = out.read_bytes()
    saved = json.loads(good)
    saved["results"]["999"] = row
    out.write_text(json.dumps(saved))
    old = out.read_bytes()
    world.calls.clear()
    with pytest.raises(ValueError, match="results.json has cases that are not in the pick"):
        pl.run(path, sha256, out, limit=1)
    assert out.read_bytes() == old and not world.calls
    out.write_bytes(good)
    assert pl.run(path, sha256, out, limit=1) == 1 and pl.score(path, out)["to_run_again"] == 1


# --- score --------------------------------------------------------------------------------

Y, N, C, P = pl.LEAK, pl.NO_LEAK, pl.CANT_TELL, pl.NO_PICTURE
# (is a leak, t/h, maths, network); one error and one day that was never run.
DONE = [
    (True, 0.5, Y, Y), (True, 1.999, N, Y), (True, 2.0, Y, C), (True, 4.9, N, N),
    (True, 5.0, N, C), (True, 90.0, C, Y), (True, 3.0, P, P), (True, 3.0, None, None),
    (False, 0.0, Y, N), (False, 0.0, N, N), (False, 0.0, C, N), (False, 0.0, C, C),
    (False, 0.0, Y, Y), (False, 0.0, "missing", None),
]


@pytest.fixture
def scored(tmp_path):
    cases, answers = [], {}
    for n, (leak, tonnes, maths, network) in enumerate(DONE):
        cases.append({"case": str(n), "place": "secret-place", "lat": 12.345678, "lon": 1.0,
                      "day": "2024-06-10", "leak": leak, "tonnes_per_hour": tonnes})
        if maths is None:
            answers[str(n)] = {"error": "down"}
        elif maths != "missing":
            answers[str(n)] = {"maths": maths, "network": network, "why": ""}
    path = tmp_path / "pick.json"
    path.write_text(json.dumps({"practice": False, "seed": 1, "cases": cases}))
    out = tmp_path / "results.json"
    out.write_text(json.dumps({"pick": pl.read_pick(path)[1], "engine": "e", "results": answers}))
    return path, out


@pytest.mark.parametrize("method, leaks, no_leaks", [
    # alarms, judged, can't tell, no picture, error, not run: counted by hand from DONE
    ("maths", (2, 5, 1, 1, 1, 0), (2, 3, 2, 0, 0, 1)),
    ("network", (3, 4, 2, 1, 1, 0), (1, 4, 1, 0, 0, 1)),
    ("both", (1, 4, 2, 1, 1, 0), (1, 4, 1, 0, 0, 1)),
    ("either", (4, 5, 1, 1, 1, 0), (2, 3, 2, 0, 0, 1)),
])
def test_the_score_of_a_small_example(scored, method, leaks, no_leaks):
    total = pl.score(*scored)["methods"][method]
    names = ("alarms", "judged", "cant_tell", "no_picture", "error", "not_run")
    for group, expected, days in (("leak_days", leaks, 8), ("no_leak_days", no_leaks, 6)):
        assert tuple(total[group][n] for n in names) == expected
        assert total[group]["days"] == days == sum(expected[1:])
        assert total[group]["percent_of_judged"] == pytest.approx(100 * expected[0] / expected[1])
        assert total[group]["with_picture"] == expected[1] + expected[2]
        assert total[group]["percent"] == pytest.approx(100 * expected[0] / sum(expected[1:3]))


def test_days_that_cannot_be_judged_lower_the_main_figure():
    total = pl.count([Y] * 6 + [N] + [C] * 26 + [P] * 3 + [pl.ERROR] * 2 + [pl.NOT_RUN])
    assert [total[n] for n in ("alarms", "with_picture", "judged", "days")] == [6, 33, 7, 39]
    assert total["percent"] == pytest.approx(18.18, abs=0.01)
    assert (total["percent_low"], total["percent_high"]) == pytest.approx((8.61, 34.39), abs=0.01)
    assert total["percent_of_judged"] == pytest.approx(85.71, abs=0.01)
    assert (total["percent_of_judged_low"], total["percent_of_judged_high"]) == pytest.approx(
        (48.69, 97.43), abs=0.01)
    assert (total["no_picture"], total["error"], total["not_run"]) == (3, 2, 1)


def test_leaks_by_size(scored):
    sizes = pl.score(*scored)["methods"]["network"]["leak_days_by_size"]
    assert {k: (v["alarms"], v["judged"], v["days"]) for k, v in sizes.items()} == {
        "under 2 t/h": (2, 2, 2), "2 to 5 t/h": (0, 1, 4), "5 t/h or more": (1, 1, 2)}


@pytest.mark.parametrize("hits, n, low, high", [
    (3, 5, 23.07, 88.24), (1, 4, 4.56, 69.94), (0, 10, 0, 27.75), (10, 10, 72.25, 100)])
def test_wilson(hits, n, low, high):
    assert pl.wilson(hits, n) == pytest.approx((low, high), abs=0.01)


def test_the_table_and_the_json_show_every_day_but_no_place(scored, tmp_path, capsys):
    path, out = scored
    pl.main(["score", "--pick", str(path), "--results", str(out),
             "--json", str(tmp_path / "total.json")])
    text, saved = capsys.readouterr().out, (tmp_path / "total.json").read_text()
    lines = [" ".join(line.split()) for line in text.splitlines()]
    middle = next(n for n, line in enumerate(lines) if line.startswith("SECOND FIGURE"))
    main, second = lines[:middle], lines[middle:]
    leaks, false = (next(n for n, line in enumerate(main) if line.startswith(title))
                    for title in ("LEAKS FOUND", "FALSE ALARMS"))
    assert main[leaks + 1:leaks + 5] == [
        "our maths 2/6 = 33% 10% to 70% 1 1 1 0 8", "UN network 3/6 = 50% 19% to 81% 2 1 1 0 8",
        "both say leak 1/6 = 17% 3% to 56% 2 1 1 0 8",
        "either says leak 4/6 = 67% 30% to 90% 1 1 1 0 8"]
    assert main[false + 1:false + 5] == [
        "our maths 2/5 = 40% 12% to 77% 2 0 0 1 6", "UN network 1/5 = 20% 4% to 62% 1 0 0 1 6",
        "both say leak 1/5 = 20% 4% to 62% 1 0 0 1 6",
        "either says leak 2/5 = 40% 12% to 77% 2 0 0 1 6"]
    assert second[3:5] == ["our maths 2/5 = 40% 12% to 77% 2/3 = 67% 21% to 94%",
                           "UN network 3/4 = 75% 30% to 95% 1/4 = 25% 5% to 70%"]
    assert second[1] == pl.WHY_JUDGED and pl.WHY_JUDGED in json.loads(saved)["second_figure"]
    assert "NOT FINISHED: 2 days" in text and "DRY RUN" not in text
    assert json.loads(saved) == pl.score(path, out)
    for secret in ("secret", "12.34", "2024", "Nowhere"):
        assert secret not in saved and secret not in text


def test_the_score_never_shows_an_image_id(ready, tmp_path, capsys):
    world, path, sha256, out = ready
    pl.run(path, sha256, out)
    capsys.readouterr()
    pl.main(["score", "--pick", str(path), "--results", str(out),
             "--json", str(tmp_path / "total.json")])
    text = capsys.readouterr().out + (tmp_path / "total.json").read_text()
    ids = {i for pair in saved_images(out).values() for i in pair}
    assert len(ids) == 5 and not any(i in text for i in ids) and "_image" not in text


def test_the_score_never_replaces_the_answers_or_the_pick(scored, tmp_path, capsys):
    path, out = scored
    before = path.read_bytes(), out.read_bytes()
    (tmp_path / "symlink.json").symlink_to(out)
    os.link(out, tmp_path / "hardlink.json")
    for bad in (out, tmp_path / "symlink.json", tmp_path / "hardlink.json", *other_case(out),
                path, *other_case(path)):
        with pytest.raises(SystemExit, match="is the pick or the answers"):
            pl.main(["score", "--pick", str(path), "--results", str(out), "--json", str(bad)])
        assert (path.read_bytes(), out.read_bytes()) == before
    assert capsys.readouterr().out == ""


def save_score(scored, out):
    path, answers = scored
    pl.main(["score", "--pick", str(path), "--results", str(answers), "--json", str(out)])


def changed(total, **changes):
    """A score in which one value of our maths on leak days is something else."""
    methods = total["methods"]
    maths = {**methods["maths"], "leak_days": {**methods["maths"]["leak_days"], **changes}}
    return {**total, "methods": {**methods, "maths": maths}}


def foreign_files(total):
    """{name: content} of files that are not a score of this tool."""
    text = json.dumps(total)
    others = [{}, [], None, 1, "x", [total], {"score": total}, {**total, "notes": "mine"},
              {**total, "methods": {}}, {**total, "methods": None}, {**total, "finished": 1},
              {name: value for name, value in total.items() if name != "engine_sha256"},
              changed(total, alarms="2"), changed(total, alarms=True), changed(total, notes=1)]
    return {"test.csv": b"isplume,satellite\nTrue,S2A\n", "notes.txt": b"mine", "empty": b"",
            "picture.png": b"\x89PNG\r\n\x1a\n\xff\x00", "deep.json": b"[" * 100_000,
            "score.json": b'{"methods": {}}', "cut.json": text[:-1].encode(),
            "utf-16.json": text.encode("utf-16"),
            "twice.json": (text[:-1] + ', "finished": true}').encode(),
            "pick.json": b'{"practice": false, "seed": 1, "cases": []}',
            "answers.json": b'{"pick": "x", "engine": "e", "results": {}}',
            **{f"{n}.json": json.dumps(other).encode() for n, other in enumerate(others)}}


def test_the_score_replaces_no_file_but_an_earlier_score(scored, tmp_path, capsys):
    folder = tmp_path / "mine"
    (folder / "a folder").mkdir(parents=True)
    files = foreign_files(pl.score(*scored))
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / "link").symlink_to(folder / "test.csv")
    os.mkfifo(folder / "pipe")  # reading it would never end
    names = sorted(file.name for file in folder.iterdir())
    for name in names:
        with pytest.raises(SystemExit, match="exists and is not an earlier score") as error:
            save_score(scored, folder / name)
        assert "\n" not in str(error.value)
    assert sorted(file.name for file in folder.iterdir()) == names
    assert {name: (folder / name).read_bytes() for name in files} == files
    assert (folder / "link").is_symlink() and capsys.readouterr().out == ""


def test_the_score_never_replaces_a_file_it_cannot_read(scored, tmp_path, monkeypatch):
    out = tmp_path / "total.json"
    save_score(scored, out)
    before, read = out.read_bytes(), Path.read_text

    def refuse(path, **options):  # chmod would not stop the administrator of a computer
        if path.name == out.name:
            raise PermissionError("no")
        return read(path, **options)
    monkeypatch.setattr(Path, "read_text", refuse)
    with pytest.raises(SystemExit, match="total.json exists and is not an earlier score"):
        save_score(scored, out)
    assert out.read_bytes() == before


def test_an_earlier_score_is_replaced(scored, tmp_path):
    """Under any name, through a link, and if it is of another pick with no day judged."""
    path, answers = scored
    total, out = pl.score(path, answers), tmp_path / "any name.txt"
    (tmp_path / "link").symlink_to(out)
    earlier = {**total, "practice": True, "finished": True, "pick_sha256": "other"}
    for old in (earlier, changed(earlier, alarms=0, percent=None, percent_low=None)):
        out.write_text(json.dumps(old))
        save_score(scored, tmp_path / "link")
        assert json.loads(out.read_text()) == total and (tmp_path / "link").is_symlink()

    saved = json.loads(answers.read_text())
    answers.write_text(json.dumps({**saved, "results": {}}))  # every percentage is null
    save_score(scored, out)
    assert json.loads(out.read_text())["methods"]["maths"]["leak_days"]["percent"] is None
    answers.write_text(json.dumps(saved))
    save_score(scored, out)
    assert json.loads(out.read_text()) == total


def test_the_score_is_never_saved_in_a_git_folder(scored, git_folder):
    path, out = scored
    for bad in paths_into(git_folder):
        with pytest.raises(SystemExit, match="outside the repository"):
            pl.main(["score", "--pick", str(path), "--results", str(out), "--json", str(bad)])
    assert len(list(git_folder.rglob("*.json"))) == 0


def test_practice_is_never_shown_as_a_result(scored):
    total = {**pl.score(*scored), "practice": True}
    assert pl.table(total).startswith("DRY RUN on training places")


def test_the_score_refuses_results_that_do_not_fit(scored):
    path, out = scored
    saved = json.loads(out.read_text())
    for change, word in (({"pick": "x"}, "another pick"),
                         ({"results": {"99": {"error": "x"}}}, "not in the pick"),
                         ({"results": {"1": {"maths": "maybe", "network": Y}}}, "is damaged")):
        out.write_text(json.dumps({**saved, **change}))
        with pytest.raises(ValueError, match=word):
            pl.score(path, out)


def change_case(scored, number, **changes):
    """Change one case of the pick and lock it again. "missing" takes a value away."""
    path, out = scored
    pick, saved = json.loads(path.read_text()), json.loads(out.read_text())
    case = {**pick["cases"][number], **changes}
    pick["cases"][number] = {k: v for k, v in case.items() if v != "missing"}
    path.write_text(json.dumps(pick))
    out.write_text(json.dumps({**saved, "pick": pl.read_pick(path)[1]}))
    return ["score", "--pick", str(path), "--results", str(out)]


@pytest.mark.parametrize("size", ["missing", None, "3.0", "", True, [3.0], 0, -1.5,
                                  float("nan"), float("inf"), float("-inf")])
def test_the_score_refuses_a_leak_without_a_usable_size(scored, capsys, size):
    command = change_case(scored, 2, tonnes_per_hour=size)
    with pytest.raises(SystemExit, match="case 2 of the pick is a leak without a usable size"):
        pl.main(command)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("size", ["missing", None])
def test_the_score_needs_no_size_of_a_day_without_a_leak(scored, size):
    methods = pl.score(*scored)["methods"]
    change_case(scored, 8, tonnes_per_hour=size)
    assert pl.score(*scored)["methods"] == methods


@pytest.mark.parametrize("changes, message", [
    ({"case": "3"}, "the pick has a case twice"),
    *(({"leak": leak}, "the leak label of case 2 in the pick is not true or false")
      for leak in (None, 1, 0, "True", "false", "")),
])
def test_the_score_refuses_a_damaged_pick(scored, changes, message):
    command = change_case(scored, 2, **changes)
    saved = json.loads(scored[1].read_text())
    del saved["results"]["2"]  # so that only the pick is wrong
    scored[1].write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match=message):
        pl.main(command)


def score_text(scored, text):
    """The command to score a pick with this text, before any day was run."""
    path, out = scored
    path.write_text(text)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    out.write_text(json.dumps({"pick": sha256, "engine": "e", "results": {}}))
    return ["score", "--pick", str(path), "--results", str(out)]


@pytest.mark.parametrize("old, new, name", [
    ('"leak": true', '"leak": true, "leak": false', "leak"),
    ('"cases": [', '"cases": [], "cases": [', "cases"),
    ('"practice": false', '"practice": true, "practice": false', "practice"),
])
def test_the_score_refuses_a_pick_with_a_name_twice(scored, capsys, old, new, name):
    command = score_text(scored, scored[0].read_text().replace(old, new, 1))
    with pytest.raises(SystemExit, match=f'pick.json has "{name}" twice'):
        pl.main(command)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("text, message", [
    *((text, "pick.json is not a pick") for text in (
        "[]", "null", '"cases"', "{}", '{"practice": false}',
        *(f'{{"practice": false, "cases": {cases}}}' for cases in (
            '""', "{}", "null", '"text"', '{"case": "0"}', "[[]]", "[null]")))),
    ('{"practice": false, "cases": []}', "the pick has no cases"),
])
def test_the_score_refuses_a_pick_without_a_list_of_cases(scored, capsys, text, message):
    command = score_text(scored, text)
    with pytest.raises(SystemExit, match=message):
        pl.main(command)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("practice", ["", "false", None, [], 0, 1, "missing"])
def test_the_score_refuses_a_pick_with_an_unclear_practice(scored, capsys, practice):
    pick = {**json.loads(scored[0].read_text()), "practice": practice}
    command = score_text(scored, json.dumps({k: v for k, v in pick.items() if v != "missing"}))
    with pytest.raises(SystemExit, match="practice in pick.json is not true or false"):
        pl.main(command)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("practice", [None, 1])
@pytest.mark.parametrize("days", [many_rows(), []])
def test_every_pick_that_is_written_can_be_read(tmp_path, days, practice):
    """Also one without cases: no place may be far enough away."""
    lists = save_lists(tmp_path / "lists", **{"train" if practice else "test": days})
    cases, sha256 = pl.pick(lists, tmp_path / "pick.json", practice=practice)
    assert bool(cases) == bool(days)
    picked, found = pl.read_pick(tmp_path / "pick.json")
    assert picked == {"practice": bool(practice), "seed": pl.SEED, "cases": cases}
    assert found == sha256
    if not cases:
        assert pl.run(tmp_path / "pick.json", sha256, tmp_path / "results.json") == 0


def test_the_score_refuses_an_empty_file_name(scored, tmp_path, monkeypatch, capsys):
    (tmp_path / "here").mkdir()
    monkeypatch.chdir(tmp_path / "here")
    with pytest.raises(SystemExit, match="choose a new name"):
        save_score(scored, "")
    assert capsys.readouterr().out == "" and not list(Path().iterdir())


def test_the_score_says_when_another_version_gave_the_answers(scored, tmp_path, capsys):
    """And it saves the version that gave them, not the one that counts them."""
    path, answers = scored
    saved, notes = json.loads(answers.read_text()), []
    for engine in ("e", pl.engine_version()):
        answers.write_text(json.dumps({**saved, "engine": engine}))
        save_score(scored, tmp_path / "total.json")
        assert json.loads((tmp_path / "total.json").read_text())["engine_sha256"] == engine
        notes.append([line for line in capsys.readouterr().out.splitlines() if "version" in line])
    assert notes == [["NOTE: another version of the engine gave these answers. The table says how "
                      "that version did, not the code here now."], []]


def test_an_earlier_score_is_replaced_in_one_step(scored, tmp_path):
    out, link = tmp_path / "total.json", tmp_path / "link.json"
    old = json.dumps({**pl.score(*scored), "pick_sha256": "other"})
    out.write_text(old)
    os.link(out, link)
    save_score(scored, out)
    assert json.loads(out.read_text()) == pl.score(*scored)
    assert link.read_text() == old  # replaced, not written over


def test_every_size_table_names_its_method(scored):
    titles = [line.split("  ")[0] for line in pl.table(pl.score(*scored)).splitlines()
              if line.startswith("LEAKS FOUND, ")]
    assert titles == ["LEAKS FOUND, our maths", "LEAKS FOUND, UN network",
                      "LEAKS FOUND, both say leak", "LEAKS FOUND, either says leak"]


def test_nothing_judged_is_said_in_words():
    total = pl.count([C, P])
    assert total["percent_of_judged"] is None and total["judged"] == 0
    assert total["percent"] == 0 and total["with_picture"] == 1
    assert pl.count([P])["percent"] is None


def test_the_commands(ready, tmp_path, capsys):
    world, path, sha256, out = ready
    lists = save_lists(tmp_path / "lists", test=many_rows())
    pl.main(["pick", "--lists", str(lists), "--out", str(tmp_path / "new.json")])
    text = capsys.readouterr().out
    assert "6 leak days and 6 no-leak days at 6 places in 1 countries" in text
    assert pl.read_pick(tmp_path / "new.json")[1] in text
    pl.main(["run", "--pick", str(path), "--sha256", sha256.upper(), "--out", str(out),
             "--limit", "3"])
    assert "1 days have no answer yet" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not the locked pick"):
        pl.main(["run", "--pick", str(path), "--sha256", "0", "--out", str(out)])


@pytest.mark.parametrize("step", ["run", "score"])
@pytest.mark.parametrize("case", ["missing", None, 0, 2, 1.5, True, [], ["2"], {}, {"id": "2"},
                                  "", "  ", "\t\n"])
def test_a_case_id_that_is_not_text_is_refused(scored, capsys, step, case):
    path, out = scored
    pick = json.loads(path.read_text())
    pick["cases"][2]["case"] = case
    if case == "missing":
        del pick["cases"][2]["case"]
    command = score_text(scored, json.dumps(pick))
    new = path.with_name("new.json")
    if step == "run":
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        command = ["run", "--pick", str(path), "--sha256", sha256, "--out", str(new)]
    else:
        command += ["--json", str(new)]
    before = {p: p.read_bytes() for p in path.parent.iterdir() if p.is_file()}
    with pytest.raises(SystemExit, match="pick.json has a case without a usable ID") as stopped:
        pl.main(command)
    assert str(stopped.value).startswith("error: ValueError: ")
    assert capsys.readouterr().out == ""
    assert {p: p.read_bytes() for p in path.parent.iterdir() if p.is_file()} == before
