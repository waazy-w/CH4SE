"""Offline tests of the scan command with fake scenes."""

import json
import os
import subprocess
import sys
import traceback
import unicodedata
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ch4se import bands, detector, images, scan, size
from ch4se.images import NoImageError, Scene
from ch4se.methane import methane_signal
from ch4se.pictures import methane_picture
from ch4se.size import CAUTION, Size
from ch4se.wind import NoWindError, Wind

N = 50  # 20 m pixels


def fake_scene(day, plume=False, orbit=8, cloudy=False):
    rng = np.random.default_rng(int(day.replace("-", "")))
    b11 = np.full((N, N), 0.4, "float32")
    b12 = (0.3 + rng.normal(0, 0.001, (N, N))).astype("float32")
    if plume:
        b12[18:33, 22:37] *= 0.9  # under 10% of the map
    return Scene(day=day, time=f"{day}T10:00:00Z", item_id=day, tile="31SGR", orbit=orbit,
                 b11=b11, b12=b12, bad=np.full((N, N), cloudy),
                 rgb=np.full((2 * N, 2 * N, 3), 100, "uint8"))


NO_PLUME, PLUME = (SimpleNamespace(score=s, alarm=a) for s, a in ((0.1234567, False), (0.98, True)))
NO_PLUME_TEXT, PLUME_TEXT = "AI score 0.1235 of 1, no alarm", "AI score 0.98 of 1, alarm"


@pytest.fixture
def ai(monkeypatch):
    """Fake detector, bands and wind. Set a part to an answer or an exception; it records calls."""
    fake = SimpleNamespace(wind=Wind(u=3.0, v=4.0, speed=5.0, bearing=36.9), network=None,
                           bands=None, found=NO_PLUME, winds=[], loads=[], calls=[])

    def answer(value):
        if isinstance(value, BaseException):
            raise value
        return value

    def wind_at(lat, lon, time):
        fake.winds.append((lat, lon, time))
        return answer(fake.wind)

    def load_bands(lat, lon, day, tile=None, size_km=2, item_ids=None):
        fake.loads.append((lat, lon, day, tile, size_km, item_ids))
        answer(fake.bands)
        return f"bands of {day}"

    def detect(day, reference, u, v):
        fake.calls.append((day, reference, u, v))
        return answer(fake.found)

    # Not raising: on a scan.py without the detector the tests fail on what it stores.
    monkeypatch.setattr(scan, "wind_at", wind_at)
    monkeypatch.setattr(scan, "load_network", lambda: answer(fake.network), raising=False)
    monkeypatch.setattr(scan, "load_bands", load_bands, raising=False)
    monkeypatch.setattr(scan, "detect", detect, raising=False)
    return fake


@pytest.fixture
def scenes(monkeypatch, ai):
    """Fake load_scene. Set scenes[day] to a Scene or an exception; calls are recorded."""
    class Scenes(dict):
        calls = []

    fake = Scenes({"2019-10-06": fake_scene("2019-10-06")})
    fake.calls = []

    def load(lat, lon, day, tile=None):
        fake.calls.append((day, tile))
        found = fake.get(day, NoImageError(f"no image on {day}"))
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(scan, "load_scene", load)
    return fake


def run(data, date="2019-11-20", **changes):
    options = {"id": "test-site", "name": "Béchar, Algeria", "lat": "31.6585",
               "lon": "5.9053", "date": date, "clean": "2019-10-06",
               "source-url": "https://example.org/paper", "data": str(data), **changes}
    scan.main([f"--{key}={value}" for key, value in options.items()])


def read(data):
    return json.loads((data / "leaks.json").read_text(encoding="utf-8"))


def snapshot(data):
    return {str(p.relative_to(data)): p.read_bytes() for p in data.rglob("*") if p.is_file()}


def test_new_file(tmp_path, scenes, capsys):
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    data = tmp_path / "new" / "data"
    run(data)
    folder = "images/test-site/2019-11-20-"
    assert read(data) == [{
        "id": "test-site", "name": "Béchar, Algeria", "lat": 31.6585, "lon": 5.9053,
        "source_url": "https://example.org/paper",
        "checks": [{
            "date": "2019-11-20", "status": "leaking", "confidence": 0.1235,
            "tonnes_per_hour": None, "tonnes_low": None, "tonnes_high": None,
            "size_note": "the satellite is not Sentinel-2A, 2B or 2C",
            "photo": folder + "photo.png", "methane": folder + "methane.png",
            "checked_by_person": False}],
        "report": None}]
    text = (data / "leaks.json").read_text(encoding="utf-8")
    assert "Béchar" in text and text.startswith('[\n  {\n    "id"') and text.endswith("]\n")
    with Image.open(data / (folder + "photo.png")) as photo:
        assert photo.size == (100, 100)
        assert photo.getpixel((0, 0)) == (100, 100, 100)
    with Image.open(data / (folder + "methane.png")) as methane:
        assert methane.size == (100, 100)
        assert sum(methane.getpixel((60, 50))) > sum(methane.getpixel((5, 5)))
    assert not list(data.rglob("*.tmp"))
    out = capsys.readouterr()
    assert out.out.startswith("2019-11-20 leaking: plume ") and out.out.count("\n") == 1
    assert out.err == ""
    assert scenes.calls == [("2019-11-20", None), ("2019-10-06", "31SGR")]


def test_tile_is_passed_on(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path, tile="31SGR")
    assert scenes.calls[0] == ("2019-11-20", "31SGR")


def test_add_sorts_and_leaves_the_rest_alone(tmp_path, scenes):
    for day in ("2019-11-20", "2019-09-01"):
        scenes[day] = fake_scene(day)
    other = {"id": "other", "name": "Other", "lat": 1, "lon": 2, "source_url": "u",
             "checks": [], "report": "reports/other.md"}
    (tmp_path / "leaks.json").write_text(json.dumps([other]))
    run(tmp_path)
    leaks = read(tmp_path)
    leaks[1]["report"] = "reports/test-site.md"
    (tmp_path / "leaks.json").write_text(json.dumps(leaks))
    run(tmp_path, date="2019-09-01")
    leaks = read(tmp_path)
    assert leaks[0] == other
    assert leaks[1]["report"] == "reports/test-site.md"
    assert [c["date"] for c in leaks[1]["checks"]] == ["2019-09-01", "2019-11-20"]


def test_replace(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    leaks = read(tmp_path)
    leaks[0]["checks"][0]["checked_by_person"] = True
    (tmp_path / "leaks.json").write_text(json.dumps(leaks))

    run(tmp_path)  # the same result: the person's check still counts
    (check,) = read(tmp_path)[0]["checks"]
    assert check["checked_by_person"] is True

    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    run(tmp_path)
    (check,) = read(tmp_path)[0]["checks"]
    assert check["status"] == "leaking" and check["checked_by_person"] is False

    leaks = read(tmp_path)
    leaks[0]["checks"][0]["checked_by_person"] = True
    (tmp_path / "leaks.json").write_text(json.dumps(leaks))
    scenes["2019-11-20"].rgb[:] = 90  # the same status, but not the picture the person saw
    run(tmp_path)
    (check,) = read(tmp_path)[0]["checks"]
    assert check["status"] == "leaking" and check["checked_by_person"] is False


def mark_checked(data, **changes):
    leaks = read(data)
    leaks[0]["checks"][0].update(checked_by_person=True, **changes)
    (data / "leaks.json").write_text(json.dumps(leaks))


def test_other_status_drops_the_check(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    mark_checked(tmp_path, status="unclear")  # the pictures stay the same
    run(tmp_path)
    (check,) = read(tmp_path)[0]["checks"]
    assert check["status"] == "no_leak_seen" and check["checked_by_person"] is False


def test_clean_day_must_differ(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    run(tmp_path)
    before = snapshot(tmp_path)
    scenes.calls.clear()
    with pytest.raises(SystemExit) as stop:
        run(tmp_path, clean="2019-11-20")
    assert stop.value.code.startswith("error: ") and "different day" in stop.value.code
    assert "\n" not in stop.value.code
    assert scenes.calls == [] and snapshot(tmp_path) == before


def test_name_that_cannot_be_written(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    # How Python passes on an argument byte that is not UTF-8.
    with pytest.raises(SystemExit) as stop:
        run(tmp_path / "data", name="B\udce9char")
    assert stop.value.code.startswith("error: ") and "UTF-8" in stop.value.code
    assert "\n" not in stop.value.code
    assert scenes.calls == [] and list(tmp_path.iterdir()) == []


def test_source_url_that_cannot_be_written(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    with pytest.raises(SystemExit) as stop:
        run(tmp_path / "data", **{"source-url": "https://example.org/\udce9"})
    assert stop.value.code.startswith("error: source URL is not valid UTF-8")
    assert "\n" not in stop.value.code
    assert scenes.calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("first, second", [("NFC", "NFD"), ("NFD", "NFC")])
def test_same_name_in_another_unicode_form(tmp_path, scenes, first, second):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    stored = unicodedata.normalize(first, "Béchar, Algeria")
    run(tmp_path, name=stored)
    run(tmp_path, name=unicodedata.normalize(second, stored))
    assert read(tmp_path)[0]["name"] == stored


def during_download(monkeypatch, action):
    """Run action while the scan is downloading."""
    load = scan.load_scene

    def edit_then_load(lat, lon, day, tile=None):
        if day == "2019-10-06":
            action()
        return load(lat, lon, day, tile=tile)

    monkeypatch.setattr(scan, "load_scene", edit_then_load)


def during_encoding(monkeypatch, action):
    """Run action just after the scan has encoded its pictures."""
    prepare = scan.prepare_pictures

    def prepare_then_edit(data, pictures):
        prepared = prepare(data, pictures)
        action()
        return prepared

    monkeypatch.setattr(scan, "prepare_pictures", prepare_then_edit)


@pytest.mark.parametrize("during", [during_download, during_encoding])
def test_edit_during_scan_is_kept(tmp_path, scenes, monkeypatch, during):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    other = {"id": "other", "name": "Other", "lat": 1, "lon": 2, "source_url": "u",
             "checks": [], "report": None}

    def edit():
        leaks = read(tmp_path)
        leaks[0]["report"] = "reports/test-site.md"
        leaks[0]["checks"][0]["checked_by_person"] = True
        (tmp_path / "leaks.json").write_text(json.dumps(leaks + [other]))

    during(monkeypatch, edit)
    run(tmp_path)
    leaks = read(tmp_path)
    assert leaks[0]["report"] == "reports/test-site.md" and leaks[1] == other
    assert leaks[0]["checks"][0]["checked_by_person"] is True


def add_second_check(data, date, confirmed_first):
    """Store a second check for the date, next to a leak that a person confirmed."""
    leaks = read(data)
    (check,) = leaks[0]["checks"]
    pair = [{**check, "date": date, "status": "leaking", "checked_by_person": True},
            {**check, "date": date, "status": "unclear", "checked_by_person": False}]
    if not confirmed_first:
        pair.reverse()
    leaks[0]["checks"] = pair if date == check["date"] else [check] + pair
    (data / "leaks.json").write_text(json.dumps(leaks))


@pytest.mark.parametrize("confirmed_first", [True, False])
def test_two_checks_for_the_date_stop_before_the_download(tmp_path, scenes, confirmed_first):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    add_second_check(tmp_path, "2019-11-20", confirmed_first)
    before = snapshot(tmp_path)
    scenes.calls.clear()
    with pytest.raises(SystemExit) as stop:
        run(tmp_path)
    assert stop.value.code.startswith("error: test-site has more than one check for 2019-11-20")
    assert "Keep one of them" in stop.value.code and "\n" not in stop.value.code
    assert scenes.calls == [] and snapshot(tmp_path) == before


@pytest.mark.parametrize("confirmed_first", [True, False])
def test_second_check_added_during_download(tmp_path, scenes, monkeypatch, confirmed_first):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    before = snapshot(tmp_path)
    edited = {}

    def edit():
        add_second_check(tmp_path, "2019-11-20", confirmed_first)
        edited["leaks.json"] = (tmp_path / "leaks.json").read_bytes()

    during_download(monkeypatch, edit)
    with pytest.raises(SystemExit, match="error: test-site has more than one check for 2019-11-20"):
        run(tmp_path)
    assert snapshot(tmp_path) == {**before, **edited}


def test_two_checks_elsewhere_do_not_stop_the_scan(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    add_second_check(tmp_path, "2019-09-01", True)
    (place,) = read(tmp_path)
    old = place["checks"][1:]
    check = {**old[0], "date": "2019-11-20"}
    other = {**place, "id": "other", "checks": [check, check]}
    (tmp_path / "leaks.json").write_text(json.dumps([place, other]))
    run(tmp_path)
    leaks = read(tmp_path)
    assert leaks[1] == other
    assert leaks[0]["checks"][:2] == old
    assert [c["date"] for c in leaks[0]["checks"]] == ["2019-09-01", "2019-09-01", "2019-11-20"]


def test_broken_during_download_changes_nothing(tmp_path, scenes, monkeypatch):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    during_download(monkeypatch, lambda: (tmp_path / "leaks.json").write_text("[1]"))
    before = snapshot(tmp_path)
    with pytest.raises(SystemExit, match="is broken"):
        run(tmp_path)
    assert snapshot(tmp_path) == {**before, "leaks.json": b"[1]"}


def test_failed_write_keeps_the_checked_pictures(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    mark_checked(tmp_path)
    before = snapshot(tmp_path)
    (tmp_path / "leaks.json.tmp").mkdir()  # so leaks.json cannot be written
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    with pytest.raises(SystemExit, match="error: "):
        run(tmp_path)
    after = snapshot(tmp_path)
    assert {name: after[name] for name in before} == before


def test_failed_replace_changes_nothing(tmp_path, scenes, monkeypatch):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    mark_checked(tmp_path)
    before = snapshot(tmp_path)
    replace = Path.replace

    def fail_for_leaks_json(self, target):
        if Path(target).name == "leaks.json":
            raise OSError("disk full")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_for_leaks_json)
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    with pytest.raises(SystemExit, match="error: disk full"):
        run(tmp_path)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("key, value", [
    ("confidence", 0.5), ("tonnes_per_hour", 12.0), ("tonnes_low", 8.0), ("tonnes_high", 20.0),
    ("photo", "images/other.png"), ("methane", "images/other.png"), ("note", "seen")])
def test_changed_value_drops_the_check(tmp_path, scenes, key, value):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    mark_checked(tmp_path, **{key: value})  # the pictures and status stay the same
    run(tmp_path)
    (check,) = read(tmp_path)[0]["checks"]
    assert check.get(key) != value and check["checked_by_person"] is False


@pytest.mark.parametrize("value", ["false", "true", 1])
def test_only_true_counts_as_checked(tmp_path, scenes, value):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    leaks = read(tmp_path)
    leaks[0]["checks"][0]["checked_by_person"] = value
    (tmp_path / "leaks.json").write_text(json.dumps(leaks))
    run(tmp_path)  # the same pictures and status
    assert read(tmp_path)[0]["checks"][0]["checked_by_person"] is False


@pytest.mark.parametrize("changes", [
    {"name": "Elsewhere"}, {"lat": "31.7"}, {"lon": "6"},
    {"source-url": "https://example.org/other"}])
def test_place_mismatch(tmp_path, scenes, changes):
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    run(tmp_path)
    before = snapshot(tmp_path)
    scenes.calls.clear()
    with pytest.raises(SystemExit, match="already stored"):
        run(tmp_path, **changes)
    assert scenes.calls == [] and snapshot(tmp_path) == before


@pytest.mark.parametrize("changes, message", [
    ({"id": "../escape"}, "id may only"), ({"id": "Site"}, "id may only"),
    ({"id": ""}, "id may only"), ({"lat": "91"}, "out of range"),
    ({"lon": "nan"}, "out of range"), ({"lat": "north"}, "not a number"),
    ({"date": "2019-02-30"}, "date must"), ({"clean": "20191006"}, "date must")])
def test_bad_arguments(tmp_path, scenes, changes, message):
    data = tmp_path / "data"
    with pytest.raises(SystemExit, match=message):
        run(data, **changes)
    assert scenes.calls == [] and list(tmp_path.iterdir()) == []


def test_all_masked(tmp_path, scenes, capsys):
    scenes["2019-11-20"] = fake_scene("2019-11-20", cloudy=True)
    run(tmp_path)
    assert read(tmp_path)[0]["checks"][0]["status"] == "unclear"
    with Image.open(tmp_path / "images/test-site/2019-11-20-methane.png") as methane:
        assert methane.getextrema() == ((0, 0), (0, 0), (0, 0))
    assert (tmp_path / "images/test-site/2019-11-20-photo.png").exists()
    assert capsys.readouterr().out == f"2019-11-20 unclear: no usable signal; {NO_PLUME_TEXT}\n"


def test_flat_view_is_saved_as_unclear(tmp_path, scenes, capsys):
    # The clean day holds the very same pixels, so the signal has no variation.
    scenes["2019-11-20"] = fake_scene("2019-10-06")
    run(tmp_path)
    assert read(tmp_path)[0]["checks"][0]["status"] == "unclear"
    assert capsys.readouterr().out == f"2019-11-20 unclear: no usable signal; {NO_PLUME_TEXT}\n"


@pytest.mark.parametrize("day, failure", [
    ("2019-11-20", NoImageError("no image that day")),
    ("2019-10-06", NoImageError("no image that day")),
    ("2019-11-20", RuntimeError("search failed:\nno network"))])
def test_missing_image_changes_nothing(tmp_path, scenes, day, failure):
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    run(tmp_path)
    before = snapshot(tmp_path)
    scenes[day] = failure
    with pytest.raises(SystemExit) as stop:
        run(tmp_path)
    # A string code goes to stderr and gives exit status 1.
    assert stop.value.code == "error: " + " ".join(str(failure).split())
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("text", ['[{"id": ', "{}", '[{"id": "x"}]', "[1]",
                                  pytest.param("[" * 100_000, id="too deep")])
def test_broken_json(tmp_path, scenes, text):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    (tmp_path / "leaks.json").write_text(text)
    with pytest.raises(SystemExit, match="is broken"):
        run(tmp_path)
    assert scenes.calls == []
    assert snapshot(tmp_path) == {"leaks.json": text.encode()}


@pytest.mark.parametrize("orbit, warned", [(8, False), (108, True), (None, False)])
def test_orbit_warning(tmp_path, scenes, capsys, orbit, warned):
    scenes["2019-11-20"] = fake_scene("2019-11-20", orbit=orbit)
    run(tmp_path)
    assert ("different orbits" in capsys.readouterr().err) is warned
    assert len(read(tmp_path)[0]["checks"]) == 1


def test_default_data_folder_is_the_repos():
    assert scan.DATA.name == "data"
    assert (scan.DATA.parent / "engine" / "ch4se" / "scan.py").is_file()


def saved_picture(data, kind):
    with Image.open(data / f"images/test-site/2019-11-20-{kind}.png") as picture:
        return np.asarray(picture)


def test_photo_is_saved_the_right_way_up(tmp_path, scenes):
    day = scenes["2019-11-20"] = fake_scene("2019-11-20")
    day.rgb[:] = np.random.default_rng(1).integers(0, 256, day.rgb.shape)
    run(tmp_path)
    np.testing.assert_array_equal(saved_picture(tmp_path, "photo"), day.rgb)


def test_methane_picture_is_saved_the_right_way_up(tmp_path, scenes):
    day = scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)  # off centre
    run(tmp_path)
    expected = methane_picture(methane_signal(day, scenes["2019-10-06"]))
    np.testing.assert_array_equal(saved_picture(tmp_path, "methane"), expected)


def test_plume_is_looked_for_at_the_centre_pixel(tmp_path, scenes, monkeypatch):
    for day in ("2019-10-06", "2019-11-20"):
        scene = fake_scene(day)
        for band in ("b11", "b12", "bad"):  # not square, so swapped axes show
            setattr(scene, band, np.pad(getattr(scene, band), ((0, 0), (0, 10)), mode="edge"))
        scenes[day] = scene
    sources = []
    find = scan.find_plume

    def record(signal, pixel_m, source=None):
        sources.append(source)
        return find(signal, pixel_m, source=source)

    monkeypatch.setattr(scan, "find_plume", record)
    run(tmp_path)
    assert sources == [(25, 30)]


def test_plume_length_uses_20_m_pixels(tmp_path, scenes, capsys):
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=True)
    run(tmp_path)
    length = float(capsys.readouterr().out.split("length ")[1].split(" m")[0])
    assert 200 <= length <= 400  # a patch 15 pixels wide; 60 m pixels give over 700


@pytest.mark.parametrize("lon", [90.5, -90.5, 135.0, -135.0, 180.0, -180.0])
def test_longitude_beyond_90_is_accepted(tmp_path, scenes, lon):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path, lon=str(lon))
    assert read(tmp_path)[0]["lon"] == lon


def test_interrupt_leaves_no_temporary_files(tmp_path, scenes, monkeypatch):
    scenes["2019-11-20"] = fake_scene("2019-11-20")

    def interrupt(self, target):
        assert len(list(tmp_path.rglob("*.tmp"))) == 3
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path)
    assert not list(tmp_path.rglob("*.tmp"))


SIZES = "tonnes_per_hour", "tonnes_low", "tonnes_high", "size_note"


@pytest.fixture
def sizes(scenes, monkeypatch):
    """A leak day and a clean day that differ in all a size needs, with fake wind and size.

    Set sizes.wind or sizes.size to an answer or an exception; calls are recorded.
    """
    def scene(day, satellite, hour, sun, view):
        made = fake_scene(day, plume=day == "2019-11-20")
        made.item_id = f"{satellite}_T31SGR_{day.replace('-', '')}T102000_L2A"
        made.time = f"{day}T{hour}:20:00Z"
        made.sun_zenith, made.view_zenith = sun, view
        return made

    scenes["2019-11-20"] = scene("2019-11-20", "S2A", 10, 53.0, 4.0)
    scenes["2019-10-06"] = scene("2019-10-06", "S2B", 11, 40.0, 8.0)
    fake = SimpleNamespace(
        day=scenes["2019-11-20"], clean=scenes["2019-10-06"], winds=[], calls=[],
        wind=Wind(u=3.0, v=4.0, speed=5.0, bearing=36.9),
        size=Size(8.4, 3.1, 13.7, errors={"wind": 4.807}))

    def answer(value):
        if isinstance(value, Exception):
            raise value
        return value

    def wind_at(lat, lon, time):
        fake.winds.append((lat, lon, time))
        return answer(fake.wind)

    def leak_size(signal, mask, wind_speed, satellite, sun_zenith, view_zenith):
        fake.calls.append((signal, mask, wind_speed, satellite, sun_zenith, view_zenith))
        return answer(fake.size)

    monkeypatch.setattr(scan, "wind_at", wind_at)
    monkeypatch.setattr(scan, "leak_size", leak_size)
    return fake


def stored(data):
    (check,) = read(data)[0]["checks"]
    return check


def stored_size(data):
    return tuple(stored(data)[key] for key in SIZES)


def test_size_is_stored_and_printed_with_its_caution(tmp_path, sizes, capsys):
    run(tmp_path)
    assert stored_size(tmp_path) == (8.4, 3.1, 13.7, CAUTION)
    assert list(stored(tmp_path)) == [
        "date", "status", "confidence", "tonnes_per_hour", "tonnes_low", "tonnes_high",
        "size_note", "photo", "methane", "checked_by_person"]
    out = capsys.readouterr()
    assert f"; size 3.1 to 13.7 tonnes per hour. {CAUTION}\n" in out.out
    assert out.out.count("\n") == 1 and out.err == ""


def test_size_is_made_from_the_leak_day(tmp_path, sizes):
    run(tmp_path)
    assert sizes.winds == [(31.6585, 5.9053, "2019-11-20T10:20:00Z")]
    ((signal, mask, *numbers),) = sizes.calls
    expected = methane_signal(sizes.day, sizes.clean)
    np.testing.assert_array_equal(signal, expected)
    np.testing.assert_array_equal(mask, scan.find_plume(expected, 20, source=(25, 25)).mask)
    assert numbers == [5.0, "S2A", 53.0, 4.0]  # wind speed, satellite, sun, view


def test_the_real_leak_size_accepts_what_scan_gives(tmp_path, scenes, sizes, monkeypatch):
    # Only the converter is a stand-in: a signal of -0.1 is 1000 ppb.
    monkeypatch.setattr(size, "_converter", lambda *scene: (lambda r: (1 - r) * 10000, -0.3))
    monkeypatch.setattr(scan, "leak_size", size.leak_size)
    rng = np.random.default_rng(0)
    for scene in (sizes.day, sizes.clean):  # a wider map, to measure its noise
        scene.b11 = np.full((150, 150), 0.4)
        scene.b12 = 0.3 + rng.normal(0, 0.001, (150, 150))
        scene.bad = np.zeros((150, 150), bool)
    sizes.day.b12[68:83, 72:87] *= 0.9
    run(tmp_path)
    middle, low, high, note = stored_size(tmp_path)
    assert 0 < low < middle < high and note == CAUTION


@pytest.mark.parametrize("day, status", [
    (fake_scene("2019-11-20"), "no_leak_seen"),
    (fake_scene("2019-11-20", cloudy=True), "unclear")])
def test_only_a_leak_gets_a_size(tmp_path, scenes, sizes, capsys, day, status):
    day.item_id, day.sun_zenith, day.view_zenith = sizes.day.item_id, 53.0, 4.0
    scenes["2019-11-20"] = day
    run(tmp_path)
    assert stored(tmp_path)["status"] == status
    assert stored_size(tmp_path) == (None,) * 4
    assert sizes.calls == []
    assert "size" not in capsys.readouterr().out


def test_an_unclear_plume_gets_no_size(tmp_path, sizes, monkeypatch):
    monkeypatch.setattr(scan, "judge", lambda plume: "unclear")
    run(tmp_path)
    assert stored_size(tmp_path) == (None,) * 4
    assert sizes.calls == []


def test_a_refused_size_says_why_and_hides_its_errors(tmp_path, sizes, capsys):
    why = "the error is as large as the leak"
    sizes.size = Size(None, None, None, why, errors={"wind": 4.807})
    run(tmp_path)
    assert stored_size(tmp_path) == (None, None, None, why)
    out = capsys.readouterr()
    assert out.out.endswith(f"; no size: {why}\n")
    for text in (out.out, out.err, (tmp_path / "leaks.json").read_text(encoding="utf-8")):
        assert "4.807" not in text and "errors" not in text


@pytest.mark.parametrize("changes, why", [
    ({"sun_zenith": None}, "does not give the angles"),
    ({"view_zenith": None}, "does not give the angles"),
    ({"item_id": "S2D_T31SGR_20191120T102000_L2A"}, "the satellite is not"),
    ({"item_id": ""}, "the satellite is not")])
def test_no_size_without_angles_or_a_known_satellite(tmp_path, sizes, capsys, changes, why):
    for key, value in changes.items():
        setattr(sizes.day, key, value)
    sizes.wind = RuntimeError("not needed for the size")
    run(tmp_path)
    *numbers, note = stored_size(tmp_path)
    assert numbers == [None] * 3 and why in note and sizes.calls == []
    assert stored(tmp_path)["status"] == "leaking"
    assert capsys.readouterr().out.endswith(f"; no size: {note}\n")


@pytest.mark.parametrize("satellite", ["S2A", "S2B", "S2C"])
def test_known_satellites_get_a_size(tmp_path, sizes, satellite):
    sizes.day.item_id = sizes.day.item_id.replace("S2A", satellite)
    run(tmp_path)
    assert sizes.calls[0][3] == satellite and stored(tmp_path)["tonnes_per_hour"] == 8.4


def test_an_overhead_view_is_not_a_missing_angle(tmp_path, sizes):
    sizes.day.view_zenith = 0.0
    run(tmp_path)
    assert sizes.calls[0][-1] == 0.0 and stored(tmp_path)["tonnes_per_hour"] == 8.4


def test_no_wind_in_the_archive_gives_no_size(tmp_path, sizes, capsys):
    sizes.wind = NoWindError("no wind for that hour")
    run(tmp_path)
    assert stored_size(tmp_path) == (None, None, None, "no wind for that hour")
    assert capsys.readouterr().out.endswith("; no size: no wind for that hour\n")


@pytest.mark.parametrize("broken", [False, True], ids=["missing", "broken"])
def test_without_marss2l_the_scan_finishes_and_says_what_to_install(
        tmp_path, sizes, capsys, monkeypatch, broken):
    for name in ("marss2l", "marss2l.mars_sentinel2"):
        module = ModuleType(name) if broken else None  # importing None fails
        if broken:  # installed, but without the part that is needed
            module.__file__ = f"/home/someone/{name}.py"
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(ImportError) as error:
        size._converter("S2A", 53.0, 4.0)
    assert ("/home/someone/" in str(error.value)) is broken
    monkeypatch.setattr(scan, "leak_size", size.leak_size)
    run(tmp_path)
    assert stored_size(tmp_path) == (
        None, None, None, "the packages in requirements-size.txt could not be loaded")
    out = capsys.readouterr()
    assert "; no size: the packages in requirements-size.txt" in out.out
    assert out.err.startswith("warning: ") and out.err.count("\n") == 1
    assert "pip install -r requirements-size.txt" in out.err
    assert "/home/" not in out.out + out.err
    assert str(error.value.__cause__) not in out.err


@pytest.fixture
def damaged(tmp_path, sizes, monkeypatch):
    """Put a marss2l first on the path that raises the given exception when it is imported."""
    def install(failure):
        package = tmp_path / "packages" / "marss2l"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(
            f"raise {failure}({str(package / 'lib.so')!r} + ' is missing')", encoding="utf-8")
        for name in [n for n in sys.modules if n.split(".")[0] == "marss2l"]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.syspath_prepend(package.parent)
        monkeypatch.setattr(scan, "leak_size", size.leak_size)
    return install


def fake_table(monkeypatch, build):
    """Put a marss2l in place that loads, and calls build to make its table."""
    part = SimpleNamespace(TransmittanceCH4InterpolationFromDict=build)
    monkeypatch.setitem(sys.modules, "marss2l", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "marss2l.mars_sentinel2",
                        SimpleNamespace(transmittance_to_ch4=part))
    monkeypatch.setattr(scan, "leak_size", size.leak_size)


def check_it_finishes_without_a_size(tmp_path, capsys):
    data = tmp_path / "data"
    run(data)
    why = "the packages in requirements-size.txt could not be loaded"
    assert stored(data)["status"] == "leaking"
    assert stored_size(data) == (None, None, None, why)
    out = capsys.readouterr()
    assert out.out.endswith(f"; no size: {why}\n")
    assert out.err == (f"warning: {why}. To install them (Python 3.12 or newer): "
                       "pip install -r requirements-size.txt\n")
    for text in (out.out, out.err, (data / "leaks.json").read_text(encoding="utf-8")):
        assert str(tmp_path) not in text


def check_the_error_has_no_details(tmp_path):
    with pytest.raises(ImportError, match="leak size needs marss2l") as error:
        size._converter("S2A", 53.0, 4.0)
    shown = "".join(traceback.format_exception(error.value))
    assert str(tmp_path) not in shown and "JSONDecodeError" not in shown


@pytest.mark.parametrize("failure", ["OSError", "RuntimeError", "AttributeError"])
def test_with_a_damaged_install_the_scan_finishes_without_a_size(
        tmp_path, damaged, capsys, failure):
    damaged(failure)
    check_it_finishes_without_a_size(tmp_path, capsys)
    check_the_error_has_no_details(tmp_path)


@pytest.mark.parametrize("content", [None, '{"S2A": [0.9, '], ids=["missing", "broken"])
def test_with_a_damaged_data_file_the_scan_finishes_without_a_size(
        tmp_path, sizes, capsys, monkeypatch, content):
    file = tmp_path / "integrated_transmittances.json"
    if content is not None:
        file.write_text(content, encoding="utf-8")
    fake_table(monkeypatch, lambda: json.loads(file.read_text(encoding="utf-8")))
    check_it_finishes_without_a_size(tmp_path, capsys)
    check_the_error_has_no_details(tmp_path)


def test_an_import_error_while_reading_the_data_file_shows_no_path(
        tmp_path, sizes, capsys, monkeypatch):
    def fail():
        raise ImportError(f"cannot import it from {tmp_path / 'lut.py'}")

    fake_table(monkeypatch, fail)
    check_it_finishes_without_a_size(tmp_path, capsys)


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_stopping_during_the_import_still_stops_the_scan(tmp_path, damaged, stop):
    damaged(stop.__name__)
    with pytest.raises(stop):
        run(tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_an_error_in_the_calculation_is_not_called_a_loading_problem(
        tmp_path, sizes, capsys, monkeypatch):
    def fail(*angles):
        raise ValueError("the sun is too low")

    fake_table(monkeypatch, lambda: SimpleNamespace(air_mass_factor=fail))
    with pytest.raises(SystemExit) as stop:
        run(tmp_path / "data")
    assert stop.value.code == "error: the sun is too low"
    assert capsys.readouterr().err == "" and not (tmp_path / "data").exists()


def test_the_text_of_an_import_error_is_not_stored(tmp_path, sizes):
    sizes.size = ImportError("cannot import it from /home/someone/marss2l.py")
    run(tmp_path)
    assert "/home/" not in (tmp_path / "leaks.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("part, failure", [
    ("wind", RuntimeError("wind lookup failed:\nno network")),
    ("wind", ValueError("time is in the future")),
    ("size", ValueError("signal and mask must be 2D maps"))])
def test_other_failures_stop_before_anything_is_written(tmp_path, sizes, part, failure):
    setattr(sizes, part, failure)
    with pytest.raises(SystemExit) as stop:
        run(tmp_path / "data")
    assert stop.value.code == "error: " + " ".join(str(failure).split())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("new", [
    None, Size(8.5, 3.1, 13.7), Size(8.4, 3.2, 13.7), Size(8.4, 3.1, 13.8),
    Size(None, None, None, "the plume mask is empty")])
def test_a_persons_check_needs_the_same_size(tmp_path, sizes, new):
    run(tmp_path)
    mark_checked(tmp_path)
    sizes.size = new or sizes.size
    run(tmp_path)
    assert stored(tmp_path)["checked_by_person"] is (new is None)


def test_a_persons_check_needs_the_same_note(tmp_path, sizes):
    run(tmp_path)
    mark_checked(tmp_path, size_note="all fine")
    run(tmp_path)
    assert stored(tmp_path)["size_note"] == CAUTION
    assert stored(tmp_path)["checked_by_person"] is False


def drop_note(data, **changes):
    """Make the stored check look like one from before size_note existed."""
    mark_checked(data, **changes)
    leaks = read(data)
    del leaks[0]["checks"][0]["size_note"]
    (data / "leaks.json").write_text(json.dumps(leaks))
    return leaks[0]["checks"][0]


def test_an_old_check_without_a_note_is_left_alone(tmp_path, scenes, sizes):
    run(tmp_path)
    old = drop_note(tmp_path, tonnes_per_hour=None, tonnes_low=None, tonnes_high=None)
    scenes["2019-11-25"] = fake_scene("2019-11-25")
    run(tmp_path, date="2019-11-25")
    checks = read(tmp_path)[0]["checks"]
    assert checks[0] == old and "size_note" not in checks[0] and len(checks) == 2


def test_an_old_check_that_now_gets_a_size_must_be_checked_again(tmp_path, sizes):
    run(tmp_path)
    drop_note(tmp_path, tonnes_per_hour=None, tonnes_low=None, tonnes_high=None)
    run(tmp_path)
    assert stored_size(tmp_path) == (8.4, 3.1, 13.7, CAUTION)
    assert stored(tmp_path)["checked_by_person"] is False


def test_a_person_never_saw_the_caution_of_a_size_without_a_note(tmp_path, sizes):
    run(tmp_path)
    drop_note(tmp_path)  # the same numbers, but no caution
    run(tmp_path)
    assert stored(tmp_path)["checked_by_person"] is False


def test_an_old_check_with_nothing_new_stays_checked(tmp_path, scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")
    run(tmp_path)
    drop_note(tmp_path)
    run(tmp_path)
    assert stored_size(tmp_path) == (None,) * 4
    assert stored(tmp_path)["checked_by_person"] is True


def quiet_day(scenes):
    scenes["2019-11-20"] = fake_scene("2019-11-20")


def test_the_score_is_stored_as_a_plain_rounded_number(tmp_path, scenes, ai, capsys):
    quiet_day(scenes)
    ai.found = SimpleNamespace(score=np.float32(0.1234567), alarm=False)
    run(tmp_path)
    assert stored(tmp_path)["confidence"] == 0.1235
    assert '"confidence": 0.1235,' in (tmp_path / "leaks.json").read_text(encoding="utf-8")
    out = capsys.readouterr()
    assert out.out.startswith("2019-11-20 no_leak_seen: ") and NO_PLUME_TEXT in out.out
    assert out.out.count("\n") == 1 and out.err == ""


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_the_ends_of_the_scale_are_scores(tmp_path, scenes, ai, score):
    quiet_day(scenes)
    ai.found = SimpleNamespace(score=score, alarm=False)
    run(tmp_path)
    assert stored(tmp_path)["confidence"] == score


def test_the_ai_gets_the_same_images_and_wind(tmp_path, sizes, ai):
    ai.wind = None  # the wind comes from sizes
    run(tmp_path)
    assert ai.loads == [
        (31.6585, 5.9053, "2019-11-20", "31SGR", 2, ["S2A_T31SGR_20191120T102000_L2A"]),
        (31.6585, 5.9053, "2019-10-06", "31SGR", 2, ["S2B_T31SGR_20191006T102000_L2A"])]
    assert ai.calls == [("bands of 2019-11-20", "bands of 2019-10-06", 3.0, 4.0)]
    assert sizes.winds == [(31.6585, 5.9053, "2019-11-20T10:20:00Z")]  # once, for both
    assert stored(tmp_path)["tonnes_per_hour"] == 8.4


@pytest.mark.parametrize("two_versions", [
    ("2019-11-20",), ("2019-10-06",), ("2019-11-20", "2019-10-06")], ids=["day", "clean", "both"])
def test_the_ai_looks_at_the_same_version_of_an_image(tmp_path, monkeypatch, ai, two_versions):
    """The newer version lacks ground that only the maths looks at, so the maths takes the older."""
    def version(day, name, baseline):
        return {"id": f"{day} {name}",
                "properties": {"datetime": f"{day}T10:20:00Z", "grid:code": "MGRS-31SGR",
                               "s2:processing_baseline": baseline},
                "assets": {band: {"href": f"{name}/{band}",
                                  "raster:bands": [{"scale": 1e-4, "offset": 0}]}
                           for band in ("scl", *bands.NAMES)}}

    def search(lat, lon, start, end):
        newer = [version(start, "newer", "05.10")] if start in two_versions else []
        return [version(start, "older", "05.09"), *newer]

    def read(href, lat, lon, size):
        name, band = href.split("/")
        n = size if band == "scl" or band.startswith("swir") else 2 * size
        pixels = np.full((n, n), 4 if band == "scl" else 3000, "uint16")
        if name == "newer" and size == 500:
            pixels[:10] = 0
        return pixels

    def load_scene(*args, **options):
        scene = images.load_scene(*args, **options)
        seen.append(scene.item_id)
        return scene

    seen = []
    monkeypatch.setattr(images, "_search", search)
    monkeypatch.setattr(images, "_read", read)
    monkeypatch.setattr(scan, "load_scene", load_scene)
    monkeypatch.setattr(scan, "load_bands", bands.load_bands)
    for day in two_versions:  # left to itself, the small square of the AI takes the newer
        assert bands.load_bands(31.6585, 5.9053, day).item_id == f"{day} newer"
    run(tmp_path)
    assert seen == ["2019-11-20 older", "2019-10-06 older"]
    assert [image.item_id for image in ai.calls[0][:2]] == seen


def test_an_alarm_turns_no_leak_seen_into_unclear(tmp_path, scenes, sizes, ai, capsys):
    quiet_day(scenes)
    ai.found = PLUME
    run(tmp_path)
    check = stored(tmp_path)
    assert (check["status"], check["confidence"]) == ("unclear", 0.98)
    assert stored_size(tmp_path) == (None,) * 4 and sizes.calls == []
    out = capsys.readouterr().out
    assert out.startswith("2019-11-20 unclear: ") and PLUME_TEXT in out


@pytest.mark.parametrize("score, alarm, status", [
    (0.98, False, "no_leak_seen"), (0.02, True, "unclear")])
def test_the_alarm_decides_and_not_the_score(tmp_path, scenes, ai, capsys, score, alarm, status):
    quiet_day(scenes)
    ai.found = SimpleNamespace(score=score, alarm=alarm)
    run(tmp_path)
    assert (stored(tmp_path)["status"], stored(tmp_path)["confidence"]) == (status, score)
    assert f"AI score {score} of 1, {'alarm' if alarm else 'no alarm'}" in capsys.readouterr().out


def test_an_alarm_never_makes_a_leak(tmp_path, scenes, ai):
    scenes["2019-11-20"] = fake_scene("2019-11-20", cloudy=True)
    ai.found = PLUME
    run(tmp_path)
    assert (stored(tmp_path)["status"], stored(tmp_path)["confidence"]) == ("unclear", 0.98)


def test_an_alarm_never_makes_a_leak_of_an_unclear_plume(tmp_path, sizes, ai, monkeypatch):
    plumes = []
    monkeypatch.setattr(scan, "judge", lambda plume: plumes.append(plume) or "unclear")
    ai.found = PLUME
    run(tmp_path)
    assert plumes[0].pixels > 0
    assert (stored(tmp_path)["status"], stored(tmp_path)["confidence"]) == ("unclear", 0.98)
    assert stored_size(tmp_path) == (None,) * 4 and sizes.calls == []


@pytest.mark.parametrize("found, text", [(NO_PLUME, NO_PLUME_TEXT), (PLUME, PLUME_TEXT)])
def test_the_ai_never_lowers_a_leak(tmp_path, sizes, ai, capsys, found, text):
    ai.found = found
    run(tmp_path)
    assert stored(tmp_path)["status"] == "leaking"
    assert stored(tmp_path)["confidence"] == round(found.score, 4)
    assert stored_size(tmp_path) == (8.4, 3.1, 13.7, CAUTION)
    assert f"; {text}; size 3.1 to 13.7 " in capsys.readouterr().out


PACKAGES = "the packages in requirements-ai.txt could not be loaded"
LOCAL = "/home/someone/file"
NO_PACKAGES = ImportError(LOCAL)
NO_PACKAGES.from_network = True  # as the real detector marks it
CANNOT_JUDGE = {
    "packages": ("network", NO_PACKAGES, PACKAGES),
    "packages, later": ("found", NO_PACKAGES, PACKAGES),
    "weights": ("network", detector.WeightsError("the network's weights could not be loaded"),
                "the network's weights could not be loaded"),
    "no wind": ("wind", NoWindError("no wind for that hour"), "no wind for that hour"),
    "wind lookup": ("wind", RuntimeError(LOCAL), "the wind could not be looked up"),
    "cloud": ("found", detector.UnusableImageError("Cloud hides 9 pixels"), "Cloud hides 9 pixels"),
    "no image": ("bands", NoImageError(LOCAL), "its images could not be read"),
    "image lookup": ("bands", RuntimeError(LOCAL), "its images could not be read"),
    "image file": ("bands", OSError(LOCAL), "its images could not be read"),
    **{f"score {s}": ("found", SimpleNamespace(score=s, alarm=True),
                      "its score is not a number from 0 to 1")
       for s in (float("nan"), float("inf"), -0.1, 1.1)},
}


@pytest.mark.parametrize("part, answer, why", CANNOT_JUDGE.values(), ids=CANNOT_JUDGE)
def test_when_the_ai_cannot_judge_the_scan_still_finishes(
        tmp_path, scenes, ai, capsys, part, answer, why):
    quiet_day(scenes)
    setattr(ai, part, answer)
    run(tmp_path)
    check = stored(tmp_path)
    assert (check["status"], check["confidence"]) == ("no_leak_seen", None)
    out = capsys.readouterr()
    assert f"; the AI could not judge: {why}" in out.out and out.out.count("\n") == 1
    assert out.err.startswith(f"warning: the AI could not judge: {why}")
    assert out.err.count("\n") == 1 and "/home/" not in out.out + out.err
    assert ("pip install -r requirements-ai.txt" in out.err) is (why == PACKAGES)


def returned_alarm(data):
    place = {"id": "test-site", "name": "Test", "lat": 31.6585, "lon": 5.9053, "source_url": "u"}
    return scan.scan(place, "2019-11-20", "2019-10-06", data)[3]


@pytest.mark.parametrize("plume", [False, True], ids=["no leak seen", "leaking"])
@pytest.mark.parametrize("score, alarm", [
    (0.02, True), (0.98, False), (0.98, np.True_), (0.02, np.False_)])
def test_scan_hands_back_the_alarm_as_a_plain_yes_or_no(
        tmp_path, scenes, ai, plume, score, alarm):
    scenes["2019-11-20"] = fake_scene("2019-11-20", plume=plume)
    ai.found = SimpleNamespace(score=score, alarm=alarm)
    assert returned_alarm(tmp_path) is bool(alarm)


@pytest.mark.parametrize("part, answer, why", CANNOT_JUDGE.values(), ids=CANNOT_JUDGE)
def test_scan_hands_back_none_when_the_ai_cannot_judge(tmp_path, scenes, ai, part, answer, why):
    quiet_day(scenes)
    setattr(ai, part, answer)
    assert returned_alarm(tmp_path) is None


FACTS = "no wind", "cloud"  # about the day or the picture, so another try gives the same
FAILED = {name: case for name, case in CANNOT_JUDGE.items() if name not in FACTS} | {
    "crash": ("found", OSError(LOCAL), "the network or its packages failed (OSError)")}
FAILED["crash"][1].from_network = True


def check_the_old_result_is_kept(data, capsys, why):
    """Scan the day again and expect an error, with every file as it was."""
    before = snapshot(data)
    assert len(before) == 3
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        run(data)
    assert snapshot(data) == before  # also no .tmp files
    assert stop.value.code == (f"error: the old result for 2019-11-20 was kept, because {why}. "
                               "Solve this and scan again")
    out = capsys.readouterr()
    assert out.out == "" and "/home/" not in out.err


@pytest.mark.parametrize("part, answer, why", FAILED.values(), ids=FAILED)
def test_a_failed_ai_never_replaces_a_score(tmp_path, scenes, ai, capsys, part, answer, why):
    quiet_day(scenes)
    ai.found = PLUME
    run(tmp_path)
    assert (stored(tmp_path)["status"], stored(tmp_path)["confidence"]) == ("unclear", 0.98)
    scenes["2019-11-20"].rgb[:] = 90  # so a replaced picture shows
    scenes["2019-11-20"].b12[:5] *= 0.9
    setattr(ai, part, answer)
    check_the_old_result_is_kept(tmp_path, capsys, f"the AI could not judge: {why}")


@pytest.mark.parametrize("part, answer, why", [CANNOT_JUDGE[name] for name in FACTS], ids=FACTS)
def test_a_fact_about_the_day_still_replaces_a_score(tmp_path, scenes, ai, part, answer, why):
    quiet_day(scenes)
    ai.found = PLUME
    run(tmp_path)
    before = snapshot(tmp_path)
    scenes["2019-11-20"].rgb[:] = 90
    setattr(ai, part, answer)
    run(tmp_path)
    assert (stored(tmp_path)["status"], stored(tmp_path)["confidence"]) == ("no_leak_seen", None)
    photo = "images/test-site/2019-11-20-photo.png"
    assert snapshot(tmp_path)[photo] != before[photo]


def test_a_score_of_0_is_kept_too(tmp_path, scenes, ai, capsys):
    quiet_day(scenes)
    ai.found = SimpleNamespace(score=0.0, alarm=False)
    run(tmp_path)
    ai.network = NO_PACKAGES
    check_the_old_result_is_kept(tmp_path, capsys, f"the AI could not judge: {PACKAGES}")


def test_a_failed_ai_replaces_a_check_without_a_score(tmp_path, sizes, ai):
    ai.network = NO_PACKAGES
    run(tmp_path)
    sizes.day.rgb[:] = 90
    run(tmp_path)  # the stored size does not matter, as there is a new one
    assert stored(tmp_path)["confidence"] is None and stored_size(tmp_path)[0] == 8.4
    assert saved_picture(tmp_path, "photo").max() == 90


def test_a_score_on_another_day_never_stops_a_scan(tmp_path, scenes, ai):
    quiet_day(scenes)
    scenes["2019-09-01"] = fake_scene("2019-09-01")
    run(tmp_path, date="2019-09-01")
    old, before = stored(tmp_path), snapshot(tmp_path)
    assert old["confidence"] == 0.1235
    ai.network = NO_PACKAGES
    run(tmp_path)
    kept, new = read(tmp_path)[0]["checks"]
    assert kept == old
    assert (new["date"], new["status"], new["confidence"]) == ("2019-11-20", "no_leak_seen", None)
    after = snapshot(tmp_path)
    assert all(after[old[kind]] == before[old[kind]] for kind in ("photo", "methane"))
    assert new["photo"] in after and new["methane"] in after


def test_a_score_at_another_place_never_stops_a_scan(tmp_path, scenes, ai):
    quiet_day(scenes)
    run(tmp_path, id="other-site")
    (old,), before = read(tmp_path), snapshot(tmp_path)
    assert old["checks"][0]["confidence"] == 0.1235
    ai.network = NO_PACKAGES
    run(tmp_path)
    kept, place = read(tmp_path)
    assert kept == old and place["id"] == "test-site"
    (new,) = place["checks"]
    assert (new["date"], new["status"], new["confidence"]) == ("2019-11-20", "no_leak_seen", None)
    after = snapshot(tmp_path)
    assert all(after[old["checks"][0][kind]] == before[old["checks"][0][kind]]
               for kind in ("photo", "methane"))
    assert new["photo"] in after and new["methane"] in after


@pytest.mark.parametrize("late, kept", [(0.5, True), (None, False)])
def test_the_score_that_counts_is_the_one_stored_last(
        tmp_path, scenes, ai, monkeypatch, late, kept):
    quiet_day(scenes)
    run(tmp_path)
    mark_checked(tmp_path, confidence=None if kept else 0.5)
    ai.network = NO_PACKAGES
    during_encoding(monkeypatch, lambda: mark_checked(tmp_path, confidence=late))
    if kept:
        with pytest.raises(SystemExit, match="was kept"):
            run(tmp_path)
    else:
        run(tmp_path)
    assert stored(tmp_path)["confidence"] == late
    assert not list(tmp_path.rglob("*.tmp"))


def test_without_marss2l_an_old_size_is_kept(tmp_path, sizes, capsys):
    run(tmp_path)
    assert stored_size(tmp_path) == (8.4, 3.1, 13.7, CAUTION)
    sizes.day.rgb[:] = 90
    sizes.size = ImportError(LOCAL)
    check_the_old_result_is_kept(
        tmp_path, capsys, "the packages in requirements-size.txt could not be loaded")


def test_a_refused_size_still_replaces_an_old_one(tmp_path, sizes):
    run(tmp_path)
    sizes.size = Size(None, None, None, "the plume mask is empty")
    run(tmp_path)
    assert stored_size(tmp_path) == (None, None, None, "the plume mask is empty")


def test_without_marss2l_a_check_without_a_size_is_replaced(tmp_path, sizes):
    sizes.size = ImportError(LOCAL)
    run(tmp_path)
    sizes.day.rgb[:] = 90
    run(tmp_path)
    assert stored(tmp_path)["status"] == "leaking" and stored_size(tmp_path)[:3] == (None,) * 3
    assert saved_picture(tmp_path, "photo").max() == 90


def test_a_second_scan_hands_back_its_own_alarm_or_stops(tmp_path, scenes, ai):
    quiet_day(scenes)
    ai.found = PLUME
    assert returned_alarm(tmp_path) is True
    working, ai.network = ai.network, NO_PACKAGES
    with pytest.raises(RuntimeError, match="was kept"):
        returned_alarm(tmp_path)
    ai.network, ai.found = working, CANNOT_JUDGE["cloud"][1]
    assert returned_alarm(tmp_path) is None  # not the alarm of the first scan
    ai.network = NO_PACKAGES
    assert returned_alarm(tmp_path) is None  # no score to keep any more


def test_a_leak_keeps_its_size_when_the_ai_cannot_judge(tmp_path, sizes, ai):
    ai.network = NO_PACKAGES
    run(tmp_path)
    assert (stored(tmp_path)["status"], stored(tmp_path)["confidence"]) == ("leaking", None)
    assert stored_size(tmp_path) == (8.4, 3.1, 13.7, CAUTION)


def test_nothing_is_downloaded_for_the_ai_without_its_packages(tmp_path, scenes, ai):
    quiet_day(scenes)
    ai.network = NO_PACKAGES
    run(tmp_path)
    assert stored(tmp_path)["confidence"] is None
    assert ai.loads == [] and ai.calls == []


@pytest.mark.parametrize("part", ["network", "bands", "found"])
@pytest.mark.parametrize("failure", [
    TypeError, KeyError, AttributeError, ImportError, KeyboardInterrupt])
def test_mistakes_in_the_code_are_not_hidden(tmp_path, scenes, ai, part, failure):
    quiet_day(scenes)
    setattr(ai, part, failure("a mistake"))
    with pytest.raises(failure):
        run(tmp_path / "data")
    assert list(tmp_path.iterdir()) == []


def test_wrong_input_to_the_ai_stops_the_scan(tmp_path, scenes, ai):
    quiet_day(scenes)
    ai.found = ValueError("The two images must show the same place and tile")
    with pytest.raises(SystemExit, match="error: The two images"):
        run(tmp_path / "data")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("before, after, kept", [
    (0.98, 0.98, True), (None, None, True),
    (0.98, 0.97, False), (0.98, None, False), (None, 0.98, False)])
def test_a_persons_check_needs_the_same_confidence(tmp_path, sizes, ai, before, after, kept):
    def answer(score):
        return detector.UnusableImageError("cloud") if score is None else SimpleNamespace(
            score=score, alarm=True)

    ai.found = answer(before)
    run(tmp_path)
    assert stored(tmp_path)["confidence"] == before
    mark_checked(tmp_path)
    ai.found = answer(after)
    run(tmp_path)
    assert stored(tmp_path)["confidence"] == after
    assert stored(tmp_path)["checked_by_person"] is kept


# Stand-ins for the AI packages. As in the real ones, satalign is only imported
# when the network runs. Each of them gives a warning, and the download logs one.
WARN = "import warnings; warnings.simplefilter('always'); warnings.warn('from a package')\n"
AI_PACKAGES = {
    "georeader/__init__.py": "",
    "georeader/geotensor.py": WARN + "class GeoTensor:\n"
                              "    def __init__(self, values, **options): self.values = values\n",
    "huggingface_hub.py": WARN + "import logging\n"
                          "def hf_hub_download(*names, **options):\n"
                          "    logging.getLogger('hub').warning('Retrying https://...')\n"
                          "    return 'file'\n",
    "marss2l/__init__.py": "",
    "marss2l/mars_sentinel2/__init__.py": "",
    "marss2l/mars_sentinel2/plume_detection_model.py": WARN + """
MODELS = {"MARS-S2L": dict.fromkeys((
    "weights", "bands", "multipass", "wind", "cloud_mask", "cat_mbmp", "norm_wind",
    "norm_data", "threshold_prediction", "threshold_pixels"))}
class MARSS2LModel:
    def __init__(self, **settings): warnings.warn("from the model")
    def predict(self, day, reference, wind, validmask):
        import satalign
        satalign.align()
        return validmask, 0.9, False, validmask
""",
    "satalign.py": WARN + "def align(): warnings.warn('from the run')\n",
}
# A whole scan in its own process, so that its exit and everything it prints are real.
# Only the images and the wind are made up.
WHOLE_SCAN = """
import logging, sys, warnings
from pathlib import Path
import numpy as np
import test_scan
from ch4se import scan
from ch4se.bands import Bands

def load_bands(lat, lon, day, tile, item_ids):
    return Bands(lat=lat, lon=lon, day=day, time=day, item_id=day, tile=tile,
                 values=np.full((6, 200, 200), 0.3, "float32"), bad=np.zeros((200, 200), bool))

scan.load_scene = lambda lat, lon, day, tile=None: test_scan.fake_scene(day)
scan.load_bands = load_bands
scan.wind_at = lambda *when: test_scan.Wind(u=3.0, v=4.0, speed=5.0, bearing=36.9)
def settings():
    return list(warnings.filters), warnings.showwarning, logging.root.manager.disable

before = settings()
test_scan.run(Path(sys.argv[1]))
assert settings() == before
"""


def whole_scan(tmp_path, **changes):
    """Run a scan with the stand-in packages, some of them replaced."""
    fakes = tmp_path / "packages"
    for name, text in {**AI_PACKAGES, **changes}.items():
        (fakes / name).parent.mkdir(parents=True, exist_ok=True)
        (fakes / name).write_text(text, encoding="utf-8")
    tests = Path(__file__).resolve().parent
    path = os.pathsep.join(map(str, (fakes, tests.parent, tests)))
    return subprocess.run(
        [sys.executable, "-B", "-c", WHOLE_SCAN, str(tmp_path / "data")],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": path})


def test_warnings_of_the_ai_packages_are_not_shown(tmp_path):
    done = whole_scan(tmp_path)
    assert (done.returncode, done.stderr) == (0, "")
    assert stored(tmp_path / "data")["confidence"] == 0.9
    assert stored(tmp_path / "data")["status"] == "no_leak_seen"


MODEL = "marss2l/mars_sentinel2/plume_detection_model.py"
BROKEN = "the network or its packages failed "
CRASH = "class PanicException(BaseException): pass\nraise PanicException(__file__)"
DAMAGED = {
    "OSError": ("satalign.py", "raise OSError(__file__)", BROKEN + "(OSError)"),
    "RuntimeError": ("satalign.py", "raise RuntimeError(__file__)", BROKEN + "(RuntimeError)"),
    "ValueError": ("satalign.py", "raise ValueError(__file__)", BROKEN + "(ValueError)"),
    "syntax": ("satalign.py", "def", BROKEN + "(SyntaxError)"),
    "empty": ("satalign.py", "", BROKEN + "(AttributeError)"),
    "import": ("satalign.py", "import no_such_package", PACKAGES),
    "exit": ("satalign.py", "raise SystemExit(__file__)", BROKEN + "(SystemExit)"),
    "Rust crash": ("satalign.py", CRASH, BROKEN + "(PanicException)"),
    "Rust crash, first import": (MODEL, CRASH, PACKAGES),
    "no settings": (MODEL, "MODELS, MARSS2LModel = {}, None", BROKEN + "(KeyError)"),
    "no model": (MODEL, AI_PACKAGES[MODEL] + "MARSS2LModel = None", BROKEN + "(TypeError)"),
    "no download": ("huggingface_hub.py", AI_PACKAGES["huggingface_hub.py"].replace(
        "return 'file'", "raise OSError(__file__)"), "the network's weights could not be loaded"),
    "odd answer": (MODEL, AI_PACKAGES[MODEL].replace("return validmask,", "return None,"),
                   BROKEN + "(AttributeError)"),
}


@pytest.mark.parametrize("file, text, why", DAMAGED.values(), ids=DAMAGED)
def test_damaged_ai_packages_never_cost_the_scan_its_result(tmp_path, file, text, why):
    done = whole_scan(tmp_path, **{file: text})
    assert done.returncode == 0, done.stderr
    check = stored(tmp_path / "data")
    assert (check["status"], check["confidence"]) == ("no_leak_seen", None)
    assert done.stderr.startswith(f"warning: the AI could not judge: {why}")
    assert done.stderr.count("\n") == 1 and len(done.stderr) < 200
    assert str(tmp_path) not in done.stdout + done.stderr


@pytest.mark.parametrize("file", ["satalign.py", MODEL])
def test_ctrl_c_in_the_ai_packages_stops_the_scan(tmp_path, file):
    done = whole_scan(tmp_path, **{file: "raise KeyboardInterrupt"})
    assert done.returncode != 0 and "KeyboardInterrupt" in done.stderr
    assert not (tmp_path / "data").exists()
