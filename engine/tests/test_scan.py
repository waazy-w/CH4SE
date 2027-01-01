"""Offline tests of the scan command with fake scenes."""

import json
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ch4se import scan
from ch4se.images import NoImageError, Scene
from ch4se.methane import methane_signal
from ch4se.pictures import methane_picture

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


@pytest.fixture
def scenes(monkeypatch):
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
            "date": "2019-11-20", "status": "leaking", "confidence": None,
            "tonnes_per_hour": None, "tonnes_low": None, "tonnes_high": None,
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
    assert capsys.readouterr().out == "2019-11-20 unclear: no usable signal\n"


def test_flat_view_is_saved_as_unclear(tmp_path, scenes, capsys):
    # The clean day holds the very same pixels, so the signal has no variation.
    scenes["2019-11-20"] = fake_scene("2019-10-06")
    run(tmp_path)
    assert read(tmp_path)[0]["checks"][0]["status"] == "unclear"
    assert capsys.readouterr().out == "2019-11-20 unclear: no usable signal\n"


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


@pytest.mark.parametrize("text", ['[{"id": ', "{}", '[{"id": "x"}]', "[1]"])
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
