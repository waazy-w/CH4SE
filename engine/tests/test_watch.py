"""Offline tests of the files the watch reads and writes."""

import json
import os

import pytest

from ch4se import scan, watch

DAY, CLEAN = "2026-12-20", "2026-12-10"
RESULT = {"id": "a", "name": "Place 1", "lat": 1.0, "lon": 5.0, "day": DAY, "clean": CLEAN,
          "hidden": 0.0, "clean_hidden": 0.0, "status": "leaking", "own_status": "leaking",
          "plume_strength": -5.0, "score": 0.98, "ai_alarm": True, "ai": "AI says",
          "photo": f"images/a/{DAY}-photo.png", "methane": f"images/a/{DAY}-methane.png"}
NEVER = [None, True, False, 10**400, -10**400, float("nan"), float("inf"), -float("inf"), "",
         "\ud800", [], {}]  # no field of an alarm the AI gave may hold one of these
WRONG = {
    "id": [5, "A", "../a", "b"], "name": [5, " ", "two\nlines"],
    "lat": [90.5, -91, "1.0"], "lon": [180.5, -181, "5.0"],
    "day": [20261220, "20261220", "2026-02-30", "2026-12-21", "x"],
    "clean": [20261210, "20261210", "2026-02-30", DAY, "2026-12-25", "x"],
    "hidden": [-0.1, 1.1, "0.1"], "clean_hidden": [-0.1, 1.1, "0.1"],
    "status": [5, "leeking", "Leaking"], "own_status": [5, "leeking", "Leaking"],
    "plume_strength": ["-5.0"], "score": [-0.1, 1.1, "0.98"],
    "ai_alarm": [0, 1, "no", "true"], "ai": [5],
    "photo": [5, "../x.png", f"images/b/{DAY}-photo.png"],
    "methane": [5, "../x.png", f"images/a/{DAY}-photo.png"],
}


def test_places_are_read_by_column_name(tmp_path):
    path = tmp_path / "places.csv"
    # Excel puts a byte order mark in front. It must not hide the first column.
    path.write_text("\ufeffid,kind,LON,median rate,lat,name,OGIM id\n"
                    'tm-1,flare,53.7614,,39.384,"Flare, north",77\n', encoding="utf-8")
    assert watch.read_places(path) == ([{"id": "tm-1", "name": "Flare, north", "lat": 39.384,
                                         "lon": 53.7614, "source_url": ""}], [])


def test_a_line_break_in_another_column_is_fine(tmp_path):
    path = tmp_path / "places.csv"
    path.write_text('id,name,lat,lon,note\na,Place 1,1,5,"two\nlines"\n')
    places, failures = watch.read_places(path)
    assert [p["id"] for p in places] == ["a"] and failures == []


@pytest.mark.parametrize("row, why", [
    ("b,Place 2,north,5", "position is not a number"),
    ("b,Place 2,3_1.65,5", "position is not a number"),
    ("b,Place 2,2,0_5", "position is not a number"),
    ("b,Place 2,91,5", "position is out of range"),
    ("B 2,Place 2,2,5", "id may only have lowercase"),
    ("b,,2,5", "it has no name"),
    ("b,Place 2,2", "it has 3 cells, the header has 4"),
    ("a,Place 2,2,5", "line 2 already uses this id"),
])
def test_a_bad_row_is_reported_and_the_others_are_read(tmp_path, row, why):
    path = tmp_path / "places.csv"
    path.write_text(f"id,name,lat,lon\na,Place 1,1,5\n{row}\n\n,,,\nc,Place 3,3,5\n")
    places, failures = watch.read_places(path)
    assert [p["name"] for p in places] == ["Place 1", "Place 3"]
    [(who, said)] = failures
    assert who == f"line 3, {row.split(',')[0]}" and why in said


@pytest.mark.parametrize("text, who", [
    ('id,name,lat,lon\nc,Place 3,3,5\nb,"Place 2,2,5\na,Place 1",1,5\n', "line 4, b"),
    ('id,name,lat,lon,note\nc,Place 3,3,5,x\na,Place 1,1,5,"lost\nb,Place 2,2,5,ok"\n',
     "line 4, a"),
])
def test_rows_swallowed_by_a_lost_quote_are_reported(tmp_path, text, who):
    path = tmp_path / "places.csv"
    path.write_text(text)
    places, failures = watch.read_places(path)
    assert [p["id"] for p in places] == ["c"]
    [(found_at, why)] = failures
    assert found_at == who and "goes on over more than one line" in why


@pytest.mark.parametrize("text, why", [
    ("id,name,lat\na,Place 1,1\n", "must have one column each"),
    ("id,name,lat,lon,lat\na,Place 1,1,5,2\n", "must have one column each"),
    ('id,name,lat,lon,"note\na,Place 1,1,5,x"\n', "header .* more than one line"),
    ('id,name,lat,lon\na,"Place 1,1,5\n', "is not a readable CSV file"),
    ("id,name,lat,lon\n,,,\n", "has no places"),
])
def test_a_wrong_list_is_refused(tmp_path, text, why):
    path = tmp_path / "places.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=why):
        watch.read_places(path)


def test_only_the_first_rows_are_read(tmp_path):
    path = tmp_path / "places.csv"
    path.write_text("id,name,lat,lon\na,Place 1,1,5\nb,Place 2,2,5\nc,,3,5\n")
    places, failures = watch.read_places(path, 2)
    assert [p["id"] for p in places] == ["a", "b"] and failures == []


def test_the_real_data_folder_is_refused():
    with pytest.raises(ValueError, match="own data folder"):
        watch.check_data_folder(scan.DATA)


@pytest.fixture
def website(tmp_path):
    """A stand-in for a copy of a branch without the engine."""
    (tmp_path / "website/data/images").mkdir(parents=True)
    (tmp_path / "website/web").mkdir()
    (tmp_path / "website/web/index.html").touch()
    return tmp_path / "website"


@pytest.mark.parametrize("way", ["itself", "a symlink", "two dots after a symlink",
                                 "a linked folder in images", "a link in an id folder",
                                 "a link in a linked id folder"])
def test_a_way_into_a_data_folder_is_refused(website, tmp_path, way):
    shown, out = website / "data", tmp_path / "out"
    if way == "itself":
        out = shown
    elif way == "a symlink":
        out.symlink_to(shown)
    elif way == "two dots after a symlink":
        (tmp_path / "link").symlink_to(shown / "images")
        out = tmp_path / "link/../new"  # this is website/data/new
    else:
        (out / "images").mkdir(parents=True)
        folder = out / "images/a"
        if way == "a linked folder in images":
            folder.symlink_to(shown / "images")
        else:
            if way == "a link in a linked id folder":
                (tmp_path / "store").mkdir()
                folder.symlink_to(tmp_path / "store")
            else:
                folder.mkdir()
            (folder / "x.png").symlink_to(shown / "x.png")
    with pytest.raises(ValueError, match="own data folder"):
        watch.check_data_folder(out)


@pytest.mark.parametrize("name", ["", "images", "images/a"])
def test_a_folder_that_cannot_be_listed_is_an_error(tmp_path, name):
    (tmp_path / "out/images/a").mkdir(parents=True)
    folder = tmp_path / "out" / name
    folder.chmod(0o300)
    try:
        if os.access(folder, os.R_OK):
            pytest.skip("this user can read every folder")
        with pytest.raises(PermissionError):
            watch.check_data_folder(tmp_path / "out")
    finally:
        folder.chmod(0o700)


def test_a_normal_or_missing_folder_is_fine(tmp_path):
    watch.check_data_folder(tmp_path / "missing")
    (tmp_path / "out/images/a").mkdir(parents=True)
    (tmp_path / "out/images/.DS_Store").touch()
    (tmp_path / "out/images/a/x.png").touch()
    watch.check_data_folder(tmp_path / "out")


def test_good_results_are_read(tmp_path):
    other = {**RESULT, "day": "2026-12-25", "name": "N\u00e4me", "score": None, "ai_alarm": None,
             "photo": "images/a/2026-12-25-photo.png",
             "methane": "images/a/2026-12-25-methane.png"}
    (tmp_path / watch.RESULTS).write_text(json.dumps([RESULT, other]), encoding="utf-8")
    assert watch.read_results(tmp_path) == {("a", DAY): RESULT, ("a", "2026-12-25"): other}


def test_no_file_means_no_results(tmp_path):
    assert watch.read_results(tmp_path) == {}
    assert watch.read_results(tmp_path / "missing") == {}


@pytest.mark.parametrize("key", RESULT)
def test_a_wrong_value_in_a_field_is_refused(tmp_path, key):
    for value in NEVER + WRONG[key]:
        if key == "ai_alarm" and type(value) is bool:  # both are real answers
            continue
        (tmp_path / watch.RESULTS).write_text(json.dumps([{**RESULT, key: value}]))
        with pytest.raises(ValueError, match="is broken"):
            watch.read_results(tmp_path)
            pytest.fail(f"{value!r} was accepted")


@pytest.mark.parametrize("leak_id, day", [
    ("../a", DAY), ("A", DAY), ("a", "2026-12-32"), ("a", "20261220")])
def test_a_wrong_id_or_day_is_refused_with_matching_pictures(tmp_path, leak_id, day):
    pictures = {k: f"images/{leak_id}/{day}-{k}.png" for k in ("photo", "methane")}
    (tmp_path / watch.RESULTS).write_text(
        json.dumps([{**RESULT, "id": leak_id, "day": day, **pictures}]))
    with pytest.raises(ValueError, match="is broken"):
        watch.read_results(tmp_path)


@pytest.mark.parametrize("text", [
    "{", "[1]", "{}", '""', "[" * 100_000, "[" + "1" * 5000 + "]",
    json.dumps([{k: v for k, v in RESULT.items() if k != "ai"}]),
    json.dumps([{**RESULT, "extra": 1}]),
    json.dumps([RESULT, {**RESULT, "own_status": "unclear", "status": "unclear"}]),
], ids=["cut off", "a number", "an object", "a string", "too deep", "too long a number",
        "a missing key", "an extra key", "a day twice"])
def test_a_broken_results_file_is_refused(tmp_path, text):
    (tmp_path / watch.RESULTS).write_text(text)
    with pytest.raises(ValueError, match="is broken, so it was left alone"):
        watch.read_results(tmp_path)


@pytest.mark.parametrize("own_status, ai_alarm, status, good", [
    ("leaking", True, "leaking", True),
    ("leaking", True, "no_leak_seen", False),
    ("leaking", True, "unclear", False),
    ("leaking", False, "leaking", True),
    ("leaking", False, "no_leak_seen", False),
    ("leaking", False, "unclear", False),
    ("leaking", None, "leaking", True),
    ("leaking", None, "no_leak_seen", False),
    ("leaking", None, "unclear", False),
    ("no_leak_seen", True, "leaking", False),
    ("no_leak_seen", True, "no_leak_seen", False),
    ("no_leak_seen", True, "unclear", True),
    ("no_leak_seen", False, "leaking", False),
    ("no_leak_seen", False, "no_leak_seen", True),
    ("no_leak_seen", False, "unclear", False),
    ("no_leak_seen", None, "leaking", False),
    ("no_leak_seen", None, "no_leak_seen", True),
    ("no_leak_seen", None, "unclear", False),
    ("unclear", True, "leaking", False),
    ("unclear", True, "no_leak_seen", False),
    ("unclear", True, "unclear", True),
    ("unclear", False, "leaking", False),
    ("unclear", False, "no_leak_seen", False),
    ("unclear", False, "unclear", True),
    ("unclear", None, "leaking", False),
    ("unclear", None, "no_leak_seen", False),
    ("unclear", None, "unclear", True),
])
def test_a_status_must_follow_from_both_checks(tmp_path, own_status, ai_alarm, status, good):
    check_reading(tmp_path, good, own_status=own_status, ai_alarm=ai_alarm, status=status,
                  score=None if ai_alarm is None else 0.5, plume_strength=-2.0)


@pytest.mark.parametrize("plume_strength, good", [
    (0.0, True), (-2.99, True), (-3.0, False), (-5.0, False)])
def test_no_leak_seen_with_a_strong_signal_is_refused(tmp_path, plume_strength, good):
    check_reading(tmp_path, good, own_status="no_leak_seen", ai_alarm=False,
                  status="no_leak_seen", score=0.5, plume_strength=plume_strength)


def check_reading(folder, good, **changes):
    """RESULT with these changes is read, or refused and left as it was."""
    path, result = folder / watch.RESULTS, {**RESULT, **changes}
    path.write_text(json.dumps([result]))
    before = path.read_bytes()
    if good:
        assert watch.read_results(folder) == {("a", DAY): result}
    else:
        with pytest.raises(ValueError, match="is broken, so it was left alone"):
            watch.read_results(folder)
    assert path.read_bytes() == before


def test_a_key_twice_in_a_result_is_refused(tmp_path):
    text = json.dumps([RESULT]).replace('"ai_alarm": true', '"ai_alarm": true, "ai_alarm": false')
    (tmp_path / watch.RESULTS).write_text(text)
    with pytest.raises(ValueError, match='has "ai_alarm" twice'):
        watch.read_results(tmp_path)


def test_a_results_symlink_that_leads_nowhere_is_an_error(tmp_path):
    (tmp_path / watch.RESULTS).symlink_to(tmp_path / "gone.json")
    with pytest.raises(FileNotFoundError):
        watch.read_results(tmp_path)


def test_write_replaces_the_file_and_leaves_no_tmp(tmp_path):
    path = tmp_path / watch.RESULTS
    path.write_text("old")
    watch.write(path, "N\u00e4me\n")
    assert path.read_text(encoding="utf-8") == "N\u00e4me\n"
    assert [p.name for p in tmp_path.iterdir()] == [watch.RESULTS]
