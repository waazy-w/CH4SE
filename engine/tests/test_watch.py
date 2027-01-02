"""Offline tests of the watch command: fake days and scenes, the real scan."""

import dataclasses
import datetime as dt
import fcntl
import io
import json
import os
import select
import signal
import sys
import termios
import time
from pathlib import Path
from subprocess import DEVNULL, PIPE, STDOUT, Popen
from subprocess import run as run_program
from types import SimpleNamespace

import pytest
from test_scan import NO_PACKAGES, NO_PLUME, PLUME, ai, fake_scene  # noqa: F401 (ai is a fixture)

from ch4se import scan, watch
from ch4se.days import Days, NoDayError
from ch4se.detector import UnusableImageError
from ch4se.images import NoImageError
from ch4se.wind import NoWindError

DAY, CLEAN = "2026-12-20", "2026-12-10"
RESULT = {"id": "a", "name": "Place 1", "lat": 1.0, "lon": 5.0, "day": DAY, "clean": CLEAN,
          "hidden": 0.0, "clean_hidden": 0.0, "status": "leaking", "own_status": "leaking",
          "plume_strength": -5.0, "score": 0.98, "ai_alarm": True,
          "ai": "AI score 0.98 of 1, alarm",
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
    one = {**RESULT, "name": "N\u00e4me"}
    other = {**one, "day": "2026-12-25", "score": None, "ai_alarm": None,
             "ai": "the AI could not judge: cloud", "photo": "images/a/2026-12-25-photo.png",
             "methane": "images/a/2026-12-25-methane.png"}
    (tmp_path / watch.RESULTS).write_text(json.dumps([one, other]), encoding="utf-8")
    assert watch.read_results(tmp_path) == {("a", DAY): one, ("a", "2026-12-25"): other}


@pytest.mark.parametrize("key, value", [("name", "Place 2"), ("lat", 9.0), ("lon", 6.0)])
def test_one_place_with_two_names_or_positions_is_refused(tmp_path, key, value):
    other = {**RESULT, "day": "2026-12-25", "photo": "images/a/2026-12-25-photo.png",
             "methane": "images/a/2026-12-25-methane.png"}
    path = tmp_path / watch.RESULTS
    path.write_text(json.dumps([RESULT, other]))
    assert len(watch.read_results(tmp_path)) == 2
    path.write_text(json.dumps([RESULT, {**other, key: value}]))
    with pytest.raises(ValueError, match=f"contradicts itself, so it was left alone: a .* {key} "):
        watch.read_results(tmp_path)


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
    score = None if ai_alarm is None else 0.5
    check_reading(tmp_path, good, own_status=own_status, ai_alarm=ai_alarm, status=status,
                  score=score, ai=scan.ai_text(score, ai_alarm), plume_strength=-2.0)


@pytest.mark.parametrize("plume_strength, good", [
    (0.0, True), (-2.99, True), (-3.0, False), (-5.0, False)])
def test_no_leak_seen_with_a_strong_signal_is_refused(tmp_path, plume_strength, good):
    check_reading(tmp_path, good, own_status="no_leak_seen", ai_alarm=False,
                  status="no_leak_seen", score=0.5, ai="AI score 0.5 of 1, no alarm",
                  plume_strength=plume_strength)


def test_an_unclear_result_can_have_a_strong_signal(tmp_path):
    check_reading(tmp_path, True, own_status="unclear", status="unclear", plume_strength=-5.0)


def test_the_same_unknown_word_in_both_statuses_is_refused(tmp_path):
    check_reading(tmp_path, False, own_status="leeking", status="leeking")


@pytest.mark.parametrize("score, ai_alarm, ai, good", [
    (0.9, True, "AI score 0.9 of 1, alarm", True),
    (0.9, False, "AI score 0.9 of 1, no alarm", True),
    (1.0, True, "AI score 1.0 of 1, alarm", True),
    (0, False, "AI score 0.0 of 1, no alarm", True),  # some programs save 0.0 as 0
    (None, None, "the AI could not judge: no wind for 1.0, 5.0", True),
    (0.9, False, "AI score 0.9 of 1, alarm", False),  # else this alarm would leave the list
    (0.9, True, "AI score 0.9 of 1, no alarm", False),
    (0.8, True, "AI score 0.9 of 1, alarm", False),
    (None, None, "AI score 0.9 of 1, alarm", False),
    (None, None, "AI score None of 1, no alarm", False),
    (0.9, False, "the AI could not judge: no wind for 1.0, 5.0", False),
    (None, None, "the AI could not judge: \ud800", False),
])
def test_the_ai_text_must_match_the_score_and_the_alarm(tmp_path, score, ai_alarm, ai, good):
    check_reading(tmp_path, good, own_status="unclear", status="unclear",
                  score=score, ai_alarm=ai_alarm, ai=ai)


@pytest.mark.parametrize("ai_alarm", [True, False])
@pytest.mark.parametrize("score, good", [
    (0.0, True), (1.0, True), (-0.001, False), (-5.0, False), (1.001, False), (1.9, False),
    (5.0, False)])
def test_a_score_outside_0_to_1_is_refused_with_a_matching_text(tmp_path, score, ai_alarm, good):
    check_reading(tmp_path, good, score=score, ai_alarm=ai_alarm,
                  ai=scan.ai_text(score, ai_alarm))


@pytest.mark.parametrize("changes, good", [
    ({"hidden": 0.3}, True), ({"hidden": 0.3001}, False),
    ({"clean_hidden": 0.9999}, True), ({"clean_hidden": 1.0}, False),
    ({"clean": "2026-09-21"}, True), ({"clean": "2026-09-20"}, False),  # 90 and 91 days
    ({"day": "2015-07-01", "clean": "2015-06-23"}, True),
    ({"day": "2015-07-01", "clean": "2015-06-22"}, False),  # before the first satellite
    ({"day": "0001-01-02", "clean": "0001-01-01"}, False),
])
def test_a_result_the_engine_cannot_give_is_refused(tmp_path, changes, good):
    check_reading(tmp_path, good, **changes)


@pytest.mark.parametrize("ahead, good", [(0, True), (1, False)])
def test_a_day_in_the_future_is_refused(tmp_path, ahead, good):
    date = dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=ahead)
    check_reading(tmp_path, good, day=str(date), clean=str(date - dt.timedelta(days=5)))


def check_reading(folder, good, **changes):
    """RESULT with these changes is read, or refused and left as it was."""
    path, result = folder / watch.RESULTS, {**RESULT, **changes}
    for picture in ("photo", "methane"):
        result[picture] = f"images/a/{result['day']}-{picture}.png"
    path.write_text(json.dumps([result]))
    before = path.read_bytes()
    if good:
        assert watch.read_results(folder) == {("a", result["day"]): result}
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


def test_a_write_that_fails_keeps_the_old_file(tmp_path):
    path = tmp_path / watch.RESULTS
    path.write_text("old")
    with pytest.raises(UnicodeEncodeError):
        watch.write(path, "new \ud800")
    assert path.read_text() == "old"


def test_the_file_is_whole_at_every_moment_of_a_write(tmp_path):
    """It looks after every single call that write() makes, as the website could."""
    path, seen = tmp_path / "x.json", []
    path.write_text("old")
    os.link(path, tmp_path / "the old file")  # shows if somebody writes into it

    def look(*args):
        seen.append(path.read_text() if path.exists() else "missing")

    before = sys.getprofile()
    sys.setprofile(look)
    try:
        watch.write(path, "new")
    finally:
        sys.setprofile(before)
    assert set(seen) == {"old", "new"}
    assert (tmp_path / "the old file").read_text() == "old"


@pytest.fixture
def world(monkeypatch, tmp_path, ai):  # noqa: F811
    """Places a, b, c ... at lat 1, 2, 3 ... Set days, plumes, cloudy and ai_finds per lat.

    days[lat] is a Days or an exception. scanned lists the lats that were downloaded.
    """
    fake = SimpleNamespace(days={}, plumes=set(), cloudy=set(), ai_finds={},
                           scanned=[], picked=[], ai=ai, data=tmp_path / "out",
                           csv=tmp_path / "places.csv")

    def pick_days(lat, lon, before=None):
        fake.picked.append((lat, before))
        found = fake.days.get(lat, days())
        if isinstance(found, BaseException):
            raise found
        return found

    def load_scene(lat, lon, day, tile=None):
        if day not in (d.clean for d in [days(), *fake.days.values()] if isinstance(d, Days)):
            fake.scanned.append(lat)
            ai.found = fake.ai_finds.get(lat, NO_PLUME)
            return fake_scene(day, plume=lat in fake.plumes, cloudy=lat in fake.cloudy)
        return fake_scene(day)

    monkeypatch.setattr(watch, "pick_days", pick_days)
    monkeypatch.setattr(scan, "load_scene", load_scene)
    return fake


def days(day=DAY, clean=CLEAN, hidden=0.0, clean_hidden=0.0):
    return Days(day, clean, "31SGR", 8, hidden, clean_hidden)


def write_places(world, count):
    rows = [f"{chr(96 + n)},Place {n},{n},5" for n in range(1, count + 1)]
    world.csv.write_text("id,name,lat,lon\n" + "\n".join(rows) + "\n")


def run(world, *options, code=None):
    """Run the command. code is the expected exit code or message, None for success."""
    arguments = [str(world.csv), "--data", str(world.data), *options]
    if code is None:
        return watch.main(arguments)
    with pytest.raises(SystemExit) as stop:
        try:
            watch.main(arguments)
        except KeyboardInterrupt:  # it would end all the tests
            pytest.fail("Ctrl-C ends in a traceback")
    if isinstance(code, int):
        assert stop.value.code == code
    else:
        assert code in str(stop.value.code)


def alarms(world):
    return (world.data / watch.ALARMS).read_text()


def counts(world):
    """{label: number} of the lines at the end of the list."""
    found = {}
    for line in alarms(world).split("Places in this run", 1)[1].splitlines()[1:]:
        label, _, number = line.partition(":")
        if number.split() and number.split()[0].isdigit():
            found[label.strip()] = int(number.split()[0])
    return found


def order(world):
    """The ids on the list, top first."""
    return [line.split("(")[1].split(")")[0]
            for line in alarms(world).splitlines() if line[:1].isdigit()]


def stored(world):
    return {r["id"]: r for r in json.loads((world.data / watch.RESULTS).read_text())}


def files(world):
    """{path: content} of everything in the folder."""
    return {p: p.read_bytes() for p in world.data.rglob("*") if p.is_file()}


def found(score, alarm):
    return SimpleNamespace(score=score, alarm=alarm)


def test_the_strongest_alarms_come_first(world):
    write_places(world, 7)
    world.plumes = {1, 2, 3, 6}
    world.ai_finds = {
        1: found(0.1, False),                          # only our check, the AI disagrees
        2: UnusableImageError("cloud"),                # only our check, the AI can't tell
        3: found(0.80, True), 6: found(0.95, True),    # both
        4: found(0.99, True), 5: found(0.999, True),   # only the AI
        7: found(0.97, False),                         # a high score is not an alarm
    }
    run(world)
    assert order(world) == ["f", "c", "e", "d", "b", "a"]
    assert counts(world) == {"checked": 7, "alarm": 6, "nothing seen": 1, "could not judge": 0,
                             "failed, not checked": 0}


@pytest.mark.parametrize("wording", ["reworded", "reworded, alarm", "reworded, no alarm"])
def test_a_new_wording_of_the_ai_text_changes_nothing_else(world, monkeypatch, wording):
    for module in (scan, watch):  # the same function writes the text and checks a stored one
        monkeypatch.setattr(module, "ai_text", lambda score, alarm, why="": wording)
    write_places(world, 6)
    world.plumes = {1, 2, 3}
    cannot = UnusableImageError("cloud")
    world.ai_finds = {1: found(0.1, False), 2: cannot, 3: found(0.8, True),
                      4: found(0.9, True), 5: found(0.97, False), 6: cannot}
    run(world)
    assert order(world) == ["c", "d", "b", "a"]
    assert {k: r["ai_alarm"] for k, r in stored(world).items()} == {
        "a": False, "b": None, "c": True, "d": True, "e": False, "f": None}
    assert counts(world)["alarm"] == 4 and counts(world)["nothing seen"] == 2
    assert "(in 1 of them the AI could not judge)" in alarms(world)
    assert alarms(world).count(f"; {wording}\n") == 4
    world.scanned.clear()
    run(world)
    assert world.scanned == [] and order(world) == ["c", "d", "b", "a"]


def test_without_a_score_the_stronger_signal_comes_first():
    def alarm(leak_id, strength):
        return {"id": leak_id, "day": DAY, "status": "leaking", "score": None,
                "ai_alarm": None, "plume_strength": strength}

    weak, strong = alarm("a", -3.0), alarm("b", -9.0)
    assert sorted([weak, strong], key=watch.strength) == [strong, weak]


def test_an_alarm_says_what_a_person_needs(world, capsys):
    write_places(world, 1)
    world.plumes, world.ai_finds = {1}, {1: PLUME}
    world.days[1] = days(hidden=0.125, clean_hidden=0.02)
    run(world)
    text = alarms(world)
    for part in ("Place 1 (a), 1.0, 5.0", f"day {DAY}, 12.5% hidden",
                 f"earlier day {CLEAN}, 2.0% hidden", "status leaking, AI score 0.98",
                 "why: our own check saw a large patch", "An alarm is not a confirmed leak",
                 "A person must look at the pictures first."):
        assert part in text
    for kind in ("photo", "methane"):
        picture = world.data.resolve() / f"images/a/{DAY}-{kind}.png"
        assert str(picture) in text and picture.is_file()
    out = capsys.readouterr().out
    assert text in out
    assert "found a leak" not in (text + out).lower()


def test_an_ai_alarm_alone_is_on_the_list(world):
    write_places(world, 1)
    world.ai_finds = {1: PLUME}
    run(world)
    assert order(world) == ["a"]
    assert "status unclear" in alarms(world) and "our own check saw nothing; AI" in alarms(world)


@pytest.mark.parametrize("failure", [
    NoDayError("too cloudy"), RuntimeError("catalogue search failed"), OSError("bad image"),
    KeyError("grid:code")])
def test_one_failing_place_does_not_stop_the_others(world, failure):
    write_places(world, 3)
    world.days[2] = failure
    run(world)
    assert world.scanned == [1, 3]
    assert counts(world)["checked"] == 2 and counts(world)["failed, not checked"] == 1
    assert f"- b: {type(failure).__name__}: " in alarms(world)
    assert str(failure.args[0]) in alarms(world)


def test_a_failing_scan_does_not_stop_the_others(world):
    write_places(world, 3)
    world.ai_finds = {2: ValueError("odd image")}
    run(world)
    assert set(stored(world)) == {"a", "c"}
    assert "- b: ValueError: odd image" in alarms(world)


def test_when_every_place_fails_the_command_fails(world):
    write_places(world, 2)
    world.days = {1: NoDayError("cloud"), 2: NoDayError("cloud")}
    run(world, code="no place could be checked")
    assert counts(world)["checked"] == 0 and counts(world)["failed, not checked"] == 2


def test_running_again_skips_stored_places_and_retries_failed_ones(world):
    write_places(world, 3)
    world.plumes, world.days[2] = {1}, NoDayError("too cloudy")
    run(world)
    del world.days[2]
    world.scanned.clear()
    run(world)
    assert world.scanned == [2]
    assert counts(world)["checked"] == 3 and counts(world)["failed, not checked"] == 0
    assert order(world) == ["a"] and "earlier run" not in alarms(world)


def test_a_newer_day_is_scanned_and_the_old_alarm_stays(world):
    write_places(world, 1)
    world.plumes = {1}
    run(world)
    world.plumes, world.days[1] = set(), days("2026-12-25", DAY)
    world.scanned.clear()
    run(world)
    assert world.scanned == [1]
    assert "1. [earlier run] Place 1 (a)" in alarms(world)
    assert "ALARMS TO LOOK AT: 1 (1 from earlier runs)" in alarms(world)
    assert counts(world)["alarm"] == 0 and counts(world)["nothing seen"] == 1


def test_a_failure_does_not_remove_an_old_alarm(world):
    write_places(world, 2)
    world.plumes = {1}
    run(world)
    world.days[1] = RuntimeError("no network")
    run(world)
    assert order(world) == ["a"] and counts(world)["failed, not checked"] == 1


def test_a_lost_picture_is_made_again(world):
    write_places(world, 2)
    run(world)
    (world.data / f"images/b/{DAY}-photo.png").unlink()
    world.scanned.clear()
    run(world)
    assert world.scanned == [2]


def test_a_moved_place_is_not_taken_as_stored(world):
    write_places(world, 2)
    run(world)
    world.csv.write_text("id,name,lat,lon\na,Place 1,9,5\nb,Place 2,2,5\n")
    run(world)
    assert "- a: ValueError: a is already stored and its lat is 1.0, not 9.0" in alarms(world)


def test_a_moved_place_keeps_its_old_alarm_also_without_leaks_json(world):
    write_places(world, 2)
    world.plumes = {1}
    run(world)
    (world.data / "leaks.json").unlink()
    good = world.csv.read_text()
    world.csv.write_text("id,name,lat,lon\na,Place 1,9,5\nb,Place 2,2,5\n")
    world.days = {n: days("2026-12-25", DAY) for n in (1, 2, 9)}
    world.scanned.clear()
    run(world)
    assert "- a: ValueError: a is already stored and its lat is 1.0, not 9.0" in alarms(world)
    assert world.scanned == [2] and order(world) == ["a"] and stored(world)["a"]["lat"] == 1

    world.csv.write_text(good)  # the file can still be used
    run(world)
    assert world.scanned == [2, 1] and counts(world)["checked"] == 2


@pytest.mark.parametrize("key, value", [("name", "Place 2"), ("lat", 9.0), ("lon", 6.0)])
@pytest.mark.parametrize("change", ["one of two days", "every day"])
def test_a_place_edited_in_the_results_only_is_refused(world, key, value, change):
    """It must not replace the old result, also not if the list of places has the same edit."""
    write_places(world, 1)
    world.plumes = {1}
    run(world)
    if change == "one of two days":
        world.days[1] = days("2026-12-25", DAY)
        run(world)
        why = "watch.json contradicts itself, so it was left alone: a is"
    else:
        why = "watch.json contradicts leaks.json, so both were left alone: a is"
    path = world.data / watch.RESULTS
    *others, last = json.loads(path.read_text())
    path.write_text(json.dumps([*others, {**last, key: value}]))
    before = files(world)
    world.picked.clear()
    place = {"id": "a", "name": "Place 1", "lat": 1, "lon": 5}
    for row in (place, {**place, key: value}):
        world.csv.write_text("id,name,lat,lon\n" + ",".join(map(str, row.values())) + "\n")
        run(world, code=why)
        assert files(world) == before and world.picked == []


def test_a_name_typed_another_way_is_still_the_same_place(world):
    """Two Unicode forms of one name: scan() accepts both, so the results must too."""
    write_places(world, 1)
    one_letter, two_signs = "N\u00e4me", "Na\u0308me"
    world.plumes = {1}
    for day, name in ((DAY, one_letter), ("2026-12-25", two_signs)):
        world.csv.write_text(f"id,name,lat,lon\na,{name},1,5\n", encoding="utf-8")
        world.days[1] = days(day)
        run(world)
    assert [r["name"] for r in json.loads((world.data / watch.RESULTS).read_text())] == [
        one_letter, two_signs]
    world.scanned.clear()
    before = files(world)
    for day in (DAY, "2026-12-25"):
        world.days[1] = days(day)
        run(world)
    assert world.scanned == [] and counts(world)["checked"] == 1
    assert files(world)[world.data / watch.RESULTS] == before[world.data / watch.RESULTS]


@pytest.mark.parametrize("during", ["pick", "scan"])
def test_ctrl_c_keeps_what_is_finished(world, during):
    write_places(world, 4)
    world.plumes = {1}
    if during == "pick":
        world.days[3] = KeyboardInterrupt()
    else:
        world.ai_finds[3] = KeyboardInterrupt()
    run(world, code=130)
    assert set(stored(world)) == {"a", "b"} and order(world) == ["a"]
    assert counts(world)["checked"] == 2 and counts(world)["not reached"] == 2
    assert not list(world.data.rglob("*.tmp"))

    world.days.clear(), world.ai_finds.clear(), world.scanned.clear()
    run(world)
    assert world.scanned == [3, 4] and counts(world)["checked"] == 4


def ctrl_c_at(monkeypatch, name, call, half=False):
    """Ctrl-C at this call of watch.<name>. half leaves half of the file that it writes."""
    real, calls = getattr(watch, name), []

    def stop(*args):
        calls.append(args)
        if len(calls) != call:
            return real(*args)
        if half:
            args[0].with_name(args[0].name + ".tmp").write_text(args[1][:40])
        raise KeyboardInterrupt

    monkeypatch.setattr(watch, name, stop)


@pytest.mark.parametrize("name", [
    "check_data_folder", "read_places", "read_results", "read_leaks"])
def test_ctrl_c_before_the_first_place_ends_the_same_way(world, monkeypatch, capsys, name):
    write_places(world, 2)
    ctrl_c_at(monkeypatch, name, 1)
    run(world, code=130)
    assert capsys.readouterr().out == "\nstopped; finished places are kept\n"
    assert world.picked == [] and not world.data.exists()


@pytest.mark.parametrize("call", [1, 2])
def test_ctrl_c_while_the_output_is_wrapped_ends_the_same_way(world, monkeypatch, capsys, call):
    ctrl_c_at(monkeypatch, "Output", call)
    run(world, code=130)
    assert capsys.readouterr() == ("\nstopped; finished places are kept\n", "")
    assert world.picked == [] and not world.data.exists()


@pytest.mark.parametrize("again", [False, True])
def test_ctrl_c_waits_a_moment_for_a_tee_that_ends_later(world, monkeypatch, capsys, again):
    """again: a second Ctrl-C during this wait."""
    write_places(world, 2)
    world.days[2] = KeyboardInterrupt()
    reader, writer = os.pipe()

    def sleep(seconds):
        os.close(reader)
        if again:
            raise KeyboardInterrupt

    with open(writer, "w") as out:
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(watch.time, "sleep", sleep)
        run(world, code=130)
    assert capsys.readouterr().err.endswith("\nstopped; finished places are kept\n")
    assert set(stored(world)) == {"a"}


@pytest.mark.parametrize("stopped_before", [False, True])
@pytest.mark.parametrize("name, call", [("write", 5), ("write", 6), ("report", 3), ("print", 1)])
def test_ctrl_c_at_the_end_ends_the_same_way(world, monkeypatch, capsys,
                                             name, call, stopped_before):
    """a and b take 4 writes and 2 reports. stopped_before: the second Ctrl-C of this run."""
    write_places(world, 3)
    world.plumes = {1}
    world.days[3] = KeyboardInterrupt() if stopped_before else NoDayError("cloud")
    if name == "print":
        def stop(*args, **kwargs):
            if "ALARMS TO LOOK AT" in str(args):
                raise KeyboardInterrupt
            print(*args, **kwargs)

        monkeypatch.setattr(watch, "print", stop, raising=False)
    else:
        more = 0 if stopped_before else 2 if name == "write" else 1  # the failed place saves too
        ctrl_c_at(monkeypatch, name, call + more, half=name == "write")
    run(world, code=130)
    assert capsys.readouterr().out.count("\nstopped; finished places are kept\n") == 1
    assert set(stored(world)) == {"a", "b"} and order(world) == ["a"]

    monkeypatch.setattr(watch, "print", print, raising=False)
    world.days.clear(), world.scanned.clear()
    run(world)
    assert world.scanned == [3] and set(stored(world)) == {"a", "b", "c"}
    assert not list(world.data.rglob("*.tmp"))


def test_the_signal_is_stored_as_measured(world, monkeypatch):
    real, seen = watch.judge, []
    monkeypatch.setattr(watch, "judge", lambda plume: seen.append(plume.strength) or real(plume))
    write_places(world, 2)
    world.plumes = {1}
    run(world)
    assert [r["plume_strength"] for r in stored(world).values()] == seen
    assert seen[0] != round(seen[0], 6)  # so a rounded one would differ


def test_results_of_places_on_another_list_are_kept(world):
    write_places(world, 2)
    world.plumes = {1}
    run(world)
    first = stored(world)
    world.csv.write_text("id,name,lat,lon\nc,Place 3,3,5\n")
    run(world)
    assert set(stored(world)) == {"a", "b", "c"}
    assert {k: r for k, r in stored(world).items() if k != "c"} == first


@pytest.fixture
def checkout(tmp_path):
    """A stand-in for a checkout of the repo, so a broken rule cannot touch the real one."""
    (tmp_path / "repo/web").mkdir(parents=True)
    (tmp_path / "repo/web/index.html").touch()
    (tmp_path / "repo/engine/ch4se").mkdir(parents=True)
    (tmp_path / "repo/engine/ch4se/scan.py").touch()
    (tmp_path / "repo/data/images").mkdir(parents=True)
    return tmp_path / "repo"


@pytest.mark.parametrize("way", ["absolute", "relative", "symlink", "inside", "images symlink",
                                 "symlink above"])
def test_the_repos_data_folder_is_refused(world, checkout, tmp_path, monkeypatch, way):
    write_places(world, 1)
    monkeypatch.chdir(checkout / "engine")
    data, link = checkout / "data", tmp_path / "link"
    if way == "symlink":
        link.symlink_to(data)
    elif way == "symlink above":
        link.symlink_to(checkout)
    elif way == "images symlink":
        link.mkdir()
        (link / "images").symlink_to(data / "images")
    world.data = {"absolute": data, "relative": "../data", "inside": data / "new",
                  "symlink above": link / "data"}.get(way, link)
    run(world, code="must not be the repo's own data folder")
    assert world.picked == []
    assert [p.name for p in data.rglob("*")] == ["images"]


def test_another_folder_named_data_is_fine(world, tmp_path):
    write_places(world, 1)
    world.data = tmp_path / "data"
    run(world)
    assert set(stored(world)) == {"a"}


@pytest.mark.parametrize("name", ["engine/data", "data"])
def test_a_data_folder_that_no_website_shows_is_fine(world, checkout, monkeypatch, name):
    write_places(world, 1)
    for folder in (checkout, checkout / "engine"):
        (folder / "README.md").write_text("# CH4SE\n")
    if name == "data":  # a copy without the website
        (checkout / "web/index.html").unlink()
    monkeypatch.chdir((checkout / name).parent)
    world.data = Path("data")
    run(world)
    assert set(stored(world)) == {"a"}


def test_two_dots_after_a_symlink_start_where_it_leads(world, website, tmp_path):
    write_places(world, 1)
    (tmp_path / "link").symlink_to(website / "data/images")
    world.data = tmp_path / "link/../new"  # this is website/data/new
    run(world, code="must not be the repo's own data folder")
    assert world.picked == [] and [p.name for p in (website / "data").rglob("*")] == ["images"]


def test_data_is_required(world, capsys):
    write_places(world, 1)
    with pytest.raises(SystemExit):
        watch.main([str(world.csv)])
    assert "--data" in capsys.readouterr().err


@pytest.mark.parametrize("row, why", [
    ("b,Place 2,north,5", "position is not a number"),
    ("b,Place 2,nan,5", "position is out of range"),
    ("b,Place 2,91,5", "position is out of range"),
    ("B 2,Place 2,2,5", "id may only have lowercase"),
    ("../b,Place 2,2,5", "id may only have lowercase"),
    ("b,,2,5", "it has no name"),
    ("b,Place 2,2", "it has 3 cells, the header has 4"),
    ("b,Place 2,Algeria,2,5", "it has 5 cells, the header has 4"),
    ("a,Place 2,2,5", "line 2 already uses this id"),
])
def test_a_bad_row_is_listed_and_the_rest_is_checked(world, row, why):
    world.csv.write_text(f"id,name,lat,lon\na,Place 1,1,5\n{row}\n\n,,,\nc,Place 3,3,5\n")
    run(world)
    assert world.scanned == [1, 3]
    assert f"- line 3, {row.split(',')[0]}: {why}" in alarms(world)
    assert "Places in this run: 3\n" in alarms(world)
    assert counts(world)["failed, not checked"] == 1


def test_a_place_swallowed_by_a_lost_quote_is_not_lost_silently(world):
    world.csv.write_text('id,name,lat,lon\na,Place 1,1,5\nb,"Place 2,2,5\nc,Place 3",3,5\n')
    run(world)
    assert world.scanned == [1]
    assert "- line 4, b: a cell goes on over more than one line" in alarms(world)


@pytest.mark.parametrize("text, why", [
    ("", "must have one column each"),
    ("id,name,lat\na,Place 1,1\n", "must have one column each"),
    ("id,name,lat,lon,lat\na,Place 1,1,5,2\n", "must have one column each"),
    ("id,name,lat,lon\n", "has no places"),
    ("id,name,lat,lon\n,,,\n\n", "has no places"),
    ('id,name,lat,lon\na,"Place 1,1,5\nb,Place 2,2,5\n', "is not a readable CSV file"),
])
def test_an_empty_or_wrong_list_is_an_error(world, text, why):
    world.csv.write_text(text)
    run(world, code=why)
    assert not world.data.exists()


def test_an_earlier_day_that_is_too_hidden_never_reads_as_nothing_seen(world):
    write_places(world, 3)
    for lat, share in ((1, 0.35), (2, 0.36), (3, 0.36)):
        world.days[lat] = days(clean_hidden=share)
    world.plumes = {3}
    world.ai_finds = {n: UnusableImageError("cloud on the earlier day") for n in (1, 2, 3)}
    run(world)
    assert stored(world)["b"]["status"] == "no_leak_seen"
    assert counts(world) == {"checked": 3, "alarm": 1, "nothing seen": 1, "could not judge": 1,
                             "failed, not checked": 0}
    assert f"- b: day {DAY}, 0.0% hidden; earlier day {CLEAN}, 36.0% hidden; " in alarms(world)
    assert "much of the earlier day is hidden, so the comparison is weak" in alarms(world)


def test_an_unclear_result_is_not_nothing_seen(world):
    write_places(world, 1)
    world.cloudy = {1}
    run(world)
    assert counts(world)["could not judge"] == 1 and counts(world)["nothing seen"] == 0


def test_without_the_ai_packages_it_works_and_says_so(world):
    write_places(world, 3)
    world.plumes, world.ai.network = {2}, NO_PACKAGES
    run(world)
    assert order(world) == ["b"] and "AI score none" in alarms(world)
    assert "nothing seen:      2 (in 2 of them the AI could not judge)" in alarms(world)
    assert world.ai.calls == []


def test_before_and_first_are_passed_on(world):
    write_places(world, 3)
    run(world, "--before", "2026-12-21", "--first", "2")
    assert world.picked == [(1.0, "2026-12-21"), (2.0, "2026-12-21")]
    assert "Places in this run: 2\n" in alarms(world)


@pytest.mark.parametrize("options", [("--before", "2026-02-30"), ("--before", "20261221"),
                                     ("--first", "0"), ("--first", "-1")])
def test_bad_options_are_refused(world, options):
    write_places(world, 1)
    run(world, *options, code=2)
    assert world.picked == []


@pytest.mark.parametrize("name", [watch.RESULTS, "leaks.json"])
@pytest.mark.parametrize("text", ["{", '[{"id": "a"}]', "[1]", "{}", '""'])
def test_a_broken_file_is_left_alone(world, name, text):
    write_places(world, 1)
    world.data.mkdir()
    (world.data / name).write_text(text)
    run(world, code="is broken, so it was left alone")
    assert (world.data / name).read_text() == text and world.picked == []


@pytest.mark.parametrize("text", [
    'a,Place 1,1,5,"lost\nb,Place 2,2,5,ok"\n',
    'a,Place 1,1,5,"12 inch\nb,Place 2,2,5,12"\n',
    'a,Place 1,1,5,x,"lost\nb,Place 2,2,5,ok"\n',
    'a,Place 1,1,5,"lost\rb,Place 2,2,5,ok"\n',
])
def test_a_place_swallowed_in_another_column_is_not_lost_silently(world, text):
    world.csv.write_text(f"id,name,lat,lon,note\n{text}c,Place 3,3,5,x\n")
    run(world)
    assert world.scanned == [3]
    assert "- line 3, a: a cell goes on over more than one line" in alarms(world)


def test_a_place_swallowed_by_the_header_is_not_lost_silently(world):
    world.csv.write_text('id,name,lat,lon,"note\na,Place 1,1,5,x"\nb,Place 2,2,5,x\n')
    run(world, code="goes on over more than one line")
    assert world.picked == []


@pytest.mark.parametrize("name", ["data", "DATA", "Data/Images", "data/new", "out/../data"])
def test_the_data_folder_of_a_website_only_copy_is_refused(world, website, name):
    write_places(world, 1)
    (website / "out").mkdir()
    world.data = website / name
    run(world, code="must not be the repo's own data folder")
    assert world.picked == [] and [p.name for p in (website / "data").rglob("*")] == ["images"]


@pytest.mark.parametrize("name", ["images", "images/a", "images/a/x.png.tmp", "watch.json.tmp"])
def test_a_symlink_inside_the_folder_into_the_data_folder_is_refused(world, website, name):
    write_places(world, 1)
    link = world.data / name
    link.parent.mkdir(parents=True)
    link.symlink_to(website / "data/images")
    run(world, code="must not be the repo's own data folder")
    assert world.picked == []


@pytest.mark.parametrize("name", ["Images/a", "IMAGES/A", f"Images/a/{DAY}-photo.png.tmp"])
def test_a_symlink_in_a_folder_spelled_another_way_is_refused(world, website, name):
    write_places(world, 1)
    link = world.data / name
    link.parent.mkdir(parents=True)
    if not (world.data / "images").exists():
        pytest.skip("here Images and images are two folders, and only images is used")
    target = website / "data/images"
    link.symlink_to(target / "x.png" if link.suffix else target)
    before = sorted(world.data.rglob("*"))
    run(world, code="must not be the repo's own data folder")
    assert world.picked == [] and sorted(world.data.rglob("*")) == before
    assert [p.name for p in (website / "data").rglob("*")] == ["images"]


def test_a_pictures_folder_that_cannot_be_listed_is_refused(world, website):
    write_places(world, 1)
    pictures = world.data / "images"
    pictures.mkdir(parents=True)
    (pictures / "a").symlink_to(website / "data/images")
    pictures.chmod(0o300)  # files can be written in it, but the symlink can't be seen
    try:
        if os.access(pictures, os.R_OK):
            pytest.skip("this user can read every folder")
        run(world, code="Permission denied")
    finally:
        pictures.chmod(0o700)
    assert world.picked == [] and [p.name for p in world.data.iterdir()] == ["images"]
    assert [p.name for p in (website / "data").rglob("*")] == ["images"]


@pytest.mark.parametrize("way", ["its name", "a link to it", "where it leads"])
def test_a_data_folder_that_is_a_symlink_is_refused(world, website, tmp_path, monkeypatch, way):
    write_places(world, 1)
    store, link = tmp_path / "store", tmp_path / "link"
    (website / "data").rename(store)
    (website / "data").symlink_to("../store")
    link.symlink_to(website / "data")
    world.data = {"its name": website / "data", "a link to it": link / "new"}.get(way, store)
    if way == "where it leads":  # only known for the copy that is running
        monkeypatch.setattr(watch, "DATA", website / "data")
    run(world, code="must not be the repo's own data folder")
    assert world.picked == [] and [p.name for p in store.rglob("*")] == ["images"]


@pytest.mark.parametrize("name", ["../out", "../../other/data"])
def test_other_folders_can_be_used_twice(world, website, tmp_path, monkeypatch, name):
    write_places(world, 1)
    (tmp_path / "other").mkdir()
    (tmp_path / "other/README.md").write_text("# Something else\n")
    monkeypatch.chdir(website / "data")
    world.data = type(tmp_path)(name)
    run(world)
    run(world)
    assert world.scanned == [1] and set(stored(world)) == {"a"}


def test_the_list_says_that_nothing_seen_is_no_proof(world):
    write_places(world, 1)
    run(world)
    assert "Nothing seen does not prove that there is no leak." in alarms(world)


def test_the_score_also_sorts_alarms_the_ai_disagrees_with(world):
    write_places(world, 3)
    world.plumes = {1, 2, 3}
    world.ai_finds = {1: found(0.1, False), 2: found(0.4, False), 3: found(0.2, False)}
    run(world)
    assert order(world) == ["b", "c", "a"]


def test_results_are_saved_after_each_place(world, monkeypatch):
    write_places(world, 3)
    real, seen = watch.pick_days, []

    def pick_days(*args):
        seen.append((set(stored(world)), counts(world)["checked"]) if world.picked else None)
        return real(*args)

    monkeypatch.setattr(watch, "pick_days", pick_days)
    run(world)
    assert seen == [None, ({"a"}, 1), ({"a", "b"}, 2)]


@pytest.mark.parametrize("name", [watch.RESULTS, watch.ALARMS])
def test_a_save_error_stops_the_run(world, monkeypatch, name):
    write_places(world, 2)
    real = watch.write

    def write(path, text):
        if path.name == name:
            raise OSError("disk full")
        real(path, text)

    monkeypatch.setattr(watch, "write", write)
    run(world, code="error: disk full")
    assert len(world.picked) == 1


def test_a_terminal_that_cannot_show_a_letter_is_no_error(world, monkeypatch):
    world.csv.write_text("id,name,lat,lon\na,N\u00e4me,1,5\nb,Place 2,2,5\nc,Place 3,3,5\n",
                         encoding="utf-8")
    world.plumes, world.days[2] = {1}, RuntimeError("n\u00e4h")
    out = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr("sys.stdout", out)
    run(world)
    out.flush()
    assert b"1. N\\xe4me (a)" in out.buffer.getvalue()
    assert world.scanned == [1, 3] and "N\u00e4me" in (world.data / watch.ALARMS).read_text("utf-8")


@pytest.mark.parametrize("key, value", [
    ("plume_strength", "x"), ("plume_strength", None), ("plume_strength", True),
    ("ai_alarm", "no"), ("ai_alarm", 1), ("ai_alarm", 0), ("ai_alarm", [])])
def test_a_wrong_value_in_the_results_is_a_broken_file(world, key, value):
    write_places(world, 1)
    run(world)
    path = world.data / watch.RESULTS
    path.write_text(json.dumps([{**stored(world)["a"], key: value}]))
    before = path.read_text()
    world.picked.clear()
    run(world, code="is broken, so it was left alone")
    assert path.read_text() == before and world.picked == []


def test_every_kind_of_result_can_be_read_again(world):
    write_places(world, 9)
    world.plumes, world.cloudy = {1, 2, 3}, {4, 5, 6}
    world.ai_finds = {n: (found(1.0, True), found(0.0, False), UnusableImageError("cloud"))[n % 3]
                      for n in range(1, 10)}
    world.days[1] = days(hidden=0.3, clean_hidden=0.99)
    run(world)
    path = world.data / watch.RESULTS
    before, first = path.read_bytes(), stored(world)
    kinds = {(r["own_status"], r["ai_alarm"]) for r in first.values()}
    assert kinds == {(own, alarm) for own in watch.STATUSES for alarm in (True, False, None)}
    assert {r["status"] for r in first.values()} == set(watch.STATUSES)
    world.scanned.clear()
    run(world)
    assert world.scanned == [] and path.read_bytes() == before




def test_a_wrong_value_in_any_field_is_a_broken_file(world):
    write_places(world, 1)
    world.plumes, world.ai_finds = {1}, {1: PLUME}
    run(world)
    path, good, listed = world.data / watch.RESULTS, stored(world)["a"], alarms(world)
    assert good.keys() == WRONG.keys()
    world.picked.clear()
    changed = [{**good, "extra": 1}]
    for key in good:
        changed.append({k: v for k, v in good.items() if k != key})
        changed += [{**good, key: value} for value in NEVER + WRONG[key]
                    if not (key == "ai_alarm" and type(value) is bool)]  # both are real answers
    for leak_id, day in (("../a", DAY), ("A", DAY), ("a", "2026-12-32"), ("a", "20261220")):
        changed.append({**good, "id": leak_id, "day": day,  # with the pictures that go with it
                        **{k: f"images/{leak_id}/{day}-{k}.png" for k in ("photo", "methane")}})
    for result in changed:
        path.write_text(json.dumps([result]))
        before = path.read_bytes()
        try:
            run(world, code="is broken, so it was left alone")
        except BaseException as e:
            differs = {k: v for k, v in result.items() if good.get(k) != v or k not in good}
            pytest.fail(f"{differs or good.keys() - result.keys()}: {e!r}")
        assert path.read_bytes() == before and alarms(world) == listed and world.picked == []


def test_two_results_for_one_day_are_a_broken_file(world):
    write_places(world, 1)
    world.plumes = {1}
    run(world)
    path, good = world.data / watch.RESULTS, stored(world)["a"]
    other = {**good, "own_status": "unclear", "status": "unclear"}  # a good row on its own
    path.write_text(json.dumps([good, other]))
    before = path.read_bytes()
    run(world, code="is broken, so it was left alone")
    assert path.read_bytes() == before


@pytest.mark.parametrize("key, other", [
    ("ai_alarm", False), ("ai_alarm", True), ("status", "no_leak_seen"), ("day", "2026-12-19")])
def test_a_key_that_is_twice_in_a_result_is_refused(world, key, other):
    write_places(world, 1)
    world.ai_finds = {1: PLUME}
    run(world)
    path, listed = world.data / watch.RESULTS, alarms(world)
    assert order(world) == ["a"]
    one = f'"{key}": {json.dumps(stored(world)["a"][key])}'
    text = path.read_text()
    assert text.count(one) == 1
    path.write_text(text.replace(one, f'{one}, "{key}": {json.dumps(other)}'))
    before = path.read_bytes()
    world.picked.clear()
    run(world, code=f'has "{key}" twice in one result, so it was left alone')
    assert path.read_bytes() == before and alarms(world) == listed and world.picked == []


def test_results_behind_a_symlink_that_leads_nowhere_are_not_a_first_run(world, tmp_path):
    write_places(world, 1)
    world.ai_finds = {1: PLUME}
    run(world)
    path, moved, listed = world.data / watch.RESULTS, tmp_path / "moved.json", alarms(world)
    path.rename(moved)
    path.symlink_to(tmp_path / "gone.json")
    world.picked.clear()
    run(world, code="No such file")
    assert path.is_symlink() and alarms(world) == listed and world.picked == []


@pytest.mark.parametrize("text", ["[" * 100_000, "[" + "1" * 5000 + "]"])
def test_json_that_python_cannot_hold_is_a_broken_file(world, text):
    write_places(world, 1)
    world.data.mkdir()
    (world.data / watch.RESULTS).write_text(text)
    run(world, code="is broken, so it was left alone")
    assert (world.data / watch.RESULTS).read_text() == text and world.picked == []


def test_a_closed_stdout_is_no_error(world, monkeypatch):
    write_places(world, 1)
    world.plumes = {1}
    monkeypatch.setattr("sys.stdout", None)
    run(world)
    assert set(stored(world)) == {"a"} and order(world) == ["a"]


def test_a_place_is_not_shown_as_finished_if_its_save_fails(world, monkeypatch, capsys):
    write_places(world, 2)

    def write(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(watch, "write", write)
    run(world, code="error: disk full")
    assert capsys.readouterr().out == "[1/2] a: "


@pytest.mark.parametrize("line, ctrl_c, tried", [
    (1, False, []),            # the start of a
    (2, False, [1]),           # its result
    (3, False, [1]),           # the start of b
    (4, False, [1, 2]),        # its failure
    (5, False, [1, 2]),        # the start of c
    (6, False, [1, 2, 3]),     # its result
    (7, False, [1, 2, 3]),     # the start of d
    (8, False, [1, 2, 3, 4]),  # its result
    (9, False, [1, 2, 3, 4]),  # the list
    (6, True, [1, 2, 3]),      # the empty line after Ctrl-C
    (7, True, [1, 2, 3]),      # the list
    (8, True, [1, 2, 3]),      # the message that it stopped
])
def test_the_reader_goes_away_before_any_line(world, monkeypatch, line, ctrl_c, tried):
    """From this line on, no line can be printed. b fails, and Ctrl-C comes while c is checked."""
    write_places(world, 4)
    world.plumes, world.days[2] = {1}, NoDayError("cloud")
    if ctrl_c:
        world.days[3] = KeyboardInterrupt()
    reader, writer = os.pipe()
    printed = []

    def print_or_lose(*args, **kwargs):
        printed.append(args)
        if len(printed) == line:
            os.close(reader)
        print(*args, **kwargs)

    with monkeypatch.context() as patch, open(writer, "w") as out:
        patch.setattr(watch, "print", print_or_lose, raising=False)
        patch.setattr(sys, "stdout", out)
        run(world, code=130 if ctrl_c else "error: the output can't be printed any more")
    kept = [lat for lat in tried if lat != 2 and not (lat == 3 and ctrl_c)]
    assert [lat for lat, _ in world.picked] == tried
    assert set(stored(world)) == {"_abcd"[lat] for lat in kept}
    assert order(world) == ["a"][:len(kept)]
    assert counts(world)["checked"] == len(kept)
    assert counts(world)["failed, not checked"] == (2 in tried)

    world.days.clear(), world.scanned.clear()
    run(world)
    assert world.scanned == [lat for lat in (1, 2, 3, 4) if lat not in kept]


def test_any_other_print_error_ends_the_same_way(world, monkeypatch):
    write_places(world, 1)
    with open(os.open(world.csv, os.O_RDONLY), "w") as out:  # as on a full disk, a write fails
        monkeypatch.setattr(sys, "stdout", out)
        run(world, code="error: the output can't be printed any more")
    assert world.picked == [] and stored(world) == {}


def test_lost_output_is_also_seen_when_the_command_runs_again(world, monkeypatch):
    """Three runs in one process. The reader goes away after the first one."""
    write_places(world, 1)
    reader, writer = os.pipe()
    with open(writer, "w") as out:
        monkeypatch.setattr(sys, "stdout", out)
        run(world)
        os.close(reader)
        for _ in range(2):
            run(world, code="error: the output can't be printed any more")


class FullDisk:
    """An output without a file behind it."""

    def write(self, text):
        raise OSError(28, "No space left on device")

    def flush(self):
        self.write("")


@pytest.mark.parametrize("way", ["a full disk", "no reader", "no file"])
def test_help_that_cannot_be_printed_is_an_error(world, monkeypatch, way):
    if way == "no reader":
        reader, writer = os.pipe()
        os.close(reader)
    else:
        world.csv.touch()
        writer = os.open(world.csv, os.O_RDONLY)  # as on a full disk, a write fails
    with open(writer, "w") as out:
        monkeypatch.setattr(sys, "stdout", FullDisk() if way == "no file" else out)
        run(world, "--help", code="error: the help can't be printed: [Errno ")


def test_help_that_is_printed_is_no_error(world, monkeypatch, capsys):
    run(world, "--help", code=0)
    assert "--before" in capsys.readouterr().out
    monkeypatch.setattr(sys, "stdout", None)  # closed: the help goes to stderr
    run(world, "--help", code=0)
    assert "--before" in capsys.readouterr().err
    monkeypatch.setattr(sys, "stderr", None)
    run(world, "--help", code="error: the help can't be printed: no output")


def test_the_help_command_says_that_its_output_is_lost(world):
    world.csv.touch()
    with open(world.csv) as out:  # as on a full disk, a write fails
        child = run_program([sys.executable, "-B", "-m", "ch4se.watch", "--help"],
                            stdout=out, stderr=PIPE, text=True, timeout=60,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert child.returncode == 1
    assert child.stderr.startswith("error: the help can't be printed: [Errno ")
    assert child.stderr.count("\n") == 1


def test_an_error_that_cannot_be_printed_keeps_its_exit_code(world):
    """Python prints this error itself, after main()."""
    reader, writer = os.pipe()
    os.close(reader)
    with open(writer, "w") as out:
        child = Popen([sys.executable, "-B", "-m", "ch4se.watch", world.csv, "--data", world.data],
                      stdout=out, stderr=out,
                      env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert child.wait(60) == 1


# The command in its own process, without the AI packages. While it checks b it says "ready" and
# waits for its stdin. With WAIT_AT=wrapping it does so before its output is wrapped.
CHILD = f"""
import os, sys
import test_scan
from ch4se import scan, watch
from ch4se.days import Days

def wait():
    try:
        print("ready", file=sys.stderr, flush=True)
        os.read(0, 1)
    except KeyboardInterrupt:
        os.read(0, 1)
        raise

def pick_days(lat, lon, before=None):
    if lat == 2:
        wait()
    return Days("{DAY}", "{CLEAN}", "31SGR", 8, 0.0, 0.0)

def load_network():
    raise test_scan.NO_PACKAGES

watch.pick_days, scan.load_network = pick_days, load_network
scan.load_scene = lambda lat, lon, day, tile=None: test_scan.fake_scene(
    day, plume=lat == 2 and day == "{DAY}")
scan.wind_at = lambda *args: test_scan.Wind(u=3.0, v=4.0, speed=5.0, bearing=36.9)

def wrap(stream, real=watch.Output, waits=[wait]):
    if waits:
        waits.pop()()
    return real(stream)

if os.environ.get("WAIT_AT") == "wrapping":
    watch.Output = wrap
watch.main()
"""


def join_group(leader):
    """For a new process: join this process group, 0 for its own one, where Ctrl-C works."""
    def join():
        os.setpgid(0, leader)
        signal.signal(signal.SIGINT, signal.SIG_DFL)  # it is ignored if the tests run with &
    return join


@pytest.fixture
def start(world):
    """Start CHILD on a list of three places. Returns it once it checks the second one."""
    started = []

    def start(stdout, stderr=PIPE, group=0):
        write_places(world, 3)
        child = Popen([sys.executable, "-B", "-c", CHILD, world.csv, "--data", world.data],
                      stdin=PIPE, stdout=stdout, stderr=stderr, text=True,
                      preexec_fn=join_group(group),
                      env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        started.append(child)
        line = ""
        while "ready" not in line:
            line = (child.stderr or child.stdout).readline()
            assert line, "it ended too early"
        return child

    yield start
    for child in started:
        with child:  # closes its pipes and waits
            child.kill()


def test_ctrl_c_that_also_ends_tee_keeps_what_is_finished(world, tmp_path, start):
    tee = Popen(["tee", tmp_path / "log"], stdin=PIPE, stdout=DEVNULL, preexec_fn=join_group(0))
    child = start(stdout=tee.stdin, group=tee.pid)
    tee.stdin.close()
    os.killpg(tee.pid, signal.SIGINT)
    assert tee.wait(60) == -signal.SIGINT
    _, error = child.communicate(timeout=60)
    assert (child.returncode, error) == (130, "\nstopped; finished places are kept\n")
    assert set(stored(world)) == {"a"} and counts(world)["not reached"] == 2

    run(world)
    assert world.scanned == [2, 3] and counts(world)["checked"] == 3


@pytest.fixture
def terminal(world, tmp_path):
    """Run CHILD and a pipe in bash in a terminal of its own, and press Ctrl-C once it waits.

    Returns all that the terminal shows.
    """
    master, slave = os.openpty()
    started = []

    def own_terminal():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
        signal.signal(signal.SIGINT, signal.SIG_DFL)  # it is ignored if the tests run with &

    def read(until=None):
        shown = b""
        while until is None or until not in shown:
            assert select.select([master], [], [], 60)[0], f"it hangs after {shown}"
            try:
                new = os.read(master, 1000)
            except OSError:  # Linux says the end this way
                new = b""
            if not new:
                assert until is None, f"it ended too early: {shown}"
                break
            shown += new
        return shown

    def press_ctrl_c(pipe, wait_at):
        write_places(world, 3)
        bash = Popen(["bash", "-c", f'trap : INT; "$@" {pipe}; echo "code ${{PIPESTATUS[0]}}"',
                      "bash", sys.executable, "-B", "-c", CHILD, world.csv, "--data", world.data],
                     stdin=slave, stdout=slave, stderr=slave, cwd=tmp_path,
                     preexec_fn=own_terminal,
                     env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
                          "WAIT_AT": wait_at})
        started.append(bash)
        os.close(slave)
        shown = read(b"ready")
        os.write(master, b"\x03")
        end = time.monotonic() + 60
        while "tee log" in pipe and run_program(  # Ctrl-C ends this tee too
                ["pgrep", "-x", "-g", str(bash.pid), "tee"], stdout=DEVNULL).returncode == 0:
            assert time.monotonic() < end, "tee goes on"
            time.sleep(0.01)
        os.write(master, b"\n")
        shown += read()
        assert bash.wait(60) == 0
        return shown.decode()

    yield press_ctrl_c
    for bash in started:
        if bash.poll() is None:
            os.killpg(bash.pid, signal.SIGKILL)
            bash.wait()
    os.close(master)


@pytest.mark.parametrize("wait_at", ["checking", "wrapping"])
@pytest.mark.parametrize("pipe, messages", [
    ("", 1), ("| tee log", 1), ("2>&1 | tee log", 0), ("| tee -i log", 1)])
def test_ctrl_c_in_a_terminal_says_that_it_stopped(world, terminal, pipe, messages, wait_at):
    """`2>&1 | tee log` leaves no place to say it. tee -i goes on after Ctrl-C."""
    shown = terminal(pipe, wait_at)
    assert shown.count("stopped; finished places are kept") == messages
    assert "Traceback" not in shown and "Exception" not in shown
    assert shown.splitlines()[-1].endswith("code 130")
    if wait_at == "checking":
        assert set(stored(world)) == {"a"} and counts(world)["not reached"] == 2
    else:
        assert not world.data.exists()


@pytest.mark.parametrize("stderr", [PIPE, STDOUT])
def test_a_reader_that_goes_away_during_a_check_loses_nothing(world, start, stderr):
    """With STDOUT, as in `2>&1 | head`, the warning about the AI packages can't be printed."""
    child = start(stdout=PIPE, stderr=stderr)
    child.stdout.close()
    if stderr == PIPE:
        _, error = child.communicate(timeout=60)
        assert error.splitlines()[-1].startswith("error: the output can't be printed any more")
        assert "Traceback" not in error and "Exception" not in error
    else:
        child.stdin.close()
    assert child.wait(60) == 1
    assert set(stored(world)) == {"a", "b"} and order(world) == ["b"]
    assert counts(world)["failed, not checked"] == 0 and counts(world)["not reached"] == 1

    run(world)
    assert world.scanned == [3] and counts(world)["checked"] == 3


# ---- Repairs: a day whose picture is lost is checked again ----

def leak_check(world):
    """What leaks.json holds for the day."""
    leak, = json.loads((world.data / "leaks.json").read_text())
    check, = [c for c in leak["checks"] if c["date"] == DAY]
    return check


def results(world):
    """{path: content} of everything in the folder but alarms.txt."""
    return {str(p.relative_to(world.data)): content for p, content in files(world).items()
            if p.name != watch.ALARMS}


def change(world, patch, what, value):
    """Set a part of the fake world. "image": the day whose image can't be loaded."""
    if what == "image":
        real = scan.load_scene

        def load_scene(lat, lon, day, tile=None):
            if day == value:
                raise NoImageError(f"no image on {day}")
            return real(lat, lon, day, tile)

        patch.setattr(scan, "load_scene", load_scene)
    else:
        patch.setattr(world if hasattr(world, what) else world.ai, what, value)


def lose(world, lost):
    for kind in lost.split(" and "):
        (world.data / f"images/a/{DAY}-{kind}.png").unlink()


LOST = "photo", "methane", "photo and methane"
EARLIER = {  # {name: (places with a plume, what the AI finds)}
    "only the AI": (set(), PLUME), "both": ({1}, PLUME), "only our check": ({1}, found(0.1, False))}
NETWORK_ERROR = ValueError("shape")
NETWORK_ERROR.from_network = True
CANNOT_JUDGE = {  # {name: (what, value, why it failed)}
    "cloud": ("ai_finds", {1: UnusableImageError("cloud on the earlier day")},
              "RuntimeError: the AI could not judge: cloud on the earlier day"),
    "no score": ("ai_finds", {1: found(float("nan"), True)}, "its score is not a number"),
    "a mistake of ours": ("ai_finds", {1: ValueError("odd image")}, "ValueError: odd image"),
    "the network crashes": ("ai_finds", {1: NETWORK_ERROR}, "failed (ValueError)"),
    "no packages": ("network", NO_PACKAGES, "requirements-ai.txt could not be loaded"),
    "no wind": ("wind", NoWindError("no wind for this hour"), "no wind for this hour"),
    "wind fails": ("wind", RuntimeError("HTTP 500"), "the wind could not be looked up"),
    "bands fail": ("bands", RuntimeError("HTTP 500"), "its images could not be read"),
    "no image": ("image", DAY, f"NoImageError: no image on {DAY}"),
    "no earlier image": ("image", CLEAN, f"NoImageError: no image on {CLEAN}"),
    "our check can't tell": ("cloudy", {1}, "RuntimeError: our own check could not tell"),
}


def test_an_alarm_stays_if_the_ai_cannot_judge_the_day_again(world):
    write_places(world, 1)
    world.ai_finds = {1: PLUME}
    run(world)
    photo = world.data / f"images/a/{DAY}-photo.png"
    photo.rename(world.data / "aside.png")
    world.ai_finds = {1: UnusableImageError("cloud on the earlier day")}
    run(world, code="no place could be checked")
    row, check = stored(world)["a"], leak_check(world)
    assert (row["status"], row["score"], row["ai_alarm"]) == ("unclear", 0.98, True)
    assert (check["status"], check["confidence"]) == ("unclear", 0.98)
    assert order(world) == ["a"] and "status unclear, AI score 0.98" in alarms(world)
    assert counts(world) == {"checked": 0, "alarm": 0, "nothing seen": 0, "could not judge": 0,
                             "failed, not checked": 1}
    assert (f"- a: the pictures of {DAY} could not be made again, so its old result was kept: "
            "RuntimeError: the AI could not judge: cloud on the earlier day\n") in alarms(world)
    assert not photo.exists()  # so the next run tries again


@pytest.mark.parametrize("lost", LOST)
@pytest.mark.parametrize("earlier", ["only the AI", "both"])
@pytest.mark.parametrize("way", CANNOT_JUDGE)
def test_a_repair_that_cannot_judge_keeps_the_old_result(world, monkeypatch, way, earlier, lost):
    write_places(world, 1)
    world.plumes, world.ai_finds = EARLIER[earlier][0], {1: EARLIER[earlier][1]}
    run(world)
    whole, text = results(world), alarms(world)
    lose(world, lost)
    damaged = results(world)
    what, value, why = CANNOT_JUDGE[way]
    for _ in range(2):  # it is tried again each time
        with monkeypatch.context() as patch:
            change(world, patch, what, value)
            world.picked.clear()
            run(world, code="no place could be checked")
        assert world.picked and results(world) == damaged
        assert order(world) == ["a"] and alarms(world).count(describe(text)) == 1
        assert counts(world)["checked"] == 0 and counts(world)["failed, not checked"] == 1
        failure = alarms(world).split("Failed, tried again on the next run:\n")[1]
        assert failure.startswith(f"- a: the pictures of {DAY} could not be made again, so its "
                                  "old result was kept: ") and why in failure

    run(world)
    assert results(world) == whole and alarms(world) == text
    world.scanned.clear()
    run(world)
    assert world.scanned == [] and alarms(world) == text


def describe(text):
    """The lines of the first alarm on the list, without its number."""
    return text.split("1. ")[1].split("\n\n")[0]


def test_a_failed_repair_does_not_stop_the_others(world):
    write_places(world, 3)
    world.ai_finds = {1: PLUME}
    run(world)
    lose(world, "photo")
    world.ai_finds = {1: UnusableImageError("cloud")}
    run(world)
    assert order(world) == ["a"] and "ALARMS TO LOOK AT: 1 (1 from earlier runs)" in alarms(world)
    assert counts(world) == {"checked": 2, "alarm": 0, "nothing seen": 2, "could not judge": 0,
                             "failed, not checked": 1}


def test_a_repair_without_days_keeps_the_old_result(world):
    write_places(world, 1)
    world.ai_finds = {1: PLUME}
    run(world)
    lose(world, "photo")
    before, world.days[1] = results(world), NoDayError("too cloudy")
    run(world, code="no place could be checked")
    assert results(world) == before and order(world) == ["a"]
    assert "- a: NoDayError: too cloudy\n" in alarms(world)


def test_a_repair_without_leaks_json_keeps_the_old_result(world):
    write_places(world, 1)
    world.ai_finds = {1: PLUME}
    run(world)
    whole = results(world)
    lose(world, "photo")
    (world.data / "leaks.json").unlink()
    before, world.ai_finds = results(world), {1: UnusableImageError("cloud")}
    run(world, code="no place could be checked")
    assert results(world) == before and order(world) == ["a"]
    world.ai_finds = {1: PLUME}
    run(world)
    assert results(world) == whole


def test_a_much_weaker_comparison_does_not_remove_an_alarm(world):
    """Nothing seen against an earlier day that is mostly hidden only means "could not judge"."""
    write_places(world, 1)
    world.plumes, world.ai.network = {1}, NO_PACKAGES
    run(world)
    lose(world, "photo")
    before, world.plumes, world.days[1] = results(world), set(), days(clean_hidden=0.5)
    run(world, code="no place could be checked")
    assert results(world) == before and order(world) == ["a"]
    assert ("RuntimeError: our own check could not tell, as much of the earlier day is hidden"
            in alarms(world))


@pytest.mark.parametrize("no_wind", [True, False])
def test_a_repair_loses_a_size_only_if_it_is_refused(world, monkeypatch, no_wind):
    """Without the wind nobody can tell the size, and it may be known again next time."""
    sizes = [(0.9, 0.5, 1.5, "a caution"), (None, None, None, "why there is none")]
    keys = "tonnes_per_hour", "tonnes_low", "tonnes_high", "size_note"
    monkeypatch.setattr(scan, "size_fields", lambda *args: dict(zip(keys, sizes[0])))
    write_places(world, 1)
    world.plumes, world.ai.network = {1}, NO_PACKAGES
    run(world)
    lose(world, "photo")
    before = results(world)
    sizes.pop(0)
    if no_wind:
        world.ai.wind = NoWindError("no wind for this hour")
    run(world, code="no place could be checked" if no_wind else None)
    assert order(world) == ["a"] and counts(world)["checked"] == (not no_wind)
    if no_wind:
        assert results(world) == before
        assert "RuntimeError: no size: why there is none" in alarms(world)
    else:
        assert leak_check(world)["size_note"] == "why there is none"


def test_a_size_from_another_command_is_not_kept(world, monkeypatch):
    """Without a row in watch.json it is no repair, so the rules of scan count."""
    monkeypatch.setattr(scan, "size_fields", lambda *args: {
        "tonnes_per_hour": 0.9, "tonnes_low": 0.5, "tonnes_high": 1.5, "size_note": "a caution"})
    write_places(world, 1)
    world.plumes, world.ai.network = {1}, NO_PACKAGES
    run(world)
    (world.data / watch.RESULTS).unlink()
    monkeypatch.undo()
    monkeypatch.setattr(scan, "load_scene", lambda lat, lon, day, tile=None: fake_scene(
        day, plume=day == DAY))
    monkeypatch.setattr(scan, "ask_ai", lambda *args: (None, None, "the AI is off"))
    monkeypatch.setattr(scan, "look_up_wind", lambda *args: NoWindError("no wind for this hour"))
    monkeypatch.setattr(watch, "pick_days", lambda *args: days())
    run(world)
    assert leak_check(world)["tonnes_per_hour"] is None and order(world) == ["a"]


NOTHING = set(), found(0.2, False)
NO_AI = set(), UnusableImageError("cloud")
OWN_ONLY = {1}, UnusableImageError("cloud")


@pytest.fixture
def repair(world, monkeypatch):
    """Store a day, lose a picture, and change what the next check finds, its photo too.

    Returns (what a new folder holds after that check, its alarms.txt as if it were here).
    """
    def prepare(old, new, lost="photo"):
        write_places(world, 1)
        world.plumes, world.ai_finds = old[0], {1: old[1]}
        run(world)
        lose(world, lost)
        real, here = scan.load_scene, world.data

        def load_scene(*args, **kwargs):
            scene = real(*args, **kwargs)
            scene.rgb[:] = 50
            return scene

        monkeypatch.setattr(scan, "load_scene", load_scene)
        world.plumes, world.ai_finds = new[0], {1: new[1]}
        world.data = here.with_name("new")
        run(world)
        expected = results(world), alarms(world).replace(str(world.data), str(here))
        world.data = here
        return expected

    return prepare


@pytest.mark.parametrize("lost", LOST)
@pytest.mark.parametrize("old, new, listed", [
    (EARLIER["only the AI"], NOTHING, False), (EARLIER["both"], NOTHING, False),
    (EARLIER["only our check"], NOTHING, False), (NOTHING, EARLIER["both"], True),
    (EARLIER["only the AI"], EARLIER["both"], True),
    (EARLIER["both"], EARLIER["only the AI"], True),
    (OWN_ONLY, EARLIER["only our check"], True), (OWN_ONLY, NOTHING, False),
    (NO_AI, NO_AI, False), (NO_AI, EARLIER["only the AI"], True), (OWN_ONLY, OWN_ONLY, True)])
def test_a_repair_that_judges_replaces_everything(world, repair, old, new, listed, lost):
    """Also if the new answer differs: then all is as if the day were checked for the first time."""
    expected = repair(old, new, lost)
    run(world)
    assert (results(world), alarms(world)) == expected
    assert order(world) == ["a"] * listed and counts(world)["checked"] == 1
    world.scanned.clear()
    run(world)
    assert world.scanned == [] and (results(world), alarms(world)) == expected


@pytest.fixture
def sigint():
    """SIGINT works as in a terminal, also if the tests run with &. A run must put it back."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    after = signal.signal(signal.SIGINT, before)
    assert after is signal.default_int_handler


def at_calls(monkeypatch, owner, name, calls, action, after=False):
    """Do action at these calls of owner.name, before or after the call. Returns all calls."""
    real, seen = getattr(owner, name), []

    def call(*args, **kwargs):
        seen.append(args)
        times = calls.count(len(seen))
        for _ in range(0 if after else times):
            action()
        result = real(*args, **kwargs)
        for _ in range(times if after else 0):
            action()
        return result

    monkeypatch.setattr(owner, name, call)
    return seen


def press():
    signal.raise_signal(signal.SIGINT)


def fail():
    raise OSError(28, "No space left on device")


def interrupt():
    raise KeyboardInterrupt


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("calls", [[n] for n in range(1, 6)] + [[1, 1], [2, 3], [3, 4], [4, 6]])
def test_ctrl_c_in_the_middle_of_a_repair_finishes_it(world, repair, monkeypatch, sigint,
                                                      calls, after):
    """The files are put in place in this order: leaks.json, two pictures, watch.json, alarms.txt.

    Then watch.json and alarms.txt again at the end of the run.
    """
    expected = repair(EARLIER["only the AI"], NOTHING)
    with monkeypatch.context() as patch:
        seen = at_calls(patch, Path, "replace", calls, press, after)
        run(world, code=130)
        assert len(seen) == 7
    assert (results(world), alarms(world)) == expected


@pytest.mark.parametrize("place", ["pick_days", "load_scene", "detect", "prepare_pictures"])
def test_ctrl_c_before_a_repair_is_stored_changes_nothing(world, repair, monkeypatch, sigint,
                                                          place):
    expected = repair(EARLIER["only the AI"], NOTHING)
    before = results(world)
    with monkeypatch.context() as patch:
        at_calls(patch, watch if place == "pick_days" else scan, place, [1],
                 interrupt if place == "prepare_pictures" else press)
        run(world, code=130)
    assert results(world) == before and order(world) == ["a"]
    assert counts(world)["checked"] == 0 and counts(world)["not reached"] == 1
    run(world)
    assert (results(world), alarms(world)) == expected


@pytest.mark.parametrize("lost", LOST)
@pytest.mark.parametrize("action", [fail, interrupt])
@pytest.mark.parametrize("call", [1, 2, 3])
def test_a_repair_that_fails_halfway_is_undone(world, repair, monkeypatch, call, action, lost):
    expected = repair(EARLIER["only the AI"], NOTHING, lost)
    before = results(world)
    with monkeypatch.context() as patch:
        at_calls(patch, Path, "replace", [call], action)
        run(world, code=130 if action is interrupt else "no place could be checked")
    assert results(world) == before and order(world) == ["a"]
    assert counts(world)["failed, not checked"] == (action is fail)
    run(world)
    assert (results(world), alarms(world)) == expected


@pytest.mark.parametrize("call", [4, 5])
def test_a_repair_that_cannot_be_saved_is_undone(world, repair, monkeypatch, call):
    """As on a full disk, at watch.json or alarms.txt."""
    expected = repair(EARLIER["only the AI"], NOTHING)
    before = files(world)
    with monkeypatch.context() as patch:
        at_calls(patch, Path, "replace", [call], fail)
        run(world, code="error: [Errno 28] No space left on device")
    assert files(world) == before
    run(world)
    assert (results(world), alarms(world)) == expected


@pytest.mark.parametrize("old, new", [
    (EARLIER["only the AI"], NOTHING), (NOTHING, EARLIER["both"]),
    (EARLIER["both"], EARLIER["only our check"])])
def test_pictures_of_another_result_are_made_again(world, repair, old, new):
    """As after a crash between leaks.json and watch.json."""
    expected = repair(old, new)
    numbers = (world.data / watch.RESULTS).read_bytes()
    run(world)
    (world.data / watch.RESULTS).write_bytes(numbers)
    world.scanned.clear()
    run(world)
    assert world.scanned == [1] and (results(world), alarms(world)) == expected


# ---- Ctrl-C once and twice ----

@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("first, calls", [
    ("save", [3]), ("save", [4]), ("save", [3, 3]), ("save", [3, 4]), ("save", [3, 5]),
    ("save", [4, 5]), ("save", [4, 6]), ("check", [5]), ("check", [6]), ("check", [5, 6])])
def test_a_second_ctrl_c_during_a_save_loses_nothing(world, monkeypatch, capsys, sigint,
                                                     first, calls, after):
    """a and b take 4 writes, the last save 2. first: where the first Ctrl-C of the run comes."""
    write_places(world, 3)
    world.plumes = {1}
    if first == "check":
        world.days[3] = KeyboardInterrupt()
    with monkeypatch.context() as patch:
        at_calls(patch, watch, "write", calls, press, after)
        run(world, code=130)
    out = capsys.readouterr().out
    assert set(stored(world)) == {"a", "b"} and order(world) == ["a"]
    assert counts(world)["checked"] == 2 and counts(world)["not reached"] == 1
    assert not list(world.data.rglob("*.tmp"))
    assert alarms(world) in out and out.count("\nstopped; finished places are kept\n") == 1

    world.days.clear(), world.scanned.clear()
    run(world)
    assert world.scanned == [3] and counts(world)["checked"] == 3


@pytest.mark.parametrize("call", [1, 2])
def test_a_second_ctrl_c_during_the_last_lines_ends_the_same_way(world, monkeypatch, capsys,
                                                                 sigint, call):
    """call: the line that ends the one of this place, and the last one."""
    write_places(world, 2)
    world.days[2] = KeyboardInterrupt()
    seen = []

    def print_or_press(*args, **kwargs):
        print(*args, **kwargs)
        if args in ((), ("\nstopped; finished places are kept",)):
            seen.append(args)
            if len(seen) == call:
                press()

    with monkeypatch.context() as patch:
        patch.setattr(watch, "print", print_or_press, raising=False)
        run(world, code=130)
    out = capsys.readouterr().out
    assert alarms(world) in out and out.count("\nstopped; finished places are kept\n") == 1
    assert set(stored(world)) == {"a"} and counts(world)["not reached"] == 1


@pytest.mark.parametrize("calls", [[1], [2, 2], [3]])
def test_ctrl_c_while_a_new_result_is_stored_finishes_the_place(world, monkeypatch, sigint, calls):
    """The files are put in place in this order: leaks.json, two pictures, watch.json ..."""
    write_places(world, 2)
    with monkeypatch.context() as patch:
        at_calls(patch, Path, "replace", calls, press)
        run(world, code=130)
    assert set(stored(world)) == {"a"} and counts(world)["checked"] == 1
    assert not list(world.data.rglob("*.tmp"))


def test_an_ignored_ctrl_c_stays_ignored(world, monkeypatch):
    """As for a command that was started with & or nohup."""
    write_places(world, 2)
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        at_calls(monkeypatch, watch, "write", [1, 2, 3], press)
        run(world)
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, before)
    assert counts(world)["checked"] == 2


# The command as `python -m ch4se.watch` starts it. Ctrl-C comes TIMES times while it loads
# the module AT.
LOADING = """
import os, runpy, signal, sys

class Press:
    def find_spec(self, name, path=None, target=None):
        if name == os.environ["AT"]:
            sys.meta_path.remove(self)
            for _ in range(int(os.environ["TIMES"])):
                os.kill(os.getpid(), signal.SIGINT)

sys.meta_path.insert(0, Press())
runpy.run_module("ch4se.watch", run_name="__main__", alter_sys=True)
"""


def load(tmp_path, at, times=1, sigint=signal.SIG_DFL, program=LOADING, **options):
    (tmp_path / "places.csv").write_text("id,name,lat,lon\n")
    return run_program(
        [sys.executable, "-B", "-c", program, tmp_path / "places.csv", "--data", tmp_path / "out"],
        **{"stdout": PIPE, **options}, stderr=PIPE, text=True, timeout=120,
        preexec_fn=lambda: signal.signal(signal.SIGINT, sigint),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "AT": at, "TIMES": str(times)})


@pytest.mark.parametrize("at, times", [
    ("argparse", 1), ("ch4se.days", 1), ("numpy", 2), ("ch4se.past_leaks", 1), ("ch4se.scan", 2)])
def test_ctrl_c_while_python_loads_ends_the_same_way(tmp_path, at, times):
    done = load(tmp_path, at, times)
    assert (done.returncode, done.stdout, done.stderr) == (
        130, "\nstopped; finished places are kept\n", "")


def test_ctrl_c_while_python_loads_is_told_on_stderr_if_the_reader_is_gone(tmp_path):
    reader, writer = os.pipe()
    os.close(reader)
    with open(writer, "w") as out:
        done = load(tmp_path, "numpy", stdout=out)
    assert (done.returncode, done.stderr) == (130, "\nstopped; finished places are kept\n")


def test_ctrl_c_while_python_ends_is_too_late(tmp_path):
    """A second one, after the message."""
    ending = """
import argparse, atexit, os, runpy, signal

def stop(*args):
    raise KeyboardInterrupt

argparse.ArgumentParser.parse_args = stop
atexit.register(os.kill, os.getpid(), signal.SIGINT)
runpy.run_module("ch4se.watch", run_name="__main__", alter_sys=True)
"""
    done = load(tmp_path, "nothing", program=ending)
    assert (done.returncode, done.stdout, done.stderr) == (
        130, "\nstopped; finished places are kept\n", "")


def test_an_ignored_ctrl_c_stays_ignored_while_python_loads(tmp_path):
    done = load(tmp_path, "numpy", 2, sigint=signal.SIG_IGN)
    assert done.returncode == 1 and "places.csv has no places" in done.stderr


def test_ctrl_c_right_after_loading_ends_the_same_way(tmp_path):
    """It waits for the list of places, so loading is over."""
    os.mkfifo(tmp_path / "places.csv")
    child = Popen([sys.executable, "-B", "-m", "ch4se.watch", tmp_path / "places.csv",
                   "--data", tmp_path / "out"], stdout=PIPE, stderr=PIPE, text=True,
                  preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
                  env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    with open(tmp_path / "places.csv", "w"):  # this waits until the command opens it
        child.send_signal(signal.SIGINT)
        out, error = child.communicate(timeout=60)
    assert (child.returncode, out, error) == (130, "\nstopped; finished places are kept\n", "")


# ---- leaks.json that contradicts itself ----

LEAK = {"id": "z", "name": "Place 9", "lat": 9.0, "lon": 5.0, "source_url": "", "checks": [],
        "report": None}


@pytest.mark.parametrize("key, value", [("name", "Place 8"), ("lat", 8.0), ("lon", 6.0)])
@pytest.mark.parametrize("leak_id", ["a", "z"])
def test_a_place_with_two_entries_that_differ_is_refused(world, leak_id, key, value):
    """Also if this run does not check it (z)."""
    write_places(world, 1)
    first = {**LEAK, "id": "a", "name": "Place 1", "lat": 1.0} if leak_id == "a" else LEAK
    world.data.mkdir()
    (world.data / "leaks.json").write_text(json.dumps([first, {**first, key: value}]))
    before = files(world)
    run(world, code=f"leaks.json is broken, so it was left alone: {leak_id} is already stored "
                    f"and its {key} is")
    assert files(world) == before and world.picked == []


@pytest.mark.parametrize("key, old, new", [
    ("name", '"name": "Place 9"', '"name": "Place 9", "name": "Place 8"'),
    ("status", '"checks": []', '"checks": [{"date": "2026-12-20", "status": "a", "status": "b"}]')])
def test_a_key_twice_in_leaks_json_is_refused(world, key, old, new):
    write_places(world, 1)
    world.data.mkdir()
    (world.data / "leaks.json").write_text(json.dumps([LEAK]).replace(old, new))
    before = files(world)
    run(world, code=f'leaks.json is broken, so it was left alone: it has "{key}" twice')
    assert files(world) == before and world.picked == []


def test_leaks_json_that_python_cannot_read_is_broken(world):
    write_places(world, 1)
    world.data.mkdir()
    (world.data / "leaks.json").write_text("[" * 100_000)
    before = files(world)
    run(world, code="leaks.json is broken, so it was left alone")
    assert files(world) == before and world.picked == []


def test_a_leaks_json_without_a_contradiction_is_still_used(world):
    """Two entries that agree, a name in another Unicode form, and an entry with less in it."""
    write_places(world, 1)
    world.data.mkdir()
    names = "N\u00e4me", "Na\u0308me"
    (world.data / "leaks.json").write_text(json.dumps(
        [*({**LEAK, "name": name} for name in names), {"id": "y", "checks": []}]))
    run(world)
    assert set(stored(world)) == {"a"} and counts(world)["checked"] == 1


# ---- An answer that only leaks.json has: a scan by hand, or a run that was killed ----

def by_hand(world, plumes, finds, checked=False):
    """Scan the day by hand. checked: then a person marks it as checked."""
    world.plumes, world.ai_finds = plumes, {1: finds}
    place = {"id": "a", "name": "Place 1", "lat": 1.0, "lon": 5.0, "source_url": ""}
    scan.scan(place, DAY, CLEAN, world.data)
    if checked:
        path = world.data / "leaks.json"
        path.write_text(path.read_text().replace('_person": false', '_person": true'))


FIRST = {  # what watch.json holds: (places with a plume, cloudy places, what the AI finds)
    "no result": None, "nothing seen": (set(), set(), found(0.2, False)),
    "nothing seen, no AI": (set(), set(), UnusableImageError("cloud")),
    "could not judge": (set(), {1}, UnusableImageError("cloud"))}


def first_run(world, first):
    write_places(world, 1)
    if FIRST[first]:
        world.plumes, world.cloudy, world.ai_finds[1] = FIRST[first]
        run(world)
        world.cloudy = set()


def unchanged(world):
    """What results(world) is after a run that stores nothing. It makes an empty watch.json."""
    return {watch.RESULTS: b"[]\n", **results(world)}


@pytest.mark.parametrize("first", FIRST)
@pytest.mark.parametrize("way, earlier, checked", [
    *((way, "both", False) for way in CANNOT_JUDGE),
    *(("cloud", earlier, checked) for earlier in EARLIER for checked in (False, True))])
def test_an_answer_that_only_leaks_json_has_is_kept(world, monkeypatch, first, way, earlier,
                                                    checked):
    first_run(world, first)
    by_hand(world, *EARLIER[earlier], checked)
    before, check = unchanged(world), leak_check(world)
    what, value, why = CANNOT_JUDGE[way]
    for _ in range(2):  # it is tried again each time
        with monkeypatch.context() as patch:
            change(world, patch, what, value)
            world.picked.clear()
            run(world, code="no place could be checked")
        assert world.picked and results(world) == before
        assert order(world) == ["a"] and why in alarms(world)
        assert "ALARMS TO LOOK AT: 1 (1 from earlier runs)" in alarms(world)
        assert "1. [only in leaks.json] Place 1 (a), 1.0, 5.0\n" in alarms(world)
        assert (f"   day {DAY}{', checked by a person' * checked}\n"
                f"   status {check['status']}, AI score {check['confidence']}\n") in alarms(world)
        assert counts(world)["checked"] == 0 and counts(world)["failed, not checked"] == 1

    run(world)  # now it can judge, and finds the same
    assert leak_check(world) == check
    row = stored(world)["a"]
    assert (row["status"], row["score"]) == (check["status"], check["confidence"])
    assert order(world) == ["a"] and "only in leaks.json" not in alarms(world)
    world.scanned.clear()
    run(world)
    assert world.scanned == [] and order(world) == ["a"]


@pytest.mark.parametrize("first", FIRST)
@pytest.mark.parametrize("finds, checked", [(NOTHING[1], False), (NOTHING[1], True),
                                            (NO_AI[1], True)])
def test_nothing_seen_by_hand_is_kept_and_is_no_alarm(world, first, finds, checked):
    first_run(world, first)
    by_hand(world, set(), finds, checked)
    agrees = is_same(world)
    before, world.cloudy, world.ai_finds = unchanged(world), {1}, {1: UnusableImageError("cloud")}
    run(world, code=None if agrees else "no place could be checked")
    assert results(world) == before and order(world) == []


def is_same(world):
    """True if watch.json holds the same answer as leaks.json, so the day is not tried again."""
    row = stored(world).get("a") if (world.data / watch.RESULTS).exists() else None
    check = leak_check(world)
    return bool(row) and (row["status"], row["score"]) == (check["status"], check["confidence"])


@pytest.mark.parametrize("first", FIRST)
@pytest.mark.parametrize("plumes, finds", [NOTHING, NO_AI, *EARLIER.values()])
@pytest.mark.parametrize("checked", [False, True])
def test_an_ai_that_sees_nothing_is_not_enough_to_replace_it(world, first, plumes, finds, checked):
    """Our own check can't judge, so the new result would be "could not judge"."""
    first_run(world, first)
    by_hand(world, plumes, finds, checked)
    check, before = leak_check(world), unchanged(world)
    agrees, alarm = is_same(world), check["status"] != "no_leak_seen"
    world.cloudy, world.ai_finds = {1}, {1: found(0.05, False)}
    run(world, code=None if agrees else "no place could be checked")
    assert results(world) == before and order(world) == ["a"] * alarm
    assert agrees or "our own check could not tell" in alarms(world)


def test_the_same_score_is_enough_to_store_a_day_that_only_leaks_json_has(world):
    """Nothing is lost then, for example after a run that was killed."""
    write_places(world, 1)
    world.cloudy = {1}
    by_hand(world, set(), found(0.05, False))
    run(world)
    assert is_same(world) and counts(world)["could not judge"] == 1


@pytest.mark.parametrize("first", FIRST)
def test_a_new_answer_replaces_the_one_that_only_leaks_json_has(world, first):
    first_run(world, first)
    by_hand(world, *EARLIER["both"], checked=True)
    world.plumes, world.ai_finds = NOTHING[0], {1: NOTHING[1]}
    run(world)
    assert order(world) == [] and counts(world)["checked"] == 1
    check = leak_check(world)
    assert (check["status"], check["confidence"]) == ("no_leak_seen", 0.2)
    assert is_same(world) and check["checked_by_person"] is False


def test_an_earlier_check_without_an_answer_is_replaced(world):
    """Nothing is lost then, so the day gets its honest "could not judge"."""
    write_places(world, 1)
    world.cloudy = {1}
    by_hand(world, *NO_AI)
    run(world)
    assert is_same(world) and counts(world)["could not judge"] == 1


@pytest.mark.parametrize("call", [2, 3, 4])
def test_a_first_check_that_was_killed_is_kept(world, monkeypatch, call):
    """As by kill -9 after leaks.json is in place and before watch.json is."""
    write_places(world, 1)
    world.ai_finds, left = {1: PLUME}, []
    with monkeypatch.context() as patch:
        at_calls(patch, Path, "replace", [call], lambda: left.append(files(world)))
        run(world)
    whole, text = results(world), alarms(world)
    for path in files(world):
        path.unlink()
    for path, old in left[0].items():
        path.write_bytes(old)
    assert leak_check(world)["confidence"] == 0.98 and not (world.data / watch.RESULTS).exists()

    world.ai_finds = {1: UnusableImageError("cloud on the earlier day")}
    run(world, code="no place could be checked")
    assert leak_check(world)["confidence"] == 0.98 and order(world) == ["a"]
    world.ai_finds = {1: PLUME}
    run(world)
    assert results(world) == whole and alarms(world) == text


# ---- leaks.json with a value that scan never writes, or without a stored day ----

SIZE = {"tonnes_per_hour": 0.9, "tonnes_low": 0.5, "tonnes_high": 1.5, "size_note": "a caution"}
WRONG_CHECKS = {  # {name: (what the check holds instead, the name in the message)}
    **{f"status {value!r}": ({"status": value}, "status") for value in ("banana", ["leaking"], None)},
    **{f"confidence {value!r}": ({"confidence": value}, "confidence")
       for value in (float("nan"), float("inf"), "0.98", -5, 1.1, True)},
    **{f"size {value!r}": ({"status": "leaking", **SIZE, "tonnes_per_hour": value}, "size")
       for value in (999, float("nan"), "0.9", None)},
    "size of no leak": (SIZE, "size"),
    "negative size": ({"status": "leaking", **SIZE, "tonnes_low": -1}, "size"),
    "size_note": ({"size_note": 5}, "size_note"),
    "photo": ({"photo": "images/b/2026-12-20-photo.png"}, "photo"),
    "methane": ({"methane": None}, "methane"),
    "checked_by_person": ({"checked_by_person": "yes"}, "checked_by_person"),
    "no real day": ({"date": "2026-02-30"}, "day"),
    "a day to come": ({"date": "2999-01-01"}, "day")}


def is_refused(world, leaks, why):
    """True if the command stops at once and leaves every file as it is."""
    (world.data / "leaks.json").write_text(json.dumps(leaks))
    before = files(world)
    world.picked.clear()
    run(world, code=f"leaks.json is broken, so it was left alone: {why}")
    return files(world) == before and world.picked == []


@pytest.fixture
def leak(world):
    """The entry of a place with an alarm."""
    write_places(world, 1)
    world.ai_finds = {1: PLUME}
    run(world)
    leak, = json.loads((world.data / "leaks.json").read_text())
    return leak


@pytest.mark.parametrize("name", WRONG_CHECKS)
def test_a_wrong_value_in_leaks_json_is_a_broken_file(world, leak, name):
    wrong, key = WRONG_CHECKS[name]
    check, = leak["checks"]
    check.update(wrong)
    assert is_refused(world, [leak], f"a has a wrong {key} on {check['date']}")


@pytest.mark.parametrize("key", ["status", "confidence", "tonnes_low", "photo", "methane",
                                 "checked_by_person"])
def test_a_value_missing_in_leaks_json_is_a_broken_file(world, leak, key):
    del leak["checks"][0][key]
    assert is_refused(world, [leak], f"a has a wrong {'size' if key == 'tonnes_low' else key} on")


@pytest.mark.parametrize("key, value", [("lat", True), ("lon", 500), ("name", None), ("id", "A b")])
def test_a_wrong_place_in_leaks_json_is_a_broken_file(world, leak, key, value):
    """Also if this run does not check it (z)."""
    other = {**leak, "id": "z", "checks": [dict(leak["checks"][0])]}
    for kind in "photo", "methane":
        other["checks"][0][kind] = f"images/z/{DAY}-{kind}.png"
    other[key] = value
    assert is_refused(world, [leak, other],
                      f"{other['id']} has a wrong {'id' if key == 'name' else key} on {DAY}")


@pytest.mark.parametrize("turned", [False, True])
def test_two_answers_for_one_day_in_leaks_json_are_a_broken_file(world, leak, turned):
    check, = leak["checks"]
    checks = [check, {**check, "status": "no_leak_seen", "confidence": 0.1}]
    if turned:
        checks.reverse()
    assert is_refused(world, [{**leak, "checks": checks}], f"a has more than one check for {DAY}")
    assert is_refused(world, [{**leak, "checks": [c]} for c in checks], "a has two entries")


def test_the_leaks_json_of_the_website_follows_the_rules():
    path = scan.DATA / "leaks.json"
    watch.check_leaks(path, scan.read_leaks(path))


@pytest.mark.parametrize("lost", ["day", "place", "file"])
def test_a_stored_day_that_leaks_json_lacks_is_put_back(world, leak, lost):
    whole, text, path = results(world), alarms(world), world.data / "leaks.json"
    if lost == "file":
        path.unlink()
    else:
        path.write_text(json.dumps([{**leak, "checks": []}] if lost == "day" else []))
    damaged, world.ai_finds = results(world), {1: UnusableImageError("cloud")}
    run(world, code="no place could be checked")
    assert results(world) == damaged and order(world) == ["a"]
    world.ai_finds = {1: PLUME}
    run(world)
    assert results(world) == whole and alarms(world) == text


# ---- Smaller faults of a repair ----

@pytest.mark.parametrize("kind", ["photo", "methane"])
@pytest.mark.parametrize("damage", ["empty", "cut"])
def test_a_damaged_picture_is_made_again(world, leak, kind, damage):
    whole, path = results(world), world.data / leak["checks"][0][kind]
    path.write_bytes(b"" if damage == "empty" else path.read_bytes()[:-20])
    run(world)
    assert results(world) == whole


def test_a_source_from_a_scan_by_hand_is_kept(world):
    write_places(world, 1)
    place = {"id": "a", "name": "Place 1", "lat": 1.0, "lon": 5.0,
             "source_url": "https://example.com/paper"}
    world.ai_finds = {1: PLUME}
    scan.scan(place, DAY, CLEAN, world.data)
    run(world)
    leak, = json.loads((world.data / "leaks.json").read_text())
    assert leak["source_url"] == place["source_url"] and stored(world)["a"]["score"] == 0.98


@pytest.mark.parametrize("angle", ["sun_zenith", "view_zenith"])
def test_a_repair_without_the_angles_keeps_the_size(world, monkeypatch, angle):
    write_places(world, 1)
    world.plumes = {1}
    with monkeypatch.context() as patch:
        patch.setattr(scan, "size_fields", lambda *args: SIZE)
        run(world)
    lose(world, "photo")
    before, real = results(world), scan.load_scene
    monkeypatch.setattr(scan, "load_scene", lambda *args, **options: dataclasses.replace(
        real(*args, **options), item_id="S2A_1", **{"sun_zenith": 30.0, "view_zenith": 5.0,
                                                    angle: None}))
    run(world, code="no place could be checked")
    assert results(world) == before and order(world) == ["a"]
    assert "no size: the image catalogue does not give the angles" in alarms(world)
