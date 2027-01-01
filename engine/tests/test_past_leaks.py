"""Offline tests of the test on past days. Every list, picture and answer in here is made up."""

import csv
import json
import os
import random

import numpy as np
import pytest

from ch4se import past_leaks as pl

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


def test_hard_days_stay_and_a_leak_day_is_never_a_no_leak_day(tmp_path):
    cases = picked(tmp_path, test=[
        row("a", "2024-03-01", leak=True, observability="cloudy"),
        row("a", "2024-03-01", tile="31SGS"),  # the other tile of the same day
        row("b", "2024-03-01", leak=True, lat=30),
        row("b", "2024-03-02", lat=30, observability="snow")])
    assert sorted((c["place"], c["leak"], c["day"]) for c in cases) == [
        ("a", True, "2024-03-01"), ("b", False, "2024-03-02"), ("b", True, "2024-03-01")]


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


def test_the_commands(tmp_path, capsys):
    lists = save_lists(tmp_path / "lists", test=many_rows())
    pl.main(["pick", "--lists", str(lists), "--out", str(tmp_path / "new.json")])
    text = capsys.readouterr().out
    assert "6 leak days and 6 no-leak days at 6 places in 1 countries" in text
    assert pl.read_pick(tmp_path / "new.json")[1] in text
