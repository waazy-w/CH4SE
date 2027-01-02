"""The files of the watch for new methane leaks: read and guard them, and write them safely."""
import csv
import datetime as dt
import json
import os
import sys
from itertools import zip_longest
from pathlib import Path

from ch4se.days import CLEAN_BACK, MAX_HIDDEN
from ch4se.images import LAUNCH
from ch4se.methane import NO_LEAK_SEEN_MIN_STRENGTH
from ch4se.past_leaks import TwiceError, no_twice
from ch4se.scan import DATA, ai_text, check_arguments

COLUMNS = "id", "name", "lat", "lon"
RESULTS = "watch.json"  # the finished checks of earlier runs


def has_lost_quote(header, row):
    """True if a cell may hold the rows below it: no place may vanish in one without a word.

    In a column we ignore, a line break alone is fine. A swallowed row also brings its commas.
    """
    return any(("\n" in cell or "\r" in cell) and (name in COLUMNS or "," in cell)
               for name, cell in zip_longest(header, row, fillvalue=""))


def read_places(path, first=None):
    """(places, failures) from the first rows of a CSV file. Other columns are ignored."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        try:
            rows = csv.reader(file, strict=True)  # or a lost quote hides the places after it
            header = [h.strip().lower() for h in next(rows, [])]
            if has_lost_quote([], header):
                raise ValueError(f"the header of {path} goes on over more than one line, "
                                 "is a quote missing?")
            if any(header.count(c) != 1 for c in COLUMNS):
                raise ValueError(f"{path} must have one column each named {', '.join(COLUMNS)}")
            lines = [(rows.line_num, row) for row in rows if any(cell.strip() for cell in row)]
        except (csv.Error, UnicodeDecodeError) as e:
            raise ValueError(f"{path} is not a readable CSV file: {e}") from None
    if not lines:
        raise ValueError(f"{path} has no places")
    places, failures, lines_of = [], [], {}
    for line, row in lines[:first]:
        cells = dict(zip(header, (" ".join(cell.split()) for cell in row)))
        leak_id, name, lat, lon = (cells.get(c, "") for c in COLUMNS)
        try:
            if has_lost_quote(header, row):
                raise ValueError("a cell goes on over more than one line, is a quote missing? "
                                 "Places inside that cell were not read")
            if len(row) != len(header):
                raise ValueError(f"it has {len(row)} cells, the header has {len(header)}")
            if not name:
                raise ValueError("it has no name")
            if "_" in lat + lon:  # Python reads 3_1 as 31
                raise ValueError(f"position is not a number: {lat!r}, {lon!r}")
            lat, lon = check_arguments(leak_id, name, "", lat, lon, [])
            if leak_id in lines_of:
                raise ValueError(f"line {lines_of[leak_id]} already uses this id")
        except ValueError as e:
            failures.append((f"line {line}, {leak_id or 'no id'}", str(e)))
            continue
        lines_of[leak_id] = line
        # The list of places gives no source, and scan wants the key.
        places.append({"id": leak_id, "name": name, "lat": lat, "lon": lon, "source_url": ""})
    return places, failures


def way_to(path):
    """path and every folder it lies in, and the same for where each symlink on the way leads."""
    found, left = set(), [path.absolute()]
    while left:
        whole = left.pop()
        step = Path(whole.anchor)
        for part in whole.parts[1:]:
            if part != "..":
                step /= part
            else:
                step = (Path(os.path.realpath(step)) if step.is_symlink() else step).parent
        if step not in found:
            found.add(step)
            left.append(step.parent)
            if step.is_symlink():
                left.append(step.parent / os.readlink(step))
    return found


def is_website_data(folder):
    """True if folder is a data/ next to the website: the pages in web/ read only ../data/."""
    if DATA.exists() and folder.exists() and folder.samefile(DATA):
        folder = DATA  # it may have another name where a symlink leads
    return folder.name.lower() == "data" and (folder.parent / "web/index.html").exists()


def listing(folder):
    """What is in folder, nothing if there is no such folder. OSError if it can't be read."""
    return list(folder.iterdir()) if folder.is_dir() else []


def check_data_folder(data):
    """Raise ValueError if results would land in what the website of any checkout shows."""
    # Opened by this name, as scan does: on a Mac that also finds a folder spelled Images.
    pictures = listing(data / "images")
    inside = [*listing(data), *pictures, *(p for folder in pictures for p in listing(folder))]
    for path in (data, *(p for p in inside if p.is_symlink())):
        if any(is_website_data(folder) for folder in way_to(path)):
            raise ValueError("the data folder must not be the repo's own data folder or lead into "
                             "it: the website shows it, and nobody has looked at these results yet")


def is_number(value, low=-sys.float_info.max, high=sys.float_info.max):
    return type(value) in (int, float) and low <= value <= high  # a bool is an int, NaN fails


STATUSES = "leaking", "no_leak_seen", "unclear"
# A finished check: every field and its rule. A rule says no by a false value or an error.
RULES = {
    "id": lambda r: check_arguments(r["id"], r["name"], "", 0, 0, []),
    "name": lambda r: r["name"] and r["name"] == " ".join(r["name"].split()),
    "lat": lambda r: is_number(r["lat"], -90, 90),
    "lon": lambda r: is_number(r["lon"], -180, 180),
    # As in pick_days, which never gives days or hidden shares outside these limits.
    "day": lambda r: day(r["day"]) <= str(dt.datetime.now(dt.timezone.utc).date()),
    "clean": lambda r: (day(r["clean"]) >= str(LAUNCH)
                        and 1 <= days_between(r["clean"], r["day"]) <= CLEAN_BACK),
    "hidden": lambda r: is_number(r["hidden"], 0, MAX_HIDDEN),
    "clean_hidden": lambda r: is_number(r["clean_hidden"], 0) and r["clean_hidden"] < 1,
    # As in scan: our own check decides, but an AI alarm turns "no leak seen" into "unclear".
    "status": lambda r: r["status"] == ("unclear" if r["ai_alarm"] is True
                                        and r["own_status"] == "no_leak_seen"
                                        else r["own_status"]),
    # As in judge: a signal this strong is never "no leak seen".
    "own_status": lambda r: (r["own_status"] in STATUSES
                             and (r["own_status"] != "no_leak_seen"
                                  or r["plume_strength"] > NO_LEAK_SEEN_MIN_STRENGTH)),
    "plume_strength": lambda r: is_number(r["plume_strength"]),
    "score": lambda r: (r["score"] is None if r["ai_alarm"] is None
                        else is_number(r["score"], 0, 1)),
    "ai_alarm": lambda r: r["ai_alarm"] is None or type(r["ai_alarm"]) is bool,
    # As ask_ai writes it. Why the AI could not judge can be any text that a file can hold.
    "ai": lambda r: (r["ai"].encode("utf-8") and r["ai"].startswith(ai_text(None, None))
                     if r["ai_alarm"] is None
                     else r["ai"] == ai_text(float(r["score"]), r["ai_alarm"])),
    "photo": lambda r: r["photo"] == f"images/{r['id']}/{r['day']}-photo.png",
    "methane": lambda r: r["methane"] == f"images/{r['id']}/{r['day']}-methane.png",
}


def read_results(data):
    """The finished checks of earlier runs as {(id, day): result}."""
    path = data / RESULTS
    if not os.path.lexists(path):  # a symlink that leads nowhere is not a first run
        return {}
    try:
        stored = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_twice)
        if not isinstance(stored, list):
            raise ValueError
        for r in stored:
            if r.keys() != RULES.keys() or not all(rule(r) for rule in RULES.values()):
                raise ValueError
        results = {(r["id"], r["day"]): r for r in stored}
        if len(results) < len(stored):  # one of two for the same day would be lost
            raise ValueError
    except TwiceError as e:  # one of the two would be lost
        raise ValueError(f'{path} has "{e}" twice in one result, so it was left alone') from None
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise ValueError(f"{path} is broken, so it was left alone") from None
    return results


def write(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def day(text):
    if dt.date.fromisoformat(text).isoformat() != text:
        raise ValueError
    return text


def days_between(first, last):
    return (dt.date.fromisoformat(last) - dt.date.fromisoformat(first)).days
