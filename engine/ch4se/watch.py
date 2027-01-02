"""Look for new methane leaks: check a list of places and list the alarms for a person.

An alarm is not a confirmed leak. A person must look at its pictures first.
"""
import argparse
import contextlib
import csv
import datetime as dt
import json
import os
import sys
import time
from itertools import zip_longest
from pathlib import Path

from ch4se.days import CLEAN_BACK, MAX_HIDDEN, pick_days
from ch4se.detector import MAX_HIDDEN_REFERENCE
from ch4se.images import LAUNCH
from ch4se.methane import NO_LEAK_SEEN_MIN_STRENGTH, judge
from ch4se.past_leaks import TwiceError, no_twice
from ch4se.scan import DATA, ai_text, check_arguments, find_leak, read_leaks, scan

COLUMNS = "id", "name", "lat", "lon"
RESULTS = "watch.json"  # every finished check, so a later run can go on from there
ALARMS = "alarms.txt"   # the list that is printed at the end
WARNING = ("An alarm is not a confirmed leak: changed ground, smoke or cloud can look the same.\n"
           "A person must look at the pictures first.")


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
            raise ValueError("--data must not be the repo's own data folder or lead into it: the "
                             "website shows it, and nobody has looked at these results yet")


def is_number(value, low=-sys.float_info.max, high=sys.float_info.max):
    return type(value) in (int, float) and low <= value <= high  # a bool is an int, NaN fails


STATUSES = "leaking", "no_leak_seen", "unclear"
# What check_place writes: every field and its rule. A rule says no by a false value or an error.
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


def check_same_places(places, known):
    """Raise ValueError if one of places has another name or position than in known."""
    first = {}
    for place in known:
        first.setdefault(place["id"], place)
    for place in places:
        if place["id"] in first:
            find_leak([first[place["id"]]], {c: place[c] for c in COLUMNS})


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
    try:
        check_same_places(stored, stored)
    except ValueError as e:
        raise ValueError(f"{path} contradicts itself, so it was left alone: {e}") from None
    return results


def outcome(result):
    """"alarm", "nothing" or "unjudged"."""
    if result["status"] == "leaking" or result["ai_alarm"]:
        return "alarm"
    # Too little of the earlier day was seen to say that nothing is there.
    if result["status"] == "no_leak_seen" and result["clean_hidden"] <= MAX_HIDDEN_REFERENCE:
        return "nothing"
    return "unjudged"


def strength(result):
    """Sort key of an alarm, strongest first."""
    leaking, score = result["status"] == "leaking", result["score"]
    if result["ai_alarm"]:
        tier = 0 if leaking else 1
    else:
        tier = 2 if result["ai_alarm"] is None else 3  # an AI that disagrees makes an alarm weaker
    return tier, -(score or 0), result["plume_strength"], result["id"], result["day"]


def check_place(place, days, data):
    """Scan one place and return the result to store."""
    check, plume, ai, ai_alarm = scan(place, days.day, days.clean, data, days.tile)
    return {
        "id": place["id"], "name": place["name"], "lat": place["lat"], "lon": place["lon"],
        "day": days.day, "clean": days.clean,
        "hidden": days.hidden, "clean_hidden": days.clean_hidden,
        "status": check["status"],
        "own_status": "unclear" if plume is None else judge(plume),
        "plume_strength": 0.0 if plume is None else plume.strength,
        "score": check["confidence"],
        "ai_alarm": ai_alarm,  # None if the AI could not judge. A high score alone is no alarm.
        "ai": ai,
        "photo": check["photo"], "methane": check["methane"],
    }


def is_stored(result, data):
    return (result is not None
            and all((data / result[p]).is_file() for p in ("photo", "methane")))


def reason(result):
    """Why an alarm is on the list."""
    own = {"leaking": "our own check saw a large patch of low signal that reaches the place",
           "no_leak_seen": "our own check saw nothing",
           "unclear": "our own check could not tell"}[result["own_status"]]
    text = f"{own}; {result['ai']}"
    if result["clean_hidden"] > MAX_HIDDEN_REFERENCE:
        text += "; much of the earlier day is hidden, so the comparison is weak"
    return text


def describe(data, result):
    """The lines of one alarm."""
    score = "none" if result["score"] is None else result["score"]
    return (f"{result['name']} ({result['id']}), {result['lat']}, {result['lon']}\n"
            f"   day {result['day']}, {result['hidden']:.1%} hidden; "
            f"earlier day {result['clean']}, {result['clean_hidden']:.1%} hidden\n"
            f"   status {result['status']}, AI score {score}\n"
            f"   why: {reason(result)}\n"
            f"   photo:   {data.resolve() / result['photo']}\n"
            f"   methane: {data.resolve() / result['methane']}")


def report(data, results, run, failures, total):
    """The text of the list. run holds the keys of the results that belong to this run."""
    found = {kind: [k for k in run if outcome(results[k]) == kind]
             for kind in ("alarm", "nothing", "unjudged")}
    alarms = sorted((r for r in results.values() if outcome(r) == "alarm"), key=strength)
    older = len(alarms) - len(found["alarm"])
    no_ai = sum(results[k]["ai_alarm"] is None for k in found["nothing"])
    left = total - len(run) - len(failures)

    title = f"ALARMS TO LOOK AT: {len(alarms)}"
    lines = [title + (f" ({older} from earlier runs)" if older else ""), WARNING, ""]
    for number, r in enumerate(alarms, 1):
        old = "" if (r["id"], r["day"]) in run else "[earlier run] "
        lines += [f"{number}. {old}{describe(data, r)}", ""]
    lines += [f"Places in this run: {total}",
              f"  checked:             {len(run)}",
              f"    alarm:             {len(found['alarm'])}",
              f"    nothing seen:      {len(found['nothing'])}"
              + (f" (in {no_ai} of them the AI could not judge)" if no_ai else ""),
              f"    could not judge:   {len(found['unjudged'])}",
              f"  failed, not checked: {len(failures)}"]
    if left:
        lines.append(f"  not reached:         {left}")
    lines.append("Nothing seen does not prove that there is no leak.")
    if found["unjudged"]:
        lines += ["", "Could not judge:"]
        lines += [f"- {r['id']}: day {r['day']}, {r['hidden']:.1%} hidden; earlier day "
                  f"{r['clean']}, {r['clean_hidden']:.1%} hidden; {r['ai']}"
                  for r in (results[k] for k in found["unjudged"])]
    if failures:
        lines += ["", "Failed, tried again on the next run:"]
        lines += [f"- {who}: {why}" for who, why in failures]
    return "\n".join(lines) + "\n"


def write(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


class Output:
    """stdout or stderr, whose reader may go away: `| head -1`, or Ctrl-C with `| tee`.

    A line that can't be printed raises nothing, or it would skip a save, look like a failed
    place or change the exit code. `lost` keeps the error, so that the run can stop.
    """
    def __init__(self, stream):
        self.stream, self.lost = stream, None

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        self.attempt(self.stream.write, text)

    def flush(self):
        self.attempt(self.stream.flush)

    def attempt(self, action, *arguments):
        try:
            action(*arguments)
        except OSError as e:
            self.lost = e
            # The rest goes nowhere, also what Python still holds and prints at its end.
            with contextlib.suppress(OSError, AttributeError):  # a stream without a file
                with open(os.devnull, "w") as nowhere:
                    os.dup2(nowhere.fileno(), self.stream.fileno())


def guard_output():
    """Put an Output around stdout and stderr, but never a second one: it would see no error.

    Not undone at the end: Python still prints the error of sys.exit and flushes both.
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream and not hasattr(stream, "lost"):  # None if it is closed
            setattr(sys, name, Output(stream))


def watch(places, failures, data, before=None):
    """Check the places one after another. Returns (report, number checked, stopped by Ctrl-C)."""
    results, failures, run = read_results(data), list(failures), []
    leaks = read_leaks(data / "leaks.json")  # a broken one would make every place fail
    try:
        check_same_places(results.values(), leaks)
    except ValueError as e:
        raise ValueError(f"{data / RESULTS} contradicts leaks.json, so both were left alone: "
                         f"{e}") from None
    data.mkdir(parents=True, exist_ok=True)
    total, stopped = len(places) + len(failures), False

    def save():
        stored = json.dumps(list(results.values()), indent=2, ensure_ascii=False)
        write(data / RESULTS, stored + "\n")
        text = report(data, results, run, failures, total)
        write(data / ALARMS, text)
        return text

    try:
        for number, place in enumerate(places, 1):
            start = time.monotonic()
            print(f"[{number}/{len(places)}] {place['id']}: ", end="", flush=True)
            if getattr(sys.stdout, "lost", None):  # this line or the one of the last place
                break
            try:
                check_same_places([place], results.values())  # or the next run refuses the file
                days = pick_days(place["lat"], place["lon"], before)
                key = place["id"], days.day
                stored = is_stored(results.get(key), data)
                if not stored:
                    results[key] = check_place(place, days, data)
            except Exception as e:  # whatever it is, the other places still get their turn
                why = " ".join(str(e).split()) or "no reason given"
                failures.append((place["id"], f"{type(e).__name__}: {why}"))
                line = f"failed, {failures[-1][1]}"
            else:
                run.append(key)
                word = {"alarm": "ALARM, a person must look", "nothing": "nothing seen",
                        "unjudged": "could not judge"}[outcome(results[key])]
                took = "already stored" if stored else f"{time.monotonic() - start:.0f} s"
                line = f"{days.day} against {results[key]['clean']}: {word} ({took})"
            save()  # before the line: what reads as finished is kept
            print(line, flush=True)
    except KeyboardInterrupt:
        stopped = True
        print(flush=True)  # ends the line of this place
    return save(), len(run), stopped


def day(text):
    if dt.date.fromisoformat(text).isoformat() != text:
        raise ValueError
    return text


def days_between(first, last):
    return (dt.date.fromisoformat(last) - dt.date.fromisoformat(first)).days


def count(text):
    if int(text) < 1:
        raise ValueError
    return int(text)


def main(argv=None):
    try:
        guard_output()
        command(argv)
    except KeyboardInterrupt:  # every file is whole: write() replaces it in one step
        guard_output()  # Ctrl-C may have come before it was done
        with contextlib.suppress(KeyboardInterrupt):
            time.sleep(0.1)  # Ctrl-C also ends the tee in `| tee log`, maybe a little later
        message = "\nstopped; finished places are kept"
        print(message, flush=True)
        if not sys.stdout or sys.stdout.lost:
            print(message, file=sys.stderr, flush=True)
        sys.exit(130)


def command(argv):
    parser = argparse.ArgumentParser(prog="python -m ch4se.watch", description=__doc__)
    parser.add_argument("places", help="CSV file with the columns id, name, lat and lon")
    parser.add_argument("--data", required=True, type=Path,
                        help="folder for the results, not the repo's own data/")
    parser.add_argument("--before", type=day,
                        help="last day to consider, YYYY-MM-DD (default: today)")
    parser.add_argument("--first", type=count, metavar="N", help="only the first N places")
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        out = sys.stdout or sys.stderr  # where --help goes
        if out:
            out.flush()
        if not e.code and (not out or out.lost):
            sys.exit(f"error: the help can't be printed: {out.lost if out else 'no output'}")
        raise
    if sys.stdout:  # None if it is closed
        sys.stdout.reconfigure(errors="backslashreplace")  # a name may not fit its encoding
    try:
        check_data_folder(args.data)
        places, failures = read_places(args.places, args.first)
        text, checked, stopped = watch(places, failures, args.data, args.before)
    except (ValueError, OSError) as e:
        sys.exit("error: " + " ".join(str(e).split()))
    print("\n" + text + f"\nThis list is also in {args.data / ALARMS}", flush=True)
    if stopped:
        raise KeyboardInterrupt  # main says so, below the list
    if lost := getattr(sys.stdout, "lost", None):
        sys.exit(f"error: the output can't be printed any more: {lost}. Finished places are "
                 f"kept, the list is in {args.data / ALARMS}")
    if not checked:
        sys.exit("error: no place could be checked")


if __name__ == "__main__":
    main()
