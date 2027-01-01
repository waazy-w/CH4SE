"""Honest test of the engine on past days: how often it finds a leak, and how often it
raises a false alarm.

Two steps, each its own command. "pick" chooses the days and prints the file's SHA-256.
"run" only accepts the pick with that SHA-256 and asks the engine about every day.

How the days are picked: Sentinel-2 rows of test.csv, at places whose id is not in train.csv
or val.csv and that are more than 5 km from every place in them. Of each place with a leak,
one leak day, and one no-leak day if it has one. Of all days that fit, the one whose SHA-256
of "seed|place|label|day" is lowest is taken: as good as random, and the same on every
computer. No day is dropped for looking hard or cloudy.

How the day to compare with is chosen, from the pictures alone: of the days 1 to 90 days
before, with the same tile and the same orbit, and whose picture reaches the place, the one
with the fewest hidden pixels (images.BAD_SCL) in the 2 km square around the place. If days
tie, the latest. If a day has more than one picture (two satellites, or two versions), the one
that covers the most of that square counts, then the newest version. Both checks get that one.
"""

import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
import sys
import time as clock
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ch4se import detector, images
from ch4se.bands import load_bands
from ch4se.images import NoImageError, load_scene
from ch4se.methane import find_plume, judge, methane_signal
from ch4se.scan import PIXEL_M
from ch4se.wind import NoWindError, wind_at

REPO = Path(__file__).resolve().parents[2]
SEED = 2027
APART_KM = 5
PRACTICE_KM = 20    # a practice place is further than this from every place of the real pick
WINDOW_DAYS = 90
NEAR_PIXELS = 100   # of 20 m: the 2 km square that the network looks at
DOWNLOADS = 3       # days at the same time
PAUSES = (5, 15)    # seconds before the second and third try; the engine retries too

LEAK, NO_LEAK, CANT_TELL, NO_PICTURE = "leak", "no leak", "can't tell", "no picture"
ERROR = "error"  # this is never an answer


# --- pick ---------------------------------------------------------------------------------

def read_list(path):
    """(Sentinel-2 days, {id: (lat, lon)} of every place) in one of the UN's lists."""
    csv.field_size_limit(10 ** 9)  # the outlines of the plumes are long
    days, places = [], {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            place, spot = row["id_location"], (float(row["lat"]), float(row["lon"]))
            if places.setdefault(place, spot) != spot:
                raise ValueError(f"{Path(path).name} has two positions for place {place}")
            if not row["satellite"].startswith("S2"):
                continue
            name = re.search(r"_R(\d{3})_T(\w{5})_", row["tile"])
            if not name or row["isplume"] not in ("True", "False"):
                raise ValueError(f"{Path(path).name} has a row that cannot be read: {row['tile']}")
            days.append({
                "place": place, "lat": spot[0], "lon": spot[1], "day": row["tile_date"][:10],
                "tile": name[2], "orbit": int(name[1]), "leak": row["isplume"] == "True",
                "country": row["country"], "tonnes_per_hour": float(row["ch4_fluxrate"] or 0) / 1000})
    return days, places


def far_places(places, *others, apart_km=APART_KM):
    """The ids in places that are in none of the others and more than apart_km from them all."""
    known = {place for other in others for place in other}
    spots = np.radians([spot for other in others for spot in other.values()]).reshape(-1, 2)
    far = set()
    for place, spot in places.items():
        lat, lon = np.radians(spot)
        h = (np.sin((spots[:, 0] - lat) / 2) ** 2
             + np.cos(lat) * np.cos(spots[:, 0]) * np.sin((spots[:, 1] - lon) / 2) ** 2)
        km = 2 * 6371.0088 * np.arcsin(np.sqrt(h))
        if place not in known and not (km <= apart_km).any():
            far.add(place)
    return far


def draw(seed, *words):
    """A number that is as good as random but the same on every computer."""
    return hashlib.sha256("|".join(map(str, (seed, *words))).encode()).hexdigest()


def pick_cases(days, allowed, seed=SEED, limit=None):
    """One leak day and, if there is one, one no-leak day of each allowed place with a leak."""
    days = [d for d in days if d["place"] in allowed]
    places = sorted({d["place"] for d in days if d["leak"]}, key=lambda p: draw(seed, p))
    cases = []
    for place in places[:limit]:
        here = [d for d in days if d["place"] == place]
        leak_days = {d["day"] for d in here if d["leak"]}
        for leak in (True, False):
            fits = [d for d in here if d["leak"] == leak and (leak or d["day"] not in leak_days)]
            if fits:
                cases.append(min(fits, key=lambda d: (
                    draw(seed, place, leak, d["day"]), d["tile"], d["orbit"])))
    # Mixed, so that neither the order nor the number of a case tells its label.
    cases.sort(key=lambda c: draw(seed, "order", c["place"], c["day"]))
    return [{"case": f"{n:03}", **c} for n, c in enumerate(cases, 1)]


def pick(lists, out, seed=SEED, practice=None, replace=True):
    """Write the pick and return (cases, its SHA-256).

    With replace=False, as the command uses it, a file with other content is never replaced.
    practice is a number of places: they then come from train.csv, more than PRACTICE_KM from
    every place of the real pick, to try the tool without touching the real test.
    """
    lists, out = Path(lists), private(out)
    read = {name: read_list(lists / f"{name}.csv") for name in ("train", "val", "test")}
    days, places = read["test"]
    cases = pick_cases(days, far_places(places, read["train"][1], read["val"][1]), seed)
    if practice:
        real = {c["place"]: places[c["place"]] for c in cases}
        days, places = read["train"]
        cases = pick_cases(days, far_places(places, real, apart_km=PRACTICE_KM), seed, practice)
    text = json.dumps({"practice": bool(practice), "seed": seed, "cases": cases},
                      indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    if not replace and out.exists() and out.read_bytes() != text.encode():
        raise ValueError(f"{out.name} exists and has other content: choose a new name")
    write(out, text)
    return cases, hashlib.sha256(text.encode()).hexdigest()


def private(path):
    """The full path, unless it is in a git folder: the UN's lists may not go into one."""
    path = Path(path).expanduser().resolve()
    for folder in path.parents:
        # samefile, because the same folder can be written in other letters on a Mac.
        if os.path.lexists(folder / ".git") or (folder.exists() and folder.samefile(REPO)):
            raise ValueError(f"{path.name} belongs to the test on the UN's lists: save it "
                             "outside the repository and every other git folder")
    return path


def write(path, text):
    """Replace a file in one step, so that a stop never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A random name and "x", because any fixed name could be somebody else's file.
    temporary = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
    file = open(temporary, "x", encoding="utf-8", newline="\n")
    try:
        with file:
            file.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_pick(path):
    """(the pick, its SHA-256)."""
    data = Path(path).expanduser().read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


# --- run ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Target:
    """Everything the engine is told about a case. The label is not in here."""
    lat: float
    lon: float
    day: str
    tile: str
    orbit: int


@dataclass
class Pictures:
    day: images.Scene
    reference: images.Scene
    day_bands: object
    reference_bands: object
    wind: object  # None if the archive has none for the moment


def _orbit(item):
    found = re.search(r"_R(\d{3})_", item["properties"].get("s2:product_uri", ""))
    return int(found[1]) if found else None


def choose_reference(target, items):
    """The image to compare with, or None. The rule is at the top of this file."""
    by_day = {}
    for item in items:
        if images._day(item) < target.day:
            by_day.setdefault(images._day(item), []).append(item)
    best, fewest = None, math.inf
    for day in sorted(by_day, reverse=True):
        maps = []
        for item in by_day[day]:
            classes = images._read(item["assets"]["scl"]["href"], target.lat, target.lon,
                                   NEAR_PIXELS)
            if classes[NEAR_PIXELS // 2, NEAR_PIXELS // 2] != 0:
                maps.append((np.count_nonzero(classes == 0), images._preference(item),
                             np.count_nonzero(np.isin(classes, images.BAD_SCL)), item))
        if maps:
            *_, hidden, item = min(maps, key=lambda m: m[:2])  # the one load_bands would take
            if hidden < fewest:
                best, fewest = item, hidden
        if fewest == 0:  # no earlier day can beat this one
            break
    return best


def load_pair(target, day, item_ids):
    """(10 km for our maths, 2 km for the network) of one and the same image of a day."""
    where = target.lat, target.lon, day, target.tile
    bands = load_bands(*where, item_ids=item_ids)
    return load_scene(*where, item_ids={bands.item_id}), bands


def fetch(target):
    """Download the day, its reference and the wind. NoImageError if the catalogue lacks one."""
    spot = target.lat, target.lon
    start = dt.date.fromisoformat(target.day) - dt.timedelta(days=WINDOW_DAYS)
    items = [i for i in images._search(*spot, start.isoformat(), target.day)
             if images._tile(i) == target.tile and _orbit(i) == target.orbit]
    wanted = {i["id"] for i in items if images._day(i) == target.day}
    if not wanted:
        raise NoImageError("the catalogue lacks the picture of this day")
    day, day_bands = load_pair(target, target.day, wanted)
    best = choose_reference(target, items)
    if best is None:
        raise NoImageError("the catalogue has no earlier picture to compare with")
    reference, reference_bands = load_pair(target, images._day(best), {best["id"]})
    try:
        wind = wind_at(*spot, day_bands.time)
    except NoWindError:
        wind = None
    return Pictures(day, reference, day_bands, reference_bands, wind)


def fetch_patiently(target):
    """fetch, tried again after internet trouble."""
    for pause in (*PAUSES, None):
        try:
            return fetch(target)
        except (RuntimeError, OSError):
            if pause is None:
                raise
            clock.sleep(pause)


def ask_maths(pictures):
    """(answer, details) of our own maths, the same steps as ch4se.scan."""
    signal = methane_signal(pictures.day, pictures.reference)
    centre = (signal.shape[0] // 2, signal.shape[1] // 2)
    try:
        plume = find_plume(signal, PIXEL_M, source=centre)
    except ValueError:
        return CANT_TELL, "no usable signal"
    answer = {"leaking": LEAK, "no_leak_seen": NO_LEAK, "unclear": CANT_TELL}[judge(plume)]
    return answer, f"{plume.pixels} px, strength {plume.strength:.1f}"


def ask_network(pictures):
    """(answer, details) of the UN's network."""
    if pictures.wind is None:
        return CANT_TELL, "no wind in the archive"
    try:
        found = detector.detect(pictures.day_bands, pictures.reference_bands,
                                pictures.wind.u, pictures.wind.v)
    except detector.UnusableImageError as e:
        return CANT_TELL, str(e)
    return LEAK if found.alarm else NO_LEAK, f"score {found.score:.2f}"


def engine_version():
    """SHA-256 of the engine's code, so that one test never mixes two versions."""
    files = sorted(Path(__file__).parent.glob("*.py"))
    return hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in files)).hexdigest()


@contextlib.contextmanager
def only_run(out):
    """Refuse a second run on the same answers. The lock ends when the process does."""
    import fcntl  # Windows lacks it; only run needs it
    out.parent.mkdir(parents=True, exist_ok=True)
    # "a", so that a file that has this name already is not emptied.
    with open(out.with_name(out.name + ".lock"), "a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another run is using {out.name}: wait until it ends") from None
        yield


class TwiceError(ValueError):
    """A name is in one JSON object twice."""


def no_twice(pairs):
    """For json.loads, which would silently keep the last one: of two answers to a case, too."""
    found = {}
    for name, value in pairs:
        if name in found:
            raise TwiceError(name)
        found[name] = value
    return found


def good_row(row):
    """Whether a saved row is an error to try again, or two answers. Never half of each."""
    if "error" in row:
        return isinstance(row["error"], str) and not {"maths", "network"} & row.keys()
    return all(row[check] in (LEAK, NO_LEAK, CANT_TELL, NO_PICTURE)
               for check in ("maths", "network"))


def read_results(path):
    """The saved answers. ValueError if the file is damaged; it is never changed here."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_twice)
        good = (isinstance(saved["pick"], str) and isinstance(saved["engine"], str)
                and all(isinstance(r, dict) and good_row(r) for r in saved["results"].values()))
    except TwiceError as e:
        raise ValueError(f'{path.name} has "{e}" twice: nothing was changed') from None
    except (ValueError, KeyError, TypeError, AttributeError):
        good = False
    if not good:
        raise ValueError(f"{path.name} is damaged or is not a file of answers: nothing was changed")
    return saved


def run(pick_path, sha256, out, limit=None):
    """Ask the engine about every case that has no answer yet. Returns the number left."""
    picked, found = read_pick(pick_path)
    if found != sha256.strip().lower():
        raise ValueError(f"this is not the locked pick: its SHA-256 is {found}")
    out = private(out)
    with only_run(out):
        return ask(picked["cases"], found, out, limit)


def ask(cases, pick_sha256, out, limit):
    """The work of run, once it is sure that no other run uses the same file."""
    saved = {"pick": pick_sha256, "engine": engine_version(), "results": {}}
    if out.exists():
        old = read_results(out)
        for key, name in (("pick", "pick"), ("engine", "version of the engine")):
            if old[key] != saved[key]:
                raise ValueError(f"{out.name} was made with another {name}: use a new file")
        saved = old
    results = saved["results"]
    targets = {c["case"]: Target(c["lat"], c["lon"], c["day"], c["tile"], c["orbit"])
               for c in cases}
    todo = [c for c in targets if "maths" not in results.get(c, {})]
    todo.sort(key=lambda c: c in results)  # days that failed come after days never asked
    now = todo[:limit]
    if now:
        detector.load_network()  # once, and before any download

    with ThreadPoolExecutor(max_workers=DOWNLOADS) as pool:
        jobs = {pool.submit(fetch_patiently, targets[c]): c for c in now}
        try:
            for job in as_completed(jobs):
                results[jobs[job]] = result = answer(job)
                write(out, json.dumps(saved, indent=1, sort_keys=True) + "\n")
                print(jobs[job], result.get("maths", ERROR), "|", result.get("network", ERROR),
                      "|", result.get("error", result.get("why", "")), flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return sum("maths" not in results.get(c, {}) for c in targets)


def answer(job):
    """What to save for one case: two answers, or an error, which is not an answer."""
    try:
        pictures = job.result()
        maths, maths_details = ask_maths(pictures)
        network, network_details = ask_network(pictures)
    except NoImageError as e:
        return {"maths": NO_PICTURE, "network": NO_PICTURE, "why": str(e)}
    except Exception as e:  # internet trouble that lasted, or a fault: run it again
        return {"error": f"{type(e).__name__}: {e}"}
    return {"maths": maths, "network": network, "why": f"{maths_details}; {network_details}",
            "reference_day": pictures.reference.day}


# --- commands -----------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ch4se.past_leaks",
                                     description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("pick", help="choose the days")
    p.add_argument("--lists", required=True, help="folder with train.csv, val.csv and test.csv")
    p.add_argument("--out", required=True, help="file for the pick, outside the repository")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--practice", type=int, metavar="PLACES",
                   help="pick this many places from train.csv instead, to try the tool")
    p = steps.add_parser("run", help="ask the engine about each day")
    p.add_argument("--pick", required=True)
    p.add_argument("--sha256", required=True, help="what pick printed")
    p.add_argument("--out", required=True, help="file for the answers, outside the repository")
    p.add_argument("--limit", type=int, help="stop after this many days; run again to go on")
    args = parser.parse_args(argv)
    for name in ("practice", "limit"):
        if getattr(args, name, None) is not None and getattr(args, name) < 1:
            parser.error(f"--{name} must be 1 or more")
    try:
        if args.step == "pick":
            cases, sha256 = pick(args.lists, args.out, args.seed, args.practice, replace=False)
            leaks = sum(c["leak"] for c in cases)
            print(f"{leaks} leak days and {len(cases) - leaks} no-leak days at "
                  f"{len({c['place'] for c in cases})} places in "
                  f"{len({c['country'] for c in cases})} countries")
            print("SHA-256", sha256)
        else:
            left = run(args.pick, args.sha256, args.out, args.limit)
            print("every day has an answer" if not left
                  else f"{left} days have no answer yet: run this again")
    except (RuntimeError, ValueError, KeyError, OSError, ImportError) as e:
        sys.exit("error: " + " ".join(f"{type(e).__name__}: {e}".split()))


if __name__ == "__main__":
    main()
