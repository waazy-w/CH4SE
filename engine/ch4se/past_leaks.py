"""Honest test of the engine on past days: how often it finds a leak, and how often it
raises a false alarm.

The first step, "pick", chooses the days and prints the file's SHA-256.

How the days are picked: Sentinel-2 rows of test.csv, at places whose id is not in train.csv
or val.csv and that are more than 5 km from every place in them. Of each place with a leak,
one leak day, and one no-leak day if it has one. Of all days that fit, the one whose SHA-256
of "seed|place|label|day" is lowest is taken: as good as random, and the same on every
computer. No day is dropped for looking hard or cloudy.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import secrets
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SEED = 2027
APART_KM = 5
PRACTICE_KM = 20    # a practice place is further than this from every place of the real pick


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
    args = parser.parse_args(argv)
    if args.practice is not None and args.practice < 1:
        parser.error("--practice must be 1 or more")
    try:
        cases, sha256 = pick(args.lists, args.out, args.seed, args.practice, replace=False)
        leaks = sum(c["leak"] for c in cases)
        print(f"{leaks} leak days and {len(cases) - leaks} no-leak days at "
              f"{len({c['place'] for c in cases})} places in "
              f"{len({c['country'] for c in cases})} countries")
        print("SHA-256", sha256)
    except (ValueError, KeyError, OSError) as e:
        sys.exit("error: " + " ".join(f"{type(e).__name__}: {e}".split()))


if __name__ == "__main__":
    main()
