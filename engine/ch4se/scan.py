"""Check one place on one day for a methane leak and add the result to data/leaks.json."""
import argparse
import contextlib
import datetime as dt
import json
import re
import sys
import unicodedata
from pathlib import Path

from PIL import Image

from ch4se.images import NoImageError, load_scene
from ch4se.methane import find_plume, judge, methane_signal
from ch4se.pictures import methane_picture

DATA = Path(__file__).resolve().parents[2] / "data"
PIXEL_M = 20


def check_arguments(leak_id, name, source_url, lat, lon, days):
    """Raise ValueError for a bad id, name, URL, position or date. Returns (lat, lon) as numbers."""
    if not re.fullmatch(r"[a-z0-9-]+", leak_id):
        raise ValueError(f"id may only have lowercase letters, digits and hyphens: {leak_id!r}")
    for label, text in (("name", name), ("source URL", source_url)):
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"{label} is not valid UTF-8: {text!r}") from None
    try:
        lat, lon = float(lat), float(lon)
    except ValueError:
        raise ValueError(f"position is not a number: {lat!r}, {lon!r}") from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"position is out of range: {lat}, {lon}")
    for day in days:
        try:
            good = dt.date.fromisoformat(day).isoformat() == day
        except ValueError:
            good = False
        if not good:
            raise ValueError(f"date must be a real day as YYYY-MM-DD: {day!r}")
    if len(set(days)) < len(days):
        raise ValueError("the clean day must be a different day from the day to check")
    return lat, lon


def read_leaks(path):
    """The list in leaks.json, or an empty list if there is no file yet."""
    if not path.exists():
        return []
    try:
        leaks = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(leaks, list)
        for leak in leaks:
            assert isinstance(leak["id"], str)
            assert all(isinstance(c["date"], str) for c in leak["checks"])
    except (ValueError, KeyError, TypeError, AssertionError):
        raise ValueError(f"{path} is broken, so it was left alone") from None
    return leaks


def normalised(value):
    """Text in one Unicode form, so the same name typed another way still matches."""
    return unicodedata.normalize("NFC", value) if isinstance(value, str) else value


def find_leak(leaks, place):
    """The stored leak with this place's id, or None. Its details must match."""
    leak = next((x for x in leaks if x["id"] == place["id"]), None)
    if leak is not None:
        differs = [f"{key} is {leak.get(key)!r}, not {value!r}"
                   for key, value in place.items()
                   if (normalised(leak.get(key)) != normalised(value) if key == "name"
                       else leak.get(key) != value)]
        if differs:
            raise ValueError(f"{place['id']} is already stored and its " + "; ".join(differs))
    return leak


def check_one_per_date(leak, date):
    """Raise ValueError if the place has two checks for the date, as a rescan would drop them."""
    if leak is not None and sum(c["date"] == date for c in leak["checks"]) > 1:
        raise ValueError(f"{leak['id']} has more than one check for {date} in leaks.json, "
                         "so nothing was changed. Keep one of them and scan again")


def prepare_pictures(data, pictures):
    """Write {path inside data: pixels} to temporary files.

    Returns the (temporary, path) moves still to do, and True if every file is already the same.
    """
    same, ready = True, []
    for name, pixels in pictures.items():
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        Image.fromarray(pixels).save(temporary, format="PNG", optimize=True)
        same = same and path.exists() and path.read_bytes() == temporary.read_bytes()
        ready.append((temporary, path))
    return ready, same


def scan(place, date, clean, data=DATA, tile=None):
    """Check one day against a clean day. Returns (status, plume or None)."""
    data = Path(data)
    json_path = data / "leaks.json"
    # Fail before the download.
    check_one_per_date(find_leak(read_leaks(json_path), place), date)

    day_scene = load_scene(place["lat"], place["lon"], date, tile=tile)
    clean_scene = load_scene(place["lat"], place["lon"], clean, tile=day_scene.tile)
    orbits = day_scene.orbit, clean_scene.orbit
    if None not in orbits and orbits[0] != orbits[1]:
        print(f"warning: the two days have different orbits ({orbits[0]} and {orbits[1]}), "
              "so the result is less reliable", file=sys.stderr)

    signal = methane_signal(day_scene, clean_scene)
    centre = (signal.shape[0] // 2, signal.shape[1] // 2)  # the pixel the place lies in
    try:
        plume = find_plume(signal, PIXEL_M, source=centre)
        status = judge(plume)
    except ValueError:  # no usable signal, for example all cloud
        plume, status = None, "unclear"

    photo = f"images/{place['id']}/{date}-photo.png"
    methane = f"images/{place['id']}/{date}-methane.png"
    temporaries = [data / f"{name}.tmp" for name in (photo, methane, json_path.name)]
    try:
        moves, unchanged = prepare_pictures(
            data, {photo: day_scene.rgb, methane: methane_picture(signal)})
        # Read again, as late as possible: the file may have changed since the start.
        leaks = read_leaks(json_path)
        leak = find_leak(leaks, place)
        check_one_per_date(leak, date)

        if leak is None:
            leak = {**place, "checks": [], "report": None}
            leaks.append(leak)
        old = next((c for c in leak["checks"] if c["date"] == date), {})
        check = {
            "date": date,
            "status": status,
            "confidence": None,
            "tonnes_per_hour": None,
            "tonnes_low": None,
            "tonnes_high": None,
            "photo": photo,
            "methane": methane,
            "checked_by_person": False,
        }
        # A person's check still counts only if the pictures and every stored value are
        # exactly what they saw.
        check["checked_by_person"] = (unchanged and old.get("checked_by_person") is True
                                      and old == {**check, "checked_by_person": True})
        others = [c for c in leak["checks"] if c["date"] != date]
        leak["checks"] = sorted(others + [check], key=lambda c: c["date"])

        temporary = json_path.with_name(json_path.name + ".tmp")
        temporary.write_text(json.dumps(leaks, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
        temporary.replace(json_path)
        # The pictures move last, so a failed write never leaves new pictures marked as checked.
        for temporary, path in moves:
            temporary.replace(path)
    except BaseException:  # leave no temporary files behind
        for temporary in temporaries:
            with contextlib.suppress(OSError):  # not made, or not a file
                temporary.unlink()
        raise
    return status, plume


def summary(date, status, plume):
    if plume is None:
        return f"{date} {status}: no usable signal"
    bearing = "none" if plume.bearing is None else f"{plume.bearing:.0f} deg"
    return (f"{date} {status}: plume {plume.pixels} px, length {plume.length_m:.0f} m, "
            f"strength {plume.strength:.1f}, bearing {bearing}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ch4se.scan", description=__doc__)
    parser.add_argument("--id", required=True, help="lowercase letters, digits and hyphens")
    parser.add_argument("--name", required=True, help="name of the place")
    parser.add_argument("--lat", required=True)
    parser.add_argument("--lon", required=True)
    parser.add_argument("--date", required=True, help="day to check, YYYY-MM-DD")
    parser.add_argument("--clean", required=True, help="day without a leak, YYYY-MM-DD")
    parser.add_argument("--source-url", required=True, help="where the place is published")
    parser.add_argument("--tile", help="MGRS tile such as 31SGR")
    parser.add_argument("--data", default=DATA, help="data folder (default: the repo's data/)")
    args = parser.parse_args(argv)
    try:
        lat, lon = check_arguments(args.id, args.name, args.source_url, args.lat, args.lon,
                                   [args.date, args.clean])
        place = {"id": args.id, "name": args.name, "lat": lat, "lon": lon,
                 "source_url": args.source_url}
        status, plume = scan(place, args.date, args.clean, args.data, args.tile)
    except (NoImageError, RuntimeError, ValueError, OSError) as e:
        sys.exit("error: " + " ".join(str(e).split()))
    print(summary(args.date, status, plume))


if __name__ == "__main__":
    main()
