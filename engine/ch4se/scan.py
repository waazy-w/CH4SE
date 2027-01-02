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

from ch4se.bands import load_bands
from ch4se.detector import UnusableImageError, WeightsError, detect, load_network
from ch4se.images import NoImageError, load_scene
from ch4se.methane import find_plume, judge, methane_signal
from ch4se.pictures import methane_picture
from ch4se.size import leak_size
from ch4se.wind import NoWindError, wind_at

DATA = Path(__file__).resolve().parents[2] / "data"
PIXEL_M = 20
SATELLITES = "S2A", "S2B", "S2C"  # the ones leak_size knows
NO_ANGLES = "the image catalogue does not give the angles of the sun and the satellite"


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
    except (ValueError, KeyError, TypeError, AssertionError, RecursionError):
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


def look_up_wind(place, scene):
    """The wind at the time of the image, or the error that says why there is none."""
    try:
        return wind_at(place["lat"], place["lon"], scene.time)
    except (NoWindError, RuntimeError) as e:
        return e


def ai_text(score, alarm, why=""):
    """What the AI said, for a person. watch also checks stored results with it."""
    if alarm is None:
        return f"the AI could not judge: {why}"
    return f"AI score {score} of 1, {'alarm' if alarm else 'no alarm'}"


def ask_ai(place, scenes, wind, failures):
    """(confidence, alarm, text for the summary).

    Alarm is True or False. It and the confidence are None if the AI could not judge.
    """
    def cannot_judge(why, hint=""):
        text = ai_text(None, None, why)
        print(f"warning: {text}{hint}", file=sys.stderr)
        return None, None, text

    def failed(why, hint=""):
        failures["confidence"] = ai_text(None, None, why)
        return cannot_judge(why, hint)

    if isinstance(wind, NoWindError):
        return cannot_judge(str(wind))
    if isinstance(wind, RuntimeError):
        return failed("the wind could not be looked up")
    try:
        load_network()  # first, so nothing is downloaded when the packages are missing
        try:
            # A date can have several versions; the AI must look at the one the maths used.
            images = [load_bands(place["lat"], place["lon"], s.day, tile=s.tile,
                                 item_ids=[s.item_id]) for s in scenes]
        except (NoImageError, RuntimeError, OSError):  # the text can hold long addresses
            return failed("its images could not be read")
        found = detect(*images, wind.u, wind.v)
    except WeightsError as e:
        return failed(str(e))
    except UnusableImageError as e:
        return cannot_judge(str(e))
    except BaseException as e:  # damaged packages can raise anything, also while the network runs
        if not getattr(e, "from_network", False):  # Ctrl-C, or a mistake in our own code
            raise
        if isinstance(e, ImportError):  # its text can hold local paths, so it is not shown
            return failed("the packages in requirements-ai.txt could not be loaded",
                          ". To install them (Python 3.12 or newer): "
                          "pip install -r requirements-ai.txt")
        return failed(f"the network or its packages failed ({type(e).__name__})")
    if not 0 <= found.score <= 1:  # also true for NaN, which JSON does not have
        return failed("its score is not a number from 0 to 1")
    score = round(float(found.score), 4)
    alarm = bool(found.alarm)
    return score, alarm, ai_text(score, alarm)


def size_fields(scene, signal, plume, wind, failures):
    """The size of the leak as stored in a check: a range with its caution, or why there is none.

    Size.errors is left out on purpose: it gives a refused size back.
    """
    def fields(note, middle=None, low=None, high=None):
        return {"tonnes_per_hour": middle, "tonnes_low": low, "tonnes_high": high,
                "size_note": note}

    satellite = scene.item_id.split("_")[0]
    if satellite not in SATELLITES:
        return fields("the satellite is not Sentinel-2A, 2B or 2C")
    if scene.sun_zenith is None or scene.view_zenith is None:
        return fields(NO_ANGLES)
    if isinstance(wind, NoWindError):
        return fields(str(wind))
    if isinstance(wind, RuntimeError):
        raise wind
    try:
        size = leak_size(signal, plume.mask, wind.speed, satellite,
                         scene.sun_zenith, scene.view_zenith)
    except ImportError:  # missing or broken; its text can hold local paths, so it is not shown
        why = "the packages in requirements-size.txt could not be loaded"
        print(f"warning: {why}. To install them (Python 3.12 or newer): "
              "pip install -r requirements-size.txt", file=sys.stderr)
        failures["tonnes_per_hour"] = why
        return fields(why)
    return fields(size.caution or size.why,
                  size.tonnes_per_hour, size.tonnes_low, size.tonnes_high)


def scan(place, date, clean, data=DATA, tile=None, accept=None):
    """Check one day against a clean day. Returns (stored check, plume or None, AI text, AI alarm).

    The AI alarm is True, False or None, None if the AI could not judge. The text is for people.
    accept(check, plume, AI text, AI alarm, wind) is called before any file changes. An error that
    it raises leaves them all as they are.
    """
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
    wind = look_up_wind(place, day_scene)
    failures = {}  # {key in the check: why it is null}, only for what another try can solve
    size = dict.fromkeys(("tonnes_per_hour", "tonnes_low", "tonnes_high", "size_note"))
    if status == "leaking":
        size = size_fields(day_scene, signal, plume, wind, failures)
    confidence, alarm, ai = ask_ai(place, (day_scene, clean_scene), wind, failures)
    if alarm and status == "no_leak_seen":
        status = "unclear"

    photo = f"images/{place['id']}/{date}-photo.png"
    methane = f"images/{place['id']}/{date}-methane.png"
    check = {
        "date": date,
        "status": status,
        "confidence": confidence,
        **size,
        "photo": photo,
        "methane": methane,
        "checked_by_person": False,
    }
    if accept:
        accept(check, plume, ai, alarm, wind)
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
        for key, why in failures.items():
            if old.get(key) is not None:
                raise RuntimeError(f"the old result for {date} was kept, because {why}. "
                                   "Solve this and scan again")
        # A person's check still counts only if the pictures and every stored value are
        # exactly what they saw. Checks from before size_note existed had no note.
        check["checked_by_person"] = (unchanged and old.get("checked_by_person") is True
                                      and {"size_note": None, **old}
                                      == {**check, "checked_by_person": True})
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
    return check, plume, ai, alarm


def summary(check, plume, ai):
    start = f"{check['date']} {check['status']}: "
    if plume is None:
        return start + f"no usable signal; {ai}"
    bearing = "none" if plume.bearing is None else f"{plume.bearing:.0f} deg"
    text = start + (f"plume {plume.pixels} px, length {plume.length_m:.0f} m, "
                    f"strength {plume.strength:.1f}, bearing {bearing}; {ai}")
    if check["tonnes_per_hour"] is not None:
        text += (f"; size {check['tonnes_low']} to {check['tonnes_high']} tonnes per hour. "
                 f"{check['size_note']}")
    elif check["size_note"] is not None:
        text += f"; no size: {check['size_note']}"
    return text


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
        check, plume, ai, _ = scan(place, args.date, args.clean, args.data, args.tile)
    except (NoImageError, RuntimeError, ValueError, OSError) as e:
        sys.exit("error: " + " ".join(str(e).split()))
    print(summary(check, plume, ai))


if __name__ == "__main__":
    main()
