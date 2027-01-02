"""Pick the newest usable day of a place, and an earlier day to compare it with.

The earlier day is only the clearest one, the one with the fewest hidden pixels. Nobody
has checked it for a leak. If the same leak was there on both days, the comparison can
miss it.
"""
import argparse
import datetime as dt
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ch4se import images

NEAR = 100  # 20 m pixels: the 2 km square around the place
WIDE = 500  # 20 m pixels: load_scene's default 10 km, where it compares a day's images
LOOK_BACK = 90   # days to search for the day to check, if the caller does not say
CLEAN_BACK = 90  # days before the day to check in which to search for the other one
# With more than about this share hidden near the place, methane.judge only says "unclear".
MAX_HIDDEN = 0.30


class NoDayError(Exception):
    """There is no usable day, or no earlier day to compare it with."""


@dataclass(frozen=True)
class Days:
    day: str             # the day to check, "2019-11-20"
    clean: str           # the clearest earlier day, not proven free of leaks
    tile: str            # pass it to load_scene for both days
    orbit: int           # relative orbit, the same on both days
    hidden: float        # share of the 2 km square that is hidden on day, 0 to 1
    clean_hidden: float  # same, on the clean day


def pick_days(lat, lon, before=None, look_back=LOOK_BACK) -> Days:
    """The newest usable day up to and including before, and a day to compare it with.

    before is "YYYY-MM-DD", by default today (UTC). look_back is how many days before it
    to search. Raises NoDayError if there is no such pair of days.
    """
    last = _date(before) if before is not None else dt.datetime.now(dt.timezone.utc).date()
    if look_back < 0:
        raise ValueError(f"look_back must be 0 or more days: {look_back}")
    if last < images.LAUNCH:
        raise NoDayError(f"the first Sentinel-2 satellite was launched on {images.LAUNCH}")
    first = last - dt.timedelta(days=min(look_back, (last - images.LAUNCH).days))
    item, hidden = _newest_usable(lat, lon, first, last)
    clean, clean_hidden = _clearest_before(lat, lon, item)
    return Days(images._day(item), clean, images._tile(item), _orbit(item),
                hidden, clean_hidden)


def _newest_usable(lat, lon, first, last):
    """The image of the newest usable day, and its hidden share."""
    days = _by_day(images._search(lat, lon, str(first), str(last)))
    for _, items in days:
        for item, near in _taken(items, lat, lon):
            hidden = _hidden(near)
            if near.all() and hidden <= MAX_HIDDEN and _orbit(item) is not None:
                return item, hidden
    today = dt.datetime.now(dt.timezone.utc).date()
    if not days and first > today:
        raise NoDayError(f"no image can exist yet: {first} to {last} is in the future "
                         f"(today is {today}, UTC)")
    if not days:
        raise NoDayError(f"the catalogue has no image of {lat}, {lon} from {first} to {last}; "
                         "it has gaps, so one may still exist")
    raise NoDayError(f"no usable day for {lat}, {lon} from {first} to {last}: on all "
                     f"{len(days)} days with an image the place is too cloudy or snowy, or cut off")


def _clearest_before(lat, lon, target):
    """The clearest earlier day in the target's tile and orbit, and its hidden share."""
    day, tile, orbit = images._day(target), images._tile(target), _orbit(target)
    date = dt.date.fromisoformat(day)
    found = images._search(lat, lon, str(date - dt.timedelta(days=CLEAN_BACK)),
                           str(date - dt.timedelta(days=1)))
    best, fewest = None, 1.0  # a day with everything hidden is no use
    for earlier, items in _by_day(i for i in found if images._tile(i) == tile):
        if orbit not in map(_orbit, items):
            continue
        # Images of other orbits stay in, because load_scene may take one of them.
        for item, near in _taken(items, lat, lon):
            if _orbit(item) == orbit and _hidden(near) < fewest:
                best, fewest = earlier, _hidden(near)
        if fewest == 0:
            break
    if best is None:
        raise NoDayError(f"{day} is usable, but there is no day to compare it with: no clear "
                         f"enough image in tile {tile} and orbit {orbit} in the "
                         f"{CLEAN_BACK} days before")
    return best, fewest


def _taken(items, lat, lon):
    """Of one day's images, the one load_scene takes in each tile, in its order.

    Pairs of an image and the scene classes of the 2 km square. Must follow the rule in
    load_scene: the place is inside, then least missing in its window, then _preference.
    """
    size = NEAR if len(items) == 1 else WIDE
    with ThreadPoolExecutor(max_workers=5) as pool:
        classes = list(pool.map(
            lambda i: images._read(i["assets"]["scl"]["href"], lat, lon, size), items))
    inside = [(i, c) for i, c in zip(items, classes) if c[size // 2, size // 2] != 0]
    inside.sort(key=lambda p: (np.count_nonzero(p[1] == 0), images._preference(p[0])))
    edge = (size - NEAR) // 2
    first = {}
    for item, c in inside:
        first.setdefault(images._tile(item), (item, c[edge:edge + NEAR, edge:edge + NEAR]))
    return list(first.values())


def _by_day(items):
    """(day, its images) pairs, newest day first."""
    days = {}
    for item in items:
        days.setdefault(images._day(item), []).append(item)
    return sorted(days.items(), reverse=True, key=lambda d: d[0])


def _hidden(classes):
    return float(np.isin(classes, images.BAD_SCL).mean())


def _orbit(item):
    """Relative orbit as in load_scene, or None."""
    found = re.search(r"_R(\d{3})_", item["properties"].get("s2:product_uri", ""))
    return int(found[1]) if found else None


def _date(text):
    try:
        date = dt.date.fromisoformat(text)
    except ValueError:
        date = None
    if date is None or date.isoformat() != text:
        raise ValueError(f"date must be a real day as YYYY-MM-DD: {text!r}")
    return date


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ch4se.days", description=__doc__)
    parser.add_argument("lat")
    parser.add_argument("lon")
    parser.add_argument("--before", help="last day to consider, YYYY-MM-DD (default: today)")
    # argparse takes -1e-05 for an option. With a space in front it is a value, and float agrees.
    argv = [re.sub(r"^(?=-\.?\d)", " ", a) for a in (sys.argv[1:] if argv is None else argv)]
    args, extra = parser.parse_known_args(argv)
    # Take that space off again, so that no message shows it.
    plain = lambda a: a and re.sub(r"^ (?=-\.?\d)", "", a)
    if extra:
        parser.error("unrecognized arguments: " + " ".join(map(plain, extra)))
    args.lat, args.lon, args.before = map(plain, (args.lat, args.lon, args.before))
    try:
        try:
            lat, lon = float(args.lat), float(args.lon)
        except ValueError:
            raise ValueError(
                f"position is not a number: {args.lat!r}, {args.lon!r}") from None
        found = pick_days(lat, lon, args.before)
    except (NoDayError, RuntimeError, ValueError, OSError) as e:
        sys.exit("error: " + " ".join(str(e).split()))
    print(f"day to check:        {found.day}, {found.hidden:.2%} hidden\n"
          f"day to compare with: {found.clean}, {found.clean_hidden:.2%} hidden\n"
          f"tile {found.tile}, orbit {found.orbit}\n"
          "The day to compare with is only the clearest earlier day. It may hold a leak too.\n"
          "Next, with your own id, name and source:\n"
          f"python -m ch4se.scan --id ID --name NAME --lat={lat} --lon={lon} "
          f"--date {found.day} --clean {found.clean} --tile {found.tile} --source-url URL")


if __name__ == "__main__":
    main()
