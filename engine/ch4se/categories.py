"""Put a methane find into words: what kind of leak it can be, how big, how often, what first.

Nothing here downloads or saves anything. Damaged or contradicting input is a ValueError,
because a wrong category sends people to the wrong site.
"""
import math
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np

from ch4se import effect, places, sources

# What each kind of known site counts as.
TYPE_OF = {**dict.fromkeys(places.KINDS.values(), "oil and gas"),
           **{kind: kind for kind in sources.KINDS}}
SEVERAL, UNKNOWN = "several possible", "unknown"
NOT_PROOF = "nearest site on our lists, not proof of who leaks"
# With a town in the words no site is called the nearest, because the landfill of the town
# can be nearer.
TOWN = ("Where our lists only know the town, the distance is not known. This is not proof of who "
        "leaks.")
# "Few or no": places.py skips these kinds, but a few come in as another kind, such as the
# processing plant "Sturgeon Refinery, Canada".
LEFT_OUT = ("Our lists have few or no wells, pipelines, refineries or terminals, and they miss "
            "other sites too.")

# Tonnes of methane per hour. The US EPA calls "100 kg/hr of methane or greater" a super-emitter
# event, if it is at or near an oil and gas site and was found by remote detection: 40 CFR
# 60.5371b (https://www.law.cornell.edu/cfr/text/40/60.5371b). We only take the size, and use
# it for every type.
SUPER_EMITTER = 0.1
# "The detection limit of ultra-emitters is around 25 tCH4.h-1", say Lauvaux et al. 2022 about
# the TROPOMI satellite (https://arxiv.org/abs/2105.06387). Their figure S14 has smaller ones
# too. To use "above 25" as a class is our own reading.
ULTRA_EMITTER = 25
SIZES = (f"below {SUPER_EMITTER} t/h", f"super-emitter size ({SUPER_EMITTER} t/h or more)",
         f"ultra-emitter size (above {ULTRA_EMITTER} t/h)")

# The share of clear days with a leak is only known as a range (see effect._share).
# Our own limits:
# Most days: the whole range is at 3 of 4 days or more. 12 of 12 days is enough, 11 of 11 is not.
MOST_DAYS = 0.75
# Not every day: the whole range is below 9 of 10 days. 1 of 3 and 2 of 4 days are enough, 1 of 2
# is not. This limit is the higher one, so that from 88 clear days on there is always an answer.
NOT_EVERY_DAY = 0.9


class Near(NamedTuple):
    kind: str
    name: str
    distance_km: float  # only to the middle of the town if position is "town"
    position: str = "site"  # or "town", see sources.Source


class Around(NamedTuple):
    sites: tuple  # every Near inside the radius, nearest first, but the towns last
    radius_km: float


class SourceType(NamedTuple):
    type: str  # one of the values of TYPE_OF, SEVERAL or UNKNOWN
    sites: tuple  # every Near inside the radius, nearest first, but the towns last
    words: str  # to show to people


class Find(NamedTuple):
    id: str
    tonnes_per_hour: float | None  # the middle size, None if there is no size
    days_seen: int
    days_with_view: int  # days on which the satellite had a clear look


def _number(value, what):
    """A finite number. float() alone also takes True and "12".

    numpy says that a time span is a whole number, but 3 hours are not 3.
    """
    if isinstance(value, Real) and not isinstance(value, (bool, np.timedelta64)):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:  # a whole number too big for a float
            pass
    raise ValueError(f"{what} must be a normal number: {effect._show(value)}")


def _list(value, what):
    """None, or a generator that is used up, would look like "nothing there"."""
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{what} must be a list, not {type(value).__name__}")
    return value


def _radius(radius_km):
    radius_km = _number(radius_km, "radius")
    if radius_km <= 0:
        raise ValueError(f"radius must be above 0: {radius_km}")
    return radius_km


def _known(kind, name, position):
    if not isinstance(kind, str) or kind not in TYPE_OF:
        raise ValueError(f"unknown kind of site: {effect._show(kind)}")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} without a name: {effect._show(name)}")
    if not isinstance(position, str) or position not in ("site", "town"):
        raise ValueError(f"position of {name} is {effect._show(position)}, not site or town")
    return kind, name, position


def _sorted(near):
    return sorted(near, key=lambda n: (n.position == "town", n.distance_km, n.kind, n.name))


def _away(km, radius_km):
    """Whole km, because a point on the lists can be some km from the leaking part of a site."""
    if km < 1:
        return "less than 1 km away"
    return f"{min(round(km), int(radius_km))} km away"  # 11.6 km is not 12 km inside 11.6 km


class Known:
    """The known sites, checked once for all finds, because the check is slow.

    sites is sources.read_sources() + places.read_sites(). It must have sites of every
    type: with a list forgotten, a gas leak beside a landfill would look like a landfill.
    """

    def __init__(self, sites):
        checked = {}  # a site given twice counts once
        for site in _list(sites, "sites"):
            try:
                # The sites of places.py have no position: all are real places.
                kind, name, position = _known(site.kind, site.name,
                                              getattr(site, "position", "site"))
                at = places._position(_number(site.lat, "lat"), _number(site.lon, "lon"))
                if checked.setdefault((kind, name, *at), position) != position:
                    raise ValueError("given as a site and as a town")
            except (AttributeError, ValueError) as e:
                raise ValueError(f"wrong site {effect._show(site)}: {e}") from e
        missing = set(TYPE_OF.values()) - {TYPE_OF[kind] for kind, *_ in checked}
        if missing:
            raise ValueError(f"the list of known sites has no {' and no '.join(sorted(missing))}")
        self.kinds, self.names, lats, lons = zip(*checked)
        self.positions = tuple(checked.values())
        self.at = places._vectors(lats, lons)


def nearby(lat, lon, known, radius_km):
    """Every site of known, a Known, within radius_km of a point, for source_type().

    radius_km is how far away the gas can come from.
    """
    lat, lon = places._position(_number(lat, "lat"), _number(lon, "lon"))
    radius_km = _radius(radius_km)
    if not isinstance(known, Known):
        raise ValueError(f"known must be Known(sites), not {type(known).__name__}")
    km = places._km(known.at, places._vectors(lat, lon))
    near = (Near(known.kinds[i], known.names[i], float(km[i]), known.positions[i])
            for i in np.flatnonzero(km <= radius_km))
    return Around(tuple(_sorted(near)), radius_km)


def source_type(near):
    """What kind of leak it can be, from the result of nearby().

    Sites of more than one type are "several possible": the nearest one is not the answer.
    A site that is only known by its town counts too, but the words give it no distance.
    """
    if not isinstance(near, Around):
        raise ValueError(f"near must be what nearby() gives, not {type(near).__name__}")
    radius_km = _radius(near.radius_km)
    # All digits, and never 1e+06.
    radius = f"{np.format_float_positional(radius_km, trim='-')} km"
    checked = []
    for site in _list(near.sites, "near"):
        try:
            kind, name, distance, position = Near(*site)
        except (TypeError, ValueError):
            raise ValueError(f"not a kind, name and distance: {effect._show(site)}") from None
        kind, name, position = _known(kind, name, position)
        distance = _number(distance, f"distance of {name}")
        if distance < 0:
            raise ValueError(f"distance of {name} is below 0: {distance}")
        checked.append(Near(kind, name, distance, position))
    inside = _sorted(n for n in checked if n.distance_km <= radius_km)
    types = {}
    for n in inside:
        types.setdefault(TYPE_OF[n.kind], []).append(n)
    if not types:
        return SourceType(UNKNOWN, (),
                          f"{UNKNOWN}: no site on our lists within {radius}. {LEFT_OUT}")
    parts = []
    for what, sites in types.items():  # in the order of inside
        kinds = ", ".join(dict.fromkeys(n.kind for n in sites))
        label = what if kinds == what else f"{what} ({kinds})"
        real = [n for n in sites if n.position == "site"]
        towns = len(sites) - len(real)
        if real:
            more = f" and {len(real) - 1} more inside {radius}" if len(real) > 1 else ""
            more += f", and {towns} known only by town" if towns else ""
            parts.append(f"{label}: {real[0].name}, {_away(real[0].distance_km, radius_km)}{more}")
        else:
            more = f" and {towns - 1} more" if towns > 1 else ""
            parts.append(f"{label}: {sites[0].name}{more}, known only by town")
    parts = "; ".join(parts)
    town = any(n.position == "town" for n in inside)
    if len(types) == 1:
        return SourceType(what, tuple(inside),
                          f"{parts}. {TOWN if town else f'This is the {NOT_PROOF}.'} {LEFT_OUT}")
    if town:
        return SourceType(SEVERAL, tuple(inside), f"{SEVERAL}: {parts}. {TOWN} {LEFT_OUT}")
    return SourceType(SEVERAL, tuple(inside), f"{SEVERAL}, nearest first: {parts}. "
                                              f"For each type this is the {NOT_PROOF}. {LEFT_OUT}")


def size_class(low, middle, high):
    """The size in words, from a range in tonnes per hour. None if there is no size.

    The middle gives the class. Each other class the range touches is named as a maybe.
    """
    if low is None and middle is None and high is None:
        return None
    low, middle, high = (_number(size, "size") for size in (low, middle, high))
    if not (0 <= low <= middle <= high and middle > 0):
        raise ValueError(f"not a low, middle and high size: {low}, {middle}, {high}")

    def step(size):
        return 2 if size > ULTRA_EMITTER else 1 if size >= SUPER_EMITTER else 0

    maybe = [SIZES[i] for i in range(step(high), step(low) - 1, -1) if i != step(middle)]
    return SIZES[step(middle)] + (f", maybe {' or '.join(maybe)}" if maybe else "")


def _days(days_seen, days_with_view):
    for days in (days_seen, days_with_view):
        if not isinstance(days, Integral) or isinstance(days, (bool, np.timedelta64)):
            raise ValueError(f"days must be a whole number: {effect._show(days)}")
        _number(days, "days")
    days_seen, days_with_view = int(days_seen), int(days_with_view)
    if not 1 <= days_seen <= days_with_view:
        raise ValueError(f"a find needs 1 or more days seen, and no more than the clear days: "
                         f"seen on {effect._show(days_seen)} of {effect._show(days_with_view)}")
    return days_seen, days_with_view


def pattern(days_seen, days_with_view):
    """How often the leak was seen, from the days it was seen and the days with a clear look.

    It can't see the order of the days, so its words never say that the leak is still there.
    """
    seen, looked = _days(days_seen, days_with_view)
    share = effect._share(seen, looked)
    if share.low >= MOST_DAYS:
        return "seen on most clear days"
    if share.high >= NOT_EVERY_DAY:
        return "too few clear days to say"
    return "seen on one clear day" if seen == 1 else "seen on some clear days"


def tonnes_per_day(tonnes_per_hour, days_seen, days_with_view):
    """Middle size times the share of clear days seen, for 24 hours. None without a size."""
    seen, looked = _days(days_seen, days_with_view)
    if tonnes_per_hour is None:
        return None
    size = _number(tonnes_per_hour, "size")
    if size <= 0:
        raise ValueError(f"size must be above 0: {size}")
    # Rounded to a gram, so that equal finds are equal on every computer.
    return round(_number(size * 24 * seen / looked, "tonnes per day"), 6)


def fix_first(finds):
    """[(find, tonnes per day)], most methane first. Finds without a size go last, with None.

    Equal finds are in the order of their id, whatever the order of the input.
    """
    ranked, ids = [], set()
    for find in _list(finds, "finds"):
        try:
            find = Find(*find)
            if not isinstance(find.id, str) or not find.id.strip():
                raise ValueError("no id")
            if find.id in ids:
                raise ValueError("id is there twice")
            ranked.append((find, tonnes_per_day(*find[1:])))
        except (TypeError, ValueError) as e:
            raise ValueError(f"wrong find {effect._show(find)}: {e}") from e
        ids.add(find.id)
    return sorted(ranked, key=lambda r: (r[1] is None, -(r[1] or 0), r[0].id))
