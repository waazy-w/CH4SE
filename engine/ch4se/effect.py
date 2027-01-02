"""What a leak does to the climate, and what it adds up to if nobody stops it.

The size of a leak in tonnes of methane per hour becomes tonnes of methane,
tonnes of CO2 that trap as much heat, and cars driven for a year. The heat is
compared with the IPCC's global warming potentials (GWP), once over 20 years
and once over 100 years: methane is strong, but most of it is gone after a few
decades.

Every amount is a low-to-high range. It covers the size of the leak and, in the
second set, the share of days. It does not cover how unsure the warming figures
are. Every effect says in its caution what its numbers leave out.

The README shows a worked example.
"""

import math
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real

from .size import CAUTION

# Tonnes of CO2 that trap as much heat as 1 tonne of methane: GWP-20 and
# GWP-100, each with its plus or minus. IPCC AR6 WG1, Table 7.15 (page 1017) AS
# CORRECTED in the errata, version 7 October 2025, page 3:
# https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Errata.pdf
# The chapter itself still prints the old numbers, 82.5 and 29.8 for fossil and
# 79.7 and 27.0 for non-fossil methane. The errata call that a calculation
# error.
# Which is which: IPCC AR6 WG1, Chapter 5 lists coal under "Fossil fuels" and
# landfills under "Agriculture and waste". It calls the first kind thermogenic
# and the second biogenic.
WARMING = {
    # "CH4-fossil": oil, gas and coal mines
    True: {"over_20_years": (77.4, 24.3), "over_100_years": (28.1, 10.4)},
    # "CH4-non fossil": landfills, farms and wetlands
    False: {"over_20_years": (74.7, 24.3), "over_100_years": (25.3, 10.4)},
}
# Metric tons of CO2 from the tailpipe of a car in a year. CO2 only, not CO2e.
# EPA, "What is the average annual carbon dioxide (CO2) emissions of a typical
# passenger vehicle?":
# https://www.epa.gov/greenvehicles/greenhouse-gas-emissions-typical-passenger-vehicle
# EPA counts cars, vans, pickups and SUVs as passenger vehicles:
# https://www.epa.gov/energy/greenhouse-gas-equivalencies-calculator-calculations-and-references
CAR_TONNES_PER_YEAR = 4.6

HOURS = {"hour": 1, "day": 24, "days_30": 30 * 24, "year": 365 * 24}

# 95 % of a bell curve lies within this many standard errors.
Z_95 = 1.959964

# size.py: one standard error to each side, "about 68 % if the errors are bell
# shaped".
SIZE_RANGE = (
    "The size range is only about 68 % (one standard error each way, if the "
    "errors follow a bell curve). So about 1 time in 3 the real size is "
    "outside it.")
KINDS = {True: "fossil (oil, gas, coal)",
         False: "non-fossil (landfills, farms, wetlands)"}
CAR = ("A car here is a typical US passenger car, van, pickup or SUV, with "
       f"{CAR_TONNES_PER_YEAR} tonnes of CO2 from its tailpipe in a year.")
KEEPS_LEAKING = (
    "numbers for a day, 30 days and a year are only true if the leak keeps "
    "going at this rate all that time. One picture cannot show that.")
ONE_SET = f"The {KEEPS_LEAKING} Low to high covers only the size of the leak."
TWO_SETS = (
    f"In the first set, the {KEEPS_LEAKING} Its low to high covers only the "
    "size of the leak. "
    "The second set counts only the share of days with a clear view that "
    "showed the leak, so its hour and day are averages. A clear view means we "
    'judged the day "leaking" or "no leak seen". Days that are "unclear" or '
    "have no picture do not count. "
    "A day when we missed the leak counts as a day without it, and in our "
    "tests we missed many known leaks. So this set can be far too low, and "
    "its high is no real upper limit. "
    "Its low to high covers the size and the share. The share alone has a "
    "95 % range (Wilson interval), which is wide when there are few days and "
    "does not cover missed leaks. Low goes with low and high with high, so "
    "this set's range is wide on purpose. "
    "It takes the clear days as a fair sample of all days, and a day with a "
    "leak as leaking all day at this rate.")


@dataclass(frozen=True)
class Range:
    low: float
    middle: float
    high: float

    def __post_init__(self):
        if not 0 < self.low <= self.middle <= self.high < math.inf:
            raise ValueError(
                "low, middle and high must be above 0, finite and in that "
                f"order: {_show(self.low)}, {_show(self.middle)}, "
                f"{_show(self.high)}")

    def times(self, low, middle, high):
        return Range(self.low * low, self.middle * middle, self.high * high)


@dataclass(frozen=True)
class Warming:
    co2_tonnes: Range       # CO2 that traps as much heat
    cars_for_a_year: Range  # cars that emit that CO2 in a year


@dataclass(frozen=True)
class Amounts:
    methane_tonnes: Range
    over_20_years: Warming
    over_100_years: Warming


@dataclass(frozen=True)
class Effect:
    """Both sets hold the Amounts for each name in HOURS."""
    if_it_keeps_leaking: dict[str, Amounts] | None
    if_only_on_the_share_of_days: dict[str, Amounts] | None = None
    share_of_days: Range | None = None
    fossil: bool = field(kw_only=True)  # no default, so nobody forgets it
    why: str = ""        # why there is no effect
    size_note: str = ""  # came with the size, besides size.CAUTION
    # Comes with every number. It cannot be passed in, so not left out either.
    caution: str = field(init=False)

    def __post_init__(self):
        cautions = []
        if self.if_it_keeps_leaking is not None:
            cautions.append(CAUTION)
            if self.size_note:
                cautions.append("The size came with this note: "
                                f'"{self.size_note}".')
            one_set = self.if_only_on_the_share_of_days is None
            cautions += [SIZE_RANGE, _kind(self.fossil), CAR,
                         ONE_SET if one_set else TWO_SETS]
        object.__setattr__(self, "caution", " ".join(cautions))


def leak_effect(tonnes_low, tonnes_per_hour, tonnes_high, *, fossil,
                days_seen=None, days_with_view=None, size_note=None) -> Effect:
    """Effect of a leak of this size for an hour, a day, 30 days and a year.

    The sizes are tonnes of methane per hour, as in data/leaks.json. All three
    None means there is no size: then there is no effect either, and why says
    so with the size_note, if there is one. With a size, a size_note other than
    size.CAUTION becomes part of the caution.

    fossil is True for oil, gas and coal mines and False for landfills, farms
    and wetlands. It has no default: the wrong kind gives wrong numbers.

    days_with_view is the number of days of the place with the status "leaking"
    or "no_leak_seen", and days_seen how many of them were "leaking". Do not
    count "unclear" days: they are no evidence either way. Count the day of the
    size too.
    """
    if not isinstance(fossil, bool):
        raise ValueError(f"fossil must be True or False: {_show(fossil)}")
    if not isinstance(size_note, str | None):
        raise ValueError(f"size_note must be text or None: {_show(size_note)}")
    note = (size_note or "").strip()
    days = _days(days_seen, days_with_view)
    sizes = {"tonnes_low": tonnes_low, "tonnes_per_hour": tonnes_per_hour,
             "tonnes_high": tonnes_high}
    if all(size is None for size in sizes.values()):
        why = "there is no size, so no effect"
        return Effect(None, fossil=fossil,
                      why=f"{why}: {note}" if note else why)
    note = " ".join(note.replace(CAUTION, " ").split())  # CAUTION comes anyway
    rate = Range(*(_number(name, size) for name, size in sizes.items()))
    if days is None:
        return Effect(_add_up(rate, fossil), fossil=fossil, size_note=note)
    if days[0] == 0:
        raise ValueError("days_seen is 0, but a leak with a size was seen on "
                         "at least one day")
    share = _share(*days)
    some_days = rate.times(share.low, share.middle, share.high)
    return Effect(_add_up(rate, fossil), _add_up(some_days, fossil), share,
                  fossil=fossil, size_note=note)


def to_dict(effect, rounded=False) -> dict:
    """The effect as a plain dict for JSON. Use rounded=True to show people."""
    def plain(pairs):
        values = dict(pairs)
        if rounded and values.keys() == {"low", "middle", "high"}:
            return asdict(round_for_people(Range(**values)))
        return values
    return asdict(effect, dict_factory=plain)


def round_for_people(amount: Range) -> Range:
    """Two significant digits, so 61,320 becomes 61,000 and 0.0123 is 0.012.

    Rounding keeps the order of numbers, and no number above 0 becomes 0.
    """
    return Range(*(float(f"{number:.2g}")
                   for number in (amount.low, amount.middle, amount.high)))


def _add_up(rate, fossil):
    """Amounts for each stretch of time at this rate (tonnes per hour)."""
    return {name: _amounts(rate.times(hours, hours, hours), fossil)
            for name, hours in HOURS.items()}


def _amounts(methane, fossil):
    warming = {}
    for years, (factor, _) in WARMING[fossil].items():
        co2 = methane.times(factor, factor, factor)
        cars = 1 / CAR_TONNES_PER_YEAR
        warming[years] = Warming(co2, co2.times(cars, cars, cars))
    return Amounts(methane, **warming)


def _share(seen, days):
    """Share of days with the leak: what we saw, and its 95 % Wilson interval.

    Formula: NIST handbook, section 7.2.4.1, here with top and bottom times n
    (https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). Unlike
    simpler methods it does not call 1 of 1 day a certain 100 %: its low is
    21 %.
    """
    centre = (seen + Z_95**2 / 2) / (days + Z_95**2)
    half = (Z_95 * math.sqrt(seen * (days - seen) / days + Z_95**2 / 4)
            / (days + Z_95**2))
    middle = seen / days
    # When every day showed it, the top is 1 but for the computer's rounding.
    high = 1.0 if seen == days else centre + half
    return Range(centre - half, middle, high)


def _kind(fossil):
    (gwp20, error20), (gwp100, error100) = WARMING[fossil].values()
    return (f"The methane is counted as {KINDS[fossil]}. The IPCC gives 1 "
            f"tonne of it as {gwp20} plus or minus {error20} tonnes of CO2 "
            f"over 20 years and {gwp100} plus or minus {error100} over 100 "
            "years (its 5 to 95 % range). Low to high leaves this plus or "
            "minus out.")


def _days(seen, with_view):
    """Both numbers of days as floats, or None when neither is given."""
    if seen is None and with_view is None:
        return None
    for name, value in ("days_seen", seen), ("days_with_view", with_view):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(
                f"{name} must be a whole number: {_show(value)}")
    if not 0 <= seen <= with_view or with_view == 0:
        raise ValueError("days_seen must be from 0 to days_with_view, and "
                         f"days_with_view at least 1: {_show(seen)}, "
                         f"{_show(with_view)}")
    return _float("days_seen", seen), _float("days_with_view", with_view)


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number: {_show(value)}")
    if value > 0:
        number = _float(name, value)
        if 0 < number < math.inf:
            return number
    raise ValueError(f"{name} must be above 0 and finite: {_show(value)}")


def _float(name, value):
    try:
        return float(value)
    except OverflowError:  # a whole number too long for a float
        raise ValueError(f"{name} is far too large") from None


def _show(value):
    """The value as short text for a message."""
    try:
        text = repr(value)
    except ValueError:  # Python prints no whole number of over 4300 digits
        return "(far too long to show)"
    return text if len(text) <= 50 else f"{text[:50]}..."
