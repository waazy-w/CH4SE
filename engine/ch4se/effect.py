"""What a leak does to the climate, and what it adds up to if nobody stops it.

The size of a leak in tonnes of methane per hour becomes tonnes of methane,
tonnes of CO2 that trap as much heat, and cars driven for a year. The heat is
compared with the IPCC's global warming potentials (GWP), once over 20 years
and once over 100 years: methane is strong, but most of it is gone after a few
decades.

Every amount is a low-to-high range. It covers the size of the leak and, in the
second set, the share of days. It does not cover how unsure the warming figures
are. Every effect with numbers says in its caution what they leave out.

The README shows a worked example.
"""

import math
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Context
from numbers import Integral, Rational, Real

from .size import CAUTION

# Tonnes of CO2 that trap as much heat as 1 tonne of methane: GWP-20 and
# GWP-100, each with its plus or minus. IPCC AR6 WG1, Table 7.15 (page 1017) AS
# CORRECTED in the errata, version 7 October 2025, page 3:
# https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Errata.pdf
# The plus or minus is a "5–95% confidence interval": Chapter 7 supplement, Table
# 7.SM.8, which the caption of Table 7.15 names for its uncertainty:
# https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Chapter07_SM.pdf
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

# No leak (tonnes per hour) and no count of days comes near this. The biggest
# leaks on record are some hundreds of tonnes per hour. Our own choice.
LIMIT = 1_000_000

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
    "going at this rate. One picture cannot show that.")
ONE_SET = f"The {KEEPS_LEAKING} Low to high covers only the size of the leak."
TWO_SETS = (
    f"In the first set, the {KEEPS_LEAKING} Its low to high covers only the "
    "size of the leak. "
    "The second set counts only the share of days with a clear view that "
    "showed the leak, so its hour and day are averages. A clear view means we "
    'judged the day "leaking" or "no leak seen". Days that are "unclear" or '
    "have no picture do not count, and leaving them out can push the share up "
    "or down. "
    "A day when we missed the leak counts as a day without it, and in our "
    "tests we missed many known leaks. So this set can be far too low, but "
    "also too high: its low is no real lower limit and its high is no real "
    "upper limit. "
    "Its low to high covers the size and the share. The share alone has a "
    "95 % range (Wilson interval), which is wide when there are few days and "
    "does not cover missed leaks, false alarms or days left out. Low goes "
    "with low and high with high, so this set's range is wide on purpose. "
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
    """What a leak of this size does. Both sets hold the Amounts for each name
    in HOURS.

    The fields with init=False cannot be passed in. They are worked out from
    the others, so the numbers always fit the kind of methane and the caution.
    """
    if_it_keeps_leaking: dict[str, Amounts] | None = field(init=False)
    if_only_on_the_share_of_days: dict[str, Amounts] | None = field(init=False)
    tonnes_per_hour: Range | None  # the size of the leak
    share_of_days: Range | None = None
    fossil: bool = field(kw_only=True)  # no default, so nobody forgets it
    why: str = ""        # why there is no effect
    size_note: str = ""  # came with the size, besides size.CAUTION
    caution: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.fossil, bool):
            raise ValueError(
                f"fossil must be True or False: {_show(self.fossil)}")
        size, share = self.tonnes_per_hour, self.share_of_days
        note = _clean(self.size_note)
        every_day = some_days = None
        caution = ""
        if size is None:
            if share is not None or note or not self.why:
                raise ValueError("without a size there must be a why, and no "
                                 "share_of_days or size_note")
        else:
            if self.why:
                raise ValueError("why is only for an effect without a size")
            _refuse_huge("tonnes_per_hour", size.high)
            every_day = _add_up(size, self.fossil)
            if share is not None:
                if share.high > 1:
                    raise ValueError("share_of_days must be at most 1: "
                                     f"{_show(share.high)}")
                some_days = _add_up(
                    size.times(share.low, share.middle, share.high),
                    self.fossil)
            caution = _caution(self.fossil, note, two_sets=share is not None)
        for name, value in (("if_it_keeps_leaking", every_day),
                            ("if_only_on_the_share_of_days", some_days),
                            ("size_note", note), ("caution", caution)):
            object.__setattr__(self, name, value)


def leak_effect(tonnes_low, tonnes_per_hour, tonnes_high, *, fossil,
                days_seen=None, days_with_view=None, size_note=None) -> Effect:
    """Effect of a leak of this size for an hour, a day, 30 days and a year.

    The sizes are tonnes of methane per hour, as in data/leaks.json. All three
    None means there is no size: then there is no effect either, and why says
    so with the size_note, if there is one. With a size, the size_note becomes
    part of the caution. size.CAUTION is taken out of it: it comes with every
    size anyway.

    fossil is True for oil, gas and coal mines and False for landfills, farms
    and wetlands. It has no default: the wrong kind gives wrong numbers.

    days_with_view is the number of days of the place with the status "leaking"
    or "no_leak_seen", and days_seen how many of them were "leaking". Count the
    day of the size too. Do not count "unclear" days: they are not settled,
    though on some of them the AI did see signs of a leak. Without a size both
    can be 0.
    """
    days = _days(days_seen, days_with_view)
    sizes = {"tonnes_low": tonnes_low, "tonnes_per_hour": tonnes_per_hour,
             "tonnes_high": tonnes_high}
    if all(size is None for size in sizes.values()):
        why, note = "there is no size, so no effect", _clean(size_note)
        return Effect(None, fossil=fossil,
                      why=f"{why}: {note}" if note else why)
    size = Range(*(_number(name, value) for name, value in sizes.items()))
    share = None
    if days is not None:
        if days[0] == 0:
            raise ValueError("days_seen is 0, but a leak with a size was seen "
                             "on at least one day")
        share = _share(*days)
    return Effect(size, share, fossil=fossil, size_note=size_note)


def to_dict(effect, rounded=False) -> dict:
    """The effect as a plain dict for JSON. Use rounded=True to show people."""
    def plain(pairs):
        values = dict(pairs)
        if rounded and values.keys() == {"low", "middle", "high"}:
            return asdict(round_for_people(Range(**values)))
        return values
    whole = asdict(effect, dict_factory=plain)
    del whole["tonnes_per_hour"]  # the same as methane_tonnes for an hour
    return whole


def round_for_people(amount: Range) -> Range:
    """Two significant digits, so 61,320 becomes 61,000 and 0.0123 is 0.012.

    Halves go up: 24.5 becomes 25. Rounding keeps the order of numbers, and no
    number above 0 becomes 0.
    """
    two_digits = Context(prec=2, rounding=ROUND_HALF_UP)
    # A computer holds 1.15 as 1.1499999999999999. 12 digits make it 1.15.
    return Range(*(float(two_digits.create_decimal(f"{number:.12g}"))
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


def _caution(fossil, note, two_sets):
    shown = f'The size came with this note: "{note}".' if note else ""
    parts = (CAUTION, shown, SIZE_RANGE, _kind(fossil), CAR,
             TWO_SETS if two_sets else ONE_SET)
    return " ".join(part for part in parts if part)


def _kind(fossil):
    (gwp20, error20), (gwp100, error100) = WARMING[fossil].values()
    return (f"The methane is counted as {KINDS[fossil]}. The IPCC gives 1 "
            f"tonne of it as {gwp20} plus or minus {error20} tonnes of CO2 "
            f"over 20 years and {gwp100} plus or minus {error100} over 100 "
            "years (its 5 to 95 % range). Low to high leaves this plus or "
            "minus out.")


def _clean(note):
    """The note on one line, without CAUTION: every size gets that anyway."""
    if not isinstance(note, str | None):
        raise ValueError(f"size_note must be text or None: {_show(note)}")
    note = " ".join((note or "").split())
    while CAUTION in note:
        note = " ".join(note.replace(CAUTION, " ").split())
    return note


def _days(seen, with_view):
    """Both numbers of days, or None when neither is given."""
    if seen is None and with_view is None:
        return None
    for name, value in ("days_seen", seen), ("days_with_view", with_view):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(
                f"{name} must be a whole number: {_show(value)}")
    seen, with_view = int(seen), int(with_view)
    if not 0 <= seen <= with_view:
        raise ValueError("days_seen must be from 0 to days_with_view: "
                         f"{_show(seen)}, {_show(with_view)}")
    _refuse_huge("days_seen", seen)
    _refuse_huge("days_with_view", with_view)
    return seen, with_view


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number: {_show(value)}")
    if not isinstance(value, Rational):  # a float cannot hold 10**400
        value = float(value)
    _refuse_huge(name, value)
    number = float(value) if value > 0 else 0.0
    if number > 0:
        return number
    raise ValueError(f"{name} must be above 0 and finite: {_show(value)}")


def _refuse_huge(name, value):
    if value > LIMIT:
        raise ValueError(f"{name} is far too large: {_show(value)}. It must "
                         f"be finite and at most {LIMIT:,}")


def _show(value):
    """The value as short text for a message."""
    try:
        text = repr(value)
    except ValueError:  # Python prints no whole number of over 4300 digits
        return "(far too long to show)"
    return text if len(text) <= 50 else f"{text[:50]}..."
