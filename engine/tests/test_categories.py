import math

import numpy as np
import pytest

from ch4se import categories, effect, places, sources
from ch4se.categories import (Around, Find, Known, Near, fix_first, nearby, pattern, size_class,
                              source_type, tonnes_per_day)
from ch4se.places import Site
from ch4se.sources import Source

FLARE = Near("gas flare", "Flare F, Algeria", 2.0)
STATION = Near("compressor station", "Station S, Algeria", 3.0)
MINE = Near("coal mine", "Mine M", 4.0)
DUMP = Near("landfill", "Dump D", 5.0)
TOWN = Near("landfill", "Dump T", 0.2, "town")
TOWN_2 = Near("landfill", "Dump U", 7.0, "town")
ROUGH = Near("coal mine", "Mine R", 9.0, "approximate")
ROUGH_DUMP = ROUGH._replace(kind="landfill")
ROUGH_2 = Near("coal mine", "Mine S", 0.1, "approximate")
NOT_NEARER = ("no other site with a known place on our lists is nearer. This is not proof of who "
              "leaks.")
LEFT_OUT = ("Our lists have few or no wells, pipelines, refineries or terminals, and they miss "
            "other sites too. Of some landfills and coal mines they only know the town or a rough "
            "place, so one can be near without being named here.")
TOWN_WORDS = ("Where our lists only know the town, the distance is not known. This is not proof of "
              "who leaks.")
# A time span of numpy says that it is a whole number.
NOT_A_NUMBER = [float("nan"), float("inf"), float("-inf"), True, np.True_, "1", None, [1], 1j,
                np.timedelta64(3, "h"), np.timedelta64(1, "D"), np.timedelta64("NaT", "D"), 10**400]
NOT_TEXT = [None, True, 7, 10**5000, b"site", ["site"], ("site",), {"site": 1}, np.void(b"ab"),
            np.array("site"), np.array(["site", "town"])]
# Spaces, line breaks and signs that do not show. Python calls the last four printable. U+202E
# turns the text after it around.
NOT_SHOWN = ["\xa0", "\u3000", "\n", "\r\n", "\t", "\0", "\x1b", "\x85", "\xad", "\u200b", "\u2028",
             "\u202e", "\u2060", "\ufeff", "\ud800", "\u2800", "\u3164", "\u115f\u1160", "\uffa0"]
wrong_numbers = pytest.mark.parametrize("bad", NOT_A_NUMBER, ids=lambda bad: repr(bad)[:20])
not_text = pytest.mark.parametrize("bad", NOT_TEXT, ids=lambda bad: effect._show(bad)[:20])


def sites_at(*positions, kind="landfill"):
    """Sites at these positions, and one of every type on the south coast of Greenland."""
    return [Source(i, kind, f"Site {i}", "XXX", lat, lon)
            for i, (lat, lon) in enumerate(positions, 1)] + [
        Source(901, "coal mine", "Far mine", "GRL", 60.0, -45.0),
        Source(902, "landfill", "Far dump", "GRL", 60.0, -45.0),
        Site(903, "gas flare", "Far flare, Greenland", 60.0, -45.0)]


# What stands near

def test_nearby_keeps_to_the_radius_nearest_first():
    # On the equator 0.1 degree is 6371 km * pi / 1800 = 11.119 km.
    known = Known(sites_at((0, 0.1), (0, 0.05), (0, -0.2)))
    assert nearby(0, 0, known, 12) == ((Near("landfill", "Site 2", 5.560),
                                        Near("landfill", "Site 1", 11.119)), 12)
    assert [n.name for n in nearby(0, 0, known, 11.119).sites] == ["Site 2", "Site 1"]
    assert [n.name for n in nearby(0, 0, known, 11.118).sites] == ["Site 2"]
    assert nearby(0, 0, known, 5) == ((), 5)


def test_nearby_mixes_both_lists():
    found = nearby(60, -45, Known(sites_at()), 1).sites
    assert found == (Near("coal mine", "Far mine", 0), Near("gas flare", "Far flare, Greenland", 0),
                     Near("landfill", "Far dump", 0))


@pytest.mark.parametrize("point, site, km", [
    ((0, 179.95), (0, -179.95), 11.119),  # 0.1 degree over the 180 degree line
    ((0, -180), (0, 180), 0),
    ((60, 179.9), (60, -179.9), 11.119),  # 0.2 degrees, half as long at 60 north
    ((89.95, 0), (89.95, 180), 11.119),  # 0.1 degree over the pole
    ((-89.95, -90), (-89.95, 90), 11.119),
    ((90, 0), (90, 123), 0),
])
def test_nearby_over_the_180_line_and_the_poles(point, site, km):
    [found] = nearby(*point, Known(sites_at(site)), 12).sites
    assert found.name == "Site 1" and found.distance_km == pytest.approx(km, abs=0.0011)


def test_order_and_repeats_of_the_sites_do_not_matter():
    sites = sites_at((0, 0.1), (0, -0.1), (0.1, 0))  # all 11.119 km away
    found = nearby(0, 0, Known(sites), 12)
    assert [n.name for n in found.sites] == ["Site 1", "Site 2", "Site 3"]
    assert nearby(0, 0, Known(sites[::-1] + sites), 12) == found


def test_known_reads_the_list_only_once():
    sites = sites_at((0, 0.1))
    known = Known(sites)
    sites.clear()
    assert [n.name for n in nearby(0, 0, known, 12).sites] == ["Site 1"]


def test_two_sites_with_one_name_and_distance_both_count():
    flares = [Site(i, "gas flare", "Unnamed gas flare, Algeria", 0.0, lon)
              for i, lon in enumerate((0.1, -0.1))]
    near = nearby(0, 0, Known([*sites_at(), *flares]), 12)
    assert near.sites == (Near("gas flare", "Unnamed gas flare, Algeria", 11.119),) * 2
    assert "11 km away and 1 more inside 12 km." in source_type(near).words


@pytest.mark.parametrize("gone", ["coal mine", "landfill", "gas flare"])
def test_a_forgotten_list_is_an_error(gone):
    what = {"gas flare": "oil and gas"}.get(gone, gone)
    with pytest.raises(ValueError, match=f"known sites has no {what}$"):
        Known([s for s in sites_at() if s.kind != gone])
    with pytest.raises(ValueError, match="no coal mine and no landfill and no oil and gas"):
        Known([])


@wrong_numbers
def test_nearby_refuses_a_wrong_number(bad):
    known = Known(sites_at())
    for args in ((bad, 0, known, 12), (0, bad, known, 12), (0, 0, known, bad)):
        with pytest.raises(ValueError, match="must be a normal number"):
            nearby(*args)
    for at in ((bad, 0), (0, bad)):
        with pytest.raises(ValueError, match="wrong site.*must be a normal number"):
            Known(sites_at(at))


@pytest.mark.parametrize("lat, lon", [(90.1, 0), (-91, 0), (0, 180.1), (0, -181)])
def test_nearby_refuses_a_position_out_of_range(lat, lon):
    with pytest.raises(ValueError, match="out of range"):
        nearby(lat, lon, Known(sites_at()), 12)
    with pytest.raises(ValueError, match="wrong site.*out of range"):
        Known(sites_at((lat, lon)))


@pytest.mark.parametrize("radius", [0, -12])
def test_nearby_refuses_a_radius_of_nothing(radius):
    with pytest.raises(ValueError, match="radius must be above 0"):
        nearby(0, 0, Known(sites_at()), radius)


def test_nearby_takes_only_a_checked_list():
    for known in (None, [], sites_at()):
        with pytest.raises(ValueError, match=r"known must be Known\(sites\), not"):
            nearby(0, 0, known, 12)


@pytest.mark.parametrize("site", [None, {"kind": "landfill"},
                                  Source(1, "volcano", "V", "ITA", 0, 0),
                                  Source(1, "landfill", "", "ITA", 0, 0),
                                  Source(1, ["landfill"], "V", "ITA", 0, 0)])
def test_known_refuses_a_wrong_site(site):
    with pytest.raises(ValueError, match="wrong site"):
        Known([*sites_at(), site])


@not_text
def test_kind_name_and_position_are_text(bad):
    for what, error in (("kind", "unknown kind of site"), ("name", "landfill without a name"),
                        ("position", "position of Site 9 is .*, not ")):
        site = Source(9, "landfill", "Site 9", "BRA", 0, 0)._replace(**{what: bad})
        with pytest.raises(ValueError, match=f"wrong site .*{error}"):
            Known([*sites_at(), site])
        near = Near("landfill", "Site 9", 1)._replace(**{what: bad})
        with pytest.raises(ValueError, match=error):
            source_type(Around([near], 12))


not_shown = pytest.mark.parametrize("sign", NOT_SHOWN, ids=ascii)


@not_shown
def test_names_are_on_one_line_and_show_all_their_signs(sign):
    name = f"{sign}Dump{sign}{sign} D{sign}"
    known = Known([*sites_at(), Source(1, "landfill", name, "BRA", 0, 0),
                   Source(2, "landfill", "Dump D", "BRA", 0, 0)])  # looks the same: counts once
    near = nearby(0, 0, known, 12)
    assert near.sites == (Near("landfill", "Dump D", 0),)
    found = source_type(Around([Near("landfill", name, 0)], 12))
    assert found == source_type(near)
    assert found.words.startswith("landfill: Dump D, less than 1 km away. ")


@not_shown
def test_a_name_that_shows_nothing_is_no_name(sign):
    for name in (sign, f" {sign} {sign}"):
        with pytest.raises(ValueError, match="wrong site.*landfill without a name"):
            Known([*sites_at(), Source(1, "landfill", name, "BRA", 0, 0)])
        with pytest.raises(ValueError, match="landfill without a name"):
            source_type(Around([Near("landfill", name, 1)], 12))


def test_no_name_of_the_saved_list_changes():
    saved = sources.read_sources()
    flare = Site(1, "gas flare", "Far flare, Greenland", 60.0, -45.0)
    assert {s.name for s in saved} | {flare.name} == set(Known([*saved, flare]).names)


@pytest.mark.parametrize("one, other", [
    ((10, 180), (10, -180)), ((0.0, 180), (-0.0, -180)), ((90, 0), (90, 123)),
    ((90, 180), (90, -180)), ((-90, -45), (-90, 45.5))])
def test_one_point_written_in_two_ways_is_one_site(one, other):
    here = [Source(9, "landfill", "Site 9", "XXX", *at) for at in (one, other)]
    for order in (here, here[::-1]):
        known = Known([*sites_at(), *order])
        for at in (one, other):
            assert nearby(*at, known, 1).sites == (Near("landfill", "Site 9", 0),)
        with pytest.raises(ValueError, match="given with two kinds of position: site and town"):
            Known([*sites_at(), order[0], order[1]._replace(position="town")])


@pytest.mark.parametrize("one, other", [
    ((89.999, 0), (89.999, 180)), ((90, 0), (-90, 0)), ((10, 179.999), (10, -179.999)),
    ((10, 180), (-10, 180)), ((10, 0), (10, -180))])
def test_two_points_are_two_sites(one, other):
    here = [Source(9, "landfill", "Site 9", "XXX", *at) for at in (one, other)]
    assert len(Known([*sites_at(), *here]).names) == 3 + 2


@pytest.mark.parametrize("empty", [None, {}, "", iter([])])
def test_only_a_list_can_be_empty(empty):
    with pytest.raises(ValueError, match="sites must be a list"):
        Known(empty)
    with pytest.raises(ValueError, match="near must be a list"):
        source_type(Around(empty, 12))
    with pytest.raises(ValueError, match=r"near must be what nearby\(\) gives"):
        source_type(empty)
    with pytest.raises(ValueError, match="finds must be a list"):
        fix_first(empty)


def test_nearby_in_the_saved_list():
    # Bhalaswa is at 28.7404, 77.1574: 0.0004 degrees north is 0.044 km, and 0.0026 degrees
    # west is 0.0026 * 111.195 * cos(28.74) = 0.253 km. Together 0.257 km.
    flare = Site(1, "gas flare", "Far flare, Greenland", 60.0, -45.0)
    first = nearby(28.74, 77.16, Known([*sources.read_sources(), flare]), 12).sites[0]
    assert first == ("landfill", "Bhalaswa", pytest.approx(0.257, abs=0.002), "site")


# Source type

@pytest.mark.parametrize("near, type_, words", [
    ([MINE], "coal mine", "coal mine: Mine M, 4 km away."),
    ([DUMP], "landfill", "landfill: Dump D, 5 km away."),
    ([FLARE], "oil and gas", "oil and gas (gas flare): Flare F, Algeria, 2 km away."),
    ([STATION, FLARE], "oil and gas", "oil and gas (gas flare, compressor station): "
     "Flare F, Algeria, 2 km away and 1 more inside 12 km."),
    ([Near("processing plant", "P, Iran", 0)], "oil and gas",
     "oil and gas (processing plant): P, Iran, less than 1 km away."),
])
def test_one_type(near, type_, words):
    assert source_type(Around(near, 12)) == (
        type_, tuple(sorted(near, key=lambda n: n.distance_km)),
        f"{words} N{NOT_NEARER[1:]} {LEFT_OUT}")


def test_several_types_name_them_all_and_pick_none():
    found = source_type(Around([DUMP, STATION, MINE, FLARE], 12))
    assert found.type == "several possible"
    assert found.sites == (FLARE, STATION, MINE, DUMP)
    assert found.words == (
        "several possible, nearest first: oil and gas (gas flare, compressor station): "
        "Flare F, Algeria, 2 km away and 1 more inside 12 km; coal mine: Mine M, 4 km away; "
        "landfill: Dump D, 5 km away. "
        f"For each type {NOT_NEARER} {LEFT_OUT}")


GAS = ("oil and gas (gas flare, compressor station): Flare F, Algeria, 2 km away and 1 more "
       "inside 12 km")


@pytest.mark.parametrize("near, sites, words", [
    # Only towns
    ([TOWN], [TOWN], "landfill: Dump T, known only by town"),
    ([TOWN_2, TOWN], [TOWN, TOWN_2], "landfill: Dump T and 1 more, known only by town"),
    ([TOWN_2, TOWN, TOWN], [TOWN, TOWN, TOWN_2], "landfill: Dump T and 2 more, known only by town"),
    # The real place comes first, also if the town is nearer
    ([TOWN, DUMP], [DUMP, TOWN], "landfill: Dump D, 5 km away, and 1 known only by town"),
    ([TOWN, TOWN_2, DUMP, DUMP], [DUMP, DUMP, TOWN, TOWN_2],
     "landfill: Dump D, 5 km away and 1 more inside 12 km, and 2 known only by town"),
    # Several types
    ([TOWN, MINE], [MINE, TOWN],
     "several possible: coal mine: Mine M, 4 km away; landfill: Dump T, known only by town"),
    ([TOWN, DUMP, MINE], [MINE, DUMP, TOWN], "several possible: coal mine: Mine M, 4 km away; "
     "landfill: Dump D, 5 km away, and 1 known only by town"),
    ([TOWN, TOWN_2, MINE, STATION, FLARE], [FLARE, STATION, MINE, TOWN, TOWN_2],
     f"several possible: {GAS}; coal mine: Mine M, 4 km away; "
     "landfill: Dump T and 1 more, known only by town"),
    ([TOWN, MINE._replace(position="town")], [TOWN, MINE._replace(position="town")],
     "several possible: landfill: Dump T, known only by town; "
     "coal mine: Mine M, known only by town"),
])
def test_a_site_known_only_by_its_town_has_no_distance(near, sites, words):
    found = source_type(Around(near, 12))
    assert found.sites == tuple(sites)
    assert found.type == words.split(":")[0]
    assert found.words == f"{words}. {TOWN_WORDS} {LEFT_OUT}"
    assert "nearest" not in found.words


ROUGH_WORDS = TOWN_WORDS.replace("the town", "a rough place")
BOTH_WORDS = TOWN_WORDS.replace("the town", "the town or a rough place")


@pytest.mark.parametrize("near, sites, words, last", [
    # By name, because the distance to a point that can be wrong says nothing
    ([ROUGH], [ROUGH], "coal mine: Mine R, known only by a rough place", ROUGH_WORDS),
    ([ROUGH_2, ROUGH], [ROUGH, ROUGH_2],
     "coal mine: Mine R and 1 more, known only by a rough place", ROUGH_WORDS),
    # After the real places and the towns, also if its point is nearer
    ([ROUGH_2, MINE], [MINE, ROUGH_2],
     "coal mine: Mine M, 4 km away, and 1 known only by a rough place", ROUGH_WORDS),
    ([ROUGH_2, ROUGH, MINE, MINE], [MINE, MINE, ROUGH, ROUGH_2],
     "coal mine: Mine M, 4 km away and 1 more inside 12 km, and 2 known only by a rough place",
     ROUGH_WORDS),
    ([ROUGH_2, DUMP], [DUMP, ROUGH_2], "several possible: landfill: Dump D, 5 km away; "
     "coal mine: Mine S, known only by a rough place", ROUGH_WORDS),
    ([ROUGH_2, TOWN_2], [TOWN_2, ROUGH_2], "several possible: landfill: Dump U, known "
     "only by town; coal mine: Mine S, known only by a rough place", BOTH_WORDS),
    ([ROUGH_DUMP, TOWN_2, TOWN], [TOWN, TOWN_2, ROUGH_DUMP],
     "landfill: Dump T and 1 more, known only by town, and 1 known only by a rough place",
     BOTH_WORDS),
    ([ROUGH_DUMP, TOWN, DUMP], [DUMP, TOWN, ROUGH_DUMP],
     "landfill: Dump D, 5 km away, and 1 known only by town, and 1 known only by a rough place",
     BOTH_WORDS),
])
def test_a_site_with_a_rough_place_has_no_distance_and_comes_last(near, sites, words, last):
    found = source_type(Around(near, 12))
    assert found.sites == tuple(sites)
    assert found.type == words.split(":")[0]
    assert found.words == f"{words}. {last} {LEFT_OUT}"


def test_the_hidden_distance_of_a_rough_place_changes_no_word():
    for near in ([ROUGH, ROUGH_2], [ROUGH, ROUGH_2, MINE, TOWN]):
        found = source_type(Around(near, 12))
        for a, b in ((0, 12), (12, 0), (3, 3)):
            moved = [n._replace(distance_km={"Mine R": a, "Mine S": b}.get(n.name, n.distance_km))
                     for n in near]
            other = source_type(Around(moved, 12))
            assert other.words == found.words
            assert [n.name for n in other.sites] == [n.name for n in found.sites]


def test_rough_places_with_one_name_do_not_depend_on_the_order_of_the_input():
    twins = [ROUGH, ROUGH._replace(distance_km=1.0)]
    assert source_type(Around(twins, 12)) == source_type(Around(twins[::-1], 12))


def test_two_sites_at_one_distance_are_not_the_nearest():
    twins = [DUMP, DUMP._replace(name="Dump E")]
    for near in (twins, twins[::-1], [*twins, MINE]):
        words = source_type(Around(near, 12)).words
        assert "landfill: Dump D, 5 km away and 1 more inside 12 km" in words
        assert "the nearest" not in words and NOT_NEARER in words.replace("No other", "no other")


@pytest.mark.parametrize("far", [TOWN, ROUGH_DUMP])
def test_a_town_or_rough_place_outside_the_radius_can_still_be_near(far):
    # Its point is 12.1 km away, but the landfill itself can be inside the 12 km.
    far = far._replace(distance_km=12.1)
    for near, type_ in (([far, DUMP], "landfill"), ([far], "unknown"), ([far, TOWN], "landfill"),
                        ([far, DUMP, MINE], "several possible")):
        found = source_type(Around(near, 12))
        assert found == source_type(Around(near[1:], 12)) and found.type == type_
        assert found.words.endswith("Of some landfills and coal mines they only know the town or "
                                    "a rough place, so one can be near without being named here.")
        assert "no site on our lists" not in found.words


def test_only_landfills_and_coal_mines_lack_a_known_place():
    # The words say so in every answer.
    saved = {(s.position, s.kind) for s in sources.read_sources()}
    assert {position for position, _ in saved} == {"site", "town", "approximate"}
    assert {kind for position, kind in saved if position != "site"} == {"landfill", "coal mine"}
    assert "position" not in Site._fields


def test_nearby_keeps_what_the_position_is():
    here = [Source(i, "landfill", f"Site {i}", "BRA", 0, lon, position)
            for i, lon, position in ((1, 0, "town"), (2, 0.1, "site"), (3, 0.05, "town"),
                                     (5, 0, "approximate"), (4, 0.05, "approximate"))]
    known = Known([*sites_at(), *here, *here])
    near = nearby(0, 0, known, 12)
    assert near.sites == (Near("landfill", "Site 2", 11.119, "site"),
                          Near("landfill", "Site 1", 0, "town"),
                          Near("landfill", "Site 3", 5.560, "town"),
                          Near("landfill", "Site 4", 5.560, "approximate"),
                          Near("landfill", "Site 5", 0, "approximate"))
    assert source_type(near).words.startswith(
        "landfill: Site 2, 11 km away, and 2 known only by town, "
        "and 2 known only by a rough place. ")
    # A site of places.py does not say what its position is: it is the real place.
    assert {n.name: n.position for n in nearby(60, -45, known, 1).sites} == dict.fromkeys(
        ("Far mine", "Far dump", "Far flare, Greenland"), "site")


@pytest.mark.parametrize("bad", ["", "city", "Town", "approximate ", "rough", None, True, ["town"]])
def test_a_wrong_position_is_an_error(bad):
    error = "position of Site 9 is .*, not site, town or approximate"
    with pytest.raises(ValueError, match=f"wrong site.*{error}"):
        Known([*sites_at(), Source(9, "landfill", "Site 9", "BRA", 0, 0, bad)])
    with pytest.raises(ValueError, match=error):
        source_type(Around([Near("landfill", "Site 9", 50, bad)], 12))  # even far away


def test_one_site_with_two_kinds_of_position_is_an_error():
    sites = [Source(9, "landfill", "Site 9", "BRA", 0, 0, position)
             for position in ("site", "town", "approximate")]
    for first in sites:
        for second in sites:
            if first == second:
                Known([*sites_at(), first, second])
                continue
            with pytest.raises(ValueError, match="wrong site.*given with two kinds of position: "
                                                 f"{first.position} and {second.position}"):
                Known([*sites_at(), first, second])


def test_a_rough_coal_mine_in_the_saved_list():
    saved = sources.read_sources()
    mine = next(s for s in saved if s.position == "approximate")
    flare = Site(1, "gas flare", "Far flare, Greenland", 60.0, -45.0)
    near = nearby(mine.lat, mine.lon, Known([*saved, flare]), 1)
    assert Near(mine.kind, mine.name, 0, "approximate") in near.sites
    assert "known only by a rough place" in source_type(near).words


def test_a_landfill_of_brazil_in_the_saved_list():
    # Only town centres stand here. Bhalaswa above is a real place.
    flare = Site(1, "gas flare", "Far flare, Greenland", 60.0, -45.0)
    near = nearby(-7.7792, -39.9382, Known([*sources.read_sources(), flare]), 12)
    assert len(near.sites) > 1 and {n.position for n in near.sites} == {"town"}
    words = source_type(near).words
    assert words.startswith("landfill: ") and "km away" not in words and TOWN_WORDS in words


@pytest.mark.parametrize("km, radius, words", [
    (0, 12, "less than 1 km"), (0.257, 12, "less than 1 km"), (0.96, 12, "less than 1 km"),
    (0.999, 12, "less than 1 km"), (0.4, 0.5, "less than 1 km"), (1, 1, "1 km"), (1.4, 12, "1 km"),
    (1.6, 12, "2 km"), (11.4, 12, "11 km"), (11.6, 12, "12 km"), (12, 12, "12 km"),
    (1234567.8, 2e6, "1234568 km"),
    (11.6, 11.7, "11 km"), (1.9, 1.95, "1 km"),  # never more than the radius
])
def test_distances_are_whole_km(km, radius, words):
    found = source_type(Around([DUMP._replace(distance_km=km)], radius))
    assert found.words.startswith(f"landfill: Dump D, {words} away. No other site ")
    assert found.sites[0].distance_km == km  # the exact number stays there


def test_a_very_near_site_does_not_win():
    near = Around([MINE._replace(distance_km=0), DUMP._replace(distance_km=12)], 12)
    assert source_type(near).type == "several possible"


@pytest.mark.parametrize("radius, type_", [(3.9, "unknown"), (4, "coal mine"), (4.9, "coal mine"),
                                           (5, "several possible")])
def test_the_radius_counts_itself_in(radius, type_):
    found = source_type(Around([MINE, DUMP], radius))
    assert found.type == type_ and all(n.distance_km <= radius for n in found.sites)


@pytest.mark.parametrize("near", [[], [MINE._replace(distance_km=12.1)]])
def test_nothing_near_is_unknown(near):
    assert source_type(Around(near, 12)) == (
        "unknown", (), f"unknown: our lists show no site within 12 km. {LEFT_OUT}")


@pytest.mark.parametrize("radius, shown", [
    (0.5, "0.5"), (1, "1"), (12.5, "12.5"), (11.99999, "11.99999"), (1234567, "1234567"),
    (1e-7, "0.0000001"), (1e30, "1" + "0" * 30)])
def test_the_words_give_the_radius_with_all_its_digits(radius, shown):
    sites = [DUMP._replace(distance_km=0)] * 2
    assert f"no site within {shown} km. " in source_type(Around((), radius)).words
    assert f"and 1 more inside {shown} km. " in source_type(Around(sites, radius)).words


def test_the_radius_of_nearby_is_the_one_in_the_words():
    known = Known(sites_at((0, 0.1)))  # 11.119 km away
    assert "our lists show no site within 1.5 km." in source_type(nearby(0, 0, known, 1.5)).words
    assert source_type(nearby(0, 0, known, 50)).type == "landfill"


def test_the_kinds_the_words_call_missing_are_not_on_the_lists():
    for word in ("well", "pipeline", "refiner", "terminal"):
        assert word in LEFT_OUT
        assert not any(word in text.lower() for kind in places.KINDS.items() for text in kind)


@wrong_numbers
def test_source_type_refuses_a_wrong_number(bad):
    with pytest.raises(ValueError, match="distance of Mine M must be a normal number"):
        source_type(Around([MINE._replace(distance_km=bad)], 12))
    with pytest.raises(ValueError, match="radius must be a normal number"):
        source_type(Around([MINE], bad))


@pytest.mark.parametrize("near, radius, error", [
    ([MINE, DUMP._replace(distance_km=-0.1)], 12, "distance of Dump D is below 0"),
    ([MINE], 0, "radius must be above 0"),
    ([MINE], -12, "radius must be above 0"),
    ([MINE, ("volcano", "Etna", 50)], 12, "unknown kind of site: 'volcano'"),  # even far away
    ([("oil and gas", "F", 1)], 12, "unknown kind"),  # a type is not a kind
    ([("Landfill", "D", 1)], 12, "unknown kind"),
    ([(None, "D", 1)], 12, "unknown kind"),
    ([("landfill", " ", 1)], 12, "landfill without a name"),
    ([("landfill", None, 1)], 12, "landfill without a name"),
    ([("landfill", 1)], 12, "not a kind, name and distance"),
    ([7], 12, "not a kind, name and distance"),
])
def test_source_type_refuses_damage(near, radius, error):
    with pytest.raises(ValueError, match=error):
        source_type(Around(near, radius))


def test_every_kind_has_a_type():
    assert categories.TYPE_OF == {
        "compressor station": "oil and gas", "processing plant": "oil and gas",
        "gas flare": "oil and gas", "coal mine": "coal mine", "landfill": "landfill"}
    assert set(categories.TYPE_OF) == {*places.KINDS.values(), *sources.KINDS}


# Size class. Super-emitter is 0.1 t/h or more, ultra-emitter is above 25 t/h.

BELOW = "below 0.1 t/h"
SUPER = "super-emitter size (0.1 t/h or more)"
ULTRA = "ultra-emitter size (above 25 t/h)"


@pytest.mark.parametrize("low, middle, high, words", [
    (0.01, 0.05, 0.09, BELOW),
    (0.099, 0.0995, 0.0999, BELOW),
    (0.1, 0.1, 0.1, SUPER),
    (0.1, 3, 25, SUPER),
    (25.1, 30, 300, ULTRA),
    (0.01, 0.05, 0.1, f"{BELOW}, maybe {SUPER}"),
    (0.09, 0.1, 25, f"{SUPER}, maybe {BELOW}"),
    (0, 1, 2, f"{SUPER}, maybe {BELOW}"),
    (10, 20, 25.1, f"{SUPER}, maybe {ULTRA}"),
    (25, 25.1, 30, f"{ULTRA}, maybe {SUPER}"),
    (0.05, 1, 30, f"{SUPER}, maybe {ULTRA} or {BELOW}"),
    (0.05, 30, 90, f"{ULTRA}, maybe {SUPER} or {BELOW}"),
    (0.01, 0.05, 30, f"{BELOW}, maybe {ULTRA} or {SUPER}"),
    (math.nextafter(0.1, 0),) * 3 + (BELOW,),
    (25, 25, 25, SUPER),
    (math.nextafter(25, 26),) * 3 + (ULTRA,),
    (1, 2, 3, SUPER),
    (np.float32(1), np.int64(2), np.float64(3), SUPER),
])
def test_size_class(low, middle, high, words):
    assert size_class(low, middle, high) == words


def test_no_size_has_no_class():
    assert size_class(None, None, None) is None


@pytest.mark.parametrize("at", [0, 1, 2])
@wrong_numbers
def test_size_class_refuses_a_wrong_number(at, bad):
    sizes = [1, 2, 3]
    sizes[at] = bad
    with pytest.raises(ValueError, match="size must be a normal number"):
        size_class(*sizes)


@pytest.mark.parametrize("sizes", [(3, 2, 4), (1, 5, 4), (4, 4, 3), (-1, 2, 3), (0, 0, 0),
                                   (0, 0, 1), (-3, -2, -1)])
def test_size_class_refuses_a_range_that_is_none(sizes):
    with pytest.raises(ValueError, match="not a low, middle and high size"):
        size_class(*sizes)


# Pattern

@pytest.mark.parametrize("seen, looked, lower, upper", [
    # By hand, with z = 1.96, so z * z = 3.8416. The code has more digits: 1.959964.
    # All days seen: n / (n + 3.8416) to 1.
    (12, 12, 0.7575, 1),
    (11, 11, 0.7412, 1),
    # 1 of 3: (0.33333 + 0.64027 -+ 1.96 * sqrt(0.074074 + 0.106711)) / 2.28053
    (1, 3, 0.0615, 0.7923),
    # 2 of 4: (0.5 + 0.4802 -+ 1.96 * sqrt(0.0625 + 0.060025)) / 1.9604
    (2, 4, 0.1500, 0.8500),
    # The example everyone uses, 10 of 100: 0.0552 to 0.1744
    (10, 100, 0.0552, 0.1744),
])
def test_share(seen, looked, lower, upper):
    share = effect._share(seen, looked)
    assert (share.low, share.high) == pytest.approx((lower, upper), abs=0.0001)


@pytest.mark.parametrize("seen, looked, words", [
    (1, 1, "too few clear days to say"),
    (1, 2, "too few clear days to say"),
    (1, 3, "seen on one clear day"),
    (1, 500, "seen on one clear day"),
    (2, 2, "too few clear days to say"),
    (2, 3, "too few clear days to say"),
    (2, 4, "seen on some clear days"),
    (2, 500, "seen on some clear days"),
    (11, 11, "too few clear days to say"),
    (12, 12, "seen on most clear days"),
    (80, 100, "seen on some clear days"),
    (85, 100, "seen on most clear days"),
    (500, 500, "seen on most clear days"),
    (np.int64(2), np.int32(4), "seen on some clear days"),
])
def test_pattern(seen, looked, words):
    assert pattern(seen, looked) == words


def test_pattern_with_many_clear_days_always_has_an_answer():
    unsure = [looked for looked in range(1, 300) for seen in range(1, looked + 1)
              if pattern(seen, looked) == "too few clear days to say"]
    assert max(unsure) == 87


def test_more_days_seen_never_looks_rarer():
    rank = ["seen on one clear day", "seen on some clear days", "too few clear days to say",
            "seen on most clear days"]
    for looked in (3, 20, 87, 200):
        ranks = [rank.index(pattern(seen, looked)) for seen in range(1, looked + 1)]
        assert ranks == sorted(ranks)


WRONG_DAYS = [
    (5, 4, "seen on 5 of 4"),
    (0, 4, "seen on 0 of 4"),  # not seen is not a find
    (0, 0, "seen on 0 of 0"),
    (-1, 4, "seen on -1 of 4"),
    *[(bad, 4, "whole number") for bad in NOT_A_NUMBER[:-1]],
    *[(1, bad, "whole number") for bad in NOT_A_NUMBER[:-1]],
    pytest.param(10**400, 10**400, "days must be a normal number", id="huge"),
    (2.0, 4, "whole number"),
    (1.5, 4, "whole number"),
]


@pytest.mark.parametrize("seen, looked, error", WRONG_DAYS)
def test_wrong_days_are_an_error(seen, looked, error):
    with pytest.raises(ValueError, match=error):
        pattern(seen, looked)
    for size in (2.0, None):
        with pytest.raises(ValueError, match=error):
            tonnes_per_day(size, seen, looked)


@pytest.mark.parametrize("job, error", [
    (lambda n: nearby(n, 0, Known(sites_at()), 12), "lat must be a normal number: SHOWN"),
    (lambda n: Known([*sites_at(), Source(n, "landfill", "S", "BRA", n, 0)]),
     "wrong site SHOWN: lat must be a normal number: SHOWN"),
    (lambda n: source_type(Around([(n,)], 12)), "not a kind, name and distance: SHOWN"),
    (lambda n: size_class(1, n, 3), "size must be a normal number: SHOWN"),
    (lambda n: pattern(1, n), "days must be a normal number: SHOWN"),
    (lambda n: pattern(1, [n]), "days must be a whole number: SHOWN"),
    (lambda n: fix_first([Find("a", n, 1, 1)]),
     "wrong find .*: size must be a normal number: SHOWN"),
])
def test_a_number_too_long_to_print_still_gives_a_clear_message(job, error):
    # Python prints no whole number of over 4300 digits. That error hid ours.
    for number, shown in (10**5000, r"\(far too long to show\)"), (10**4000, r"\D*10{30,50}\.\.\."):
        with pytest.raises(ValueError, match=f"^{error.replace('SHOWN', shown)}$"):
            job(number)


# What to fix first

@pytest.mark.parametrize("size, seen, looked, tonnes", [
    (10, 1, 4, 60),  # 10 * 24 / 4
    (2, 12, 12, 48),
    (0.5, 1, 3, 4),
    (None, 1, 4, None),
])
def test_tonnes_per_day(size, seen, looked, tonnes):
    assert tonnes_per_day(size, seen, looked) == tonnes


def test_fix_first():
    big_but_rare = Find("a", 10.0, 1, 10)  # 10 * 24 / 10 = 24 t a day
    small_but_always = Find("b", 2.0, 12, 12)  # 48
    no_size = Find("0", None, 12, 12)
    tiny = Find("d", 0.01, 1, 10)  # 0.024
    assert fix_first([no_size, tiny, big_but_rare, small_but_always]) == [
        (small_but_always, 48), (big_but_rare, 24), (tiny, 0.024), (no_size, None)]


def test_fix_first_puts_equals_in_the_order_of_their_id():
    # All 8 t a day: 1 * 24 / 3, 0.5 * 24 * 2 / 3 and 0.1 * 24 * 10 / 3.
    finds = [Find("c", 1.0, 1, 3), Find("a", 0.5, 2, 3), Find("b", 0.1 * 10, 10, 30),
             Find("z", None, 1, 1), Find("y", None, 3, 3)]
    for order in (finds, finds[::-1]):
        assert [(f.id, tonnes) for f, tonnes in fix_first(order)] == [
            ("a", 8), ("b", 8), ("c", 8), ("y", None), ("z", None)]


def test_fix_first_of_nothing():
    assert fix_first([]) == []


@wrong_numbers
def test_fix_first_refuses_a_wrong_size(bad):
    if bad is None:
        return  # no size, see test_fix_first
    with pytest.raises(ValueError, match="wrong find .*size must be a normal number"):
        fix_first([Find("a", 1.0, 1, 1), Find("b", bad, 1, 1)])


@pytest.mark.parametrize("find, error", [
    (Find("b", 0, 1, 1), "size must be above 0"),
    (Find("b", -1.0, 1, 1), "size must be above 0"),
    (Find("b", 1e308, 1, 1), "tonnes per day must be a normal number"),
    (Find("b", 1.0, 2, 1), "seen on 2 of 1"),
    (Find("b", None, 2, 1), "seen on 2 of 1"),
    (Find("a", 2.0, 1, 1), "id is there twice"),
    (Find("", 1.0, 1, 1), ": no id$"),
    (Find("   ", 1.0, 1, 1), ": no id$"),
    (Find(7, 1.0, 1, 1), ": id must be text: 7$"),
    (Find(None, 1.0, 1, 1), ": id must be text: None$"),
    (Find(10**5000, 1.0, 1, 1), r": id must be text: \(far too long to show\)$"),
    (Find(" b", 1.0, 1, 1), ": id has spaces or signs that do not show: ' b'$"),
    (Find("b ", 1.0, 1, 1), ": id has spaces or signs that do not show: 'b '$"),
    (("b", 1.0, 1), "wrong find"),
    (None, "wrong find"),
    ({"id": "b", "tonnes_per_hour": 1.0, "days_seen": 1, "days_with_view": 1}, "wrong find"),
])
def test_fix_first_refuses_damage(find, error):
    with pytest.raises(ValueError, match=error):
        fix_first([Find("a", 1.0, 1, 1), find])


@not_text
def test_an_id_is_text(bad):
    with pytest.raises(ValueError, match="wrong find .*: id must be text: "):
        fix_first([Find(bad, 1.0, 1, 1)])


@not_shown
def test_an_id_shows_all_its_signs(sign):
    with pytest.raises(ValueError, match="wrong find .*: no id$"):
        fix_first([Find(sign, 1.0, 1, 1)])
    for bad in (f"a{sign}", f"{sign}a", f"a{sign}b"):  # the first two look like "a"
        with pytest.raises(ValueError, match="id has spaces or signs that do not show: .a?") as e:
            fix_first([Find("a", 1.0, 1, 1), Find(bad, 1.0, 1, 1)])
        assert str(e.value).isprintable()


def test_an_id_can_have_a_space_in_it():
    for id in ("a b", "28.74, 77.16", "é-ß_中"):
        assert fix_first([Find(id, None, 1, 1)]) == [(Find(id, None, 1, 1), None)]


def test_a_gram_is_the_smallest_step():
    assert tonnes_per_day(1 / 24, 1, 3) == 0.333333
    assert math.isclose(tonnes_per_day(0.1, 1, 7), 2.4 / 7, abs_tol=5e-7)
