"""The signs that the point of a coal mine is wrong, on a small world of squares."""
import io
import json
import zipfile

import pytest

from ch4se.rough import SIGNS, read_borders, read_gem, read_register, signs
from ch4se.sources import Source

KM = 1 / 111.195  # one km in degrees, to the north
NAMES = ("name", "name_alt", "name_local", "name_en", "gn_name", "gns_name", "woe_name", "abbrev",
         "region", "geonunit")


def mine(lat, lon, name="Big Coal Mine", country="USA"):
    return Source(1, "coal mine", name, country, round(lat, 4), round(lon, 4))


def gem(*mines):
    """The map file of GEM, from (name, region, lat, lon) and maybe an owner."""
    return read_gem(json.dumps({"features": [
        {"properties": {"name": name, "subnational": region, "Latitude": lat, "Longitude": lon,
                        "owner": owner[0] if owner else None}}
        for name, region, lat, lon, *owner in mines]}).encode())


def square(south, west, size=2):
    north, east = south + size, west + size
    return [[west, south], [east, south], [east, north], [west, north], [west, south]]


def borders(*regions):
    """The map of Natural Earth, from (country, postal, parts, names)."""
    return read_borders(json.dumps({"features": [
        {"properties": {**dict.fromkeys(NAMES), "adm0_a3": country, "postal": postal, **names},
         "geometry": {"type": "MultiPolygon", "coordinates": parts} if len(parts) > 1 else
                     {"type": "Polygon", "coordinates": parts[0]}}
        for country, postal, parts, names in regions]}).encode())


def register(*mines):
    """The mine register of the USA, from (state, name, lat, lon) and maybe a kind and an operator."""
    text = ("MINE_ID|CURRENT_MINE_NAME|COAL_METAL_IND|CURRENT_OPERATOR_NAME|STATE|LATITUDE|LONGITUDE\r\n"
            + "".join(f'"1"|"{name}"|"{kind}"|"{operator}"|"{state}"|"{lat}"|"{lon}"\r\n'
                      for state, name, lat, lon, kind, operator in
                      ((*m, *("C", "")[len(m) - 4:]) for m in mines)))
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as z:
        z.writestr("Mines.txt", text.encode("latin-1"))
    return read_register(content.getvalue())


# Two states next to each other and a third one far away. The middle of Ohio is 40, -101.
OHIO = ("USA", "OH", [[square(39, -102)]], {"name": "Ohio"})
UTAH = ("USA", "UT", [[square(39, -100)]], {"name": "Utah"})
IOWA = ("USA", "IA", [[square(50, -80)]], {"name": "Iowa"})
USA = borders(OHIO, UTAH, IOWA)
HERE = (40, -101)


def check(point, listed, near=(), world=USA, others=(), **about):
    ours = mine(*point, **about)
    return signs([ours, *others], gem(*listed), world, register(*near))[ours]


def test_a_mine_that_all_lists_agree_on_has_no_sign():
    assert check(HERE, [("Big Coal Mine", "Ohio", *HERE)], [("OH", "BIG", 40.01, -101.01)]) == set()


def test_every_sign_has_a_meaning():
    far = check(HERE, [("Big", "Utah", *HERE), ("Small", "Utah", *HERE)], [("UT", "Big", 40, -99)])
    assert far | check(HERE, []) == set(SIGNS)


# The region

@pytest.mark.parametrize("km, found", [(-50, set()), (0, set()), (4, set()), (6, {"region"}),
                                       (900, {"region"})])
def test_a_point_outside_its_region_is_a_sign(km, found):
    """A few km are fine, because the borders are coarse."""
    for point in ((41 + km * KM, -101), (39 - km * KM, -101)):  # north and south of Ohio
        assert check(point, [("Big", "Ohio", *point)]) == found
    west = (40, -102 - km * KM / 0.766)  # a degree is shorter here: cos 40° is 0.766
    assert check(west, [("Big", "Ohio", *west)]) == found


def test_a_hole_in_a_region_is_outside_and_every_part_is_inside():
    world = borders(("USA", "OH", [[square(39, -102), square(39.5, -101.5, 1)], [square(50, -80)]],
                     {"name": "Ohio"}))
    for point, found in ((HERE, {"region"}), ((39.2, -101), set()), ((51, -79), set()),
                         ((45, -90), {"region"})):
        assert check(point, [("Big", "Ohio", *point)], world=world) == found


@pytest.mark.parametrize("gem_has, map_has", [
    ("Ohio", {"name": "OHIO"}),
    ("State of Ohio", {"name": "Ohio"}),
    ("Silesia Voivodeship", {"name": "Śląskie", "name_en": "Silesia Voivodeship"}),
    ("Umnugovi", {"name": "x", "name_alt": "Gobi|Ömnügovi|Umnugovi Aimag"}),
    ("Santa-Fe", {"name": "Santa Fé"}),
    ("Scotland", {"name": "Fife", "geonunit": "Scotland"}),
    ("Jharkhand", {"name": "x", "region": "Jharkhand"}),
])
def test_regions_are_known_by_all_their_names(gem_has, map_has):
    world = borders(("IND", None, [[square(39, -102)]], map_has),
                    ("IND", None, [[square(50, -80)]], {"name": "Iowa"}))
    assert check(HERE, [("Big", gem_has, *HERE)], world=world, country="IND") == set()
    assert check((51, -79), [("Big", gem_has, 51, -79)], world=world, country="IND") == {"region"}


@pytest.mark.parametrize("region", ["Nowhere", "", None])
def test_without_a_known_region_the_country_is_looked_at(region):
    assert check((51, -79), [("Big", region, 51, -79)]) == set()
    assert check((45, -90), [("Big", region, 45, -90)]) == {"region"}


@pytest.mark.parametrize("ours, theirs", [("XKX", "KOS"), ("SJM", "NOR")])
def test_countries_that_the_map_calls_something_else(ours, theirs):
    world = borders((theirs, None, [[square(39, -102)]], {"name": "x"}))
    assert check(HERE, [("Big", "", *HERE)], world=world, country=ours) == set()


def test_a_country_that_the_map_does_not_have_is_an_error():
    with pytest.raises(ValueError, match="no borders for the country IND"):
        check(HERE, [("Big", "", *HERE)], country="IND")


# Points that are shared or gone

def test_two_mines_at_the_same_point_are_a_sign_for_both():
    listed = [("Big Coal Mine", "Ohio", *HERE), ("Small Coal Mine", "Ohio", *HERE),
              ("Third Coal Mine", "Ohio", 40.001, -101)]
    assert check(HERE, listed) == {"shared"}
    assert check(HERE, listed, name="Small Coal Mine") == {"shared"}
    assert check((40.001, -101), listed, name="Third Coal Mine") == set()  # 111 m from them


def test_two_mines_of_our_list_at_the_same_point_are_a_sign_too():
    """GEM has put them together since then, or has lost one."""
    listed = [("Big", "Ohio", *HERE), ("Big", "Ohio", 40.5, -101)]
    assert check(HERE, listed, others=[mine(*HERE, "Small Mine")]) == {"shared"}
    assert check(HERE, listed, others=[mine(*HERE, "Big Mine LLC"), mine(40.5, -101, "Small")]) == set()


def test_a_mine_with_a_new_name_at_gem_shares_its_point_with_nobody():
    assert check(HERE, [("Great Mine, was Big", "Ohio", *HERE)]) == set()


def test_one_mine_that_is_there_twice_shares_its_point_with_nobody():
    assert check(HERE, [("Big Coal Mine", "Ohio", *HERE), ("BIG mine, LLC", "Ohio", *HERE),
                        ("Big Mine (OH)", "Ohio", *HERE), ("Bíg", "Ohio", *HERE)]) == set()


def test_of_two_mines_at_one_point_each_has_its_own_region():
    listed = [("Big", "Ohio", *HERE), ("Small", "Iowa", *HERE)]
    assert check(HERE, listed) == {"shared"}
    assert check(HERE, listed, name="Small") == {"shared", "region"}


def test_points_are_compared_as_our_list_has_them():
    assert check((40.12344, -101.00004), [("Big", "Ohio", 40.1234399, -101.0000401)]) == set()


def test_a_point_that_gem_gave_up_is_a_sign():
    assert check(HERE, [("Big", "Ohio", 40.1, -101)]) == {"gone"}


# The mine register of the USA

@pytest.mark.parametrize("km, found", [(1, set()), (9, set()), (11, {"register"}), (900, {"register"})])
def test_a_point_far_from_the_one_in_the_register_is_a_sign(km, found):
    listed = [("Big Coal Mine", "Ohio", *HERE)]
    for lat, lon in ((40 + km * KM, -101), (40, -101 + km * KM / 0.766)):
        assert check(HERE, listed, [("OH", "BIG MINE", lat, lon)]) == found
        assert check(HERE, listed, [("OH", "#Big", lat, -lon)]) == found  # lost its minus sign


@pytest.mark.parametrize("other", [
    ("OH", "Bigger", 40.5, -101), ("UT", "Big", 40.5, -101), ("OH", "Big", 40.5, -101, "M"),
    ("OH", "Big", "", -101), ("OH", "Big", 40.5, ""), ("OH", "Big 2", 40.5, -101),
])
def test_only_the_same_coal_mine_in_the_same_state_counts(other):
    assert check(HERE, [("Big", "Ohio", *HERE)], [other]) == set()


def test_the_register_is_only_for_the_usa():
    brazil = borders(("BRA", "SC", [[square(39, -102)]], {"name": "Santa Catarina"}))
    assert check(HERE, [("Big", "Santa Catarina", *HERE)], [("SC", "Big", 30, -80)], brazil,
                 country="BRA") == set()


def test_of_mines_with_one_name_the_nearest_counts():
    far = ("OH", "Big", 40.9, -101)
    assert check(HERE, [("Big", "Ohio", *HERE)], [far, ("OH", "Big", 40.05, -101)]) == set()
    assert check(HERE, [("Big", "Ohio", *HERE)], [far, ("OH", "Big", 40.5, -101)]) == {"register"}


@pytest.mark.parametrize("owner, operator, found", [
    ("Ramaco Resources [100.0%]", "Ramaco Resources, LLC", {"register"}),
    ("Other Co. [50.0%]; The Ramaco Resources Inc [50.0%]", "RAMACO RESOURCES", {"register"}),
    ("Ramaco Resources [100.0%]", "Ramaco Development LLC", set()),  # not known there by this name
    (None, "", set()),
])
def test_of_mines_with_one_name_those_of_the_same_operator_count(owner, operator, found):
    """Hundreds of mines are called No. 1. The nearest one is then another mine."""
    near = [("OH", "Big", *HERE, "C", "Stiltner Mining"),
            ("OH", "Big", 40 + 20 * KM, -101, "C", operator)]
    assert check(HERE, [("Big", "Ohio", *HERE, owner)], near) == found


def test_of_mines_of_the_same_operator_the_nearest_counts():
    near = [("OH", "Big", 40 + km * KM, -101, "C", "Ramaco") for km in (300, 5)]
    assert check(HERE, [("Big", "Ohio", *HERE, "Ramaco [100.0%]")], near) == set()
