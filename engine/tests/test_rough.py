"""The signs that the point of a coal mine or a landfill is wrong, on a small world of squares."""
import io
import json
import zipfile

import pytest

from ch4se.rough import (E_PRTR_COUNTRIES, LANDFILL_KM, SIGNS, km_outside, read_borders, read_counties,
                         read_gem, read_lmop, read_register, signs)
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


# Landfills

def lmop(*landfills):
    """The list of the EPA, an Excel file, from (GHGRP ID, Landfill ID, state, county)."""
    texts, rows = [], []
    for row in [("GHGRP ID", "Landfill ID", "State", "County"), *landfills]:
        cells = []
        for column, value in zip("ABDH", row):  # other columns are between them
            if isinstance(value, str):  # a text is in a file of its own, and the cell has its number
                texts.append(f"<si><t>{value}</t></si>")
                cells.append(f'<c r="{column}{len(rows) + 1}" t="s"><v>{len(texts) - 1}</v></c>')
            else:
                cells.append(f'<c r="{column}{len(rows) + 1}" s="4">' + (f"<v>{value}</v>" if value else "")
                             + "</c>")
        rows.append(f"<row>{''.join(cells)}</row>")
    about = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {about}>{''.join(texts)}</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {about}><sheetData/></worksheet>")
        z.writestr("xl/worksheets/sheet2.xml",
                   f"<worksheet {about}><sheetData>{''.join(rows)}</sheetData></worksheet>")
    return read_lmop(content.getvalue())


def counties(*areas):
    """The map of the Census Bureau, from (state, name, full name, outer border, *holes)."""
    def ring(kind, points):
        points = " ".join(f"{lon},{lat},0.0" for lon, lat in points)
        return (f"<{kind}BoundaryIs><LinearRing><coordinates>{points}</coordinates></LinearRing>"
                f"</{kind}BoundaryIs>")

    marks = [f'<Placemark><name>x</name><ExtendedData><SchemaData><SimpleData name="NAME">{name}</SimpleData>'
             f'<SimpleData name="NAMELSAD">{full}</SimpleData><SimpleData name="STUSPS">{state}</SimpleData>'
             f"</SchemaData></ExtendedData><MultiGeometry><Polygon>{ring('outer', outer)}"
             f"{''.join(ring('inner', hole) for hole in holes)}</Polygon></MultiGeometry></Placemark>"
             for state, name, full, outer, *holes in areas]
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as z:
        z.writestr("cb_2021_us_county_5m.kml.iso.xml", "<x/>")
        z.writestr("cb_2021_us_county_5m.kml", '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                                               f"{''.join(marks)}</Document></kml>")
    return read_counties(content.getvalue())


POLK = ("IA", "Polk", "Polk County", square(39, -102))
LAKE = ("IA", "Lake", "Lake County", square(50, -80))
ITALY = ("ITA", None, [[square(39, -102)]], {"name": "Puglia"})
SICILY = ("ITA", None, [[square(50, -80)]], {"name": "Sicilia"})


def outside(point, official_id, listed=((1000001, 7, "IA", "Polk"),), areas=(POLK, LAKE),
            world=(ITALY, SICILY), country="USA"):
    landfill = Source(1, "landfill", "Dump", country, *point, official_id=official_id)
    return km_outside([landfill], borders(*world), lmop(*listed), counties(*areas))[landfill]


@pytest.mark.parametrize("official_id", ["EPA 7", "EPA 1000001"])  # Climate TRACE has both kinds
@pytest.mark.parametrize("km", [0, 1, 19, 21, 900])
def test_a_landfill_of_the_epa_is_compared_with_its_county(official_id, km):
    assert outside((41 + km * KM, -101), official_id) == pytest.approx(km, abs=0.01)
    assert outside(HERE, official_id) == 0


def test_the_limit_is_in_the_empty_space_between_right_and_wrong_points():
    """In the USA no point is 14.2 to 62 km outside its county, see the README."""
    assert 15 <= LANDFILL_KM <= 60


@pytest.mark.parametrize("epa_has, map_has", [
    ("Polk", ("POLK", "x")), ("St. Clair", ("St. Clair", "x")), ("Dona Ana", ("Doña Ana", "x")),
    ("LaSalle", ("La Salle", "x")), ("Carson City", ("Carson", "Carson City")),
    ("Prince George&apos;s", ("Prince George&apos;s", "x")), ("Añasco", ("Añasco", "x")),
])
def test_counties_are_known_by_both_their_names(epa_has, map_has):
    areas = ("IA", *map_has, square(39, -102)), LAKE
    assert outside(HERE, "EPA 7", [(None, 7, "IA", epa_has)], areas) == 0
    assert outside((51, -79), "EPA 7", [(None, 7, "IA", epa_has)], areas) > 1000


def test_of_two_counties_with_one_name_only_those_in_the_state_count():
    here, other = ("IA", "Polk", "x", square(50, -80)), ("OH", "Polk", "x", square(39, -102))
    assert outside(HERE, "EPA 7", areas=(here, other)) > 1000
    # A city and the county around it can have one name. The nearest one counts.
    assert outside(HERE, "EPA 7", areas=(here, ("IA", *other[1:]))) == 0


def test_a_landfill_in_a_hole_of_its_county_is_outside():
    hole = square(39.5, -101.5, 1)
    assert outside(HERE, "EPA 7", areas=[(*POLK, hole)]) == pytest.approx(0.383 / KM, abs=1)


def test_one_id_of_the_epa_for_two_landfills():
    both = [(1000001, 7, "IA", "Lake"), (1000001, 8, "IA", "Polk")]
    assert outside(HERE, "EPA 1000001", both) == 0
    assert outside(HERE, "EPA 7", both) > 1000


@pytest.mark.parametrize("official_id, listed", [
    ("", [(1000001, 7, "IA", "Polk")]),  # not from a list that we can check
    ("EPA 1000002", [(1000001, 7, "IA", "Polk")]),  # the EPA does not have it in this list
    ("EPA 7", [(None, 7, "GU", None)]),  # no county in it
    ("E-PRTR 10023", []), ("E-PRTR http://a.b/c.FACILITY", []),  # an id that names no country
])
def test_a_landfill_that_nobody_can_check_is_told_from_one_in_its_place(official_id, listed):
    assert outside(HERE, official_id, listed) is None


def test_a_county_that_the_map_does_not_have_is_an_error():
    with pytest.raises(ValueError, match="no borders for the county Pulk, IA"):
        outside(HERE, "EPA 7", [(None, 7, "IA", "Pulk")])


@pytest.mark.parametrize("official_id", ["E-PRTR IT.EEA/12.FACILITY", "E-PRTR IT.CAED/a b.Facility"])
def test_a_landfill_of_europe_is_compared_with_the_country_in_its_id(official_id):
    for country in ("ITA", "HRV"):  # Andria in Italy is on the list for Croatia, where its point is
        assert outside((41 + 21 * KM, -101), official_id, country=country) == pytest.approx(21, abs=0.01)
    assert outside(HERE, official_id) == outside((51, -79), official_id) == 0  # in one of its regions


def test_a_country_that_we_do_not_know_in_an_id_is_an_error():
    with pytest.raises(ValueError, match="unknown country in the id E-PRTR XX.EEA/12"):
        outside(HERE, "E-PRTR XX.EEA/12")
    assert (E_PRTR_COUNTRIES["UK"], E_PRTR_COUNTRIES["EL"]) == ("GBR", "GRC")  # not the ISO codes
