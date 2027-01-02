import csv
import hashlib
import http.server
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile

import pytest

from ch4se import places, rough, sources
from ch4se.sources import KINDS, Source, read_package, read_sector, read_sources, sources_csv

HEAD = "source_id,source_name,iso3_country,subsector,start_time,lat,lon\n"
COAL = "15681,Xiaochang Coal Mine,CHN,coal-mining,2026-06-01,36.214281,113.016781\n"
WASTE = "46015322,Bhalaswa,IND,solid-waste-disposal,2026-06-01,28.74041964,77.15741158\n"
WASTE_HEAD = HEAD.replace("\n", ",other1,other1_def,other3,other3_def\n")
WASTE = WASTE.replace("\n", ",OSM; Waste Atlas,Metadata source,,Native waste id\n")
MINE = Source(15681, "coal mine", "Xiaochang Coal Mine", "CHN", 36.2143, 113.0168, "site")
DUMP = Source(46015322, "landfill", "Bhalaswa", "IND", 28.7404, 77.1574, "site")
LIST = ("id,kind,name,country,lat,lon,position\n"
        "15681,coal mine,Xiaochang Coal Mine,CHN,36.2143,113.0168,site\n"
        "46015322,landfill,Bhalaswa,IND,28.7404,77.1574,site\n")
MEMBER = "DATA/{}_emissions_sources_v5_10_0.csv"


@pytest.fixture(autouse=True)
def normal_field_limit():
    """ch4se.past_leaks raises this limit for the whole process, so its tests would change ours."""
    before = csv.field_size_limit(131_072)
    yield
    csv.field_size_limit(before)


def check_files(folder, lat=36.2142812, region="Shanxi", near=(36.2, 113.1)):
    """Small files like the five in CHECKS, with one mine in a square province, and one landfill
    with the id 7 in a county of that size."""
    folder.mkdir()
    gem = {"name": "Xiaochang Coal Mine", "subnational": region, "Latitude": lat, "Longitude": 113.016781,
           "owner": "Gaoping Coal [100.0%]"}
    (folder / "gem.geojson").write_text(json.dumps({"features": [{"properties": gem}]}))
    names = dict.fromkeys(("name_alt", "name_local", "name_en", "gn_name", "gns_name", "woe_name",
                           "abbrev", "region", "geonunit"))
    square = [[110, 34], [115, 34], [115, 40], [110, 40], [110, 34]]
    (folder / "borders.geojson").write_text(json.dumps({"features": [
        {"properties": {**names, "adm0_a3": country, "name": "Shanxi", "postal": "SX"},
         "geometry": {"type": "Polygon", "coordinates": [square]}} for country in
        ("CHN", "IND", "USA", "ITA")]}))
    with zipfile.ZipFile(folder / "Mines.zip", "w") as z:
        z.writestr("Mines.txt",
                   "CURRENT_MINE_NAME|COAL_METAL_IND|CURRENT_OPERATOR_NAME|STATE|LATITUDE|LONGITUDE\n"
                   f"XIAOCHANG|C|GAOPING COAL|SX|{near[0]}|-{near[1]}\n")
    about = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with zipfile.ZipFile(folder / "lmop.xlsx", "w") as z:
        words = ("GHGRP ID", "Landfill ID", "State", "County", "SX", "Shan")
        z.writestr("xl/sharedStrings.xml",
                   f"<sst {about}>{''.join(f'<si><t>{word}</t></si>' for word in words)}</sst>")
        head = "".join(f'<c r="{column}1" t="s"><v>{i}</v></c>' for i, column in enumerate("ABDH"))
        z.writestr("xl/worksheets/sheet2.xml",
                   f'<worksheet {about}><sheetData><row>{head}</row><row><c r="B2"><v>7</v></c>'
                   '<c r="D2" t="s"><v>4</v></c><c r="H2" t="s"><v>5</v></c></row></sheetData></worksheet>')
    with zipfile.ZipFile(folder / "counties.zip", "w") as z:
        z.writestr("counties.kml", '<kml xmlns="http://www.opengis.net/kml/2.2"><Placemark>'
                   '<SimpleData name="NAME">Shan</SimpleData><SimpleData name="NAMELSAD">Shan County'
                   '</SimpleData><SimpleData name="STUSPS">SX</SimpleData><Polygon><outerBoundaryIs>'
                   f"<coordinates>{' '.join(f'{x},{y},0.0' for x, y in square)}</coordinates>"
                   "</outerBoundaryIs></Polygon></Placemark></kml>")
    return {str(folder / name): (hashlib.sha256((folder / name).read_bytes()).hexdigest(), read)
            for name, read in (("gem.geojson", rough.read_gem), ("borders.geojson", rough.read_borders),
                               ("Mines.zip", rough.read_register), ("lmop.xlsx", rough.read_lmop),
                               ("counties.zip", rough.read_counties))}


@pytest.fixture(autouse=True)
def checks(tmp_path_factory, monkeypatch):
    """No test downloads the real files."""
    monkeypatch.setattr(sources, "CHECKS", check_files(tmp_path_factory.mktemp("checks") / "files"))


@pytest.fixture
def expect(monkeypatch):
    """expect(text) makes this text the one right list."""
    return lambda text: monkeypatch.setattr(
        sources, "SHA256", hashlib.sha256(text.encode("utf-8")).hexdigest())


def coal(text, kind="coal mine"):
    return read_sector(io.StringIO(text, newline=""), kind)


def waste(text):
    return coal(text, "landfill")


def package(path, text, kind="coal mine", **more):
    """A zip like those of Climate TRACE, with its near-matches."""
    sector = KINDS[kind][1]
    files = {MEMBER.format(sector): text,
             f"DATA/{sector}_emissions_sources_ownership_v5_10_0.csv": "owner\nx\n",
             f"DATA/{sector}_emissions_sources_confidence_v5_10_0.csv": "sure\nx\n",
             "DATA/other-sector_emissions_sources_v5_10_0.csv": "x\n", **more}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return path


def packages(folder, coal_text=HEAD + COAL, waste_text=WASTE_HEAD + WASTE):
    package(folder / "fossil_fuel_operations.zip", coal_text)
    package(folder / "waste.zip", waste_text, "landfill")
    return folder


# Reading the rows

def test_one_site_for_all_its_months():
    months = COAL + COAL.replace("2026-06", "2026-05") + COAL.replace("2026-06", "2026-04")
    assert coal(HEAD + months) == [MINE]


def test_columns_are_found_by_name():
    text = ("lon,lat,subsector,iso3_country,source_name,source_id,x\n"
            "113.016781,36.214281,coal-mining,CHN,Xiaochang Coal Mine,15681,\n")
    assert coal(text) == [MINE]


@pytest.mark.parametrize("name, clean", [
    ('"Rosario\nLandfill"', "Rosario Landfill"),
    ('"  Two\t\t words \r\n"', "Two words"),
    ('"Smith, Sons"', "Smith, Sons"),
    ('"The ""Old"" Pit"', 'The "Old" Pit'),
    ("Seropédica", "Seropédica"),
    ("=1+1", "1+1"),
    ("@-+ =cmd", "cmd"),
    ("a\u202eb\x07c", "a b c"),
    ("", "Unnamed coal mine"),
    ("==", "Unnamed coal mine"),
    ("Dump =-", "Dump =-"),
    ("Salt &Amp; Lake &amp; Sons", "Salt & Lake & Sons"),
    ("Lee&#39;S &#40;East&#41; &#X28;", "Lee'S (East) ("),
    ("&#61;cmd", "cmd"),
    ("AT&T &copy Pit; R&D", "AT&T &copy Pit; R&D"),  # not codes
    ("Residuos De A Coru¿A", "Residuos De A Coruña"),
])
def test_names(name, clean):
    found = coal(HEAD + COAL.replace("Xiaochang Coal Mine", name))
    assert [s.name for s in found] == [clean]
    assert [r["name"] for r in csv.DictReader(io.StringIO(sources_csv(found)))] == [clean]


@pytest.mark.parametrize("old, new, error", [
    ("36.214281", "91", "out of range"),
    ("36.214281", "-90.0001", "out of range"),
    ("113.016781", "180.1", "out of range"),
    ("36.214281", "nan", "not a plain number"),
    ("36.214281", "", "not a plain number"),
    ("36.214281", "3_6", "not a plain number"),  # Python reads it as 36
    ("36.214281", "٣٦", "not a plain number"),
    ("36.214281", "3.6.2", "could not convert"),
    ("36.214281,113.016781", "0,0.0", "no position"),
    ("36.214281,113.016781", "0.00001,-0.00004", "no position"),  # 0, 0 in the list
    ("15681", "", "wrong id"),
    ("15681", "-5", "wrong id"),
    ("15681", "015681", "wrong id"),
    ("15681", "15681.0", "wrong id"),
    ("15681", "١٥", "wrong id"),
    ("CHN", "China", "wrong country"),
    ("CHN", "chn", "wrong country"),
    ("CHN", "", "wrong country"),
    ("Xiaochang", "Xiao\ufffdchang", "damaged name"),
    ("Xiaochang", "Xiao\0chang", "damaged name|NUL"),
    ("Xiaochang", "Xiao&#0;chang", "damaged name"),
    ("Xiaochang", "<script>alert(1)</script>", "damaged name, it has < or >"),
    ("Xiaochang", "a &Lt;b", "damaged name, it has < or >"),
    ("Xiaochang", "a &#62; b", "damaged name, it has < or >"),
    ("coal-mining", "solid-waste-disposal", "sector is"),
    (",113.016781", "", "6 values, not 7"),
    ("113.016781", "113.016781,1", "8 values, not 7"),
    ("Xiaochang", '"Xiao"chang', "expected after"),
])
def test_one_wrong_value_stops_it_and_names_the_line(old, new, error):
    good = COAL.replace("15681", "1")
    assert old in COAL
    with pytest.raises(ValueError, match=f"line 3: .*({error})"):
        coal(HEAD + good + COAL.replace(old, new))


@pytest.mark.parametrize("old, new", [
    ("36.214281", "36.3"), ("113.016781", "113.1"), ("CHN", "IND"), ("Xiaochang", "Other"),
])
def test_a_site_that_changes_between_months_is_an_error(old, new):
    with pytest.raises(ValueError, match="line 3: id 15681 has two different rows"):
        coal(HEAD + COAL + COAL.replace(old, new))


def test_a_site_whose_sector_changes_is_an_error():
    with pytest.raises(ValueError, match="line 3: sector is"):
        coal(HEAD + COAL + COAL.replace("coal-mining", "oil"))


@pytest.mark.parametrize("text, error", [
    ("", "needs one column source_id"),
    ("<html>not found</html>", "needs one column source_id"),
    (HEAD, "no sites"),
    (HEAD + COAL + COAL.replace("Xiaochang", '"Xiaochang'), "unexpected end of data"),
    (HEAD.replace("lat", "latitude") + COAL, "needs one column lat"),
    (HEAD.replace("start_time", "lat") + COAL, "needs one column lat"),  # two of them
])
def test_a_file_that_is_not_right_is_an_error(text, error):
    with pytest.raises(ValueError, match=error):
        coal(text)


@pytest.mark.parametrize("lat, lon", [("0", "32.5"), ("51.5", "0"), ("-90", "-180"), ("90", "180")])
def test_lines_and_ends_of_the_map_are_fine(lat, lon):
    found = coal(HEAD + COAL.replace("36.214281,113.016781", f"{lat},{lon}"))
    assert [(s.lat, s.lon) for s in found] == [(float(lat), float(lon))]


@pytest.mark.parametrize("lists, position", [
    ("SINIR (Brazil)", "town"),
    ("OSM; SINIR (Brazil)", "town"),
    ("SINIR (Brazil); GPW", "town"),
    ("OSM", "site"),
    ("INEGI (Mexico)", "site"),
    ("E-PRTR (EU)", "site"),
])
def test_the_lists_of_a_landfill_tell_if_its_point_is_the_town(lists, position):
    assert waste(WASTE_HEAD + WASTE.replace("OSM; Waste Atlas", lists)) == [
        DUMP._replace(position=position)]


@pytest.mark.parametrize("old, new, error", [
    ("OSM; Waste Atlas", "", "line 2: it does not say which list"),
    ("Metadata source", "Coal Type", "line 2: it does not say which list"),
    (",OSM; Waste Atlas,Metadata source", "", "line 2: 9 values, not 11"),
])
def test_a_landfill_without_its_lists_is_an_error(old, new, error):
    assert old in WASTE
    with pytest.raises(ValueError, match=error):
        waste(WASTE_HEAD + WASTE.replace(old, new))


@pytest.mark.parametrize("lists, native, official_id", [
    ("LMOP (USA)", "7", "EPA 7"),
    ("GHGRP (USA); LMOP (USA)", "1011026", "EPA 1011026"),
    ("GHGRP (USA)", "1011026", "EPA 1011026"),
    ("OSM; E-PRTR (EU)", "IT.EEA/12.FACILITY", "E-PRTR IT.EEA/12.FACILITY"),
    ("GHGRP (Canada)", "G11624", ""),  # only these lists have ids that we can look up
    ("INEGI (Mexico)", "3412", ""),
    ("OSM", "", ""),
])
def test_a_landfill_keeps_its_id_on_an_official_list(lists, native, official_id):
    text = WASTE.replace("OSM; Waste Atlas", lists).replace("source,,", f"source,{native},")
    assert waste(WASTE_HEAD + text) == [DUMP._replace(official_id=official_id)]


def test_a_landfill_whose_id_means_something_else_is_an_error():
    with pytest.raises(ValueError, match="line 2: it does not say which id it has on that list"):
        waste(WASTE_HEAD + WASTE.replace("Native waste id", "Coal Type"))


def test_a_landfill_whose_lists_change_is_an_error():
    with pytest.raises(ValueError, match="line 3: id 46015322 has two different rows"):
        waste(WASTE_HEAD + WASTE + WASTE.replace("OSM", "SINIR"))


def test_a_waste_file_without_the_lists_is_an_error():
    with pytest.raises(ValueError, match="needs one column other1_def, other1"):
        waste(HEAD + WASTE)


@pytest.mark.parametrize("wrong", ["14896", "56166205", "56166207", "43162266"])
def test_mines_with_a_wrong_point_are_left_out(wrong):
    assert coal(HEAD + COAL.replace("15681", wrong) + COAL) == [MINE]
    with pytest.raises(ValueError, match="line 2: .*out of range"):  # but still checked
        coal(HEAD + COAL.replace("15681", wrong).replace("36.214281", "91") + COAL)


# Packages

def test_reads_the_right_file_of_a_package(tmp_path):
    path = package(tmp_path / "a.zip", "\ufeff" + HEAD + COAL)
    assert read_package(path, "coal mine") == [MINE]


@pytest.mark.parametrize("more, error", [
    ({"old/coal-mining_emissions_sources_v5_9_0.csv": HEAD + COAL}, "2 files for coal-mining"),
    ({MEMBER.format("coal-mining"): b"\xff\xfe"}, "codec can't decode"),
])
def test_a_package_with_wrong_contents_is_an_error(tmp_path, more, error):
    path = package(tmp_path / "a.zip", HEAD + COAL, **more)
    with pytest.raises(ValueError, match=f"a.zip: .*{error}"):
        read_package(path, "coal mine")


def test_a_package_without_the_file_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="0 files for solid-waste-disposal"):
        read_package(package(tmp_path / "a.zip", HEAD + COAL), "landfill")


def many(count=3000):
    """Many sites, so that the packed file is long enough to damage."""
    return HEAD + "".join(f"{i},Mine {i * 7919 % 10007},CHN,coal-mining,x,{i % 90}.5,{i % 180}.25\n"
                          for i in range(1, count + 1))


def test_every_cut_off_or_damaged_package_is_an_error(tmp_path):
    good = package(tmp_path / "a.zip", many()).read_bytes()
    assert len(read_package(tmp_path / "a.zip", "coal mine")) == 3000
    bad = tmp_path / "bad.zip"
    for cut in (0, 1, 100, len(good) // 2, len(good) - 30, len(good) - 1):
        bad.write_bytes(good[:cut])
        with pytest.raises(ValueError, match="bad.zip: "):
            read_package(bad, "coal mine")
    for at in range(200, 10_000, 700):  # inside the packed rows
        bad.write_bytes(good[:at] + bytes([good[at] ^ 0x10]) + good[at + 1:])
        with pytest.raises(ValueError, match="bad.zip: "):
            read_package(bad, "coal mine")


def test_a_changed_digit_is_found_by_the_checksum(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(MEMBER.format("coal-mining"), HEAD + COAL)
    path.write_bytes(path.read_bytes().replace(b"36.214281", b"63.214281"))
    with pytest.raises(ValueError, match="CRC"):
        read_package(path, "coal mine")


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_every_kind_of_packing_can_be_damaged(tmp_path, method):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", method) as z:
        z.writestr(MEMBER.format("coal-mining"), many(200))
    good = path.read_bytes()
    want = read_package(path, "coal mine")
    assert len(want) == 200
    refused = 0
    for at in range(0, len(good), 7):
        path.write_bytes(good[:at] + bytes([good[at] ^ 0xff]) + good[at + 1:])
        try:
            assert read_package(path, "coal mine") == want  # a byte that does not matter
        except ValueError as e:
            assert str(e).startswith(f"{path}: ") and "\n" not in str(e)
            refused += 1
    assert refused > len(good) / 7 * 0.8


def zip_header(path, offset, value):
    """Change two bytes of the only file's entry in both directories of the zip."""
    data = bytearray(path.read_bytes())
    for start, at in ((data.index(b"PK\1\2"), offset + 2), (data.index(b"PK\3\4"), offset)):
        data[start + at:start + at + 2] = value.to_bytes(2, "little")
    path.write_bytes(data)


@pytest.mark.parametrize("offset, value, error", [
    (6, 1, "locked with a password"),
    (8, 99, "compression method is not supported"),
])
def test_a_package_we_can_not_open_is_named(tmp_path, offset, value, error):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(MEMBER.format("coal-mining"), HEAD + COAL)
    zip_header(path, offset, value)
    with pytest.raises(ValueError, match=f"a.zip: .*{error}"):
        read_package(path, "coal mine")


def test_a_package_that_ends_inside_the_rows_is_an_error(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(MEMBER.format("coal-mining"), HEAD + COAL)
    data = bytearray(path.read_bytes())
    at = data.index(b"PK\1\2") + 20  # the packed size and the real size: more than there is
    data[at:at + 8] = (10**6).to_bytes(4, "little") * 2
    path.write_bytes(data)
    with pytest.raises(ValueError, match="a.zip: (cut off|Overlapped entries)"):  # by Python version
        read_package(path, "coal mine")


def test_a_read_after_the_end_of_a_package_is_an_error(tmp_path, monkeypatch):
    def cut_off(lines, kind):
        raise EOFError  # what older Python versions say, without a word

    monkeypatch.setattr(sources, "read_sector", cut_off)
    with pytest.raises(ValueError, match="a.zip: cut off"):
        read_package(package(tmp_path / "a.zip", HEAD + COAL), "coal mine")


def test_a_package_that_is_not_there_is_named_once(tmp_path):
    with pytest.raises(ValueError) as e:
        read_package(tmp_path / "a.zip", "coal mine")
    assert str(e.value) == f"{tmp_path / 'a.zip'}: No such file or directory"


# Downloads

@pytest.fixture
def server(monkeypatch):
    """A web server on this computer that sends parts. server(body, **faults) returns the URL."""
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(sources.clock, "sleep", lambda seconds: web["waits"].append(seconds))
    web = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            web["asked"] += 1
            web["agents"].add((self.headers["User-Agent"], self.headers["Accept-Encoding"]))
            body, fault = web["body"], web["fault"]
            first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            part = body[first:last + 1]
            broken = web["asked"] in web["at"]
            size, tag, status = len(body), '"one"', 206
            if broken and fault == "other size":
                size += 1
            if broken and fault == "other tag":
                tag = '"two"'
            if broken and fault == "short":
                part = part[:-1]
            if broken and fault == "other part":
                first, last = first + 1, last + 1
            if broken and fault == "earlier part":  # of the right length and with the right end
                first -= 1
            if broken and fault == "refused":
                status, part = 503, b"busy"
            if broken and fault in ("whole file", "whole file without end"):
                status, part = 200, body
            if broken and fault == "silent":
                web["stop"].wait(20)
                return
            self.send_response(status)
            if status == 206:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.send_header("ETag", tag)
            if broken and fault == "slow head":
                self.flush_headers()
                self.drip(b"X-Slow: " + b"x" * 5000)
                return
            if broken and "without end" in fault:
                self.end_headers()
                self.drip(part, 2**16, 0)
                return
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            if broken and fault == "slow":
                self.drip(part)
                return
            self.wfile.write(part)
            web["sent"] += len(part)

        def drip(self, part, size=1, pause=0.02):
            """Send until the other side hangs up: a byte at a time, or as much as it takes."""
            try:
                end = time.monotonic() + 8  # a test that fails should also end
                while time.monotonic() < end and not web["stop"].wait(pause):
                    self.wfile.write((part * size)[:size])
                    web["sent"] += size
            except OSError:
                web["hung up"] = True

        def log_message(self, *args):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http_server:
        def start(body, fault=None, at=()):
            web.update(body=body, fault=fault, at=at, asked=0, sent=0, agents=set(), waits=[],
                       stop=threading.Event())
            return f"http://127.0.0.1:{http_server.server_port}/a.zip"

        start.web = web
        threading.Thread(target=http_server.serve_forever, args=(0.01,), daemon=True).start()
        yield start
        if web:
            web["stop"].set()
        http_server.shutdown()


def test_download_takes_only_the_parts_it_needs(tmp_path, server, monkeypatch):
    monkeypatch.setattr(sources, "PART", 1000)
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("big.bin", b"x" * 500_000)
        z.writestr(MEMBER.format("coal-mining"), HEAD + COAL)
        z.writestr("big2.bin", b"x" * 500_000)
    assert read_package(server(path.read_bytes()), "coal mine") == [MINE]
    assert server.web["sent"] < 10_000
    assert server.web["agents"] == {("ch4se", "identity")}  # packed again, parts would not fit


@pytest.mark.parametrize("fault", ["refused", "short", "other part", "earlier part"])
def test_download_asks_again_for_a_lost_part(tmp_path, server, fault):
    body = package(tmp_path / "a.zip", HEAD + COAL).read_bytes()
    assert read_package(server(body, fault, at=(2, 3)), "coal mine") == [MINE]
    assert server.web["waits"] == [1, 2]  # give the server time


@pytest.mark.parametrize("fault, error, asked", [
    ("refused", "download failed: 503", 4),
    ("short", "download failed: .*got", 4),
    ("other part", "download failed: .*got", 4),
    ("earlier part", "download failed: .*got", 4),
    ("other size", "changed while we read it", 2),
    ("other tag", "changed while we read it", 2),
    ("whole file", "does not send parts", 2),
])
def test_download_that_stays_wrong_is_an_error(tmp_path, server, fault, error, asked):
    body = package(tmp_path / "a.zip", HEAD + COAL).read_bytes()
    with pytest.raises(RuntimeError, match=error):
        read_package(server(body, fault, at=range(2, 99)), "coal mine")
    assert server.web["asked"] == asked


def test_a_server_that_says_nothing_is_asked_again(tmp_path, server, monkeypatch):
    monkeypatch.setattr(sources, "TIMEOUT", 0.2)
    body = package(tmp_path / "a.zip", HEAD + COAL).read_bytes()
    with pytest.raises(RuntimeError, match="download failed: .*timed out"):
        read_package(server(body, "silent", at=range(2, 99)), "coal mine")
    assert server.web["asked"] == 4


@pytest.mark.parametrize("fault", ["slow", "slow head", "silent"])
def test_a_server_that_is_too_slow_is_stopped(tmp_path, server, monkeypatch, fault):
    monkeypatch.setattr(sources, "PART_TIME", 0.4)
    body = package(tmp_path / "a.zip", many()).read_bytes()
    start, before = time.monotonic(), threading.enumerate()
    with pytest.raises(RuntimeError, match="download failed: http.*a.zip is too slow, .*0.4 s"):
        read_package(server(body, fault, at=range(2, 99)), "coal mine")
    assert time.monotonic() - start < 5
    assert all(t.daemon for t in threading.enumerate() if t not in before)  # the program can end


@pytest.mark.parametrize("fault, error", [
    ("part without end", "download failed: .*got"),
    ("whole file without end", "does not send parts"),
])
def test_a_server_that_never_stops_sending_is_stopped(tmp_path, server, fault, error):
    body = package(tmp_path / "a.zip", HEAD + COAL).read_bytes()
    with pytest.raises(RuntimeError, match=error):
        read_package(server(body, fault, at=range(2, 99)), "coal mine")
    assert server.web["sent"] < 30e6  # what fits between the two, not all it has


# The files that the points are checked with

def test_a_check_file_is_read_in_few_requests(server, monkeypatch):
    monkeypatch.setattr(sources, "PART", 1000)
    body = b"x" * 3500
    checksum = hashlib.sha256(body).hexdigest()
    assert sources.read_check(server(body), checksum, len) == 3500
    assert server.web["asked"] == 5  # one for the size and four parts


@pytest.mark.parametrize("change", [lambda c: c[:-1], lambda c: c + b" ", lambda c: b"",
                                    lambda c: c.replace(b"36.2", b"36.3")])
def test_a_damaged_or_newer_check_file_is_an_error(tmp_path, change):
    (path, (checksum, read)), *_ = sources.CHECKS.items()
    assert sources.read_check(path, checksum, read)
    bad = tmp_path / "gem.geojson"
    with open(path, "rb") as file:
        bad.write_bytes(change(file.read()))
    with pytest.raises(ValueError, match="gem.geojson is not the file we know. Its SHA-256 is "
                                         f"{hashlib.sha256(bad.read_bytes()).hexdigest()}.*owner replaced"
                                         ".*saved list stays good.*--checks.*CHECKS in ch4se/sources.py"):
        sources.read_check(bad, checksum, read)


@pytest.mark.parametrize("fault", ["refused", "no internet", "no file"])
def test_a_check_file_that_we_do_not_get_is_not_called_damaged(tmp_path, server, fault):
    """Nobody has seen the file, so nobody knows if it is damaged or if its owner replaced it."""
    path, said = {
        "refused": (server(b"x", "refused", at=range(99)), "download failed: 503.*a.zip"),
        "no internet": ("https://not-there.invalid/a.zip", "download failed: .*not-there.invalid"),
        "no file": (tmp_path / "gem.geojson", "No such file.*gem.geojson"),
    }[fault]
    with pytest.raises(ValueError, match=f"{said}.*saved list stays good.*--checks") as e:
        sources.read_check(path, "0", len)
    assert not re.search("damaged|replaced|moved", str(e.value))


def test_the_check_files_are_fixed(monkeypatch):
    monkeypatch.undo()
    urls = list(sources.CHECKS)
    assert [read for _, read in sources.CHECKS.values()] == [
        rough.read_gem, rough.read_borders, rough.read_register, rough.read_lmop, rough.read_counties]
    assert all(re.fullmatch("[0-9a-f]{64}", checksum) for checksum, _ in sources.CHECKS.values())
    assert "/v5.1.2/" in urls[1] and urls[2].startswith("https://web.archive.org/web/20261224024857id_/")


# The list

def test_sources_csv():
    assert sources_csv([DUMP, MINE]) == LIST


def test_order_is_kind_then_country_then_id():
    a, b, c, d = (MINE._replace(id=i, country=x) for i, x in
                  ((9, "AUS"), (10, "AUS"), (2, "CHN"), (100, "CHN")))
    rows = sources_csv([DUMP._replace(country="AFG", id=1), d, c, b, a]).splitlines()[1:]
    assert [r.split(",")[0] for r in rows] == ["9", "10", "2", "100", "1"]


def test_an_id_in_both_lists_is_an_error():
    with pytest.raises(ValueError, match="id 15681 is there twice"):
        sources_csv([MINE, DUMP._replace(id=MINE.id)])


def test_positions_have_four_digits():
    found = coal(HEAD + COAL.replace("36.214281", "-0.00001").replace("113.016781", "-7.12345678"))
    assert sources_csv(found).splitlines()[1].endswith(",0.0000,-7.1235,site")
    found = coal(HEAD + COAL.replace("113.016781", "-0.00001"))
    assert sources_csv(found).splitlines()[1].endswith(",36.2143,0.0000,site")


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])  # git on Windows changes them
def test_read_sources_gives_back_what_was_saved(tmp_path, expect, line_end):
    odd = MINE._replace(id=7, name='The "Old" Pit, North', lat=-90.0, lon=180.0)
    town = DUMP._replace(id=8, name="Lixão & Sons", position="town")
    rough_one = MINE._replace(id=9, position="approximate")
    path = tmp_path / "sources.csv"
    text = sources_csv([MINE, DUMP, odd, town, rough_one])
    expect(text)
    path.write_text(text.replace("\n", line_end), encoding="utf-8", newline="")
    assert set(read_sources(path)) == {MINE, DUMP, odd, town, rough_one}


@pytest.mark.parametrize("old, new, error", [
    ("77.1574,site\n", "77.15", "cut off"),
    ("46015322", "15681", "line 3: id 15681 is there twice"),
    ("46015322,landfill", "46015322,volcano", "line 3: unknown kind"),
    ("28.7404", "98.7404", "line 3: .*out of range"),
    ("28.7404", "", "line 3: not a plain number"),
    ("28.7404,77.1574", "0.0000,0.0000", "line 3: no position"),
    ("77.1574,site", "77.1574,city", "line 3: position is 'city'"),
    ("77.1574,site", "77.1574,", "line 3: position is ''"),
    ("77.1574,site", "77.1574,Approximate", "line 3: position is 'Approximate'"),
    ("Bhalaswa", "<b>", "line 3: damaged name"),
    (",IND", ",IN", "line 3: wrong country"),
    (",77.1574", "", "line 3: 6 values, not 7"),
    ("id,kind", "id,sort", "needs one column kind"),
    (LIST, "", "cut off"),
    ("46015322,landfill,Bhalaswa,IND,28.7404,77.1574,site\n", "", "no landfill in it"),
    ("15681,coal mine,Xiaochang Coal Mine,CHN,36.2143,113.0168,site\n", "", "no coal mine in it"),
    ("Bhalaswa", '"Bhalaswa', "unexpected end of data"),
])
def test_a_damaged_list_is_an_error(tmp_path, expect, old, new, error):
    path = tmp_path / "sources.csv"
    assert old in LIST
    expect(LIST)
    path.write_text(LIST.replace(old, new), encoding="utf-8", newline="")
    with pytest.raises(ValueError, match=f"sources.csv: .*{error}.*python -m ch4se.sources"):
        read_sources(path)


DUMP_LINE = "46015322,landfill,Bhalaswa,IND,28.7404,77.1574,site\n"


@pytest.mark.parametrize("old, new", [
    (DUMP_LINE, DUMP_LINE + DUMP_LINE.replace("46015322", "46015323")),
    ("28.7404,77.1574", "77.1574,28.7404"),
    ("28.7404", "28.7405"),
    ("IND", "ZZZ"),
    ("46015322,landfill", "46015322,coal mine"),
    ("77.1574,site", "77.1574,town"),
    ("77.1574,site", "77.1574,approximate"),
    ("Bhalaswa", "=Bhalaswa"),
    ("Bhalaswa", ""),
    ("Bhalaswa", "Bhalaswa "),
    ("Bhalaswa", '"Bhalaswa"'),
])
def test_a_list_that_looks_right_but_was_changed_is_an_error(tmp_path, expect, old, new):
    path = tmp_path / "sources.csv"
    expect(LIST + DUMP_LINE.replace("46015322", "9"))
    text = LIST + DUMP_LINE.replace("46015322", "9")
    path.write_text(text, encoding="utf-8")
    assert len(read_sources(path)) == 3
    assert old in LIST
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="sources.csv: .*not the list that we saved.*python -m ch4se"):
        read_sources(path)


def test_a_lost_row_another_order_or_another_column_is_an_error(tmp_path, expect):
    path = tmp_path / "sources.csv"
    more = DUMP_LINE.replace("46015322", "9")
    expect(LIST + more)
    extra = "\n".join(f"{line},{'x' if i else 'more'}" for i, line in
                      enumerate((LIST + more).splitlines())) + "\n"
    for text in (LIST, LIST.replace(DUMP_LINE, more + DUMP_LINE), extra):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="not the list that we saved"):
            read_sources(path)


def test_no_saved_list_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="sources.csv: No such file.*python -m ch4se.sources"):
        read_sources(tmp_path / "sources.csv")


# The command

def test_command(tmp_path, capsys, expect):
    out = tmp_path / "sources.csv"
    expect(LIST)
    for _ in range(2):  # the second run replaces the list with the same one
        sources.main(["--packages", str(packages(tmp_path)), "--out", str(out)])
        assert out.read_bytes() == LIST.encode()
    printed = capsys.readouterr().out
    assert "1 coal mines in 1 countries\n1 landfills in 1 countries\n" in printed
    assert f"{len(LIST)} bytes saved" in printed
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("wrong, meaning", [
    ({"region": "Shanxi", "lat": 36.3}, "gone"),
    ({"region": "Henan"}, None),  # not on the map, and the point is in the country
])
def test_command_marks_the_mines_with_a_sign(tmp_path, capsys, monkeypatch, expect, wrong, meaning):
    monkeypatch.setattr(sources, "CHECKS", check_files(tmp_path / "files", **wrong))
    text = LIST.replace("113.0168,site", "113.0168,approximate") if meaning else LIST
    expect(text)
    sources.main(["--packages", str(packages(tmp_path)), "--out", str(tmp_path / "sources.csv")])
    assert (tmp_path / "sources.csv").read_text() == text
    printed = capsys.readouterr().out
    assert f"{1 if meaning else 0} coal mines are approximate" in printed
    for sign, words in rough.SIGNS.items():
        assert f"  {int(sign == meaning)} {words}\n" in printed


def test_command_gives_each_check_to_the_rule_that_needs_it(tmp_path, expect):
    # If the mine is in the USA, the register counts. There it is in the west.
    text = LIST.replace("CHN", "USA").replace("113.0168,site", "113.0168,approximate")
    expect(text)
    sources.main(["--packages", str(packages(tmp_path, HEAD + COAL.replace("CHN", "USA"))),
                  "--out", str(tmp_path / "sources.csv")])
    assert (tmp_path / "sources.csv").read_text() == text


@pytest.mark.parametrize("lists, native, lat, position", [
    ("LMOP (USA)", "7", 39.9, "site"), ("LMOP (USA)", "7", 40.1, "site"),
    ("LMOP (USA)", "7", 40.3, "approximate"), ("LMOP (USA)", "8", 40.3, "site"),
    ("E-PRTR (EU)", "IT.EEA/1", 40.1, "site"), ("E-PRTR (EU)", "IT.EEA/1", 40.3, "approximate"),
    ("OSM", "", 40.3, "site"),
])
def test_command_marks_the_landfills_far_from_their_official_area(tmp_path, capsys, expect, lists, native,
                                                                  lat, position):
    """The area ends at 40 degrees north, and 0.2 degrees are 22 km."""
    text = LIST.replace("28.7404,77.1574,site", f"{lat}000,112.0000,{position}")
    expect(text)
    row = WASTE.replace("OSM; Waste Atlas", lists).replace("source,,", f"source,{native},").replace(
        "28.74041964,77.15741158", f"{lat},112")
    sources.main(["--packages", str(packages(tmp_path, waste_text=WASTE_HEAD + row)),
                  "--out", str(tmp_path / "sources.csv")])
    assert (tmp_path / "sources.csv").read_text() == text
    checked, found = int(lists != "OSM" and native != "8"), int(position == "approximate")
    assert f"{found} landfills are approximate, {checked} could be checked\n" in capsys.readouterr().out


def test_command_marks_juan_grande(tmp_path, expect):
    """Its point is on another island than the landfill, and no list that we check with shows it."""
    text = LIST.replace("46015322", "46007016").replace("77.1574,site", "77.1574,approximate")
    expect(text)
    sources.main(["--packages", str(packages(tmp_path, waste_text=WASTE_HEAD + WASTE.replace(
        "46015322", "46007016"))), "--out", str(tmp_path / "sources.csv")])
    assert (tmp_path / "sources.csv").read_text() == text


def test_command_takes_the_checks_from_a_folder(tmp_path, monkeypatch, expect):
    files = check_files(tmp_path / "old copies")
    monkeypatch.setattr(sources, "CHECKS", {
        f"https://not-there.invalid/a/{os.path.basename(path)}": how for path, how in files.items()})
    expect(LIST)
    out = tmp_path / "sources.csv"
    sources.main(["--packages", str(packages(tmp_path)), "--checks", str(tmp_path / "old copies"),
                  "--out", str(out)])
    assert out.read_bytes() == LIST.encode()


def test_command_with_a_bad_check_file_keeps_the_old_list(tmp_path, expect):
    with open(list(sources.CHECKS)[1], "ab") as file:
        file.write(b" ")
    expect(LIST)
    out = tmp_path / "sources.csv"
    out.write_bytes(b"old")
    with pytest.raises(SystemExit, match="error: .*borders.geojson is not the file we know"):
        sources.main(["--packages", str(packages(tmp_path)), "--out", str(out)])
    assert out.read_bytes() == b"old"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGINT for one program")
def test_ctrl_c_stops_the_command_during_a_download(tmp_path, server):
    url = server(b"x", "silent", at=range(99)).rsplit("/", 1)[0]
    program = ("import signal, sys\n"
               "from ch4se import sources\n"
               "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
               "sources.CHECKS = {}\n"
               "sources.main(sys.argv[1:])\n")
    command = subprocess.Popen(
        [sys.executable, "-c", program, "--packages", url, "--out", str(tmp_path / "sources.csv")],
        cwd=sources.OUT.parent, stderr=subprocess.PIPE)
    try:
        end = time.monotonic() + 30
        while server.web["asked"] < 2 and time.monotonic() < end:  # both downloads have begun
            threading.Event().wait(0.01)  # time.sleep does not wait in these tests
        command.send_signal(signal.SIGINT)
        _, said = command.communicate(timeout=8)  # the server says nothing for 20 s
    finally:
        command.kill()
        command.wait()
    assert b"KeyboardInterrupt" in said and command.returncode != 0
    assert not list(tmp_path.iterdir())


def test_command_counts_the_countries(tmp_path, capsys, expect):
    mines = [MINE, MINE._replace(id=2), MINE._replace(id=3, country="IND")]
    texts = [COAL, COAL.replace("15681", "2"), COAL.replace("15681", "3").replace("CHN", "IND")]
    expect(sources_csv([*mines, DUMP]))
    sources.main(["--packages", str(packages(tmp_path, HEAD + "".join(texts))),
                  "--out", str(tmp_path / "sources.csv")])
    assert "3 coal mines in 2 countries\n1 landfills in 1 countries\n" in capsys.readouterr().out


def test_command_refuses_a_list_we_do_not_know(tmp_path, expect):
    """Good packages with too few sites in them, or a new version."""
    out = tmp_path / "sources.csv"
    out.write_bytes(b"old")
    checksum = hashlib.sha256(LIST.encode()).hexdigest()
    with pytest.raises(SystemExit, match=f"error: .*nothing was saved.*{checksum}.*ch4se/sources.py"):
        sources.main(["--packages", str(packages(tmp_path)), "--out", str(out)])
    assert out.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp"))


def test_command_refuses_a_folder_before_it_reads_anything(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "read_package", None)
    with pytest.raises(SystemExit, match=f"error: {tmp_path} is a folder"):
        sources.main(["--out", str(tmp_path)])
    assert not tmp_path.with_name(tmp_path.name + ".tmp").exists()


def test_command_with_a_bad_server_keeps_the_old_list(tmp_path, server):
    out = tmp_path / "sources.csv"
    out.write_bytes(b"old")
    url = server(b"x", "whole file", at=range(99)).rsplit("/", 1)[0]
    with pytest.raises(SystemExit, match="error: http.*the server does not send parts of a file"):
        sources.main(["--packages", url, "--out", str(out)])
    assert out.read_bytes() == b"old"


def test_command_reads_the_version_that_the_readme_names(tmp_path, monkeypatch, expect):
    asked = []

    def read(package, kind):
        asked.append(package)
        return [MINE] if kind == "coal mine" else [DUMP]

    monkeypatch.setattr(sources, "read_package", read)
    expect(LIST)
    sources.main(["--out", str(tmp_path / "sources.csv")])
    version = "https://downloads.climatetrace.org/v5.10.0/sector_packages/ch4"
    assert sorted(asked) == [f"{version}/fossil_fuel_operations.zip", f"{version}/waste.zip"]
    for readme in (sources.OUT.parent / "README.md", sources.OUT.parents[1] / "README.md"):
        assert "v5.10.0" in readme.read_text(encoding="utf-8")


@pytest.mark.parametrize("texts, error", [
    ({"coal_text": HEAD}, "fossil_fuel_operations.zip: no sites"),
    ({"waste_text": WASTE_HEAD + WASTE + WASTE[:30]}, "waste.zip: line 3"),
    ({"waste_text": WASTE_HEAD + WASTE.replace("46015322", "15681")}, "id 15681 is there twice"),
])
def test_command_with_a_bad_package_keeps_the_old_list(tmp_path, texts, error):
    out = tmp_path / "sources.csv"
    out.write_bytes(b"old")
    with pytest.raises(SystemExit, match=f"error: .*{error}"):
        sources.main(["--packages", str(packages(tmp_path, **texts)), "--out", str(out)])
    assert out.read_bytes() == b"old"


def test_command_without_a_package_keeps_the_old_list(tmp_path):
    (packages(tmp_path) / "waste.zip").unlink()
    out = tmp_path / "sources.csv"
    out.write_bytes(b"old")
    with pytest.raises(SystemExit, match="error: .*waste.zip"):
        sources.main(["--packages", str(tmp_path), "--out", str(out)])
    assert out.read_bytes() == b"old"


@pytest.mark.parametrize("error, seen", [
    (OSError("disk full"), SystemExit), (KeyboardInterrupt(), KeyboardInterrupt)])
def test_an_interrupted_write_keeps_the_old_list(tmp_path, monkeypatch, expect, error, seen):
    out = tmp_path / "sources.csv"
    out.write_bytes(b"old")
    expect(LIST)

    def write_half(self, content):
        with open(self, "wb") as f:
            f.write(content[:10])
        raise error

    monkeypatch.setattr(places.Path, "write_bytes", write_half)
    with pytest.raises(seen, match="error: disk full" if seen is SystemExit else None):
        sources.main(["--packages", str(packages(tmp_path)), "--out", str(out)])
    with open(out, "rb") as f:
        assert f.read() == b"old"
    assert not list(tmp_path.glob("*.tmp"))  # the half one is gone


def test_git_ignores_what_a_killed_write_leaves():
    assert "*.tmp" in (sources.OUT.parents[1] / ".gitignore").read_text().splitlines()


def test_the_list_is_replaced_in_one_step(tmp_path, monkeypatch, expect):
    out = tmp_path / "sources.csv"
    out.write_bytes(b"old")
    expect(LIST)
    seen = []
    monkeypatch.setattr(places.Path, "replace", lambda new, old: seen.append(
        (new.read_bytes(), old.read_bytes())))
    sources.main(["--packages", str(packages(tmp_path)), "--out", str(out)])
    assert seen == [(LIST.encode(), b"old")]  # the new one is complete, the old one still there


# The list in the repo

@pytest.fixture(scope="module")
def committed():
    return read_sources()


def readme(path):
    return " ".join(path.read_text(encoding="utf-8").split())


def test_committed_list_follows_the_rules(committed):
    saved = sources.OUT.read_bytes().replace(b"\r\n", b"\n")
    assert sources_csv(committed).encode("utf-8") == saved  # right order and form
    text = readme(sources.OUT.parent / "README.md")
    for kind in KINDS:
        found = [s for s in committed if s.kind == kind]
        assert f"{len(found):,} {kind}s in {len({s.country for s in found})} countries" in text


def test_committed_list_marks_the_towns_of_brazil(committed):
    towns = [s for s in committed if s.position == "town"]
    assert {(s.kind, s.country) for s in towns} == {("landfill", "BRA")}
    assert f"{len(towns):,} of the {sum((s.kind, s.country) == ('landfill', 'BRA') for s in committed):,}" \
        in readme(sources.OUT.parent / "README.md")


def test_committed_list_marks_the_coal_mines_with_a_doubtful_point(committed):
    marked = {s.id for s in committed if s.position == "approximate" and s.kind == "coal mine"}
    # These ten are 45 to 891 km from their place in the mine register of the USA.
    assert {710710, 708928, 708927, 710900, 709309, 711536, 708827, 709518, 3164565, 710828} <= marked
    assert 709349 not in marked  # Guojiashan, which is in Yunnan: only its English name says Guizhou
    mines = [s for s in committed if s.kind == "coal mine"]
    american = {s.id for s in mines if s.country == "USA"}
    text = readme(sources.OUT.parent / "README.md")
    assert f"{len(marked)} of the {len(mines):,} coal mines are `approximate`" in text
    assert f"{len(marked & american)} of them are in the USA" in text


def test_committed_list_marks_the_landfills_with_a_doubtful_point(committed):
    landfills = [s for s in committed if s.kind == "landfill"]
    marked = {s.id for s in landfills if s.position == "approximate"}
    # 13 landfills in the USA that are 109 to 2,372 km from the middle of their county, Andria
    # (Italy, on the list for Croatia) and Juan Grande (Gran Canaria, its point is on Lanzarote).
    assert {46007636, 46007864, 46008261, 46007990, 46008132, 46007725, 46008192, 46008341, 46008147,
            46008012, 46008128, 46008197, 46007835, 46007649, 46007016} <= marked
    assert 46007953 not in marked  # Dartmouth, 14 km: there the county of the EPA is wrong
    assert f"{len(marked)} of the {len(landfills):,} landfills are `approximate`" in readme(
        sources.OUT.parent / "README.md")


def test_committed_list_has_no_two_sites_at_one_point_with_different_names(committed):
    names = {}
    for s in committed:
        if s.kind == "coal mine" and s.position == "site":
            names.setdefault((s.lat, s.lon), set()).add(rough._mine_name(s.name))
    assert not [found for found in names.values() if len(found) > 1]


def test_readme_does_not_promise_that_a_site_is_exact():
    text = readme(sources.OUT.parent / "README.md")
    assert "a point that somebody gave for the site itself" not in text
    assert "It can still be wrong" in text
    assert "For the rest of the world nobody has measured it" in text


def test_committed_list_has_clean_names_and_no_wrong_points(committed):
    assert not [s for s in committed if re.search(r"[<>\ufffd]|&#?\w+;|¿\w", s.name)]
    assert not {s.id for s in committed} & sources.WRONG
    assert not [s for s in committed if s.lat == int(s.lat) and s.lon == int(s.lon)]


def test_committed_list_has_known_sites(committed):
    found = {s.id: s for s in committed}
    assert found[15681] == MINE
    assert found[46015322] == DUMP
    assert found[46005485].name == "Lee'S Summit Resource Recovery Park"


@pytest.mark.parametrize("path", ["engine/README.md", "README.md"])
def test_readme_gives_the_credits_that_the_licences_ask_for(path):
    text = readme(sources.OUT.parents[1] / path)
    for part in ("[OpenStreetMap](https://www.openstreetmap.org/copyright)",
                 "© OpenStreetMap contributors, 3,374 landfills",
                 "[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/)",
                 "[Climate TRACE](https://climatetrace.org)", "v5.10.0",
                 "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
                 "Contains information licensed under the Open Government Licence – Canada",
                 "Fuente: INEGI, Censo Nacional de Gobiernos Municipales y Delegacionales 2017",
                 "[Global Plastic Watch](https://www.globalplasticwatch.org/)",
                 "Its own [files](https://github.com/earthrise-media/plastics) are [CC BY-NC 4.0]"
                 "(https://creativecommons.org/licenses/by-nc/4.0/), non-commercial. "
                 "Climate TRACE gives the data on as CC BY 4.0.",
                 "Source: European Environment Agency (EEA), European Pollutant Release and Transfer "
                 "Register (E-PRTR)",
                 "Global Energy Monitor, [Global Coal Mine Tracker]"
                 "(https://globalenergymonitor.org/projects/global-coal-mine-tracker), August 2026 release",
                 "[Natural Earth](https://www.naturalearthdata.com/)",
                 "[Mine register of the USA]"
                 "(https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp)",
                 "[Landfill list of the LMOP](https://www.epa.gov/lmop/lmop-landfill-and-project-database)",
                 "US Environmental Protection Agency (EPA)",
                 "[Borders of the counties]"
                 "(https://www.census.gov/geographies/mapping-files/time-series/geo/kml-cartographic-"
                 "boundary-files.html)", "US Census Bureau"):
        assert part in text
