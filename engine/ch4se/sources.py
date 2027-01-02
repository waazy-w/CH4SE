"""Make the list of the world's known coal mines and landfills (engine/sources.csv).

Both make a lot of methane. With this list and the map of oil and gas sites we can say
what stands near a methane spot. The list comes from Climate TRACE.
"""
import argparse
import csv
import hashlib
import html
import io
import lzma
import re
import sys
import threading
import time as clock
import zipfile
import zlib
from concurrent.futures import Future, wait
from pathlib import Path
from typing import NamedTuple

import requests

from ch4se import rough
from ch4se.places import TIMEOUT, TRIES, USER_AGENT, _number, _position, _write

# Climate TRACE data v5.10.0 (August 2026), CC BY 4.0, https://climatetrace.org. The version is
# fixed, so the right list is known exactly. Look for a newer one on climatetrace.org/data.
# For each landfill it names the lists that it used, such as OSM (OpenStreetMap). They have
# licences of their own, see the README.
PACKAGES = "https://downloads.climatetrace.org/v5.10.0/sector_packages/ch4"
# The checksum of the list that this version gives. For a new version, or after a change to the
# code below, run the command: it prints the new one. Look at the new list before you trust it.
SHA256 = "14e08df63aa49f6fdcfc5112166f24bd361e345227eeec9ead63de632df0eb0d"
# What we look for wrong points with, see rough.py: the SHA-256 of each file, and what reads it.
# The first three are for coal mines, and the last three for landfills. If one is replaced at its
# address, the saved list stays good, but to make it again you need the old file (--checks) or the
# address of the new one. For the first one that is in
# https://globalenergymonitor.github.io/interim-maps/trackers/gcmt/config.js
CHECKS = {
    # Global Energy Monitor, Global Coal Mine Tracker, August 2026 release, CC BY 4.0
    "https://publicgemdata.nyc3.cdn.digitaloceanspaces.com/Current_maps/gcmt-smp/"
    "gcmt-smp_map_2026-08.geojson":
        ("56679de78a7405a513b13b364486bcd44b7bc63cc89c5f21ffb892b4fdaf7958", rough.read_gem),
    # Natural Earth 5.1.2, states and provinces, public domain
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
    "ne_10m_admin_1_states_provinces.geojson":
        ("22d0e3ad85eb3e27f17cabf8ba2d50e554fbc27a87796ff891d958185da62fb5", rough.read_borders),
    # Mine register of the USA (MSHA), 18 December 2026. MSHA replaces it every week, so we use
    # the copy in the Internet Archive.
    "https://web.archive.org/web/20261224024857id_/"
    "https://arlweb.msha.gov/OpenGovernmentData/DataSets/Mines.zip":
        ("44ba4e7fb0fc324e9b71ef1db99a32617cb6640e7bbec654bf4ff603585fe6c6", rough.read_register),
    # Landfill list of the EPA (LMOP), September 2024
    "https://www.epa.gov/system/files/documents/2024-09/landfilllmopdata.xlsx":
        ("2fc1d72ca9c022fb3ce9225f3b4ae5466b0b9c28b7d7efe7a10d2ac1415a0aa6", rough.read_lmop),
    # US Census Bureau, borders of the counties in 2021. In later files Connecticut has other areas,
    # but the EPA names the old counties.
    "https://www2.census.gov/geo/tiger/GENZ2021/kml/cb_2021_us_county_5m.zip":
        ("333abcfe5c60ff6e101e07334087aed31a81bbd9d7e790c833df5e9cdc02b341", rough.read_counties),
}
# What we call it: the package, and the name Climate TRACE uses in it.
KINDS = {
    "coal mine": ("fossil_fuel_operations.zip", "coal-mining"),
    "landfill": ("waste.zip", "solid-waste-disposal"),  # open dumps too
}
# This list gives the middle of the town, not the landfill: half of its points are less than
# 0.3 km from a town centre. For OpenStreetMap that is 5 km. No other list is like this.
TOWN_LIST = "SINIR"  # the waste register of Brazil
# The lists whose ids we can look up. The first two are both from the EPA.
OFFICIAL_LISTS = {"LMOP (USA)": "EPA", "GHGRP (USA)": "EPA", "E-PRTR (EU)": "E-PRTR"}
# Left out, because the point is wrong in the data. Look again in a new version.
WRONG = {
    14896,  # Jellinbah, Australia: in the Pacific, 3,600 km north of Australia
    56166205,  # Santa Maria, Spain: in the sea near the equator, 3,500 km from Spain
    56166207,  # Sierra de Arcos, Spain: the same point
    43162266,  # Weller, USA: 33, -87 in whole degrees. OpenStreetMap has it 40 km from there
}
# Kept, but the point is wrong and the files in CHECKS do not show it. Look again in a new version.
DOUBTFUL = {
    # Juan Grande, Spain: the landfill is in San Bartolomé de Tirajana on Gran Canaria, see
    # https://www.gobiernodecanarias.org/boc/2019/006/022.html. The point is in San Bartolomé on
    # Lanzarote, another island. A copy of the E-PRTR from 2022 has it there too.
    46007016,
}
NAMES = {"Coru¿A": "Coruña"}  # a letter that got lost in the data
OUT = Path(__file__).resolve().parents[1] / "sources.csv"
PART = 4 * 2**20  # bytes per request: few requests, and a lost one costs little
PART_TIME = 120  # seconds for one part, with all its tries


class Source(NamedTuple):
    id: int  # the source_id of Climate TRACE
    kind: str
    name: str
    country: str  # three letters, ISO 3166
    lat: float
    lon: float
    # "site", "town" if the point is only the middle of the town, or "approximate" if something
    # speaks against it. Only a "site" has a distance, and even that point can be wrong.
    position: str = "site"
    official_id: str = ""  # its id on one of the OFFICIAL_LISTS. Not saved, only for the check


COLUMNS = Source._fields[:-1]  # of the saved list


def _start(work, *args):
    """Do some work in the background, and give back its Future.

    Unlike those of a ThreadPoolExecutor, the thread ends with the program, also if it is stuck.
    So Ctrl-C works during a download.
    """
    result = Future()

    def run():
        try:
            result.set_result(work(*args))
        except Exception as e:
            result.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    return result


class _Remote(io.RawIOBase):
    """A file on a web server, read in parts: we need a fifth of it and save none of it."""

    def __init__(self, url):
        self.url, self.at, self.size, self.tag = url, 0, None, None
        self._part(0, 1)  # finds the size

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.at = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.at, io.SEEK_END: self.size}[whence]
        return self.at

    def readinto(self, buffer):
        end = min(self.at + len(buffer), self.size)
        if end <= self.at:
            return 0
        part = self._part(self.at, end)
        buffer[:len(part)] = part
        self.at = end
        return len(part)

    def _part(self, start, end):
        """The bytes from start to end. TIMEOUT is for one read, so a slow server needs a limit too."""
        part = _start(self._ask, start, end)
        if not wait([part], PART_TIME).done:
            raise RuntimeError(f"download failed: {self.url} is too slow, we stopped after {PART_TIME} s")
        return part.result()

    def _ask(self, start, end):
        headers = {"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end - 1}",
                   "Accept-Encoding": "identity"}
        for attempt in range(1, TRIES + 1):
            try:
                with requests.get(self.url, timeout=TIMEOUT, headers=headers, stream=True) as r:
                    r.raise_for_status()
                    found = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""),
                                         re.ASCII)
                    # Look first, read later: a server that can't send parts sends the whole file.
                    if not found:
                        raise RuntimeError(f"{self.url}: the server does not send parts of a file")
                    first, last, size = map(int, found.groups())
                    tag = r.headers.get("ETag")
                    if self.size is None:
                        self.size, self.tag = size, tag
                    if (size, tag) != (self.size, self.tag):
                        raise RuntimeError(f"{self.url} changed while we read it, run again")
                    content = bytearray()
                    for piece in r.iter_content(2**16):
                        content += piece
                        if len(content) > end - start:  # too much, and it may never end
                            break
                if (first, last + 1, len(content)) != (start, end, end - start):
                    raise requests.ConnectionError(
                        f"{self.url}: got {len(content)} bytes from {first}, not {end - start} "
                        f"from {start}")
                return content
            except requests.RequestException as e:
                if attempt == TRIES:
                    raise RuntimeError(f"download failed: {e}") from e
                clock.sleep(attempt)


def _open(path):
    """A file, or a URL that we read in parts."""
    if str(path).startswith(("https://", "http://")):
        return io.BufferedReader(_Remote(path), PART)
    return open(path, "rb")


def _name(text, kind):
    """A name on one line. Some have HTML codes in them, line breaks or signs that do not show."""
    # Small letters first, because the data has &Amp; for &amp; too.
    text = re.sub(r"&#?\w+;", lambda code: html.unescape(code[0].lower()), text)
    if "\0" in text or "\ufffd" in text:
        raise ValueError("damaged name")
    if "<" in text or ">" in text:
        raise ValueError("damaged name, it has < or > in it")
    for wrong, right in NAMES.items():
        text = text.replace(wrong, right)
    text = "".join(c if c.isprintable() else " " for c in text)
    # A spreadsheet would run a name that starts with one of these signs as a formula.
    return " ".join(text.split()).lstrip("=+-@ ") or f"Unnamed {kind}"


def _source(kind, source_id, name, country, lat, lon, position, official_id=""):
    """A Source from text. Anything odd is an error."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind: {kind!r}")
    if not re.fullmatch(r"[1-9][0-9]*", source_id):
        raise ValueError(f"wrong id: {source_id!r}")
    if not re.fullmatch(r"[A-Z]{3}", country):
        raise ValueError(f"wrong country code: {country!r}")
    if position not in ("site", "town", "approximate"):
        raise ValueError(f"position is {position!r}, not site, town or approximate")
    # 4 digits are 11 m. Adding 0.0 makes -0.0 a plain 0.0.
    lat, lon = (round(x, 4) + 0.0 for x in _position(_number(lat), _number(lon)))
    if lat == lon == 0:  # open sea, and what a lost position looks like
        raise ValueError("no position, it is 0, 0")
    return Source(int(source_id), kind, _name(name, kind), country, lat, lon, position,
                  official_id)


def _rows(lines, wanted):
    """(where, values of the wanted columns) for each row. Damage is an error."""
    rows = csv.reader(lines, strict=True)
    try:
        header = next(rows, [])
        missing = [w for w in wanted if header.count(w) != 1]
        if missing:
            raise ValueError(f"needs one column {', '.join(missing)}")
        at = [header.index(w) for w in wanted]
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"line {rows.line_num}: {len(row)} values, not {len(header)}")
            yield f"line {rows.line_num}", [row[i] for i in at]
    except csv.Error as e:
        raise ValueError(f"line {rows.line_num}: {e}") from e


def _known_place(meaning, lists):
    """Is the point of this landfill on the site, or only in the town? Its lists tell."""
    if meaning != "Metadata source" or not lists:
        raise ValueError("it does not say which list it comes from")
    return "town" if TOWN_LIST in lists else "site"


def _official_id(meaning, native, lists):
    """What a landfill is called on the official list that it comes from."""
    if meaning != "Native waste id":
        raise ValueError("it does not say which id it has on that list")
    found = [register for name, register in OFFICIAL_LISTS.items() if name in lists]
    return f"{found[0]} {native}" if found and native else ""


def read_sector(lines, kind):
    """One Source per site from a Climate TRACE file, which has a row per site and month."""
    sector = KINDS[kind][1]
    wanted = ["source_id", "source_name", "iso3_country", "lat", "lon", "subsector"]
    if kind == "landfill":
        wanted += ["other1_def", "other1", "other3_def", "other3"]
    found, seen = [], {}
    for where, row in _rows(lines, wanted):
        if seen.get(row[0]) == row:
            continue  # another month of the same site
        site, subsector, about = row[:5], row[5], row[6:]
        try:
            if subsector != sector:
                raise ValueError(f"sector is {subsector!r}, not {sector!r}")
            if row[0] in seen:
                raise ValueError(f"id {row[0]} has two different rows")
            known = [_known_place(*about[:2]), _official_id(*about[2:], about[1])] if about else ["site"]
            found.append(_source(kind, *site, *known))
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from e
        seen[row[0]] = row
    if not found:
        raise ValueError("no sites in it")
    return [s for s in found if s.id not in WRONG]


def read_package(package, kind):
    """All sites of one kind from a Climate TRACE package, a URL or a file."""
    sector = KINDS[kind][1]
    print(f"reading {package}", file=sys.stderr)
    try:
        with _open(package) as file, zipfile.ZipFile(file) as z:
            # The package also has files on owners and on how sure the numbers are.
            names = [n for n in z.namelist()
                     if re.search(rf"(^|/){sector}_emissions_sources_v[0-9_]+\.csv$", n)]
            if len(names) != 1:
                raise ValueError(f"{len(names)} files for {sector} in it, not 1")
            if z.getinfo(names[0]).flag_bits & 1:
                raise ValueError("locked with a password")
            # Read to the end, zipfile also compares the checksum.
            with z.open(names[0]) as packed, io.TextIOWrapper(packed, "utf-8-sig", newline="") as lines:
                return read_sector(lines, kind)
    except (ValueError, EOFError, OSError, NotImplementedError, zipfile.BadZipFile, zlib.error,
            lzma.LZMAError) as e:
        raise ValueError(f"{package}: {getattr(e, 'strerror', None) or str(e) or 'cut off'}") from e


def read_check(path, checksum, read):
    """One of the CHECKS, a URL or a file. It has to be exactly the one we know."""
    print(f"reading {path}", file=sys.stderr)
    advice = ("The saved list stays good. To make it again, give a folder with an old copy to --checks, "
              "or put the new file in CHECKS in ch4se/sources.py")
    try:
        with _open(path) as file:
            content = b"".join(iter(lambda: file.read(PART), b""))
    except (RuntimeError, OSError) as e:  # no internet, no such file: the error says what happened
        raise ValueError(f"{e}. {advice}") from e
    found = hashlib.sha256(content).hexdigest()
    if found != checksum:
        raise ValueError(f"{path} is not the file we know. Its SHA-256 is {found}. It is damaged, or its "
                         f"owner replaced it. {advice}")
    return read(content)


def sources_csv(sources):
    """The list as CSV text, in a fixed order. An id that is there twice is an error."""
    ids = set()
    for s in sources:
        if s.id in ids:
            raise ValueError(f"id {s.id} is there twice")
        ids.add(s.id)
    text = io.StringIO()
    rows = csv.writer(text, lineterminator="\n")
    rows.writerow(COLUMNS)
    for s in sorted(sources, key=lambda s: (s.kind, s.country, s.id)):
        rows.writerow([s.id, s.kind, s.name, s.country, f"{s.lat:.4f}", f"{s.lon:.4f}",
                       s.position])
    return text.getvalue()


def _checksum(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_sources(path=OUT):
    """The saved list. It has to be exactly the one we made, anything else is an error."""
    try:
        text = Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n")  # git on Windows
        if not text.endswith("\n"):
            raise ValueError("cut off, its last line has no end")
        found = {}
        for where, row in _rows(io.StringIO(text, newline=""), COLUMNS):
            source_id, kind, *rest = row
            try:
                source = _source(kind, source_id, *rest)
                if source.id in found:
                    raise ValueError(f"id {source.id} is there twice")
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from e
            found[source.id] = source
        missing = [kind for kind in KINDS if all(s.kind != kind for s in found.values())]
        if missing:
            raise ValueError(f"no {' and no '.join(missing)} in it")
        if _checksum(text) != SHA256:  # the checks above only give a better message
            raise ValueError("something in it was changed, it is not the list that we saved")
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: {getattr(e, 'strerror', None) or e}. "
                         "Make it again with: python -m ch4se.sources") from e
    return list(found.values())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ch4se.sources", description=__doc__)
    parser.add_argument("--packages", default=PACKAGES,
                        help="folder or URL with the two zip files (default: Climate TRACE)")
    parser.add_argument("--checks", type=Path,
                        help="folder with the files in CHECKS (default: download them)")
    parser.add_argument("--out", default=OUT, type=Path, help="default: engine/sources.csv")
    args = parser.parse_args(argv)
    try:
        if args.out.is_dir():
            raise ValueError(f"{args.out} is a folder, --out needs a file")
        # All at once, it is mostly waiting.
        checks = [_start(read_check, args.checks / url.rpartition("/")[2] if args.checks else url, *how)
                  for url, how in CHECKS.items()]
        mines, landfills = [_start(read_package, f"{args.packages}/{package}", kind)
                            for kind, (package, _) in KINDS.items()]
        mines, landfills = mines.result(), landfills.result()
        gem, borders, register, lmop, counties = (check.result() for check in checks)
        signs = rough.signs(mines, gem, borders, register)
        outside = rough.km_outside(landfills, borders, lmop, counties)
        far = {landfill for landfill, km in outside.items()
               if landfill.id in DOUBTFUL or km is not None and km > rough.LANDFILL_KM}
        doubtful = far.union(mine for mine, found in signs.items() if found)
        lists = [[site._replace(position="approximate") if site in doubtful else site for site in sites]
                 for sites in (mines, landfills)]
        text = sources_csv([s for found in lists for s in found])
        if _checksum(text) != SHA256:
            raise ValueError(
                f"this is not the list we know, so nothing was saved. Its SHA-256 is {_checksum(text)}. "
                "If you changed the version or the rules, put that in SHA256 in ch4se/sources.py, run "
                "again and look at what changed in the list. If not, the download is wrong")
        _write(args.out, text.encode("utf-8"))
    except (RuntimeError, ValueError, OSError) as e:
        sys.exit("error: " + " ".join(str(e).split()))
    for kind, found in zip(KINDS, lists):
        print(f"{len(found)} {kind}s in {len({s.country for s in found})} countries")
    print(f"{sum(map(bool, signs.values()))} coal mines are approximate, some for more than one reason:")
    for sign, meaning in rough.SIGNS.items():
        print(f"  {sum(sign in found for found in signs.values())} {meaning}")
    print(f"{len(far)} landfills are approximate, {sum(km is not None for km in outside.values())} could "
          "be checked")
    print(f"{len(text.encode('utf-8'))} bytes saved")


if __name__ == "__main__":
    main()
