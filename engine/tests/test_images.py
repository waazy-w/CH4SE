"""Offline tests with fake catalogue answers."""

import pytest
import requests

from ch4se import images

LAT, LON = 32.513809, 5.135125


def make_entry(name, tile="31SGR", day="2019-11-20", baseline="05.00"):
    """A fake catalogue item without its images."""
    return {
        "id": name,
        "properties": {
            "datetime": f"{day}T10:22:08Z",
            "grid:code": f"MGRS-{tile}",
            "eo:cloud_cover": 1.5,
            "s2:processing_baseline": baseline,
        },
    }


class Reply:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def json(self):
        return self.data


def serve(monkeypatch, *pages):
    """Answer searches with the given pages in turn, linked by "next"."""
    sent = []

    def post(url, json, timeout, headers):
        assert timeout and headers["User-Agent"] == "ch4se"
        sent.append(json)
        number = json.get("next", 0)
        links = []
        if number + 1 < len(pages):
            links = [{"rel": "next", "href": url,
                      "body": {**json, "next": number + 1}}]
        return Reply({"features": pages[number], "links": links})

    monkeypatch.setattr(images.requests, "post", post)
    return sent


def test_find_days_reads_all_pages_sorted_without_old_versions(monkeypatch):
    late = make_entry("late", day="2019-11-25")
    old = make_entry("old", baseline="02.13")
    new = make_entry("new")
    other = make_entry("other", tile="32SKA")
    sent = serve(monkeypatch, [late, old], [new, other])

    found = images.find_days(LAT, LON, "2019-11-01", "2019-11-30")

    assert len(sent) == 2
    assert [(f["day"], f["tile"], f["item_id"]) for f in found] == [
        ("2019-11-20", "31SGR", "new"),
        ("2019-11-20", "32SKA", "other"),
        ("2019-11-25", "31SGR", "late"),
    ]
    assert found[0]["cloud"] == 1.5


def test_search_retries_then_gives_a_clear_error(monkeypatch):
    calls = []
    monkeypatch.setattr(images.time, "sleep", lambda s: None)

    def post(url, **kwargs):
        calls.append(url)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(images.requests, "post", post)
    with pytest.raises(RuntimeError, match="catalogue"):
        images.find_days(LAT, LON, "2019-11-20", "2019-11-20")
    assert len(calls) == images.TRIES


def test_search_does_not_retry_a_bad_request(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return Reply({}, status=400)

    monkeypatch.setattr(images.requests, "post", post)
    with pytest.raises(RuntimeError):
        images.find_days(LAT, LON, "2019-11-20", "2019-11-20")
    assert len(calls) == 1


NAN, INF = float("nan"), float("inf")
BAD_PLACES = [
    *[("lat", v) for v in (90.1, -90.1, NAN, INF)],
    *[("lon", v) for v in (180.1, -180.1, NAN, -INF)],
]


@pytest.mark.parametrize("name, value", BAD_PLACES)
def test_find_days_refuses_bad_places_before_any_request(monkeypatch, name, value):
    sent = serve(monkeypatch, [])
    place = {"lat": LAT, "lon": LON, name: value}
    with pytest.raises(ValueError, match=name):
        images.find_days(start="2019-11-20", end="2019-11-20", **place)
    assert not sent


def test_reversed_dates_are_refused_before_any_request(monkeypatch):
    sent = serve(monkeypatch, [])
    with pytest.raises(ValueError, match="start is after end"):
        images.find_days(LAT, LON, "2019-11-30", "2019-11-01")
    assert not sent
