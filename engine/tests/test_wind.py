"""Offline tests with fake archive answers."""

import datetime as dt

import pytest
import requests

from ch4se import wind

UTC = dt.timezone.utc
NOON = dt.datetime(2019, 11, 20, 12, tzinfo=UTC)


class Reply:
    def __init__(self, data, status=200, text=""):
        self.data, self.status_code, self.text = data, status, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def json(self):
        return self.data


def serve(monkeypatch, hours, *failures):
    """Answer with hours ({time: (speed, direction)}) after the failures."""
    sent, failures = [], list(failures)

    def get(url, params, timeout, headers):
        assert url == wind.API
        assert timeout and headers["User-Agent"] == "ch4se"
        sent.append(params)
        if failures:
            failure = failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return Reply({"hourly": {
            "time": list(hours),
            "wind_speed_10m": [s for s, _ in hours.values()],
            "wind_direction_10m": [d for _, d in hours.values()],
        }})

    monkeypatch.setattr(wind.requests, "get", get)
    monkeypatch.setattr(wind.clock, "sleep", lambda s: None)
    return sent


@pytest.mark.parametrize("comes_from, u, v, bearing", [
    (0, 0, -5, 180),    # from the north, blows south
    (90, -5, 0, 270),   # from the east, blows west
    (180, 0, 5, 0),
    (270, 5, 0, 90),
])
def test_compass_directions(monkeypatch, comes_from, u, v, bearing):
    serve(monkeypatch, {"2019-11-20T12:00": (5, comes_from)})
    w = wind.wind_at(31.6, 5.9, NOON)
    assert (w.u, w.v) == pytest.approx((u, v), abs=1e-9)
    assert w.speed == pytest.approx(5)
    assert w.bearing == pytest.approx(bearing)
    assert 0 <= w.bearing < 360


def test_interpolates_the_vector_not_the_angle(monkeypatch):
    serve(monkeypatch, {"2019-11-20T12:00": (4, 350),
                        "2019-11-20T13:00": (4, 10)})
    w = wind.wind_at(31.6, 5.9, NOON.replace(minute=30))
    assert w.bearing == pytest.approx(180)  # averaging angles would give 0
    assert w.u == pytest.approx(0, abs=1e-9)
    assert w.speed == pytest.approx(3.939231)


def test_weights_the_nearer_hour(monkeypatch):
    serve(monkeypatch, {"2019-11-20T12:00": (2, 270),
                        "2019-11-20T13:00": (6, 270)})
    assert wind.wind_at(31.6, 5.9, NOON.replace(minute=15)).u == pytest.approx(3)


def test_near_midnight_asks_for_both_days_in_ms_and_utc(monkeypatch):
    sent = serve(monkeypatch, {"2019-11-20T23:00": (2, 270),
                               "2019-11-21T00:00": (4, 270)})
    # 00:30 on the 21st at UTC+1 is 23:30 on the 20th in UTC.
    there = dt.timezone(dt.timedelta(hours=1))
    w = wind.wind_at(31.6, 5.9, dt.datetime(2019, 11, 21, 0, 30, tzinfo=there))
    assert w.u == pytest.approx(3)
    assert sent == [{
        "latitude": 31.6, "longitude": 5.9,
        "start_date": "2019-11-20", "end_date": "2019-11-21",
        "hourly": "wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "ms", "timezone": "UTC",
    }]


def test_takes_the_time_text_of_a_scene(monkeypatch):
    serve(monkeypatch, {"2019-11-20T12:00": (2, 270),
                        "2019-11-20T13:00": (4, 270)})
    assert wind.wind_at(31.6, 5.9, "2019-11-20T12:30:00.000000Z").u == (
        pytest.approx(3))


@pytest.mark.parametrize("hours", [
    {"2019-11-20T12:00": (2, 270), "2019-11-20T13:00": (None, 270)},
    {"2019-11-20T12:00": (2, None), "2019-11-20T13:00": (2, 270)},
    {"2019-11-20T12:00": (2, 270)},  # the second hour is not there at all
])
def test_missing_values_are_an_error_not_calm(monkeypatch, hours):
    serve(monkeypatch, hours)
    with pytest.raises(wind.NoWindError, match="no wind .* 2019-11-20T1"):
        wind.wind_at(31.6, 5.9, NOON.replace(minute=30))


@pytest.mark.parametrize("name, args", [
    ("lat", (90.1, 5.9, NOON)),
    ("lat", (float("nan"), 5.9, NOON)),
    ("lon", (31.6, -180.1, NOON)),
    ("lon", (31.6, float("inf"), NOON)),
    ("timezone", (31.6, 5.9, NOON.replace(tzinfo=None))),
    ("timezone", (31.6, 5.9, "2019-11-20T12:00:00")),
    ("future", (31.6, 5.9, dt.datetime.now(UTC) + dt.timedelta(days=1))),
])
def test_bad_input_is_refused_before_any_request(monkeypatch, name, args):
    sent = serve(monkeypatch, {})
    with pytest.raises(ValueError, match=name):
        wind.wind_at(*args)
    assert not sent


def test_refuses_an_hour_that_is_not_over(monkeypatch):
    # Just after the last full hour, the next one is still a forecast.
    last = dt.datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    sent = serve(monkeypatch, {
        (last + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M"): (2, 270)
        for h in (-1, 0, 1)})
    with pytest.raises(wind.NoWindError, match="no wind yet"):
        wind.wind_at(31.6, 5.9, last + dt.timedelta(microseconds=1))
    assert not sent
    assert wind.wind_at(31.6, 5.9, last).u == pytest.approx(2)
    just_before = last - dt.timedelta(microseconds=1)
    assert wind.wind_at(31.6, 5.9, just_before).u == pytest.approx(2)


@pytest.mark.parametrize("answer", [
    {}, {"error": True}, {"hourly": {}}, {"hourly": None}, [],
    {"hourly": {"time": ["2019-11-20T12:00"], "wind_speed_10m": ["fast"],
                "wind_direction_10m": [270]}},
    {"hourly": {"time": ["2019-11-20T12:00"], "wind_speed_10m": [2],
                "wind_direction_10m": ["west"]}},
])
def test_an_odd_answer_is_one_clear_error(monkeypatch, answer):
    serve(monkeypatch, {}, Reply(answer))
    with pytest.raises(RuntimeError, match="wind lookup failed: odd answer"):
        wind.wind_at(31.6, 5.9, NOON)


@pytest.mark.parametrize("bad", [
    (float("nan"), 270), (float("inf"), 270), (float("-inf"), 270),
    (2, float("nan")), (2, float("inf")),
])
def test_refuses_numbers_that_are_not_real(monkeypatch, bad):
    serve(monkeypatch, {"2019-11-20T12:00": (2, 270),
                        "2019-11-20T13:00": bad})
    with pytest.raises(RuntimeError, match="not a real wind"):
        wind.wind_at(31.6, 5.9, NOON.replace(minute=30))


@pytest.mark.parametrize("failure", [
    Reply({}, 503), Reply({}, 429), requests.ConnectionError("dropped")])
def test_retries_a_passing_failure(monkeypatch, failure):
    sent = serve(monkeypatch, {"2019-11-20T12:00": (2, 270)}, failure)
    assert wind.wind_at(31.6, 5.9, NOON).u == pytest.approx(2)
    assert len(sent) == 2


def test_gives_up_clearly_when_it_stays_down(monkeypatch):
    sent = serve(monkeypatch, {}, *[Reply({}, 503)] * wind.TRIES)
    with pytest.raises(RuntimeError, match="wind lookup failed: 503"):
        wind.wind_at(31.6, 5.9, NOON)
    assert len(sent) == wind.TRIES


def test_a_refusal_is_not_retried_and_says_why(monkeypatch):
    sent = serve(monkeypatch, {}, Reply({}, 400, "out of allowed range"))
    with pytest.raises(RuntimeError, match="out of allowed range"):
        wind.wind_at(31.6, 5.9, NOON)
    assert len(sent) == 1


@pytest.mark.network
def test_real_wind():
    # Hassi Messaoud: light wind from the south-southeast.
    w = wind.wind_at(31.6585, 5.9053,
                     dt.datetime(2019, 11, 20, 10, 20, tzinfo=UTC))
    assert 0.3 < w.speed < 1.5
    assert 300 < w.bearing < 360
