"""Wind at a place and past moment, from the Open-Meteo archive (no login)."""

import datetime as dt
import math
import time as clock
from dataclasses import dataclass

import requests

API = "https://archive-api.open-meteo.com/v1/archive"
USER_AGENT = "ch4se"
TIMEOUT = 30  # seconds per request
TRIES = 3
HOUR = dt.timedelta(hours=1)


class NoWindError(Exception):
    """The archive has no wind for the moment."""


@dataclass
class Wind:
    u: float        # m/s eastward: where the air moves to
    v: float        # m/s northward
    speed: float    # m/s
    bearing: float  # degrees the wind blows towards, clockwise from north


def wind_at(lat, lon, time) -> Wind:
    """Wind 10 m above the ground, interpolated between the two hours around.

    time is a datetime with a timezone, or ISO text such as Scene.time.
    Values of the last days are model estimates that may still change.
    """
    if not -90 <= lat <= 90:
        raise ValueError(f"lat must be -90 to 90: {lat}")
    if not -180 <= lon <= 180:
        raise ValueError(f"lon must be -180 to 180: {lon}")
    if isinstance(time, str):
        time = dt.datetime.fromisoformat(time.replace("Z", "+00:00"))
    if time.utcoffset() is None:
        raise ValueError(f"time needs a timezone: {time}")
    time = time.astimezone(dt.timezone.utc)
    now = dt.datetime.now(dt.timezone.utc)
    if time > now:
        raise ValueError(f"time is in the future: {time}")

    first = time.replace(minute=0, second=0, microsecond=0)
    part = (time - first) / HOUR
    hours = [first, first + HOUR] if part else [first]
    # The archive also answers for hours to come, with a forecast.
    if hours[-1] > now:
        raise NoWindError(f"no wind yet for {time}: try again in an hour")
    answer = _get({
        "latitude": lat,
        "longitude": lon,
        "start_date": str(hours[0].date()),
        "end_date": str(hours[-1].date()),
        "hourly": "wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    })
    try:
        hourly = answer["hourly"]
        table = dict(zip(hourly["time"], zip(hourly["wind_speed_10m"],
                                             hourly["wind_direction_10m"])))
        vectors = []
        for hour in hours:
            stamp = hour.strftime("%Y-%m-%dT%H:%M")
            speed, direction = table.get(stamp, (None, None))
            if speed is None or direction is None:
                raise NoWindError(f"no wind for {lat}, {lon} at {stamp} UTC")
            if not (math.isfinite(speed) and math.isfinite(direction)):
                raise RuntimeError(
                    f"wind lookup failed: {speed} m/s from {direction} "
                    f"degrees at {stamp} UTC is not a real wind")
            # direction is where the wind comes FROM, so the air moves opposite.
            angle = math.radians(direction)
            vectors.append((-speed * math.sin(angle),
                            -speed * math.cos(angle)))
    except (KeyError, TypeError) as e:
        raise RuntimeError(
            f"wind lookup failed: odd answer {str(answer)[:200]}") from e

    u, v = (a + part * (b - a) for a, b in zip(vectors[0], vectors[-1]))
    # The second % 360 turns a rounded-up 360.0 into 0.
    bearing = math.degrees(math.atan2(u, v)) % 360 % 360
    return Wind(u=u, v=v, speed=math.hypot(u, v), bearing=bearing)


def _get(params):
    for attempt in range(1, TRIES + 1):
        try:
            r = requests.get(API, params=params, timeout=TIMEOUT,
                             headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            final = status is not None and status < 500 and status != 429
            if final or attempt == TRIES:
                # The body of a refusal says what was wrong.
                why = getattr(e.response, "text", "")[:200]
                raise RuntimeError(f"wind lookup failed: {e} {why}") from e
            clock.sleep(attempt)
