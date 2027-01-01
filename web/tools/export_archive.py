"""Prepare static site archives using the engine's find_days, load_scene and wind_at."""
import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site')
    parser.add_argument('start', type=dt.date.fromisoformat)
    parser.add_argument('end', type=dt.date.fromisoformat)
    parser.add_argument('--engine', type=Path, default=ROOT / 'engine')
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    from ch4se.images import find_days, load_scene, NoImageError
    from ch4se.wind import wind_at, NoWindError

    sites = json.loads((ROOT / 'data/leaks.json').read_text())
    site = next(s for s in sites if s['id'] == args.site)
    lat, lon = site['lat'], site['lon']
    directory = WEB / 'archive' / site['id']
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / 'index.json'
    rows = json.loads(index.read_text()) if index.exists() else []
    records = {row['date']: row for row in rows}
    # Multiple overlapping tiles on one day still represent one calendar date.
    items = find_days(lat, lon, args.start.isoformat(), args.end.isoformat())
    clouds = {item['item_id']: item.get('cloud') for item in items}
    days = sorted({item['day'] for item in items})
    print(f'{len(items)} satellite records on {len(days)} days', flush=True)

    def prepare(day):
        target = directory / (day + '.jpg')
        row = records.get(day, {})
        if not (row.get('photo') and target.exists()):
            try:
                scene = load_scene(lat, lon, day)
            except (RuntimeError, NoImageError) as exc:
                print(day, exc, flush=True)
                return None
            Image.fromarray(scene.rgb).save(target, quality=92, optimize=True)
            row = dict(date=day, time=scene.time, item=scene.item_id, tile=scene.tile,
                       photo=target.name, wind=None)
        cloud = clouds.get(row.get('item'))
        if cloud is not None:
            row['mostly_cloudy'] = cloud > 50
        if row.get('wind') is None:
            try:
                wind = wind_at(lat, lon, row['time'])
                row['wind'] = dict(speed=round(wind.speed, 3), bearing=round(wind.bearing, 2) % 360)
            except (RuntimeError, NoWindError, ValueError) as exc:
                print(day, exc, flush=True)
        return row

    with ThreadPoolExecutor(max_workers=2) as workers:
        for day, row in zip(days, workers.map(prepare, days)):
            if row is None:
                records.pop(day, None)
            else:
                records[day] = row
                print(row, flush=True)
            temp = index.with_suffix('.tmp')
            temp.write_text(json.dumps([records[d] for d in sorted(records)], indent=2, allow_nan=False) + '\n')
            temp.replace(index)


if __name__ == '__main__':
    main()
