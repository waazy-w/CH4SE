# CH4SE engine

Gets free Sentinel-2 satellite images. No account or key is needed.
The catalogue it uses has gaps. It lacks most images from before April 2019 and
from 2022, and other days can be missing too. So "no image" never proves that
none was taken.

## Install

You need Python 3.10 or newer. Inside this folder:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Wind

`wind_at(lat, lon, time)` in `ch4se/wind.py` gives the wind at a place and past
moment, from the Open-Meteo historical archive. No key is needed.

[Weather data by Open-Meteo.com](https://open-meteo.com/)

## Methane signal

`methane_signal(day, clean)` in `ch4se/methane.py` compares a scene with one
from a clean day. Low values can mean methane. Ground that changed between the
two days can look the same. Missing, cloudy or very dark pixels are left empty.

## Methane picture

`methane_picture(signal)` in `ch4se/pictures.py` turns the signal into colours
for a PNG. Brighter means a lower signal, and -0.08 or lower is the brightest.
Empty pixels are black. Each pixel is drawn 2x2, to match the 10 m photo.

## Plume and verdict

`find_plume(signal)` finds the largest patch of low signal that reaches the
source. `judge(plume)` turns it into one of three words:

- `leaking`: a large patch of low signal reaches the source. It may be a plume,
  or only ground that changed between the two days.
- `no_leak_seen`: we looked and saw no leak. This does not prove there is none.
- `unclear`: too much is hidden, or the picture is too noisy or odd to tell.

These can be missed:

- a weak leak
- a real leak hidden by ground that changed between the two days
- a leak that starts more than about 100 m from the listed position
- even a strong leak, if a small cloud or data gap covers just the plume: up to
  30% of the ground near the source may be missing, wherever it falls
- a leak in images without 20 m pixels: the pixel limits (20 and 200) and the
  3x3 filter do not scale, and at 60 m a real leak read `no_leak_seen`. The
  engine only makes 20 m images.

So a person must look at the pictures before anyone says there is a leak or that
one is fixed. The limits were set by hand, mostly on one site. They are not an
accuracy claim.

## Check a place

Compare a day with a day that had no leak. Inside this folder:

    python -m ch4se.scan --id hassi-messaoud-2019 --name "Hassi Messaoud, Algeria" --lat 31.6585 --lon 5.9053 --date 2019-11-20 --clean 2019-10-06 --source-url https://amt.copernicus.org/articles/14/2771/2021/

It saves a photo and a methane picture in `data/images/` and adds the result to
`data/leaks.json`. A day with no usable signal is saved as `unclear`. Checking a
day again replaces it, and `checked_by_person` stays true only if the pictures
and every stored value are the same. Use `--data` for another folder and
`--tile` to pick a satellite tile. If `leaks.json` has two checks for that
place and day, nothing changes until you keep only one.

Run one scan at a time; scans that finish at the same moment can damage
`leaks.json`. If a scan stops with an error while saving, run it again, because
the pictures and `leaks.json` may not match until you do.

## Run the tests

    pytest              # quick tests, no internet
    pytest -m network   # downloads a real satellite image
