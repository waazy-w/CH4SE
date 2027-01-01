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

## Run the tests

    pytest              # quick tests, no internet
    pytest -m network   # downloads a real satellite image
