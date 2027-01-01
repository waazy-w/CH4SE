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

## AI detector

`ch4se/detector.py` looks for a plume with a neural network that the UN trained.
It needs Python 3.12 or newer and about 2 GB of extra packages:

    pip install -r requirements-ai.txt

The network is MARS-S2L by the UN Environment Programme's International Methane
Emissions Observatory (IMEO). The first check downloads its
[weights](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) (163 MB). They are
licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):
give credit, no commercial use, and share changed versions under the same
licence. They are not part of this repository. The `marss2l` package is LGPL-3.0.

`detect` has three outcomes: alarm, no alarm, or can't tell (it raises
`UnusableImageError`). It only says "no alarm" when no pixel of the 2 km square
is hidden on either day, because a small cloud can cover a whole plume.

"No alarm" is not proof that there is no leak. Hidden pixels are only the ones
that the satellite's own cloud mask flags or that are missing or broken. If the
mask misses a cloud, a leak under it can still come back as "no alarm".

The network can be wrong. A person must check every alarm.

- It learned from images of light at the top of the atmosphere (L1C). We give it
  images corrected to the ground (L2A), so its published accuracy may not hold
  for us.
- Hassi Messaoud, our first site, was in its training data, so a hit there
  proves little.
