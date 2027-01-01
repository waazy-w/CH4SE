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

## Run the tests

    pytest              # quick tests, no internet
    pytest -m network   # downloads a real satellite image
