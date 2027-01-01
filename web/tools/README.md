# Satellite archive

The website reads static files. To add dated photos and historical wind, use a Python environment with the engine dependencies and Pillow installed. Run this from the repository root once the three engine modules are present.

    python3 web/tools/export_archive.py hassi-messaoud-2019 2019-11-01 2019-11-30

For a separate checkout, add `--engine /path/to/engine`. The script reads site coordinates from `data/leaks.json` and writes only to `web/archive/<site id>/`. It groups overlapping satellite tiles by date, uses the engine to select a covering image and asks for wind at the selected scene time. Running again reuses saved photos and retries missing images and wind. “Mostly cloudy” means the catalogue reports over 50% cloud cover across the selected tile. It describes the wider satellite scene. Dates without a downloaded photo are skipped and retried on the next run. Inspect the generated index before committing.

A photo alone has no methane result. The shared file is authoritative for detection, status, review and plume imagery. Its photo and methane layer always stay paired. The archive supplies context for matching dates and standalone photos for other dates. No scheduled refresh is configured.

Images contain modified Copernicus Sentinel data (2019), accessed via [Earth Search](https://earth-search.aws.element84.com/v1/). Wind at 10 m is interpolated from [Open-Meteo historical weather](https://open-meteo.com/). Bearings point toward the direction of travel.
