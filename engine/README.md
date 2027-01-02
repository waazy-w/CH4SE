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

## Leak size

`leak_size(signal, mask, wind_speed, satellite, sun_zenith, view_zenith)` in
`ch4se/size.py` turns a methane map, the plume on it and the wind into tonnes of
methane per hour: `tonnes_low`, `tonnes_per_hour` and `tonnes_high`. When there
is no reliable size all three are `None` and `why` says why.

**A dark patch of ground can look like methane, so a person must check the
picture before a size is used.** The low-to-high range does not cover this
mistake. Every size says so in `caution`: always show it next to the number.

The angles are in the image catalogue: `sun_zenith` is 90 minus
`view:sun_elevation` and `view_zenith` is `view:incidence_angle`. `load_scene`
returns both, or `None` for one the catalogue does not give.

It uses the integrated mass enhancement method of
[Varon et al. 2021](https://amt.copernicus.org/articles/14/2771/2021/):
size = Ueff x methane mass / square root of plume area, with
Ueff = 0.33 x wind at 10 m + 0.45 m/s.

It also needs [marss2l](https://pypi.org/project/marss2l/) (LGPL-3.0) to turn
the signal into methane. That is a large install and needs Python 3.12 or newer:

    pip install -r requirements-size.txt

The range is one standard error to each side. These errors are combined as
independent ones (square root of the sum of squares):

| Error | How big | Where from |
| --- | --- | --- |
| Wind | 2.5 m/s | [Varon et al. 2018](https://amt.copernicus.org/articles/11/5673/2018/), section 7, for a plume 5 minutes old (2.0 m/s for one an hour old). Our three test plumes are 5 to 10 minutes old. Measured for GEOS-FP weather data at US airports. Not checked for Open-Meteo. |
| Map noise | measured on each map | The plume's shape moved to other parts of the map (Varon et al. 2021). At least 10 places. |
| Plume edge | measured on each map | The plume one pixel wider and narrower, as its 3x3 filter can move the edge that far. |
| Method | 0.17 t/h + 12 % | Varon et al. 2018, table 1, at 5 % instrument noise. Ours is likely noisier, and this partly counts the noise twice. |
| Clean day | 20 % | Varon et al. 2021: sizes made with other clean days differ by 20 % (root mean square), at Hassi Messaoud only. |

There is no size when:

- The wind is below 2 m/s. Varon et al. 2018 give the error the wind causes only
  for 2 to 7 m/s, and find that below 2 m/s it tends to be one-sided, which this
  range cannot show. Just above 2 m/s the range is very wide.
- The wind is 32.7 m/s (hurricane force) or more. That is more likely km/h by
  mistake. Varon et al. 2018 simulated winds of 2 to 8 m/s for this method. The
  2021 paper, where our formula comes from, names no wind range. So a strong
  wind below this limit is a guess too.
- More than 5 % of the methane is in pixels too dark for marss2l's table. The
  table ends near 6,500 ppb, a signal of -0.07 to -0.14 depending on the
  satellite and the angles. Such dark pixels are often ground, not methane. Up
  to 5 % they count as the end of the table. 5 % is our choice: it is small
  beside the 23 % or more that the method and the clean day add to the range.
- The light path, 1/cos(sun) + 1/cos(view), is longer than 3.92, where the table
  ends too. That is a sun about 70 degrees from straight up.
- The plume touches the edge of the map, or unseen pixels that touch it are more
  than 5 % of its size. Part of the leak may then be missing.
- The low end of the range would be 0.0 or less.

Other assumptions:

- Dark ground that stays inside the table looks the same as methane here. It
  makes the size too large, or gives a size where there is no leak at all. The
  range does not cover this.
- Pixels brighter than on the clean day count as negative methane, as much as an
  equally darker pixel would be positive. The table hardly covers them.
- The Ueff formula was fitted for GEOS-FP wind and a plume outlined in another
  way than ours.
- The converter's ratio is taken as 1 + signal, which holds where the clean
  day's signal is near 0.
- Air pressure is that at sea level. Higher ground has less air, so the size
  there is a little too high.
- The mass is the signal summed inside the mask. No background is subtracted.
- The converter was made for top-of-atmosphere images. Ours are surface
  reflectance.

## Effect on the climate

`leak_effect(tonnes_low, tonnes_per_hour, tonnes_high, fossil=True)` in
`ch4se/effect.py` says what a leak of that size does in one hour, and what it adds
up to in a day, 30 days and a year if nobody stops it.

You must always say `fossil`: `True` for oil, gas and coal mines, `False` for
landfills, farms and wetlands. A landfill counted as fossil comes out 3.6 % too
high over 20 years and 11 % too high over 100 years.

**A made-up example, not a real leak:** a gas leak of 7 tonnes per hour, with a
range of 4 to 10, rounded for people:

| If it keeps leaking like this | 1 hour | 1 year |
| --- | --- | --- |
| Methane, tonnes | 7 (4 to 10) | 61,000 (35,000 to 88,000) |
| CO2 that traps as much heat over 20 years, tonnes | 540 (310 to 770) | 4,700,000 (2,700,000 to 6,800,000) |
| The same as cars driven for a year, over 20 years | 120 (67 to 170) | 1,000,000 (590,000 to 1,500,000) |
| CO2 that traps as much heat over 100 years, tonnes | 200 (110 to 280) | 1,700,000 (980,000 to 2,500,000) |
| The same as cars driven for a year, over 100 years | 43 (24 to 61) | 370,000 (210,000 to 540,000) |

**A day, 30 days and a year are only true if the leak keeps going at this rate.
One picture cannot show that.** Every effect with a size says so in `caution`, with
the caution of the size itself. Always show it next to the numbers.

| Figure | Value | Where from |
| --- | --- | --- |
| Fossil methane, 20 years | 77.4 ± 24.3 times CO2 | IPCC AR6 WG1, Table 7.15, corrected |
| Fossil methane, 100 years | 28.1 ± 10.4 times CO2 | the same |
| Other methane, 20 years | 74.7 ± 24.3 times CO2 | the same |
| Other methane, 100 years | 25.3 ± 10.4 times CO2 | the same |
| A car: a typical US passenger car, van, pickup or SUV | 4.6 tonnes of CO2 a year, from the tailpipe only | EPA: [the number](https://www.epa.gov/greenvehicles/greenhouse-gas-emissions-typical-passenger-vehicle), [which vehicles](https://www.epa.gov/energy/greenhouse-gas-equivalencies-calculator-calculations-and-references) |

The IPCC chapter itself still prints 82.5 and 29.8 for fossil methane. The IPCC
found a calculation error and
[corrected them](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Errata.pdf)
(version 7 October 2025, page 3).

### How sure the numbers are

- **The size range is only about 68 %.** It is one standard error to each side. If
  the errors follow a bell curve, the real size is outside it about 1 time in 3.
  So it is not a 95 % range.
- In this first set, low to high covers only the size of the leak. It leaves out
  the ± of the IPCC figures, which is their 5 to 95 % range
  ([Table 7.SM.8](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Chapter07_SM.pdf)).
- If the size came with a note of its own, give it as `size_note`. It is then shown
  in `caution`. Without a size it is shown in `why`.

### Only on the share of days we saw it

With `days_seen=3, days_with_view=10` there is a second set of numbers, for a leak
that is only there on the share of days we saw it. The share is 30 %, with a 95 %
[Wilson interval](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)
of 11 to 60 %. A leak seen on 1 of 1 day gets 21 to 100 %.

`days_with_view` counts the days with the status `leaking` or `no_leak_seen`, and
`days_seen` only those with `leaking`. Count the day of the size too. Days that are
`unclear` or have no picture do not count. On an `unclear` day our own maths could
not tell, or it saw no leak but the AI did. So the day is not settled, and we leave
it out, even when the AI did see signs of a leak.

**This set can be far too low, but also too high.** Its low is no real lower limit
and its high is no real upper limit. The 95 % range covers none of this:

- **Missed leaks make it too low.** A day when the leak was there but we missed it
  counts as a day without it. That happens a lot: in [our tests](TEST-RESULTS.md)
  our own maths found 11 of 63 known leaks. Before the newest engine change, it
  judged 10 leak days in test 1 and missed the leak on 6 of them, and 15 in test 2
  and missed it on 11.
- **Days we leave out can push it up or down.** In the same tests, also before that
  change, our own maths could not tell on 38 of 63 leak days and on 46 of 62 days
  without a leak. At those rates alone, a true share of 30 % reads as about 40 %, and
  50 % as about 61 %. Where a bigger part of the leak days is left out than of the
  days without a leak, the share gets too low.
- **A false alarm makes it too high.** It counts as a day with the leak.

In this set, low to high covers the size and the share. Low goes with low and high
with high, which makes the range wide on purpose. It takes the clear days as a fair
sample of all days, and a day with a leak as leaking all day at this rate.

### As JSON

`to_dict(effect)` gives a plain dict for JSON. `to_dict(effect, rounded=True)`
rounds every number to two digits, halves up, to show to people. Without a size
there is no effect, and `why` says why.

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
source. If that patch has at least 20 pixels, it also counts every other patch of
at least 20 pixels within 60 m of it, so a small gap does not cut off a plume.
Smaller specks are not added, and neither are patches that are only close to an
added patch. The 20 pixels and the 60 m were chosen on one site, Hassi Messaoud
in Algeria. `judge(plume)` turns the result into one of three words:

- `leaking`: a large area of low signal reaches the source, in one patch or with
  the patches close to it. It may be a plume, or only ground that changed between
  the two days. Changed ground beside a small patch at the source can be counted
  too.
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
one is fixed. The limits were set by hand, mostly on one site, and the 60 m on a
single day there. They are not an accuracy claim.

## Pick the days

Find the newest usable day of a place, and an earlier day to compare it with.
Inside this folder:

    python -m ch4se.days 31.6585 5.9053 --before 2019-11-20

It prints both days, the satellite tile, how much of each day is hidden, and the
`ch4se.scan` command to run next. `--before` is the last day it may pick.
Without it, that is today. In Python, use `pick_days(lat, lon)` in
`ch4se/days.py`.

- The day to check is the newest one of the last 90 days on which the 2 km square
  around the place is fully inside the image and at most 30% of it is hidden by
  cloud, shadow, snow or missing data.
- The day to compare with is the one with the least hidden in that square, up to
  90 days earlier, in the same tile and orbit. If days tie, the nearest wins.

**The day to compare with is only the clearest earlier day. Nobody has checked it
for a leak.** It may hold one too, and then a steady leak can be missed. It can
also still be partly hidden, so look at the share that is printed.

## Check a place

Compare a day with a day that had no leak. Inside this folder:

    python -m ch4se.scan --id hassi-messaoud-2019 --name "Hassi Messaoud, Algeria" --lat 31.6585 --lon 5.9053 --date 2019-11-20 --clean 2019-10-06 --source-url https://amt.copernicus.org/articles/14/2771/2021/

It saves a photo and a methane picture in `data/images/` and adds the result to
`data/leaks.json`. A day with no usable signal is saved as `unclear`. Checking a
day again replaces it, unless a score or size would be lost because something
failed (see below). `checked_by_person` stays true only if the pictures and every
stored value are the same. Use `--data` for another folder and `--tile` to pick a
satellite tile. If `leaks.json` has two checks for that place and day, nothing
changes until you keep only one.

Every scan looks up the wind, as the AI detector needs it. When the result is
`leaking`, it also saves the leak size:

- `tonnes_low`, `tonnes_per_hour` and `tonnes_high`: the range and its middle
- `size_note`: the warning to show next to the size. If there is no size, it
  says why, and the three numbers are `null`.

For any other result all four are `null`. The size needs the packages in
`requirements-size.txt` (see "Leak size"). Without them the scan still works, but
saves no size. If a size is missing only because of that, a stored check that has
one is kept (see below).

Every scan also asks the AI detector, which needs its own packages:

    pip install -r requirements-ai.txt

- `confidence` is the detector's score from 0 to 1: how strongly it thinks the
  image contains a methane plume. It is not the chance that there is a leak.
- The detector looks at the same two images as our own methane signal.
- The status comes from our own methane signal, with one exception: if that says
  `no_leak_seen` but the detector gives an alarm, the scan saves `unclear`. An
  alarm never makes a result `leaking`, and no alarm never lowers `leaking`.
- `confidence` is `null` when the detector could not judge, for example without
  its packages, without wind data or with cloud in the way. The scan still
  finishes and prints a warning that says why. There are two exceptions. If the
  wind lookup itself fails and the result is `leaking`, from Sentinel-2A, 2B or
  2C with known angles, the scan stops with an error and saves nothing, because
  the leak size needs the wind too. And if the day already has a score or a size,
  and the new one is missing only because something failed (packages, weights, a
  download), the scan stops with an error and keeps the old result. An empty
  `--data` folder has no old result.

A person must check every alarm (see "AI detector").

Run one scan at a time; scans that finish at the same moment can damage
`leaks.json`. If a scan stops with an error while saving, run it again, because
the pictures and `leaks.json` may not match until you do.

## Places to check

`places.csv` lists 60 oil and gas sites that are worth a look. **A place on this
list is not a found leak.** It is a site near a spot where another satellite saw
methane again and again.

`ch4se/places.py` makes the list:

1. It groups two years of methane plumes, seen by the TROPOMI instrument, into
   spots 12 km around. A spot counts if it had plumes on 6 or more different
   days, and one in the last half year.
2. It looks for compressor stations, processing plants and gas flares within
   12 km of each spot. It lists up to 3 per spot. It leaves out a site inside the
   2 km square around a listed place (up to 1 km north, south, east or west),
   because checking that place looks at it too.
   Within a spot, compressor stations come first, then processing plants, then
   flares; for the same kind, the site with the most sites of any kind in the
   2 km square around it, then the nearest.
3. Spots with plumes on the most days come first. Every spot gets one place
   before any spot gets a second.

To make the list again (a few minutes; it needs the internet):

    pip install -r requirements-places.txt
    python -m ch4se.places --plumes plumes --download

This saves the weekly plume files in the folder `plumes`. The same files always
give the same list; new weeks can change it. The command also prints every spot
it skipped and why. Damaged rows are left out and counted. If a file is empty, cut
off in the middle of a line or damaged in another way that can hide rows, the
command stops with an error and keeps the old list. A file cut exactly between
two rows can't be noticed, but the command prints the number of files and plumes.

Columns: `distance_km` is from the site to the middle of the spot. `plume_days`,
`last_plume` and `median_rate_t_h` (tonnes per hour) **belong to the whole spot,
not to the site**.

What to keep in mind:

- TROPOMI positions are only good to several km. The methane can come from
  another site, or from something that is not on the map.
- Oil and gas wells are left out, because there are millions of them. 71 of the
  119 active spots have none of the three kinds of site near and are skipped.
  Many are cities or coal mines, but some are in oil fields.
- 14 spots are skipped because the CAMS Methane Hotspot Explorer puts at least
  85% of its plumes within 12 km of them down to coal mines or landfills. We
  looked that up by hand on January 1, 2027, so it can be wrong or get old.
- A flare on the map may be a little off, or gone by now.

Sources. We grouped, filtered and joined their data, so the list is not theirs:

- Plumes: [SRON weekly methane plumes](https://www.sron.nl/en/pillars/science/earth/methane/methane-plume-maps/),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit for the data
  goes to the SRON team (earth.sron.nl/methane-emissions/); see
  [Schuit et al. (2023)](https://doi.org/10.5194/acp-23-9071-2023). Copernicus
  (modified) Sentinel-5p data have been used. SRON checks the plumes only
  roughly.
- Sites: [Oil and Gas Infrastructure Mapping (OGIM) database v3.1](https://doi.org/10.5281/zenodo.24505991)
  by O'Brien, Omara, Himmelberger, Weatherby and Gautam, Environmental Defense
  Fund and MethaneSAT, LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
  see [Omara et al. (2023)](https://doi.org/10.5194/essd-15-3761-2023) and
  O'Brien et al. (2026), "A global update to the oil and gas infrastructure
  mapping database for methane emissions assessment - OGIM v3" (in review).
- Coal and landfill spots: [CAMS Methane Hotspot Explorer](https://atmosphere.copernicus.eu/ghg-services/cams-methane-hotspot-explorer).
  Contains modified Copernicus Atmosphere Monitoring Service information 2027
  ([licence](https://ads.atmosphere.copernicus.eu/licences/licence-to-use-copernicus-products)).
  Neither the European Commission nor ECMWF is responsible for any use that may
  be made of the Copernicus information or data it contains.

## Known coal mines and landfills

`sources.csv` lists 4,799 coal mines in 68 countries and 13,656 landfills in 157
countries. Open dumps count as landfills. Both kinds of place make a lot of
methane, so the list helps to say what stands near a methane spot. **A site on
this list is not a found leak.**

To make the list again (one or two minutes; it needs the internet):

    python -m ch4se.sources

This reads only the parts it needs of the data of Climate TRACE (about 67 of 310 MB)
and five files to check the points with (64 MB). It saves only the list.

Columns: `id` is the number of the site at Climate TRACE. `country` is the
three-letter ISO code (and `XKX` for Kosovo). `lat` and `lon` have 4 digits, which
is about 11 m. `position` says what the point is:

- `site`: a point for the site itself, and we found no sign that it is wrong. It can
  still be wrong, see below.
- `approximate`: there is a sign that the point is wrong. The real mine or landfill can
  be hundreds of km away.
- `town`: only the centre of the town. The real site can be many km away.

Only for a `site` does it make sense to say how far away it is, or that it is the
nearest one.

**Which points are towns.** Climate TRACE names the lists that each landfill comes
from. We measured how far the points of each list are from the nearest town centre
in [GeoNames](https://www.geonames.org) (towns with over 500 people). One list stands
out: SINIR, the national list of Brazil. Half of its points are less than 0.3 km
from a town centre, and 88% are less than 1 km. For points from OpenStreetMap half
are more than 4.9 km away, and 2% are less than 1 km. So every site that SINIR is a
source of is a `town`: 3,886 of the 4,128 landfills in Brazil. A few of them may be
real positions, because we can not tell them apart.
Coal mines are not at town centres: half are more than 10 km from one.

**Which coal mines are approximate.** Climate TRACE takes its coal mines from
[Global Energy Monitor](https://globalenergymonitor.org/projects/global-coal-mine-tracker)
(GEM). GEM knows some places only roughly: by
[its own count](https://github.com/GlobalEnergyMonitor/gem-tracker-metadata-audit)
1,048 of 5,382 mines (19%, May 2026). But its map file does not say which ones, and
neither does Climate TRACE. So `ch4se/rough.py` looks for signs that a point is wrong.
455 of the 4,799 coal mines are `approximate`, and 199 of them are in the USA. Some
have more than one sign:

| Sign | Mines |
| --- | --- |
| Another mine has exactly the same point | 239 |
| USA only: over 10 km from the mine of that name in the same state in the mine register (MSHA) | 147 |
| Over 5 km outside the state or province that GEM gives. If our map does not have it: outside the country | 102 |
| GEM does not have this point any more | 13 |

Many mines in the register have the same name: in Virginia alone hundreds are called
"No. 1". So we look at those of the operator that GEM names, and only if there are none
at all mines of that name. In both cases the nearest one counts.

Some of these points are right. Two mines can stand side by side, a big mine is many
km wide, and the register has mistakes too. We do not move any point, we only say that
we doubt it.

**Which landfills are approximate.** 18 of the 13,656 landfills are `approximate`. Two
official lists name an area for each id that Climate TRACE gives. The
[landfill list](https://www.epa.gov/lmop/lmop-landfill-and-project-database) of the US
Environmental Protection Agency (EPA) names the county. An id of the European register
E-PRTR starts with the country. So we look how far outside that area the point is:

| | USA, outside the county | Europe, outside the country |
| --- | --- | --- |
| Inside | 1,799 | 869 |
| Less than 6 km | 13 | 5 |
| 14 km | 1 | 0 |
| 63 to 2,330 km | 16 | 1 |
| Checked | 1,829 | 875 |

Over 20 km is `approximate`. Any limit between 15 and 60 km finds the same 17 landfills.
The one at 14 km (Dartmouth, Massachusetts) stays a `site`: its point is right, and the
county in the list of the EPA is wrong. For 2 of the 17 that may be so too: Union Hill
Church Road (Georgia) and Guayama (Puerto Rico).

We added one by hand: Juan Grande in Spain. It is on Gran Canaria, but its point is on
Lanzarote, another island. This check can not see that, because both are in Spain.

The 16 wrong points in the USA are not a mistake of Climate TRACE: the list of the EPA has
the same ones. Juan Grande has the same point in a copy of the E-PRTR from 2022. Andria
(Italy) does not: there it is 4 degrees further south. Here it is in Croatia, and we do
not know who changed it.

**Landfills that nobody checked.** These are 7,066 of the 9,752 landfills that are a
`site`: 7 from the EPA whose county we do not know, 152 from the E-PRTR whose id does not
name a country, and 6,907 that are on neither list. So nobody checked any landfill
outside the USA, Europe and their overseas areas. For the other 2,686 we only know that
the county or the country fits. A county can be over 100 km wide, so these points can be
wrong too.

**How many wrong points of coal mines are left.** Some `site` points of coal mines are
wrong, and we can not say which. We could only measure it in the USA, for the 516 mines
that the register has with the same name, state and operator:

| | Mines | Over 10 km off | Over 25 km off |
| --- | --- | --- | --- |
| Before, when all were `site` | 516 | 119 (23%) | 65 (13%) |
| With the three signs that work everywhere | 460 | 92 (20%) | 43 (9%) |
| With all four signs | 368 | 0 | 0 |

The last line looks better than it is, because the fourth sign uses the same register.
In the USA 124 more mines are a `site`. For 45 of them the register has the name, but
not with this operator, so the mine we compared them with can be another one. For the
other 79 it does not have the name, so nobody checked them. For the rest of the world
nobody has measured it. The middle line is the only hint: there, about one in ten could
be over 25 km off.

**One exact list.** The version of the data is fixed in `ch4se/sources.py`, and so
is the SHA-256 of the list. If one letter in `sources.csv` is changed or a row is
lost, the engine refuses to read it. If a download is damaged, the command says so
and keeps the old list. For a new version of the data: change `PACKAGES` and run the
command. It saves nothing, but prints the new SHA-256. Put that in `SHA256`, run
it again and look at what changed in the list before you commit it.

The five files for the checks are fixed by their SHA-256 in the same way. If one of them
is replaced or taken away, the command stops, and `sources.csv` stays as it is and stays
good. That is most likely for the file of GEM. To make the list again, put old copies of
the five files in a folder and add `--checks FOLDER`. Or put the address and the SHA-256
of the new file in `CHECKS`. Then other sites can become `approximate`.

What to keep in mind:

- The list is not complete. Small, new and illegal sites can be missing.
- Climate TRACE says if a landfill is active or not. We leave that out. 1,529 of the
  landfills are not active, but they can leak for many years.
- Not every site is confirmed. Climate TRACE says so about the landfills from
  OpenStreetMap: "not every location in this dataset was confirmed".
- A position is one point, but a big mine is many km wide. We compared points with
  Wikidata, for sites with the same name. 20 of 22 landfills were less than 1.5 km
  apart. Of 185 coal mines that were a `site` then, 168 were less than 10 km apart and 12 more
  than 25 km. (This is without China, where Wikidata often copies GEM.) Of those 12, 7
  look like another mine with the same name. The other 5 are Savage, Dry Fork and
  Rawhide (USA, 54, 37 and 31 km), Kalinin (Ukraine, 41 km) and La Francia (Colombia,
  26 km). We do not know which point is right.
- We left out 4 coal mines with a wrong point. Jellinbah (Australia), Santa Maria and
  Sierra de Arcos (both Spain) have a point in the sea, over 3,000 km from their country.
  Weller (USA) has only whole degrees, and OpenStreetMap shows it 40 km from there.
- Some sites are on the list twice under two names. 507 sites share their exact
  point with another one. Most of them are a `town` or `approximate`.
- Many names say little, such as "Dump" or "Openstreetmap Landfill".

Sources. We kept one row per site and six columns, added `position`, cleaned the
names and rounded the positions:

- [Climate TRACE](https://climatetrace.org) emissions data, v5.10.0 (August 2026),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Coal mines: Piscopo,
  Tate, Mei and Lewis (2026), WattTime and Global Energy Monitor. Landfills:
  Runyan, Wu, Scheinwald et al. (2026), RMI and WattTime.
- Climate TRACE took every landfill from other lists: SINIR (Brazil, 3,886
  landfills), OpenStreetMap (3,373), INEGI (Mexico, 2,137), LMOP and GHGRP of the US
  EPA (1,831 and 1,229), GPW, which is Global Plastic Watch (1,642), E-PRTR of the
  European Environment Agency (1,027), Waste Atlas (272), GHGRP of Canada (117) and CATF (2). Some are on two or three
  of them. One more landfill has only its outline from OpenStreetMap.
- Mexico: Fuente: INEGI, Censo Nacional de Gobiernos Municipales y Delegacionales 2017
  ([terms](https://www.inegi.org.mx/inegi/terminos.html)). Climate TRACE and we changed
  the data, and INEGI has not approved this list.
- Canada: Contains information licensed under the Open Government Licence – Canada
  ([licence](https://open.canada.ca/en/open-government-licence-canada)).
- Europe: Source: European Environment Agency (EEA), European Pollutant Release and
  Transfer Register (E-PRTR). Climate TRACE and we changed the data.
- [Global Plastic Watch](https://www.globalplasticwatch.org/) (2021) found 1,642 of the
  landfills in satellite images. Its own
  [files](https://github.com/earthrise-media/plastics) are
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial.
  Climate TRACE gives the data on as CC BY 4.0.
- `sources.csv` contains information from
  [OpenStreetMap](https://www.openstreetmap.org/copyright)
  (© OpenStreetMap contributors, 3,374 landfills), which is made available here under
  the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
- We found the `approximate` coal mines with three more files. Global Energy Monitor,
  [Global Coal Mine Tracker](https://globalenergymonitor.org/projects/global-coal-mine-tracker),
  August 2026 release, [CC BY 4.0](https://globalenergymonitor.org/creative-commons-license).
  Borders of states and provinces: made with
  [Natural Earth](https://www.naturalearthdata.com/) 5.1.2, public domain.
  [Mine register of the USA](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp):
  Mine Safety and Health Administration (MSHA), 18 December 2026.
- We found the `approximate` landfills with the same borders and two more files.
  [Landfill list of the LMOP](https://www.epa.gov/lmop/lmop-landfill-and-project-database):
  US Environmental Protection Agency (EPA), September 2024.
  [Borders of the counties](https://www.census.gov/geographies/mapping-files/time-series/geo/kml-cartographic-boundary-files.html):
  US Census Bureau, 2021.

## What kind of leak it is

`ch4se/categories.py` puts a find into words. It downloads and saves nothing. Wrong
or contradicting input is a `ValueError`, never a guess.

    from ch4se import categories, places, sources

    known = categories.Known(sources.read_sources() + places.read_sites())
    near = categories.nearby(28.74, 77.16, known, radius_km=12)
    print(categories.source_type(near).words)

    landfill: Bhalaswa, less than 1 km away and 3 more inside 12 km. No other site with a
    known place on our lists is nearer. This is not proof of who leaks. Our lists have few
    or no wells, pipelines, refineries or terminals, and they miss other sites too. Of some
    landfills and coal mines they only know the town or a rough place, so one can be near
    without being named here.

`places.read_sites()` needs `requirements-places.txt` and the internet, and takes a
minute or more. Make `known` once and use it for every find: it checks the whole list, and
after that a find takes a few thousandths of a second.

- `source_type(near)` gives `oil and gas`, `coal mine`, `landfill`, `several possible`
  or `unknown` (no site on our lists inside the radius). One satellite pixel can be
  5.5 x 7 km, so sites of several types inside the radius are normal. Then it lists them
  all and picks none. Every answer says what the lists miss.
- A site whose `position` is `town` or `approximate` (see above) counts if its point is
  inside the radius. The words give it no distance and never call it the nearest. Sites
  with a real place are named first, nearest first. Then come the towns, and last the
  rough places, by name. At -23.4126, 148.577 in Australia they are:

      coal mine: Ensham Coal Mine, 9 km away, and 2 known only by a rough place. Where our
      lists only know a rough place, the distance is not known. This is not proof of who
      leaks. Our lists have few or no wells, pipelines, refineries or terminals, and they
      miss other sites too. Of some landfills and coal mines they only know the town or a
      rough place, so one can be near without being named here.

  And at -7.7792, -39.9382 in Brazil they start with:

      landfill: Bom Jardim Dump and 5 more, known only by town. Where our lists only know
      the town, the distance is not known. This is not proof of who leaks.

- The words never say "the nearest site", because two can be equally near. At 40.4703,
  -112.3564 in the USA two landfills are on the same point.
- Distances in the words are whole km, because a point on the lists can be some km from
  the part of the site that leaks. `near.sites` has the exact numbers. For a `town`
  or `approximate` the number there is only the distance to the town or the rough point,
  so the website must not show it.
- `size_class(low, middle, high)` takes tonnes per hour. It gives `below 0.1 t/h`,
  `super-emitter size (0.1 t/h or more)` or `ultra-emitter size (above 25 t/h)`. If the
  range crosses a limit it says so, such as
  `super-emitter size (0.1 t/h or more), maybe below 0.1 t/h`. No size gives `None`.
- `pattern(days_seen, days_with_view)` gives `seen on most clear days`,
  `seen on some clear days`, `seen on one clear day` or `too few clear days to say`. It
  uses the 95% Wilson range of the share of clear days with a leak. "Most" needs the
  whole range at 75% or more (12 of 12 days is enough, 11 of 11 is not). "Some" and
  "one" need the whole range below 90%.
- `fix_first(finds)` puts the most tonnes of methane per day first: middle size x 24
  hours x the share of clear days with a leak. Finds without a size go last, with
  `None`. Every find needs its own `id`, a text without line breaks, extra spaces or signs
  that do not show.

What to keep in mind:

- For oil and gas the lists only have compressor stations, processing plants and gas
  flares. Wells, pipelines, refineries and terminals are left out (a few come in as
  another kind, such as the processing plant Sturgeon Refinery), and sites of every kind
  are missing. So a find with only a landfill near it can still be a gas leak.
- A site known only by its town or a rough place can be inside the radius while its point
  is outside. Then the words can not name it, and the other way round they can name one
  that is far away. So every answer ends with a sentence about it. The towns are all
  landfills in Brazil, and the rough places are all coal mines.
- The point of a `site` can be wrong too, above all of a coal mine (see above). Then its
  distance in the words is wrong, and it may not be near at all.
- A wider radius finds more types. Use the distance the gas can really come from.
- Site names come from outside lists and can hold HTML. The website must show them as
  text, never as HTML.
- Super-emitter: the US EPA uses the word for "100 kg/hr of methane or greater" at or near
  an oil and gas site, found by remote detection
  ([40 CFR 60.5371b](https://www.law.cornell.edu/cfr/text/40/60.5371b)). We only take the
  size, and use it for every type. So it does not mean that the EPA calls this leak one.
  As of January 2, 2027 the rule is on hold until January 22, 2027, and on October 29, 2026
  the EPA
  [proposed to end the program](https://www.govinfo.gov/content/pkg/FR-2026-10-29/html/2026-22082.htm).
- Ultra-emitter: 25 t/h is "around" the detection limit that
  [Lauvaux et al. 2022](https://arxiv.org/abs/2105.06387) give for the TROPOMI satellite.
  They show smaller ones too. To use "above 25" as a class is our own reading.
- The 75% and 90% are our own choice.
- `pattern` and `fix_first` do not look at the order of the days. Whatever they say, the
  leak can be over by now.
- `fix_first` uses the plain share of days. A leak seen on its only clear day counts as
  there every day, so show the pattern next to it.

## Run the tests

    pytest              # quick tests, no internet
    pytest -m network   # downloads a real satellite image

## AI detector

`ch4se/detector.py` looks for a plume with a neural network. The UN made and
trained it, not us. `python -m ch4se.scan` runs it on every check. It needs
Python 3.12 or newer and about 2 GB of extra packages:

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

## Test on past leaks

[The results of our two tests](TEST-RESULTS.md) are on one page.

`ch4se/past_leaks.py` tests the engine on past days: how often does it find a
leak that was there, and how often does it raise a false alarm?

The days come from the UN's MARS-S2L lists, `train.csv`, `val.csv` and
`test.csv` in the same
[dataset](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) as the weights.
Their licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
does not fit the MIT licence of our code, so the full lists stay out of this
repository. Only the two newer places on the website, with one leak day each and a
few no-leak days, come from them. The
[main README](../README.md#credits-and-licences) credits them.

Keep the lists, and the pick and answer files made from them, in a folder outside
this repository. The tool refuses to save inside any git folder. Inside this
folder, with the AI packages installed:

    python -m ch4se.past_leaks pick --lists LISTS --out FOLDER/pick.json
    python -m ch4se.past_leaks run --pick FOLDER/pick.json --sha256 HASH --out FOLDER/answers.json
    python -m ch4se.past_leaks score --pick FOLDER/pick.json --results FOLDER/answers.json --json FOLDER/score.json

1. `pick` takes the places in `test.csv` that are not in the two lists the
   network was made with, and not within 5 km of a place in them. Of each place
   with a leak it takes one leak day and, if there is one, one no-leak day. The
   draw is fixed (seed 2027), so everybody gets the same days. Cloudy days stay
   in. It prints a SHA-256, a fingerprint of the file. It never replaces a file
   that has other content.
2. `run` only accepts the file with that fingerprint. It asks our own maths and
   the UN's network about each day, and never tells them what the UN saw. It
   saves after every day, so after a stop the same command goes on where it was.
   Days that failed, for example because the internet was down, are tried again
   after the days that were never asked. `--limit 10` stops after ten days. Only
   one run at a time can use a file of answers; the empty `.lock` file beside it
   is for that. This step needs a Mac or Linux.
   Each answer also saves the catalogue IDs of the two satellite images it used,
   or `null` for an image that was not loaded.
3. `score` compares the answers with the UN's labels. "Both" is an alarm if both
   say leak, "either" if at least one does. Every percentage has its 95% Wilson
   interval. `--json` makes a new file or replaces an earlier score, and nothing
   else. If any file in `ch4se/` has changed since `run`, it prints a note: the
   table then says how the older version did, not the code you have now.

The main figure is the alarms out of all days with a picture. "Can't tell" counts
as a day without an alarm. Errors, days not run and days without a picture stand
beside it. The second figure is the alarms out of the judged days only, those
with an alarm or a "no leak". It leaves out the "can't tell" days, so the leaks
found look better and the false alarms look worse. For example, 6 leaks found, 1
missed and 26 "can't tell" is 18% in the main figure and 86% in the second. We
chose the main figure before we ran the real test. The `--json` file has both.

Both answers need an earlier day to compare with. The tool chooses it from the
pictures alone: 1 to 90 days earlier, same satellite tile and orbit, and the
fewest hidden pixels in the 2 km square around the place. If days tie, it takes
the latest. If a day has more than one picture, both checks get the same one.
Without a usable earlier picture, the day counts as "no picture".

Our saved real run was made with an older version of the engine, before commit
`19c46b4`. In that version each check looked up its own picture of a day. We
later compared the two lookups for all 65 days, and they chose the same picture
every time, so the two lookups did not change that run's results.

To try the tool without touching the real test, add `--practice 6` to `pick`. It
then takes 6 places from `train.csv`, more than 20 km from every place of the
real test. The network learned from those places, so the result is not a score.

Limits:

- A leak counts as found (a "hit") if there is any alarm in the area. We do not
  compare the alarm with the outline that the UN drew.
- In `ch4se.scan`, only our own maths can make a result `leaking`. The network's
  alarm never does. So "UN network", "both" and "either" are not what a scan
  reports as `leaking`.
- "Our maths" can differ from a scan too. For a scan, whoever starts it chooses
  the clean day, by hand or with a program. This test picks that day itself.
- Three pairs of places are only 1.6 to 2 km apart, so the places are not fully
  independent.
- The UN marked 64 of the 65 picked days as clear, so the test says little about
  cloudy days.
- The day to compare with may have a leak too. That can hide a leak.
- For 17 of the 33 leak days and 24 of the 32 no-leak days, the UN had seen a
  plume at the same place in the 90 days before. So on those days, the day we
  compare with is more likely to have a leak too.
- "No leak" means that the UN saw none. Small leaks may be missed there, so some
  "false alarms" may be real.
- The network learned from L1C images and we give it L2A images.
- Our free picture catalogue lacks some days. They count as "no picture".
- The places are ones where the UN found a leak at least once. The result says
  little about other kinds of places.
- The test is small, so look at the interval and not only at the percentage.
