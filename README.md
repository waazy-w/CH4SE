# CH4SE

CH4SE (say "methane chase") looks for huge methane leaks in free satellite images and shows the evidence.

**See it live: https://imwaazy.github.io/CH4SE/**

| Photo | Methane picture |
| --- | --- |
| ![Satellite photo of orange desert with a few tracks and a road](data/images/hassi-messaoud-2019/2019-11-20-photo.png) | ![Dark picture of the same place with a bright streak running north from the centre](data/images/hassi-messaoud-2019/2019-11-20-methane.png) |

Hassi Messaoud oil field, Algeria, 20 November 2019. Both pictures show the same area, 10 km by 10 km. The photo looks normal. In the methane picture, a bright streak starts at the centre and runs north. It matches the leak that scientists published. The other bright spots may not be methane: changes on the ground or noise can look bright too. Dark areas can mean little signal or missing data.

Scientists [published this leak in 2021](https://amt.copernicus.org/articles/14/2771/2021/). Our code saw it again. We did not discover it.

Image credit: Contains modified Copernicus Sentinel data 2019.

Made by two students for the 12 Days of AI hackathon. Track: AI for Planet.

## Why it matters

- Methane has caused [around 30% of the rise in global temperatures](https://www.iea.org/reports/global-methane-tracker-2025) since the Industrial Revolution.
- Over 20 years it is [about 80 times more potent than CO2](https://www.globalmethanepledge.org/).
- A [small number of large sources](https://arxiv.org/abs/2511.21777) cause an outsized share of methane emissions. Finding those few is worth a lot.

## How it works

1. **Get the images.** Our code downloads free Sentinel-2 satellite images of a place. No account is needed.
2. **Compare two days.** Methane absorbs some infrared light that our eyes can't see. The code compares the day with a clean day at the same place. For the leak above, we picked that day by hand. For the two newer places, a program picked a day when the UN's list shows no leak. Extra methane makes the ground look darker in that light. Our methane picture draws those spots bright. A [day picker](engine/README.md#pick-the-days) can now suggest both days, but it does not check the earlier day for leaks.
3. **Check the shape.** Does a large patch reach the source? The answer is "leaking", "no leak seen" or "unclear".
4. **Estimate the size.** With the wind speed, the code works out a low and a high number of tonnes per hour. If the wind or the image is not good enough, it gives no size and says why.
5. **Ask a neural network.** If its extra packages are installed, a network trained by the UN looks at the same two days and, when it can, raises an alarm or not. An alarm never makes a result "leaking", but it turns "no leak seen" into "unclear".

The website then shows the photo, the methane picture and the result. Days we have not checked show only a photo.

**Who made what.** The neural network is [MARS-S2L](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L), made by the UN Environment Programme's International Methane Emissions Observatory and its partners. We did not make or train it. The comparison and size methods come from [published research](https://amt.copernicus.org/articles/14/2771/2021/). With a lot of help from AI tools, we built the code that reads the images, compares the days, checks the plume's shape, gives the size range and saves the evidence, and we built the website.

**Where it stands.** The website has three places. At the one above, our code says `leaking` on 4 of 18 days. The two newer places are near Zallaq in Bahrain and south of Midkiff in Texas, with one day each in 2024. Our code says `leaking` on one and `unclear` on the other. Checks don't start by themselves. The goal is to keep checking each leak until it stops, but that is not built yet. The [plan](PLAN.md) shows what comes next.

**Where the newer places come from.** We did not discover them. The UN observatory's [published list](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) shows a leak at each of them on that day. Our tool scanned 20 places from that list. We kept the two where the streak in the methane picture is easiest to see. AI agents looked at the pictures. No person has confirmed them yet. Because we picked these places, they say nothing about how often our tool is right. The [test results](#how-well-it-works) do. They are not fully separate from these places: Midkiff is also one of the 33 places in the test below, on two other days. Zallaq is in our [second test](engine/TEST-RESULTS.md), on one other day, a leak day.

Not everything bright in these two methane pictures is methane: in Bahrain the bright dots are probably something else, and in Texas the straight line beside the streak is a road and the half circles are farmland. Part of the Texas streak itself, 189 of its 685 pixels, runs along a dirt track. The pictures do not settle whether that part is methane.

The `leaking` in Texas depends on the clean day. We tried four days in 2024 when the UN's list shows no leak. Two gave `leaking`: 9 August, the one we use, and 19 August. Two gave `no_leak_seen`: 30 June and 15 July. So this result is weaker than one that holds with every clean day.

## How well it works

Our own check's numbers are from an older version; the UN network's part did not change. See the [newer result of our own check](engine/TEST-RESULTS.md#the-newer-engine).

We ran 65 checks at 33 places across 54 dates in 2024. A check is one place on one date. In every check, the network and our own check used the same satellite images. The checks come from the [published test list](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) of the UN network. A fixed random seed drew them from that list before the run, using only Sentinel-2 days and only places with a listed leak: one day with a leak at each place, and one day without if the list had one. That gave 33 checks with a leak and 32 without. None of the places is in the network's training or validation list, or within 5 km of a place that is. For this test a program, not a person, picked the earlier day to compare with: the one with the least cloud or missing data. It did not check that day for leaks. In 11 of the 65 checks, the UN's list shows a leak on the comparison day too, and that can hide a leak.

| | UN network, run by our code | Our own comparison and shape check |
| --- | --- | --- |
| Leaks found in checks with a leak | 18 of 33 (55%) | 4 of 33 (12%) |
| Leaks of 5 tonnes per hour or more | 13 of 17 | 4 of 17 |
| Smaller leaks | 5 of 16 | 0 of 16 |
| False alarms in checks with no leak | 2 of 32 | 1 of 32 |
| Checks with no clear answer | 11 of 65 | 48 of 65 |

- **The better result is not ours.** We did not make the network. We only ran it on our images.
- **Our own check did badly.** It could not tell in most checks, and it found no leak that the network missed.
- **The test is small.** The 95% interval for the network's 55% runs from 38% to 70%.
- **"No leak" means the UN's list shows none that day.** A small leak could be missing from the list.

## What it can't do

- **It misses many leaks, most of all smaller ones.** In our test, our own check found none under 5 tonnes per hour, and the network found 5 of 16. At two oil and gas sites, [researchers detected leaks](https://amt.copernicus.org/articles/14/2771/2021/) as small as roughly 3 tonnes per hour (2.6 at one, 3.5 at the other; Varon et al. 2021, section 3.5). Patchy ground, like farmland or towns, makes a plume harder to see. We haven't measured CH4SE's own detection limit yet.
- **It can't see through clouds.** Even a small cloud can hide a leak.
- **A result is not proof.** Ground that changed between the two days can look like methane. A person has to check the pictures.
- **"No leak seen" does not mean there is no leak.**
- **The size is always a range,** and the real number can still be outside it. The leak above has no size on 20 November: the wind was too light.
- **Our own check is tuned on very little.** We set its limits by hand, mostly on the Algerian place above.
- **The network may do worse for us than for its makers.** It learned from images of a slightly different type (L1C, ours are L2A). The Algerian leak was in its training data, so a hit there is not a fair test and says nothing about accuracy. Its high score at Zallaq may be flattering too: three places it was trained on are within 5 km, the nearest about 3.3 km away.

## Run it

You need Python 3.10 or newer and internet. This checks the leak above again:

```bash
git clone https://github.com/imwaazy/CH4SE.git
cd CH4SE/engine
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ch4se.scan --id hassi-messaoud-2019 --name "Hassi Messaoud, Algeria" --lat 31.6585 --lon 5.9053 --date 2019-11-20 --clean 2019-10-06 --source-url https://amt.copernicus.org/articles/14/2771/2021/ --data /tmp/ch4se-test
```

With the basic install it should say `leaking` and save the pictures in `/tmp/ch4se-test/images/`. It warns that the size and AI packages could not be loaded, and says `no size`. This is expected.

The website shows the stored results in `data/`, not this test scan. To see the website, go to the main folder and start a small server:

```bash
cd ..
python3 -m http.server 8000
```

Then open http://localhost:8000/.

The leak size and the neural network need about 2 GB of extra packages and Python 3.12 or newer. The [engine notes](engine/README.md) explain both, and how to run the tests.

## Credits and licences

- **Satellite images:** Contains modified Copernicus Sentinel data 2019, 2020 and 2024. Found through [Earth Search](https://element84.com/earth-search/) by Element 84.
- **Wind:** [Weather data by Open-Meteo.com](https://open-meteo.com/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We change it: we estimate the wind between the hourly values. The free service is for non-commercial use.
- **Map:** [MapLibre GL JS](https://github.com/maplibre/maplibre-gl-js) (BSD-3-Clause), [OpenFreeMap](https://openfreemap.org/) © [OpenMapTiles](https://openmaptiles.org/), data from [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL).
- **Night lights:** The globe uses [NASA Black Marble, 2016](https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps/). We converted the imagery into map tiles and a preview image.
- **Map relief and place search:** Made with [Natural Earth](https://www.naturalearthdata.com/).
- **Leak list:** The newer places and their days come from the [MARS-S2L dataset](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) by UNEP's International Methane Emissions Observatory, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial.
- **Coal mines and landfills:** `engine/sources.csv` is made from [Climate TRACE](https://climatetrace.org) v5.10.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We changed it: [what we did and who made it](engine/README.md#known-coal-mines-and-landfills). It contains information from [OpenStreetMap](https://www.openstreetmap.org/copyright) (© OpenStreetMap contributors, 3,374 landfills), which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). Landfills in Mexico: Fuente: INEGI, Censo Nacional de Gobiernos Municipales y Delegacionales 2017, changed. In Canada: Contains information licensed under the Open Government Licence – Canada. In Europe: Source: European Environment Agency (EEA), European Pollutant Release and Transfer Register (E-PRTR), changed. Some landfills were found by [Global Plastic Watch](https://www.globalplasticwatch.org/). Its own [files](https://github.com/earthrise-media/plastics) are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial. Climate TRACE gives the data on as CC BY 4.0. We checked the coal mines with: Global Energy Monitor, [Global Coal Mine Tracker](https://globalenergymonitor.org/projects/global-coal-mine-tracker), August 2026 release, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); [Natural Earth](https://www.naturalearthdata.com/); [Mine register of the USA](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp) (MSHA). We checked 2,704 of the landfills with: Natural Earth; [Landfill list of the LMOP](https://www.epa.gov/lmop/lmop-landfill-and-project-database), US Environmental Protection Agency (EPA); [Borders of the counties](https://www.census.gov/geographies/mapping-files/time-series/geo/kml-cartographic-boundary-files.html), US Census Bureau.
- **Neural network:** [MARS-S2L code](https://github.com/UNEP-IMEO-MARS/marss2l) (LGPL-3.0) and [weights](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial) by UNEP's International Methane Emissions Observatory. [Paper](https://arxiv.org/abs/2511.21777). The weights are not in this repository.
- **Method:** Varon et al., [High-frequency monitoring of anomalous methane point sources with multispectral Sentinel-2 satellite observations](https://amt.copernicus.org/articles/14/2771/2021/), 2021. Wind errors: [Varon et al., 2018](https://amt.copernicus.org/articles/11/5673/2018/).

Our own code is under the [MIT licence](LICENSE). That does not cover the images, data, map or network above, and not the list of coal mines and landfills in `engine/sources.csv`.
