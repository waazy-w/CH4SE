# CH4SE

CH4SE (say "methane chase") looks for huge methane leaks in free satellite images and shows the evidence.

**See it live: https://waazy-w.github.io/CH4SE/**

| Photo | Methane picture |
| --- | --- |
| ![Satellite photo of orange desert with a few tracks and a road](data/images/hassi-messaoud-2019/2019-11-20-photo.png) | ![Dark picture of the same place with a bright streak running north from the centre](data/images/hassi-messaoud-2019/2019-11-20-methane.png) |

Hassi Messaoud oil field, Algeria, 20 November 2019. Both pictures show the same area, 10 km by 10 km. The photo looks normal. In the methane picture, a bright streak starts at the centre and drifts north. That is the leak. Other bright spots are most likely ground that changed or noise. Black here means no sign of methane.

Scientists [published this leak in 2021](https://amt.copernicus.org/articles/14/2771/2021/). Our code saw it again. We did not discover it.

Image credit: Contains modified Copernicus Sentinel data 2019.

Made by two students for the 12 Days of AI hackathon. Track: AI for Planet.

## Why it matters

- Methane has caused [around 30% of the rise in global temperatures](https://www.iea.org/reports/global-methane-tracker-2025) since the Industrial Revolution.
- Over 20 years it is [about 80 times more potent than CO2](https://www.globalmethanepledge.org/).
- A [small number of large sources](https://arxiv.org/abs/2511.21777) cause an outsized share of methane emissions. Finding those few is worth a lot.

## How it works

1. **Get the images.** Our code downloads free Sentinel-2 satellite images of a place. No account is needed.
2. **Compare two days.** Methane absorbs some infrared light that our eyes can't see. The code compares the day with a clean day at the same place, which we pick by hand. Extra methane makes the ground look darker in that light. Our methane picture draws those spots bright.
3. **Check the shape.** Does a large patch reach the source? The answer is "leaking", "no leak seen" or "unclear".
4. **Estimate the size.** With the wind speed, the code works out a low and a high number of tonnes per hour. If the wind or the image is not good enough, it gives no size and says why.
5. **Ask a neural network.** A network trained by the UN looks at the same two days and raises an alarm or not. For now this is a separate step, so the website shows no AI result yet.

The website then shows the photo, the methane picture and the result. Days we have not checked show only a photo.

**Who made what.** The neural network is [MARS-S2L](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L), made by the UN Environment Programme's International Methane Emissions Observatory and its partners. We did not make or train it. The comparison and size methods come from [published research](https://amt.copernicus.org/articles/14/2771/2021/). With a lot of help from AI tools ([see below](#how-we-used-ai)), we built the code that reads the images, compares the days, checks the plume's shape, gives the size range and saves the evidence, and we built the website.

**Where it stands.** The website has one leak so far, the one above. A person starts every check. The goal is to keep checking each leak until it stops, but that is not built yet. The [plan](PLAN.md) shows what comes next.

## What it can't do

- **It only sees very large leaks.** The method we use finds leaks of [about 3 tonnes per hour or more](https://amt.copernicus.org/articles/14/2771/2021/), and only over even ground. Bright, dry desert works best.
- **It can't see through clouds.** Even a small cloud can hide a leak.
- **A result is not proof.** Ground that changed between the two days can look like methane. A person has to check the pictures.
- **"No leak seen" does not mean there is no leak.**
- **The size is always a range,** and the real number can still be outside it. The leak above has no size.
- **We have not measured our own accuracy yet.** We set the limits by hand, mostly on this one place.
- **The network may do worse for us than for its makers.** It learned from images of a slightly different type (L1C, ours are L2A). The Algerian leak was in its training data, so a hit there is not a fair test.

## Run it

You need Python 3.10 or newer and internet. This checks the leak above again:

```bash
git clone https://github.com/waazy-w/CH4SE.git
cd CH4SE/engine
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ch4se.scan --id hassi-messaoud-2019 --name "Hassi Messaoud, Algeria" --lat 31.6585 --lon 5.9053 --date 2019-11-20 --clean 2019-10-06 --source-url https://amt.copernicus.org/articles/14/2771/2021/
```

It should say `leaking` and save the pictures in `data/images/`. It also warns that the size packages could not be loaded and says `no size`. This is expected with the basic install. To see them on the website, go to the main folder and start a small server:

```bash
cd ..
python3 -m http.server 8000
```

Then open http://localhost:8000/.

The leak size and the neural network need about 2 GB of extra packages and Python 3.12 or newer. The [engine notes](engine/README.md) explain both, and how to run the tests.

## Credits and licences

- **Satellite images:** Contains modified Copernicus Sentinel data 2019. Found through [Earth Search](https://element84.com/earth-search/) by Element 84.
- **Wind:** [Weather data by Open-Meteo.com](https://open-meteo.com/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We change it: we estimate the wind between the hourly values. The free service is for non-commercial use.
- **Map:** [MapLibre GL JS](https://github.com/maplibre/maplibre-gl-js) (BSD-3-Clause), [OpenFreeMap](https://openfreemap.org/) © [OpenMapTiles](https://openmaptiles.org/), data from [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL).
- **Map relief and place search:** Made with [Natural Earth](https://www.naturalearthdata.com/).
- **Neural network:** [MARS-S2L code](https://github.com/UNEP-IMEO-MARS/marss2l) (LGPL-3.0) and [weights](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial) by UNEP's International Methane Emissions Observatory. [Paper](https://arxiv.org/abs/2511.21777). The weights are not in this repository.
- **Method:** Varon et al., [High-frequency monitoring of anomalous methane point sources with multispectral Sentinel-2 satellite observations](https://amt.copernicus.org/articles/14/2771/2021/), 2021. Wind errors: [Varon et al., 2018](https://amt.copernicus.org/articles/11/5673/2018/).

Our own code is under the [MIT licence](LICENSE). That does not cover the images, data, map or network above.

## How we used AI

AI tools did much of the work. Claude (Claude Code) wrote most of the engine code and its tests, helped plan, checked the work and helped write this page. Codex wrote most of the website code, and [this list](web/AI-use.md) says which parts. The team made the decisions.
