# CH4SE plan

AI finds huge methane leaks in free satellite images, proves them, and keeps checking until they stop.

- Repo: https://github.com/waazy-w/CH4SE
- Track: AI for Planet
- Deadline: January 13, 2027, 11:45pm Central (January 14, 2:45pm Japan time). We submit on January 12.
- Only the 2-4 minute video is scored, so every phase must produce something we can film.

## Who owns what

| | Teammate A: the engine | Teammate B: the website |
|---|---|---|
| Folder | `engine/` | `web/` |
| Job | Satellite images in, leak evidence out | Turns the evidence into a story anyone understands |
| Tools | Python | A static website, no server or login |

Nobody edits the other person's folder. The two halves meet in one place, `data/`: the engine writes it, the website reads it.

## The shared file

`data/leaks.json`, agreed in phase 0. Changing its shape later needs both of us.

```json
[
  {
    "id": "hassi-messaoud-2019",
    "name": "Hassi Messaoud, Algeria",
    "lat": 31.6585,
    "lon": 5.9053,
    "source_url": "https://amt.copernicus.org/articles/14/2771/2021/",
    "checks": [
      {
        "date": "2019-11-20",
        "status": "leaking",
        "confidence": null,
        "tonnes_per_hour": null,
        "tonnes_low": null,
        "tonnes_high": null,
        "size_note": null,
        "photo": "images/hassi-messaoud-2019/2019-11-20-photo.png",
        "methane": "images/hassi-messaoud-2019/2019-11-20-methane.png",
        "checked_by_person": false
      }
    ],
    "report": null
  }
]
```

`status` is `leaking`, `no_leak_seen` or `unclear`. `no_leak_seen` means we looked and saw no leak, which does not prove there is none. `null` means not filled in yet.

- `confidence` goes from 0 to 1. Any size, picture, confidence or report can be missing.
- Picture and report paths are inside `data/`.
- The photo and methane picture of one check cover the same area at the same pixel size, so switching between Normal and Infrared lines up.
- With a size, `size_note` holds the warning that must be shown next to the number. When a leak has no size it says why. Otherwise it is `null`. The older sample entry does not have the key yet.
- One exception to the folder rule: B writes `data/reports/` in phase 3.

## Phases

One short branch per phase. Merge both before the next phase starts.

### Phase 0: Setup, January 1-2

- A, `setup/shared-data`, merges first: folders, `data/leaks.json` with sample data, this plan.
- A also switches on GitHub Pages from `main`, so B's site gets a public link at /web/.
- B, `setup/website`: a bare site that loads the sample data and is live on a public link.
- Done when: the live site shows one sample leak.

### Phase 1: See a leak, January 3-5

- A, `engine/scan`: give it a place and a date, get the photo, the methane picture and a line of data.
- B, `web/map`: world map of leaks, and a leak page with Normal and Infrared buttons that switch between the photo and the methane picture.
- Done when: the real 2019 Algeria leak is on the live site.

### Phase 2: Add the AI, January 6-8

- A, `engine/ai-detector`: run the UN's open detector, estimate leak size as a range, and measure how often it is right on known leak days and known clean days.
- B, `web/chase`: the timeline. Play the dates, watch the plume move, see the count of days between first and last sighting.
- Done when: the AI marks the leak days and we have a table of its hits and mistakes.
- The detector is a neural network the UN already trained (`marss2l`). We run it, we do not train it, and we say so in the video.
- Test it on images it was not trained on, or the accuracy number is not fair. The Algeria leak may be in its training data, so check.
- If the detector will not run by the end of January 7, train a small neural network on part of the open dataset instead.

### Phase 3: Make it real, January 9-10

- A, `engine/more-sites`: about 10 known leak sites with recent dates. A person checks every result.
- B, `web/report`: an AI-written evidence report for each leak, with sources, limits and a print button.
- Done when: every leak on the site is checked by a person and has a report.
- **No new features after January 10.**

### Phase 4: Video and submission, January 11-12

- A, `docs/submission`: README, Devpost text, accuracy table, how we used AI, credits and licences.
- B, `docs/video`: script, screen recordings, final polish on the site.
- Together: record the voice, edit, watch it once with somebody who knows nothing about it.
- Submit on January 12. January 13 is only for emergencies.

## Working rules

1. Start every branch from a fresh `main`.
2. Open the pull request when the "done when" line is true, with a screenshot.
3. The other person opens the site or runs the command before approving.
4. Review the same day, because one approval is required and nobody can approve their own.
5. Never commit passwords or API keys. The repo is public. Reports are written on our own computer and saved as files, so the website needs no key.
6. Do not commit the UN dataset or model. It is about 100 GB and for non-commercial use with credit. Download only what we need.

## First test results, January 1

- Hassi Messaoud, no AI: plume easy to see on October 31, November 20, November 30 and December 5, 2019. Weak plume on October 11, November 18 and March 12, 2020. Five 2020 dates are unclear. Six dates outside the leak show no plume.
- Published leak period: October 9, 2019 to August 9, 2020.
- Korpezhe, Turkmenistan: plumes on June 24 and 29, 2018, and June 14 is uncertain. We missed June 19, which the paper found. Eight 2019 dates showed nothing convincing, with heavy stripes in the pictures.
- False signals come from roads, haze and ground that changed since the clean date.
- About 22 seconds per check. Only the November 20 pictures from this test are in the repo.

## Honesty rules, because judges may check

- Say "we detected a known leak again" unless we really found a new one.
- Never name a company as guilty. Name the place and link the source.
- Count days between sightings. Do not claim it leaked every day in between.
- Always show the size as a range.

## Prompts to paste

**A, phase 1:** "Read PLAN.md. Work only in `engine/` and `data/`, on branch `engine/scan`. Build a Python command that takes a latitude, longitude, leak date and clean reference date, reads free Sentinel-2 L2A images from the Earth Search STAC API, and applies the multi-band multi-pass method from Varon et al. 2021. Save a true-colour photo and a methane picture at the same scale, and add the check to `data/leaks.json` in the agreed shape. Test it on Hassi Messaoud, 31.6585, 5.9053: November 20, 2019 against October 6, 2019 must show a plume, and September 1, 2019 must not. Show me both pictures."

**B, phase 1:** "Read PLAN.md. Work only in `web/`, on branch `web/map`. Build a static site that reads `data/leaks.json`. Home page: a dark world map with one glowing dot per leak. Clicking a dot opens a leak page with a drag slider between the satellite photo and the methane picture, plus place, date, status and source link. Keep it simple, with lots of space and few words. It must work on a phone. Handle a missing size or picture without breaking. Show me screenshots of both pages."

## Video outline

1. An ordinary desert photo. "Nothing to see here."
2. Switch to Infrared. The plume appears. "This is methane. You can't see it, and neither could they."
3. Play the dates. The plume swings with the wind, and it is still there five weeks later (October 31 to December 5, 2019). Say "months" only if the AI confirms the weaker 2020 dates.
4. Why it matters, and that only about 12% of UN satellite alerts got a response in 2025.
5. How our AI finds it, how often it is right, and where it fails.
6. The report, the other sites, and the live link.
