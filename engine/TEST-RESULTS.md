# How well does our leak finder do?

The UN's network found a bit more than half of the listed leaks, and most of the
big ones (5 tonnes of methane an hour or more). Our own maths finds few. Before
[the engine change](#the-newer-engine), under 5 tonnes an hour it found 0 of 16
leaks in test 1 and 1 of 22 in test 2. With the change it found 11 of 63 leaks
of all sizes, instead of 8.

We asked both about past days, and compared the answers with the UN's lists.
Each question was about one place on one past day. Each day is listed with a leak
or without one.

Test 1 was run with the `past_leaks.py` tool in this repo. Test 2 used extra
scripts that are not in this repo, so test 2 can't be repeated from the repo
alone.

| Test | Who answered | Leaks found | 5 t/h or more | False alarms | Can't tell (leak / no-leak days) |
|---|---|---|---|---|---|
| 1 (1 January 2027) | UN's network | 18 of 33 (38–70%) | 13 of 17 | 2 of 32 (2–20%) | 2 / 9 |
| 1 (1 January 2027) | Our maths | 4 of 33 (5–27%) | 4 of 17 | 1 of 32 (1–16%) | 23 / 25 |
| 2 (2 January 2027) | UN's network | 17 of 30 (39–73%) | 7 of 8 | 2 of 30 (2–21%) | 3 / 11 |
| 2 (2 January 2027) | Our maths | 4 of 30 (5–30%) | 3 of 8 | 0 of 30 (0–11%) | 15 / 21 |

Brackets are 95% ranges (Wilson). A false alarm is an alarm on a day listed
without a leak. "Can't tell" counts as no alarm.

## The newer engine

When the patch at the source has at least 20 pixels, the engine now also joins
other patches of at least 20 pixels within 60 m of it. It stops there: a patch
that is only near an added patch is left out. Before running it, we fixed this
rule and the pass mark: at most one more false alarm than before.

We ran it once on the same 125 days as tests 1 and 2 together (63 leak days, 62
no-leak days), only with our own maths, without the UN's network.

| Our maths | Leaks found | False alarms |
|---|---|---|
| Before the change | 8 of 63 (7–23%) | 1 of 62 (0–9%) |
| After the change | 11 of 63 (10–29%) | 1 of 62 (0–9%) |

Adding the two tests here only serves to compare before with after on the same
days. Three more leaks are too few to claim that the engine got better in
general, and these days were used before, so this is not a fresh test. The
problem was seen at a site in Algeria: on one day a small gap cut the plume off
from its source, so the day came out "unclear". None of the 125 days is at that
site. We used extra scripts that are not in this repo, so this can't be repeated
from the repo alone.

## What we tried and did not build

Test 2 also tried two changes, with the rule for accepting them fixed
beforehand: more leaks and no more false alarms. Giving the network its own
image type (L1C) found 16 leaks instead of 17, with 4 false alarms instead of 2.
Comparing our maths with up to five earlier days instead of one found 5 leaks
instead of 4, with 1 false alarm instead of 0. Neither passed, so we built
neither.

Giving the network several earlier days did not reach test 2. In a practice test
on 40 other days, its best version found 11 of 20 leaks instead of 12, with the
same false alarms (1 of 20). All 40 of those days are at places within 5 km of
places the network learned from.

## What these numbers do not show

- The network may look better in test 2 than it is. All 30 leak places and 15 of
  the 30 no-leak places there are within 5 km of places it learned from. In test
  1, no place is.
- "No leak" in the UN's list does not prove that there was none.
- About half of the test days had a leak. In real use far fewer do, so a much
  larger share of the alarms will be false.
- The numbers of days are small. Add the two tests together only to compare
  before with after.
- The first table is from before the change in "The newer engine". The results
  after that change are in that section.
- A person must check every alarm.

## Credit

The network is the UN's, not ours. The detector and the lists of leak days are
MARS-S2L by the UN's International Methane Emissions Observatory
([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)), from
the [MARS-S2L dataset](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L).
