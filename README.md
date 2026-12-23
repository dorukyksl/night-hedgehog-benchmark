# How often does a night camera miss a hedgehog?

In 2021, 18 robot mowers were tested with dead hedgehogs, and every one of them
had to touch the hedgehog to notice it
([Rasmussen et al., 2021](https://doi.org/10.3390/ani11051191)). Newer mowers
have cameras, and some makers say these also see hedgehogs at night
([example](https://www.husqvarna.com/uk/learn-and-discover/pro-robotics-news-article)).
I could not find a public number for how often such a camera misses one. This
project measures it for a few methods on public trail camera pictures and asks
what fewer misses cost in needless stops.

Only software and public data are used. **No robot mower was tested**, neither
from Husqvarna nor from anyone else, and this work has no connection to any
manufacturer. The pictures come from trail cameras in New Zealand. The numbers
compare methods and show what makes a hedgehog hard to see. They do not describe
any product.

![Missed hedgehogs against needless stops](results/figures/tradeoff.png)

*Night pictures. Each line shows what a method can do at every threshold, lower
left is better. The dots are the thresholds chosen beforehand on other camera
sites, for 5 % needless stops.*

## Results

The third network, tested on pictures that no network had scored before:

| 385 night pictures of hedgehogs, 38 camera sites, mean of three training runs | first network | second | **third** |
|---|---|---|---|
| missed, robot stops only for hedgehogs | 26.5 % | 18.5 % | **15.9 %** |
| the same, clear hedgehogs only (238) | 11.9 % | 7.1 % | **5.7 %** |
| missed, robot stops for any animal | 19.7 % | 18.1 % | **12.4 %** |
| the same, clear hedgehogs only | 7.3 % | 6.9 % | **2.7 %** |

A clear hedgehog is one that MegaDetector finds and that takes up more than 15 % of
the picture height. The stop threshold was fixed on other camera sites, so that 5 % of
the pictures without a hedgehog stop the robot. On the fresh pictures from new
sites the networks then stopped needlessly in 5.4, 4.2 and 4.9 % of them.

Compared with the second network, the third misses 2.6 points less when it stops
only for hedgehogs (95 % interval 1.1 to 4.2) and 5.7 points less when it stops for
any animal (4.0 to 7.5). For clear hedgehogs the first gain is not certain (1.4
points, -0.8 to 3.6), the second is (4.2 points, 2.2 to 6.5).

All methods on all test pictures, 1,165 hedgehogs from 76 camera sites, none used in
training. The brackets are 95 % intervals. Some pictures labelled hedgehog show none, so
the miss rates are probably too high ([more on this](#where-it-misses)).

If the robot should stop **only for hedgehogs**, a cat, rabbit, rat or possum
that stops it counts as a needless stop:

| method | missed, new sites | needless stops there | missed, unseen project | needless stops there |
|---|---|---|---|---|
| CLIP, not trained on this task | 74 % (65 to 82) | 6.4 % | 34 % (27 to 42) | 23 % |
| first small network, fine-tuned | 32 % (25 to 39) | 3.5 % | 22 % (17 to 26) | 12 % |
| second small network | 19 % (13 to 25) | 3.9 % | 16 % (12 to 20) | 16 % |
| **third small network** | **17 % (11 to 21)** | 5.6 % | **14 % (11 to 18)** | 9.8 % |
| the third network in int8 | 16 % (11 to 21) | 6.6 % | 12 % (8 to 16) | 12 % |

If it may stop **for any animal**, only stops for empty pictures are needless:

| method | missed, new sites | needless stops there | missed, unseen project |
|---|---|---|---|
| CLIP, not trained on this task | 64 % (54 to 73) | 9.6 % | 22 % (16 to 29) |
| MegaDetector | 14 % (9 to 17) | 6.8 % | 23 % (18 to 28) |
| first small network, fine-tuned | 23 % (16 to 29) | 7.4 % | 12 % (9 to 17) |
| second small network | 19 % (13 to 25) | 2.5 % | 15 % (11 to 19) |
| **third small network** | 15 % (10 to 20) | 5.2 % | **10 % (7 to 14)** |
| the third network in int8 | 14 % (9 to 19) | 6.8 % | 8 % (5 to 12) |

**Three networks, and how blind the test is.** The first network was finished before
I opened the test pictures. It missed small hedgehogs most often, so the second one
sees the picture at 640 x 384 instead of 416 x 256. It still missed some hedgehogs that
anyone can see, so I trained a third. By then I had seen the test results twice.
Before the third network I therefore drew fresh pictures from moments that no
earlier draw had used, and wrote down which number would decide. Then I scored them once
with all three networks. They are new pictures but mostly not new places: they come from
the same test sites and the same unseen project. All settings of all networks were chosen
on the validation sites.

What I take from this:

- **Stopping for any animal is the safer rule, and it costs little.** The third network
  then misses 2.7 % of the clear hedgehogs on the fresh pictures, instead of 5.7 %. The
  threshold is lower, so in the reported run cats, rabbits, rats and possums stop the robot in
  10 instead of 7 % of their pictures on new sites and in 13 instead of 10 % on the unseen
  project.
- **Several networks together overlook less than one.** On the validation sites, averaged
  over needless stop rates from 2 to 20 %, one second network missed 17.1 %. The mean
  answer of five networks missed 14.5 %. Five networks are too slow for a robot, so the
  third network is a single one that learned from the labels and from those five. It
  misses 15.0 % there and is as fast as the second.
- **More pictures alone did not help.** I added 1,344 training pictures of hedgehogs. A
  network trained on them in the old way missed 17.2 %, the same as before. A larger
  network body did worse (26.4 %, one run).
- **A larger picture helped most of all.** It was the main step from the first network
  to the second.
- **Size decides.** Hedgehogs smaller than 10 % of the picture height are missed in 28 %
  of the pictures, those above 45 % in 1 %. On a robot, small in the picture mostly
  means far away.
- **A fixed threshold may not travel.** The unseen project has no empty pictures,
  so compare pictures of other animals only. There the same threshold gives 7.1 %
  needless stops on new sites (4.8 to 9.4) and 9.8 % on the unseen project (6.7 to 13.3),
  and in all three training runs the second number is higher (10 to 13 %). The intervals
  overlap, so this is not certain. For the second network the gap was larger (5.6 and 16 %).
- **int8 costs little, but only after two fixes.** The file shrinks from 12.0 to 3.4 MB.
  Over the four comparisons it misses 0.2 to 2.4 points less than the full network, but it
  also stops needlessly more often (6.6 instead of 5.6 % on new sites), so it is not better,
  it only stops more easily.
  - My first int8 file worked on my laptop and failed on another machine without
    any error message. On x86 processors that have AVX2 but not the newer VNNI instructions
    the 8-bit weights overflow. The weights now use 7 bits.
  - In the third network 7 bits cost too much: 20 instead of 17 % missed on new sites, and
    the validation sites showed the same. Most of the error came from the first two
    layers, which hold 0.04 % of the weights. They now stay in full precision. I chose this
    fix on the validation sites, after I had seen the test result of the worse file.
  - The miss rates now agree to 0.4 points on the Apple chip and in emulation with and
    without AVX2.
- **Brightness makes no clear difference**, neither within the Wellington
  pictures nor within the rest.
- **Daylight is not covered.** The test has 11 daytime hedgehogs and the network
  misses 9. That is too few for a rate, and training had only 4 of them, but it
  should not be used by day.

MegaDetector was trained on one of the two data sets and on part of the other,
so its numbers may be too good. It only says "animal", so at 5 % needless stops
in the first table it misses every hedgehog and is left out there.

The two large tables show the first of three training runs of each network, a choice made
before looking at the test. Over its three runs the third network misses 17 to 18 % on new
sites and 12 to 14 % on the unseen project when it stops only for hedgehogs, and 14 to 15 %
and 8 to 10 % when it stops for any animal. For the second network it was 18 to 19 %, 16 to
18 %, 17 to 19 % and 15 to 18 %. The intervals cover the choice of camera sites, not the luck
of training. The three runs of the third network also share the same five teachers, so
they are more alike than three separate trainings.

## Where it misses

![Miss rate by size, project and brightness](results/figures/where_it_misses.png)

*The third network when it stops only for hedgehogs, one training run, all 1,165 pictures.
"None found" means that MegaDetector sees no animal either. Groups with fewer than
five camera sites are left out.*

181 of the 1,165 pictures are missed. In 46 of them the animal is smaller than
15 % of the picture height. In 88 MegaDetector finds no animal at all. Some of
those really are empty: the cameras take bursts, and a burst carries one label
even if the hedgehog has already left. Counting only pictures in which
MegaDetector sees an animal, the network misses 10 % instead of 17 % on new
sites and 7 % instead of 14 % on the unseen project. The truth is probably
somewhere between, because MegaDetector also overlooks real hedgehogs.

![Missed pictures](results/figures/missed_examples.png)

*Missed pictures, from the smallest animal to the largest. The boxes are from
MegaDetector. Pictures: New Zealand Department of Conservation and Anton et al.
(2018), via LILA, cropped. Not every box holds a hedgehog, so the labels are not
perfect either.*

**A small blind check of the labels.** I looked at 74 test pictures in random
order without seeing the label or the score (`python -m nhb.audit`, answers in
[benchmark/audit.csv](benchmark/audit.csv)). 66 of them are labelled hedgehog. I
saw one in 33, was not sure in 14 and saw none in 19.

My answers are not good enough to replace the labels. I took both rats for
hedgehogs, and a second look at the 19 pictures, enlarged and with the label
known, shows a hedgehog in at least seven of them, mostly at the edge or in the
glare. The useful part is where two agree. 62 of the 66 are still in the test. The third
network misses 9 of them, and in 6 of these 9 neither I nor MegaDetector found an animal.

So the miss rates in the tables are probably too high, but 74 pictures are too
few to say by how much. The other 1,103 test pictures labelled hedgehog have not been
checked by a person.

## Data

Both sets are on LILA under the Community Data License Agreement, permissive
variant 1.0:

- [Trail Camera Images of New Zealand Animals](https://lila.science/datasets/nz-trailcams),
  New Zealand Department of Conservation. The page gives no citation text.
- [Wellington Camera Traps](https://lila.science/datasets/wellingtoncameratraps):
  Anton, Hartley, Geldenhuis and Wittmer (2018), *Monitoring the mammalian fauna
  of urban areas using remote cameras and citizen science*, Journal of Urban
  Ecology 4(1).

The hedgehog in New Zealand is the European hedgehog, the species that also
lives in Swedish gardens.

The sample has 8,085 pictures (6.7 GB to download, fetched one by one). The
list with web address, SHA-256 and split is in
[benchmark/frames.csv](benchmark/frames.csv).

| | camera sites | night hedgehog | night empty | night cat, rabbit, rat, possum |
|---|---|---|---|---|
| training | 224 | 2,360 | 399 | 1,339 |
| validation | 30 | 246 | 229 | 214 |
| test, new sites | 46 | 659 | 324 | 506 |
| of these fresh | 35 | 190 | 56 | 149 |
| test, unseen project (EFH) | 30 | 506 | 0 | 374 |
| of these fresh | 27 | 195 | 0 | 146 |

Six things in the data could have made the result wrong:

- **Copies.** The New Zealand set contains a cleaned copy of the Wellington set
  (project `WLG`): 57 % of its files have the same name in both. Only the
  original is used.
- **Unknown sites.** 21,632 of the 24,163 hedgehog pictures in project `TGH`
  have the site `unknown`. 1,000 of them are now training pictures. Any of them could
  show a test site, so `TGH` is no longer tested or used for thresholds, for all three
  networks. That takes 34 hedgehogs out of the test and 16 out of validation, and the
  numbers of the first two networks differ a little from those I gave before.
- **One site, two names.** Wellington writes the same site as `0632` and `632`.
  A search for near-identical pictures across the splits found it
  (`scripts/check_leakage.py`). The sample was already drawn, so 16 sites were
  merged and 62 pictures moved to the split that held the rest of their site. The pairs
  that still look alike are blank white or plain dark pictures from different sites.
- **Info bars.** The cameras print their name, brand and the time on the
  picture. The top 5 % and the bottom 10 % are cut off, which sometimes also
  cuts an animal at the edge.
- **The clock.** Many pictures with a daytime clock are infrared. Night is
  decided from the picture: infrared frames have no colour
  ([histogram](results/figures/night_check.png)).
- **No empty pictures.** The New Zealand set has none, so all of them come from
  Wellington. The first draw gave only 44 at night for setting the threshold. A
  second draw, made before any reported network was trained, added 566.

## Method

Pictures of one class at one site less than 10 minutes apart count as one
event. One random picture per event is kept, with a cap per site. Whole sites
go to training, validation or test. Project `EFH` is never used for training or
for choosing anything. `EFD`, which is in the training set, uses the same camera
brand, so `EFH` is new ground but not a completely new kind of picture. It has
no empty pictures, so its needless stops are for other animals only.

The second network got 640 more training pictures from the same training sites, the third
1,000 more from `TGH`, 344 more hedgehogs from the training sites and 629 more pictures of
other animals, 400 of them from sites that no split uses. For these, MegaDetector's published
results picked pictures in which the animal is visible. The fresh test pictures were drawn at
random, without MegaDetector.

When only hedgehogs count, empty pictures count for half of the needless stops and cat,
rabbit, rat and possum for one eighth each. The intervals come from drawing
whole camera sites with replacement, because pictures from one site look alike.

All three small networks are EfficientNet-Lite0 with 3.0 M parameters. My very first
attempt averaged over the whole picture and learned slowly on the validation
sites. A hedgehog often fills only a few percent of the picture, so the networks
here score a grid of cells, 26 x 16 in the first and 40 x 24 in the others, and
take a soft maximum. Boxes from MegaDetector tell them during training where the
animal is. From the second network on, the 50 training pictures that are labelled
hedgehog but show MegaDetector no animal are skipped, and a running average of the
weights is used. The boxes are not used for the test, but the networks are not fully
independent of MegaDetector.

The third network has five teachers: the three runs of the second network, one trained with
the new pictures and one trained with turned and partly overexposed pictures. For every
training picture it copies the mean of their cell scores and also learns from the
label. In three of ten steps two pictures are laid over each other and only the teachers
say what is in them. No teacher saw a validation or test picture.

CLIP is ViT-B/16 (LAION-2B weights) and compares the picture with a few
sentences such as "a hedgehog in the grass at night".

## What this does not show

- A trail camera hangs still and has its own infrared flash. A mower camera
  moves, sits low and has a different light.
- Rates are per picture. A robot sees many pictures of the same hedgehog, so it
  gets more chances, but those pictures are alike. I did not measure misses per
  encounter or needless stops per hour.
- A trail camera takes a picture because something moved. A hedgehog that curls
  up and sits still may be rare in this data.
- Distance is not known. The size in the picture stands in for it.
- Speed was timed on a laptop only: 17 ms per picture for int8 and 36 ms for the
  full network (Apple M4 Pro, one CPU thread). The larger picture makes both
  more than twice as slow as in the first network. That says little about the chip
  in a mower.
- New Zealand gardens and bush are not Swedish lawns.

## Reproduce

You need [uv](https://docs.astral.sh/uv/), about 7 GB of downloads and
preferably an Apple or NVIDIA GPU.

```bash
./run_all.sh
```

The download checks every picture against the frozen list. The eight training
runs, five teachers and the third network three times, take about 3 hours on an Apple M4
Pro, the rest a few minutes. On 23 December 2026 I ran every step after the download again
from a fresh clone (commit `0af3f20`) on the same laptop. All eight networks, the int8
file, every score and every number in `results/summary.json` came out identical. The
pictures were reused, not downloaded a second time.

Another machine or another PyTorch version will give slightly different numbers. The second network is rebuilt on the way, as three of the
teachers. The first one is not, its code is in commit `1ad8a49`. The scores of both are in
[benchmark/earlier_network_scores.csv](benchmark/earlier_network_scores.csv).

The tests and a run of the int8 network on 64 small pictures that ship with the
repository take under a minute and need neither the data nor PyTorch:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q && .venv/bin/python -m nhb.sample
```

GitHub Actions runs the same two commands.

## Licence

The code is under the MIT licence. The pictures in `sample/` and in the figures
keep the licence of the data sets, see [sample/README.md](sample/README.md).
