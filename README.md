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

814 night pictures of hedgehogs from 84 camera sites, none of them used in
training. The threshold is fixed on other sites so that 5 % of the pictures
without a hedgehog stop the robot. The brackets are 95 % intervals. Some pictures
labelled hedgehog show none, so the miss rates are probably too high
([more on this](#where-it-misses)).

If the robot should stop **only for hedgehogs**, a cat, rabbit, rat or possum
that stops it counts as a needless stop:

| method | missed, new sites | needless stops there | missed, unseen project | needless stops there |
|---|---|---|---|---|
| CLIP, not trained on this task | 73 % (63 to 81) | 6.1 % | 35 % (28 to 43) | 27 % |
| first small network, fine-tuned | 28 % (21 to 35) | 2.9 % | 23 % (17 to 30) | 10 % |
| **second small network, fine-tuned** | **17 % (11 to 24)** | 4.5 % | **16 % (11 to 20)** | 16 % |
| the second network in int8 | 16 % (10 to 22) | 7.0 % | 15 % (10 to 20) | 15 % |

If it may stop **for any animal**, only stops for empty pictures are needless:

| method | missed, new sites | needless stops there | missed, unseen project |
|---|---|---|---|
| CLIP, not trained on this task | 61 % (51 to 71) | 6.3 % | 24 % (17 to 31) |
| MegaDetector | **13 % (9 to 18)** | 7.8 % | 24 % (19 to 29) |
| first small network, fine-tuned | 19 % (13 to 25) | 7.5 % | **13 % (8 to 19)** |
| second small network, fine-tuned | 17 % (11 to 24) | 3.0 % | 15 % (11 to 19) |
| the second network in int8 | 16 % (10 to 22) | 7.1 % | 15 % (10 to 20) |

**Why two networks.** The first one was finished before I opened the test
pictures. It missed small hedgehogs most often. The second one sees the picture at
640 x 384 instead of 416 x 256 and has 640 more training pictures. I already
knew the first test results when I built it, so for the second network the test
is no longer completely blind. I chose its settings on the validation sites
only, fixed beforehand what would count as better, and then scored the test
once.

What I take from this:

- **Size decides.** Hedgehogs smaller than 10 % of the picture height are
  missed in 34 % of the pictures, those above 45 % in 3 %. On a robot, small
  in the picture mostly means far away.
- **A larger picture helped most.** On the validation sites, averaged over
  needless stop rates from 2 to 20 %, the first network missed 26 %. More and
  cleaner training pictures and averaged weights brought this to 23 % (one
  training run), the larger picture on top of that to 16 % (three runs).
- **One training run is not enough to compare.** The tables show one run of each
  network, and on the unseen project that pair makes the gain look twice as
  large as it is. Averaged over three runs each, the second network misses 17
  instead of 27 % on new sites (9.9 points less, 7.1 to 12.7) and 17 instead of
  21 % on the unseen project (3.8 points less, 1.7 to 5.9). These intervals cover
  the choice of camera sites, not the luck of training. On the unseen project
  the runs almost overlap (19 to 23 % and 16 to 19 %), so there the gain at a
  fixed threshold is small and not certain.
- **With equally many needless stops the gain is clear.** With thresholds that
  make both networks stop needlessly in 5 % of the pictures, the second one
  misses 17 instead of 25 % on new sites and 23 instead of 37 % on the unseen
  project, and each of its three runs beats each run of the first network. A
  real robot could not set its threshold this way, because it does not know the
  new place beforehand.
- **If the robot may stop for any animal, less is gained:** 17 instead of 21 %
  missed on new sites (4.3 points less, 1.8 to 6.8) and no clear change on the
  unseen project (16 and 14 %, 2.1 points more, -0.5 to 4.8). I added this second
  rule after seeing that MegaDetector fails completely under the first one.
- **A fixed threshold does not travel.** The unseen project has no empty
  pictures, so compare pictures of other animals only: there the same threshold
  gives 6.1 % needless stops on new sites (3.3 to 9.6) and 16 % on the unseen
  project (11 to 22). Between the three runs of the second network the rate on the
  unseen project goes from 8 to 16 %.
- **int8 costs little, but only after a fix.** The file shrinks from 12.0 to
  3.4 MB and the miss rate changes by between -1.4 and 0.0 percentage points
  over the four comparisons. Needless stops on new sites rise from 4.5 to 7.0 %,
  so int8 is not better, it only stops more easily.
- **My first int8 file worked on my laptop and failed elsewhere.** The test on
  GitHub passed once and then failed on another machine. I could reproduce it in
  emulation: on x86 processors that have AVX2 but not the newer VNNI
  instructions the 8-bit weights overflow without any error message, and the
  first network missed 55 % instead of 29 % on new sites. The weights now use 7 bits.
  The miss rates of the second network then agree to 0.1 points on the Apple chip
  and in emulation with and without AVX2.
- **Brightness makes no clear difference**, neither within the Wellington
  pictures nor within the rest.
- **Daylight is not covered.** The test has 8 daytime hedgehogs and the network
  misses 7. That is too few for a rate, and training had only 4 of them, but it
  should not be used by day. Without a hedgehog it stopped in 0.3 % and 0.4 % of
  the daytime pictures.

MegaDetector was trained on one of the two data sets and on part of the other,
so its numbers may be too good. It only says "animal", so at 5 % needless stops
in the first table it misses every hedgehog and is left out there.

For both networks the tables show the first of three training runs, a choice
made before looking at the test. Over its three runs the second network misses
17 % each time on new sites and 16 to 19 % on the unseen project when it stops
only for hedgehogs, and 16 to 17 % and 15 to 19 % when it stops for any animal.
For the first network it was 26 to 28 %, 19 to 23 %, 19 to 23 % and 13 to 15 %.

## Where it misses

![Miss rate by size, project and brightness](results/figures/where_it_misses.png)

*The second network at the first table's threshold, all 814 pictures. "None
found" means that MegaDetector sees no animal either. Groups with fewer than
five camera sites are left out.*

135 of the 814 pictures are missed. In 35 of them the animal is smaller than
15 % of the picture height. In 54 MegaDetector finds no animal at all. Some of
those really are empty: the cameras take bursts, and a burst carries one label
even if the hedgehog has already left. Counting only pictures in which
MegaDetector sees an animal, the network misses 12 % instead of 17 % on new
sites and 9 % instead of 16 % on the unseen project. The truth is probably
somewhere between, because MegaDetector also overlooks real hedgehogs.

![Missed pictures](results/figures/missed_examples.png)

*Missed pictures, from the smallest animal to the largest. The boxes are from
MegaDetector. Pictures: New Zealand Department of Conservation and Anton et al.
(2018), via LILA, cropped. The seventh may not be a hedgehog at all, so the
labels are not perfect either.*

**A small blind check of the labels.** I looked at 74 test pictures in random
order without seeing the label or the score (`python -m nhb.audit`, answers in
[benchmark/audit.csv](benchmark/audit.csv)). 66 of them are labelled hedgehog. I
saw one in 33, was not sure in 14 and saw none in 19.

My answers are not good enough to replace the labels. I took both rats for
hedgehogs, and a second look at the 19 pictures, enlarged and with the label
known, shows a hedgehog in at least seven of them, mostly at the edge or in the
glare. The useful part is where two agree: in 8 of the 66 neither I nor
MegaDetector found an animal, and both networks count as missing all 8. Without
them the second one misses 7 of 58 in this sample instead of 15 of 66. In one of the
8 something may be hidden behind a bait cage.

So the miss rates in the tables are probably too high, but 74 pictures are too
few to say by how much. The other 748 pictures labelled hedgehog have not been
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

The sample has 5,343 pictures (5.0 GB to download, fetched one by one). The
list with web address, SHA-256 and split is in
[benchmark/frames.csv](benchmark/frames.csv).

| | camera sites | night hedgehog | night empty | night cat, rabbit, rat, possum |
|---|---|---|---|---|
| training | 115 | 1,016 | 399 | 728 |
| validation | 34 | 262 | 229 | 218 |
| test, new sites | 54 | 503 | 268 | 359 |
| test, unseen project (EFH) | 30 | 311 | 0 | 228 |

Six things in the data could have made the result wrong:

- **Copies.** The New Zealand set contains a cleaned copy of the Wellington set
  (project `WLG`): 57 % of its files have the same name in both. Only the
  original is used.
- **Unknown sites.** 21,632 of the 24,163 hedgehog pictures in project `TGH`
  have the site `unknown`. They cannot be split by site, so they are left out.
- **One site, two names.** Wellington writes the same site as `0632` and `632`.
  A search for near-identical pictures across the splits found it
  (`scripts/check_leakage.py`). The sample was already drawn, so 16 sites were
  merged and 62 pictures moved to the split that held the rest of their site.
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

The 640 extra training pictures of the second network come from the same 115
training sites. MegaDetector's published results picked a frame in which the
animal is visible, and about half of the added hedgehogs are small. Validation
and test pictures did not change.

In the first table empty pictures count for half of the needless stops and cat,
rabbit, rat and possum for one eighth each. The intervals come from drawing
whole camera sites with replacement, because pictures from one site look alike.

Both small networks are EfficientNet-Lite0 with 3.0 M parameters. My very first
attempt averaged over the whole picture and learned slowly on the validation
sites. A hedgehog often fills only a few percent of the picture, so the networks
here score a grid of cells, 26 x 16 in the first and 40 x 24 in the second, and
take a soft maximum. Boxes from MegaDetector tell them during training where the
animal is. The second network also skips the 50 training pictures that are
labelled hedgehog but show MegaDetector no animal, and uses a running average of
its weights. I also tried a finer grid (80 x 48). It was not better. The boxes
are not used for the test, but the networks are not fully independent of
MegaDetector.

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
- Speed was timed on a laptop only: 17 ms per picture for int8 and 38 ms for the
  full network (Apple M4 Pro, one CPU thread). The larger picture makes both
  more than twice as slow as in the first network. That says little about the chip
  in a mower.
- New Zealand gardens and bush are not Swedish lawns.

## Reproduce

You need [uv](https://docs.astral.sh/uv/), about 5 GB of downloads and
preferably an Apple or NVIDIA GPU.

```bash
./run_all.sh
```

The download checks every picture against the frozen list. The three training
runs take about 50 minutes on an Apple M4 Pro, the rest a few minutes. Training
the reported network a second time on the same machine gave exactly the same
weights. I have not run the whole script in one go since I added the second
network. Another machine or another PyTorch version will give slightly different
numbers. The first network is not trained again. Its code is in commit `1ad8a49`, its scores
are in [benchmark/first_network_scores.csv](benchmark/first_network_scores.csv).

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
