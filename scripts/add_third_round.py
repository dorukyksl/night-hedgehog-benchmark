"""One-off: more training pictures for the third network and a fresh blind set.

Training: hedgehogs of project TGH whose camera site is unknown, unused events at
training sites, and other animals from sites that no split uses. Because the site
is unknown, a TGH picture could show a test site, so TGH is no longer evaluated.
Fresh set: events at the test sites and in the unseen project that no earlier draw
touched. They are drawn at random, without looking at MegaDetector.
"""
import numpy as np
import pandas as pd

from add_training_pictures import published_boxes
from nhb import config as C, metadata
from nhb.download import FROZEN

NIGHT = lambda d: d[(d.time.dt.hour >= 19) | (d.time.dt.hour < 7)]


def events(df):
    df = df.sort_values(["site", "label", "time", "file"])
    gap = df.groupby(["site", "label"]).time.diff()
    return df.assign(event=(gap.isna() | (gap > pd.Timedelta(minutes=C.EVENT_GAP_MIN))).cumsum())


def draw(d, n, per_site, seed):
    """One random picture per event, at most per_site from one site, n in total."""
    d = d.sample(frac=1, random_state=C.SEED + seed).drop_duplicates("event")
    return d[d.groupby("site").cumcount() < per_site].head(n)


def boxed(d, low=0.3):
    b = published_boxes(set(d.url))
    return d.join(b, on="url").query("conf >= @low")


if __name__ == "__main__":
    old = pd.read_csv(FROZEN, dtype={"id": str}, parse_dates=["time"])
    df = metadata.load_all()
    df["site"] = df.site.str.replace(r"(?<!\d)0+(?=\d)", "", regex=True)
    df = NIGHT(events(df))
    split = df.site.map(old.drop_duplicates("site").set_index("site").split)
    free = ~df.event.isin(df.event[df.url.isin(old.url)])
    hog = df.label == C.POSITIVE
    train = df[free & (split == "train")]
    parts = [
        boxed(train[(train.label == C.POSITIVE) & (train.project != "WCT")]).pipe(draw, 160, 30, 10),
        boxed(train[(train.label == C.POSITIVE) & (train.project == "WCT")]).pipe(draw, 200, 10, 11)]
    other = df[split.isna() & (df.project != C.HELD_OUT_PROJECT) & (df.label != "empty")]
    parts += [boxed(other[other.label == c]).pipe(draw, 100, 3, 12) for c in ("cat", "rabbit", "rat", "possum")]

    # TGH without a site: cameras cannot be told apart, so one picture per two minutes.
    raw = pd.DataFrame(metadata.read_zipped_json(C.DATA / "meta" / "nz.json.zip")["images"])
    raw = raw[(raw.project == "TGH") & raw.location.str.contains("unknown", case=False)]
    tgh = pd.DataFrame(dict(project="TGH", site="TGH_unknown", label=raw.species.map(C.LABEL_MAP), file=raw.file_name,
                            time=pd.to_datetime(raw.datetime, format="mixed", errors="coerce"),
                            url=C.NZ_IMAGES + raw.file_name)).dropna(subset=["label", "time"])
    tgh = NIGHT(tgh).sort_values("time")
    tgh["event"] = tgh.time.dt.floor("2min").astype(str) + tgh.label
    parts += [boxed(tgh[tgh.label == c]).pipe(draw, n, 10_000, 13)
              for c, n in ((C.POSITIVE, 1000), ("rabbit", 160), ("cat", 90))]
    add = [pd.concat(parts).assign(split="train")]

    for name, base in (("fresh", "test"), ("fresh_heldout", "heldout")):
        d = df[free & (split == base) & (df.project != "TGH")]
        add += [draw(d[d.label == c], n, 14, 14).assign(split=name)
                for c, n in ((C.POSITIVE, 220), ("empty", 60), ("cat", 40), ("rabbit", 40), ("rat", 40), ("possum", 40))]
    new = pd.concat(add).drop_duplicates("url")
    new = new[~new.url.isin(old.url)]
    start = int(old.id.astype(int).max()) + 1
    new = new.assign(id=[f"{start + i:05d}" for i in range(len(new))])
    print(new.assign(tgh=new.site == "TGH_unknown").groupby(["split", "tgh", "label"]).agg(n=("id", "size"), sites=("site", "nunique")).to_string())
    print(len(new), "pictures")
    pd.concat([old, new[["id", "split", "project", "site", "label", "time", "url"]]]).to_csv(FROZEN, index=False)
