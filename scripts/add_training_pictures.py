"""One-off: add training pictures for the second network to the frozen list.

Only training sites, only events that no earlier draw touched. MegaDetector's
published results pick a frame in which an animal is visible, and half of the
hedgehogs are small in the picture, because the first network missed those on
the validation sites. Validation and test rows are not changed.
"""
import numpy as np
import pandas as pd

from nhb import config as C, metadata
from nhb.download import FROZEN

WANT = {"hedgehog": 330, "rabbit": 80, "rat": 60, "possum": 60, "cat": 50, "empty": 60}
PER_SITE = {"hedgehog": 14, "empty": 3}         # other animals: 4


def published_boxes(urls):
    """Confidence and height of the best animal box for the given pictures."""
    out = {}
    for name, base in (("md_nz.zip", C.NZ_IMAGES), ("md_wct.zip", C.WCT_IMAGES)):
        raw = metadata.read_zipped_json(C.DATA / "meta" / name)
        animal = {k for k, v in raw["detection_categories"].items() if v == "animal"}
        want = {u.removeprefix(base).lower(): u for u in urls if u.startswith(base)}
        for im in raw["images"]:
            key = im["file"].replace("\\", "/").lower()
            u = want.get(key) or want.get(key.split("images/")[-1])
            if u:
                det = [d for d in im.get("detections") or [] if d["category"] in animal]
                best = max(det, key=lambda d: d["conf"], default=None)
                out[u] = (best["conf"], best["bbox"][3]) if best else (0.0, np.nan)
    return pd.DataFrame.from_dict(out, orient="index", columns=["conf", "h"])


if __name__ == "__main__":
    old = pd.read_csv(FROZEN, dtype={"id": str}, parse_dates=["time"])
    df = metadata.load_all()
    df["site"] = df.site.str.replace(r"(?<!\d)0+(?=\d)", "", regex=True)
    split = old.drop_duplicates("site").set_index("site").split
    df = df[df.site.map(split) == "train"].sort_values(["site", "label", "time", "file"])
    gap = df.groupby(["site", "label"]).time.diff()
    df["event"] = (gap.isna() | (gap > pd.Timedelta(minutes=C.EVENT_GAP_MIN))).cumsum()
    df = df[~df.event.isin(df.event[df.url.isin(old.url)]) & ((df.time.dt.hour >= 19) | (df.time.dt.hour < 7))]
    df = df.join(published_boxes(set(df.url)), on="url")
    df = df[(df.label == "empty") | (df.conf >= 0.3)]
    df = df.sample(frac=1, random_state=C.SEED + 2).drop_duplicates("event")

    parts = []
    for label, n in WANT.items():
        d = df[df.label == label]
        d = d[d.groupby("site").cumcount() < PER_SITE.get(label, 4)]
        if label == C.POSITIVE:
            small = d[d.h < 0.15].head(n // 2)
            d = pd.concat([small, d.drop(small.index)])
        parts.append(d.head(n))
    new = pd.concat(parts)
    start = int(old.id.astype(int).max()) + 1
    new = new.assign(split="train", id=[f"{start + i:05d}" for i in range(len(new))])
    assert not set(new.url) & set(old.url)
    print(new.groupby("label").agg(n=("id", "size"), sites=("site", "nunique")).to_string())
    print("hedgehogs under 15 % of the picture height:", int((new[new.label == C.POSITIVE].h < 0.15).sum()))
    pd.concat([old, new[["id", "split", "project", "site", "label", "time", "url"]]]).to_csv(FROZEN, index=False)
