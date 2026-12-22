"""Pick one frame per event, cap events per site, split by camera site."""
import numpy as np
import pandas as pd

from . import config as C


def pick_events(df, rng):
    """One random frame from every run of frames of a class at a site."""
    df = df.sort_values(["site", "label", "time", "file"]).reset_index(drop=True)
    gap = df.groupby(["site", "label"]).time.diff()
    df["event"] = (gap.isna() | (gap > pd.Timedelta(minutes=C.EVENT_GAP_MIN))).cumsum()
    df["_r"] = rng.random(len(df))
    return df.sort_values("_r").drop_duplicates("event").drop(columns="_r")


def cap_sites(events, rng):
    def cap(split, label):
        pos, neg, empty = C.CAPS[split]
        return {C.POSITIVE: pos, "empty": empty}.get(label, neg)

    ev = events.assign(_r=rng.random(len(events))).sort_values("_r")
    rank = ev.groupby(["site", "label"]).cumcount()
    caps = [cap(s, l) for s, l in zip(ev.split, ev.label)]
    return ev[rank < np.array(caps)].drop(columns="_r")


def assign_splits(df, rng):
    """Whole sites go to one split. Balanced within project by hedgehog count."""
    split = {}
    for project, g in df.groupby("project"):
        if project == C.HELD_OUT_PROJECT:
            split |= {s: "heldout" for s in g.site.unique()}
            continue
        n = g[g.label == C.POSITIVE].groupby("site").size().clip(upper=20)
        sites = list(g.site.unique())
        rng.shuffle(sites)
        sites.sort(key=lambda s: -n.get(s, 0))
        filled = {k: 0.0 for k in C.SPLIT}
        for s in sites:
            if s in split:            # same site seen in a sister project
                continue
            k = min(filled, key=lambda k: filled[k] / C.SPLIT[k])
            split[s] = k
            filled[k] += n.get(s, 0) + 0.5
    return df.assign(split=df.site.map(split))


def build(df):
    rng = np.random.default_rng(C.SEED)
    has_pos = set(df[df.label == C.POSITIVE].site)
    # Negatives come from sites that also saw hedgehogs, so the background
    # alone cannot tell the classes apart.
    df = df[df.site.isin(has_pos)]
    out = cap_sites(assign_splits(pick_events(df, rng), rng), rng)
    out["id"] = [f"{i:05d}" for i in range(len(out))]
    out = out.reset_index(drop=True)
    return pd.concat([out, more_night_empties(df, out)], ignore_index=True)


def more_night_empties(df, sample):
    """Second draw. The first one gave only 44 empty night pictures for
    validation, too few to set a threshold on. Same sites, same splits, only
    events that the first draw did not touch, clock between 20 and 6."""
    rng = np.random.default_rng(C.SEED + 1)
    split = sample.drop_duplicates("site").set_index("site").split
    e = df[(df.label == "empty") & df.site.isin(split.index)]
    e = e[(e.time.dt.hour >= 20) | (e.time.dt.hour < 6)].sort_values(["site", "time", "file"])
    gap = e.groupby("site").time.diff()
    event = (gap.isna() | (gap > pd.Timedelta(minutes=C.EVENT_GAP_MIN))).cumsum()
    used = set(event[e.url.isin(sample.url)])
    e = e[~event.isin(used)]
    e = pick_events(e, rng).assign(split=lambda d: d.site.map(split))
    e = e.sample(frac=1, random_state=C.SEED + 1)
    caps = np.array([C.CAPS_MORE_EMPTY[s] for s in e.split], dtype=int)
    e = e[e.groupby("site").cumcount().to_numpy() < caps]
    start = int(sample.id.astype(int).max()) + 1
    return e.assign(id=[f"{start + i:05d}" for i in range(len(e))]).reset_index(drop=True)
