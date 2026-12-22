"""Turn the score files into results/summary.json, summary.md and the error breakdown."""
import json

import pandas as pd

from . import config as C, metrics as M
from .frames import manifest

METHODS = {
    "clip": "CLIP, not trained on this task",
    "megadetector": "MegaDetector (any animal)",
    "fp32": "small network, fine-tuned",
    "int8": "small network, int8",
}
SEEDS = ("small_seed0", "small_seed1", "small_seed2")


def scores(name):
    if name == "megadetector":
        return pd.read_parquet(C.DATA / "boxes.parquet")[["id", "md_conf"]].rename(columns={"md_conf": "score"})
    return pd.read_parquet(C.DATA / f"scores_{name}.parquet")


def table(name, frames=None):
    out = (manifest() if frames is None else frames).merge(scores(name), on="id", how="left")
    if out.score.isna().any():
        raise SystemExit(f"{name}: {int(out.score.isna().sum())} pictures have no score, run that step again")
    return out


def thresholds(df, policy="hedgehog"):
    mix = C.POLICIES[policy]
    neg = df[(df.split == "val") & df.night & df.label.isin(mix.keys())]
    w = M.negative_weights(neg.label, mix)
    return {q: M.threshold_at(neg.score, w, q) for q in C.IDLE_TARGETS}


def evaluate_method(name, policy="hedgehog", frames=None):
    df, out = table(name, frames), {}
    for q, t in thresholds(df, policy).items():
        row = {"threshold": t}
        for split in ("test", "heldout"):
            row[split] = M.evaluate(df[(df.split == split) & df.night], t, C.POLICIES[policy])
        out[f"{q:g}"] = row
    return out


def groups(df, thr):
    """Miss rate of night hedgehogs by apparent size, brightness and project."""
    size = pd.cut(df.box_h, [0, 0.1, 0.15, 0.2, 0.3, 0.45, 1.01],
                  labels=["<10", "10-15", "15-20", "20-30", "30-45", ">45"])
    size = size.cat.add_categories("none found").where(df.md_conf >= 0.2, "none found")
    keys = {"apparent size, % of picture height": size,
            "project": df.project}
    # Wellington is both brighter and harder, so brightness is compared within a source.
    source = df.project.where(df.project == "WCT", "other")
    third = df.groupby(source).brightness.transform(lambda b: b.rank(method="first", pct=True))
    word = pd.cut(third, [0, 1 / 3, 2 / 3, 1], labels=["dark", "middle", "bright"]).astype(str)
    order = [f"{s}\n{w}" for s in ("WCT", "other") for w in ("dark", "middle", "bright")]
    keys["brightness, thirds within each source"] = pd.Categorical(source + "\n" + word, order)
    out = {}
    for key, g in keys.items():
        out[key] = [dict(group=str(v), n=len(x), sites=int(x.site.nunique()), miss=M.miss_rate(x, thr),
                         ci=M.bootstrap(x, thr, ("miss",))["miss"]) for v, x in df.groupby(g, observed=True)]
    return out


def checked_labels():
    """Miss rate on pictures where a person, not knowing the label or the score,
    said that a hedgehog is visible. None until the check has been done."""
    from .audit import answers
    a = answers()
    if not a:
        return None
    m = manifest()
    m = m[m.id.isin(a)].assign(seen=lambda d: d.id.map(a))
    hog = m[m.label == C.POSITIVE]
    out = {"checked": len(m), "hedgehog_label": hog.seen.value_counts().to_dict(),
           "other_label": m[m.label != C.POSITIVE].seen.value_counts().to_dict()}
    for policy in C.POLICIES:
        for name in METHODS:
            df = table(name)
            thr = thresholds(df, policy)[C.PRIMARY_IDLE]
            d = df[df.id.isin(hog.id[hog.seen == "yes"])]
            out[f"{policy}/{name}"] = {
                s: dict(n=len(g), miss=M.miss_rate(g, thr), miss_ci=M.bootstrap(g, thr, ("miss",))["miss"])
                for s, g in d.groupby("split")}
    return out


def pct(x):
    return "0" if x == 0 else f"{100 * x:.1f}" if x < 0.0995 else f"{100 * x:.0f}"


def cell(r):
    return f"{pct(r['miss'])} % ({pct(r['miss_ci'][0])} to {pct(r['miss_ci'][1])})"


ANIMALS = {c: 1.0 for c in C.NEGATIVES if c != "empty"}


def extras(name):
    """Daytime, animals only, and hedgehogs that MegaDetector sees too."""
    df = table(name).merge(pd.read_parquet(C.DATA / "boxes.parquet")[["id", "md_conf"]], on="id")
    thr, out = thresholds(df)[C.PRIMARY_IDLE], {}
    for split in ("test", "heldout"):
        d = df[df.split == split]
        day, night = d[~d.night], d[d.night]
        boxed = night[(night.label == C.POSITIVE) & (night.md_conf >= 0.2)]
        hog = day[day.label == C.POSITIVE]
        out[split] = dict(
            day_hedgehogs=len(hog), day_missed=int((hog.score < thr).sum()),
            day_others=len(day) - len(hog), day_idle=M.idle_rate(day, thr),
            night_idle_animals_only=M.idle_rate(night, thr, ANIMALS),
            night_idle_animals_only_ci=M.bootstrap(night, thr, ("idle",), ANIMALS)["idle"],
            miss_where_megadetector_sees_an_animal=M.miss_rate(boxed, thr), n_boxed=len(boxed))
    return out


def markdown(res):
    q = f"{C.PRIMARY_IDLE:g}"
    out = []
    for policy, title in (("hedgehog", "Stop only for hedgehogs (cats, rabbits, rats and possums count as idle stops)"),
                          ("animal", "Stop for any animal (only empty pictures count as idle stops)")):
        out += [f"**{title}**", "",
                "| method | missed, new sites | idle stops reached | missed, unseen project | idle stops reached |",
                "|---|---|---|---|---|"]
        for name, label in METHODS.items():
            t, h = res[policy][name][q]["test"], res[policy][name][q]["heldout"]
            idle = lambda r: "no empty pictures" if r["idle"] is None else pct(r["idle"]) + " %"
            out.append(f"| {label} | {cell(t)} | {idle(t)} | {cell(h)} | {idle(h)} |")
        out.append("")
    return "\n".join(out)


def run():
    res = {p: {n: evaluate_method(n, p) for n in METHODS} for p in C.POLICIES}
    q = f"{C.PRIMARY_IDLE:g}"
    res["seeds"] = {p: {s: {k: evaluate_method(s, p)[q][k]["miss"] for k in ("test", "heldout")} for s in SEEDS
                        if (C.DATA / f"scores_{s}.parquet").exists()} for p in C.POLICIES}
    res["extras"] = {n: extras(n) for n in ("clip", "fp32", "int8")}
    res["checked_labels"] = checked_labels()
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    (C.RESULTS / "summary.md").write_text(markdown(res))
    print(markdown(res))
    print("seeds", json.dumps(res["seeds"]))
    return res


if __name__ == "__main__":
    run()
