"""Turn the score files into results/summary.json, summary.md and the error breakdown."""
import json

import numpy as np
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
# Night scores of the first two networks, three training runs each, kept so that all
# networks can be compared on the same pictures.
EARLIER = C.ROOT / "benchmark" / "earlier_network_scores.csv"
NETWORKS = {"first": [f"first{k}" for k in range(3)], "second": [f"second{k}" for k in range(3)], "third": SEEDS}
CLEAR = 0.15        # a clear hedgehog: MegaDetector finds it and it is taller than this share of the picture


def scores(name):
    if name in NETWORKS["first"] + NETWORKS["second"]:
        return pd.read_csv(EARLIER, dtype={"id": str}, usecols=["id", name]).rename(columns={name: "score"})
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
    """What a person saw in a blind look at some night test pictures. None without answers.

    The answers have mistakes of their own, so they do not replace the labels. The part to
    rely on is the pictures in which neither the person nor MegaDetector sees an animal.
    """
    from .audit import answers
    a = answers()
    if not a:
        return None
    df = table("fp32").merge(pd.read_parquet(C.DATA / "boxes.parquet")[["id", "md_conf"]], on="id")
    d = df[df.id.isin(a) & df.split.isin(["test", "heldout"])].assign(seen=lambda x: x.id.map(a))
    hog, other = d[d.label == C.POSITIVE], d[d.label != C.POSITIVE]
    nobody = (hog.seen == "no") & (hog.md_conf < 0.2)
    out = {"checked": len(d), "hedgehog_label": hog.seen.value_counts().to_dict(),
           "other_label": {k: g.seen.value_counts().to_dict() for k, g in other.groupby("label")},
           "nobody_sees_an_animal": int(nobody.sum())}
    for policy in C.POLICIES:
        miss = hog.score < thresholds(df, policy)[C.PRIMARY_IDLE]
        out[policy] = dict(missed=int(miss.sum()), of=len(hog),
                           missed_without_those=int(miss[~nobody].sum()), of_without_those=int((~nobody).sum()))
    return out


def compare_networks(n=4000):
    """The three networks on the same night pictures, mean of three training runs each. One
    run is not enough: runs of the same network differ. `fresh` holds only the pictures that
    were scored for the first time when all networks were final. The interval covers the
    choice of camera sites, not the luck of training."""
    if not EARLIER.exists():
        return None
    m = manifest()
    m = m[m.night & m.split.isin(["val", "test", "heldout"])]
    boxes = pd.read_parquet(C.DATA / "boxes.parquet").set_index("id").reindex(m.id)
    m = m.assign(clear=((boxes.md_conf >= 0.2) & (boxes.box_h > CLEAR)).to_numpy())
    nets = {net: [table(s, m).score.to_numpy() for s in runs] for net, runs in NETWORKS.items()}
    val = (m.split == "val").to_numpy()
    parts = {"test": m.split == "test", "heldout": m.split == "heldout", "both": m.split != "val"}
    parts |= {f"fresh {k}": v & m.fresh for k, v in parts.items()}
    out = {}
    for policy, mix in C.POLICIES.items():
        no_hog = m.label.isin(mix.keys()).to_numpy()
        w = M.negative_weights(m.label[val & no_hog], mix)
        limit = {net: [M.threshold_at(x[val & no_hog], w, C.PRIMARY_IDLE) for x in runs] for net, runs in nets.items()}
        for part, here in parts.items():
            here = here.to_numpy()
            hog, neg = here & (m.label == C.POSITIVE).to_numpy(), here & no_hog
            # Empty pictures exist only at the new sites, so "both" has no stop rate of its own there.
            idle = neg.any() and not (policy == "animal" and part.endswith("both"))
            w = M.negative_weights(m.label[neg], mix)
            row = {"hedgehogs": int(hog.sum()), "sites": int(m.site[hog].nunique()), "clear_hedgehogs": int((hog & m.clear).sum())}
            missed = {net: np.stack([x < t for x, t in zip(runs, limit[net])]) for net, runs in nets.items()}
            for net, runs in nets.items():
                each = missed[net][:, hog].mean(1)
                row[net] = {"missed": float(each.mean()), "missed_each_run": each.tolist(),
                            "clear_missed": float(missed[net][:, hog & m.clear.to_numpy()].mean())}
                if idle:
                    row[net]["idle"] = float(np.mean([np.average(x[neg] >= t, weights=w) for x, t in zip(runs, limit[net])]))
                    row[net]["missed_at_equal_idle"] = float(np.mean([(x[hog] < M.threshold_at(x[neg], w, C.PRIMARY_IDLE)).mean() for x in runs]))
            for a, b in (("third", "second"), ("third", "first"), ("second", "first")):
                for what, pick in (("", hog), ("clear ", hog & m.clear.to_numpy())):
                    row[f"{what}{a} minus {b}"] = paired(missed[a][:, pick].mean(0) - missed[b][:, pick].mean(0), m.site[pick], n)
            out[f"{policy}/{part}"] = row
    return out


def paired(diff, site, n):
    """Mean difference with a 95 % interval from drawing whole camera sites."""
    code, sites = pd.factorize(site)
    if not len(sites):
        return None
    draws = np.random.default_rng(C.SEED).multinomial(len(sites), np.full(len(sites), 1 / len(sites)), size=n)
    boot = draws @ np.bincount(code, weights=diff) / (draws @ np.bincount(code))
    return [float(v) for v in (diff.mean(), *np.percentile(boot, [2.5, 97.5]))]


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
    res["networks"] = compare_networks()
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    (C.RESULTS / "summary.md").write_text(markdown(res))
    print(markdown(res))
    print("seeds", json.dumps(res["seeds"]))
    return res


if __name__ == "__main__":
    run()
