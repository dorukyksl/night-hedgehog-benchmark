"""The two figures in the README."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C, metrics as M, report as R
from .frames import COLOUR_LIMIT, load, manifest

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOUR = {"first0": "#a3a8ae", "fp32": "#257de0", "clip": "#f47230", "megadetector": "#00b894"}
NAME = {"first0": "first small network", "fp32": "third small network", "clip": "CLIP, not trained", "megadetector": "stop for any animal"}
plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 160})


def tradeoff(path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    titles = {"test": "Camera sites not seen in training",
              "heldout": "A project not seen in training (has no empty pictures)"}
    m = manifest()
    m = m[m.night & m.split.isin(["val", "test", "heldout"])]
    for ax, (split, title) in zip(axes, titles.items()):
        for name, col in COLOUR.items():
            if name == "first0" and not R.EARLIER.exists():
                continue
            df = R.table(name, m)
            thr = R.thresholds(df)[C.PRIMARY_IDLE]
            d = df[(df.split == split) & df.night]
            c = M.curve(d)
            ax.plot(100 * c.idle, 100 * c.miss, color=col, lw=2, label=NAME[name], solid_capstyle="round")
            ax.plot(100 * M.idle_rate(d, thr), 100 * M.miss_rate(d, thr), "o", ms=9, color=col,
                    mec="white", mew=2, zorder=5)
        ax.set(xlim=(0, 40), ylim=(0, 100), xlabel="pictures without a hedgehog that stop the robot, %")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("hedgehog pictures missed, %")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


MIN_SITES = 5       # with fewer camera sites an interval means nothing


def where_it_misses(path, groups):
    groups = {k: [r for r in rows if r["sites"] >= MIN_SITES] for k, rows in groups.items()}
    keys = list(groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.1 * len(keys), 4.0), sharey=True,
                             gridspec_kw={"width_ratios": [max(3, len(groups[k])) + 1 for k in keys]})
    for ax, key in zip(np.atleast_1d(axes), keys):
        rows = groups[key]
        y = np.array([100 * r["miss"] for r in rows])
        lo, hi = np.array([[100 * c for c in r["ci"]] for r in rows]).T
        x = np.arange(len(rows))
        ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], fmt="o", ms=8,
                    color=COLOUR["fp32"], ecolor=COLOUR["fp32"], elinewidth=2, mec="white", mew=1.5)
        ax.set_xticks(x, [f"{r['group']}\nn={r['n']}" for r in rows], fontsize=8.5)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_title(key, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 100)
    np.atleast_1d(axes)[0].set_ylabel("hedgehog pictures missed, %")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def missed_examples(path, df, thr, rows=3, cols=4):
    """Missed pictures in which MegaDetector sees an animal, at most one per site,
    spread evenly from the smallest animal to the largest."""
    middle = df.box_y + df.box_h / 2      # some animals are in the strips that were cut off
    d = df[(df.score < thr) & (df.md_conf >= 0.5) & middle.between(C.CROP_TOP, 1 - C.CROP_BOTTOM)].sort_values("score").drop_duplicates("site").sort_values("box_h")
    if len(d) < 2:
        return
    d = d.iloc[np.unique(np.linspace(0, len(d) - 1, min(rows * cols, len(d))).astype(int))]
    keep = 1 - C.CROP_TOP - C.CROP_BOTTOM
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 1.98 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, d.itertuples()):
        with Image.open(C.DATA / "frames" / f"{r.id}.jpg") as im:
            ax.imshow(np.asarray(im.convert("L")), cmap="gray", vmin=0, vmax=255, aspect="auto",
                      extent=(0, 1, 1, 0))
        ax.add_patch(plt.Rectangle((r.box_x, (r.box_y - C.CROP_TOP) / keep), r.box_w, r.box_h / keep,
                                   fill=False, ec=COLOUR["clip"], lw=1.6))
        ax.set(xlim=(0, 1), ylim=(1, 0))
        ax.set_title(f"{r.project}, animal {100 * r.box_h:.0f} % of height", fontsize=8.5, loc="left", pad=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def night_check(path):
    """Colour in every picture: infrared pictures have none."""
    m = manifest()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.hist(np.clip(m.colour_spread, 0, 30), bins=np.arange(0, 30.5, 0.5), color=COLOUR["fp32"])
    ax.axvline(COLOUR_LIMIT, color=MUTED, lw=1.2, ls="--")
    ax.text(COLOUR_LIMIT + 0.4, ax.get_ylim()[1] * 0.85, "limit: night to the left", color=MUTED)
    ax.set(xlabel="spread of the colour differences over the picture", ylabel="pictures")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run():
    out = C.RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tradeoff(out / "tradeoff.png")
    night_check(out / "night_check.png")
    df = R.table("fp32")
    thr = R.thresholds(df)[C.PRIMARY_IDLE]
    df = df[(df.label == C.POSITIVE) & df.night & df.split.isin(["test", "heldout"])]
    df = df.merge(pd.read_parquet(C.DATA / "boxes.parquet"), on="id", how="left")
    df["brightness"] = np.median(load(df.id, size=(96, 60)), axis=(1, 2))
    missed_examples(out / "missed_examples.png", df, thr)
    g = R.groups(df, thr)
    (C.RESULTS / "where_it_misses.json").write_text(json.dumps(g, indent=1) + "\n")
    where_it_misses(out / "where_it_misses.png", g)


if __name__ == "__main__":
    run()
