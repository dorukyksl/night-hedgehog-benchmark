"""A few small frames that ship with the repository, so CI can run the real
int8 model end to end. `python -m nhb.sample` checks them, `--make` rebuilds them."""
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C, metrics as M
from .frames import H, W, load, manifest
from .quantize import INT8, score

DIR = C.ROOT / "sample"


def make(per_class=8):
    m = manifest()
    m = m[(m.split == "test") & m.night & (m.project == "WCT") & ~m.fresh]
    pick = pd.concat([g.sample(min(len(g), per_class * (3 if l == C.POSITIVE else 1)), random_state=C.SEED)
                      for l, g in m.groupby("label")])
    (DIR / "frames").mkdir(parents=True, exist_ok=True)
    for i in pick.id:
        with Image.open(C.DATA / "frames" / f"{i}.jpg") as im:
            im.convert("L").resize((W, H), Image.BILINEAR).save(DIR / "frames" / f"{i}.jpg", quality=88)
    out = pick[["id", "site", "label", "url"]].assign(
        score=score(INT8, load(pick.id, folder=DIR / "frames")).round(3))
    out.to_csv(DIR / "expected.csv", index=False)
    print(len(out), "sample frames written")


def check(allowed=0.10):
    """CPUs round int8 arithmetic differently, so compare the stop decisions and
    let a few borderline pictures change sides."""
    e = pd.read_csv(DIR / "expected.csv", dtype={"id": str})
    s = score(INT8, load(e.id, folder=DIR / "frames"))
    thr = json.loads((C.RESULTS / "summary.json").read_text())["hedgehog"]["int8"][f"{C.PRIMARY_IDLE:g}"]["threshold"]
    changed = float(((s >= thr) != (e.score >= thr)).mean())
    d = e.assign(score=s)
    print(f"{len(e)} pictures: {changed:.0%} of the stop decisions changed, largest score change "
          f"{np.abs(s - e.score).max():.2f}\nmissed {M.miss_rate(d, thr):.0%}, idle stops {M.idle_rate(d, thr):.0%} "
          "(far too few pictures to mean anything, this only checks that the model runs)")
    if changed > allowed:
        raise SystemExit("too many decisions changed")


if __name__ == "__main__":
    make() if "--make" in sys.argv else check()
