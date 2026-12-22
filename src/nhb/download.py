"""Download the sampled frames one by one, crop the info bars, store small copies."""
import hashlib
import io
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C, metadata, sampling


def crop_bars(im):
    """Cut the strips where cameras print their name, brand and the time."""
    w, h = im.size
    return im.crop((0, round(h * C.CROP_TOP), w, round(h * (1 - C.CROP_BOTTOM))))


def colour_spread(im):
    """How much the colour varies over the frame. Infrared frames are grey or
    carry one constant tint, so the channel differences barely change."""
    a = np.asarray(im.convert("RGB").resize((96, 64), Image.BILINEAR), dtype=np.float32)
    rg, bg = a[..., 0] - a[..., 1], a[..., 2] - a[..., 1]
    return float(np.hypot(rg.std(), bg.std()))


def prepare(raw):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    size = im.size
    im = crop_bars(im)
    return im.resize((C.STORE_W, C.STORE_H), Image.LANCZOS), size, colour_spread(im)


class Budget:
    def __init__(self, limit):
        self.limit, self.used, self.lock = limit, 0, threading.Lock()

    def add(self, n):
        with self.lock:
            self.used += n

    @property
    def left(self):
        return self.used < self.limit


def get(row, budget, tries=3):
    if not budget.left:
        return None
    for k in range(tries):
        try:
            with urllib.request.urlopen(row.url, timeout=60) as r:
                raw = r.read()
            break
        except OSError:
            if k == tries - 1:
                return None
            time.sleep(1 + 2 * k)
    budget.add(len(raw))
    try:
        im, size, spread = prepare(raw)
    except OSError:
        return None
    im.save(C.DATA / "frames" / f"{row.id}.jpg", quality=92)
    return dict(id=row.id, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                width=size[0], height=size[1], colour_spread=spread)


FROZEN = C.ROOT / "benchmark" / "frames.csv"


def frame_list():
    """The frozen list if there is one, otherwise a fresh sample."""
    if FROZEN.exists():
        return pd.read_csv(FROZEN, dtype={"id": str}, parse_dates=["time"])
    return sampling.build(metadata.load_all())


def freeze():
    m = pd.read_parquet(C.DATA / "manifest.parquet")
    FROZEN.parent.mkdir(exist_ok=True)
    m[["id", "split", "project", "site", "label", "time", "url", "sha256"]].to_csv(FROZEN, index=False)
    print(f"froze {len(m)} frames")


def run(workers=24):
    (C.DATA / "frames").mkdir(parents=True, exist_ok=True)
    out = C.DATA / "manifest.parquet"
    sample = frame_list()
    done = pd.read_parquet(out) if out.exists() else None
    if done is not None and set(done.url) >= set(sample.url):
        print(f"{len(done)} frames already here")
        return
    have = set(done.url) if done is not None else set()
    expected = dict(sample.set_index("id").pop("sha256").dropna()) if "sha256" in sample else {}
    sample = sample.drop(columns="sha256", errors="ignore")
    # Shuffle so that hitting the byte budget would thin every group equally.
    todo = sample[~sample.url.isin(have)].sample(frac=1, random_state=C.SEED)
    budget, t0 = Budget(C.BYTE_BUDGET), time.time()
    with ThreadPoolExecutor(workers) as ex:
        rows = []
        for i, r in enumerate(ex.map(lambda r: get(r, budget), todo.itertuples()), 1):
            rows.append(r)
            if i % 500 == 0:
                print(f"{i}/{len(todo)}  {budget.used / 1e9:.2f} GB  {time.time() - t0:.0f} s", flush=True)
    got = pd.DataFrame([r for r in rows if r])
    m = sample.merge(got, on="id").sort_values("id")
    changed = [i for i, h in zip(m.id, m.sha256) if expected.get(i, h) != h]
    if changed:
        raise SystemExit(f"{len(changed)} files differ from the frozen list, first: {changed[:5]}")
    m = pd.concat([done, m], ignore_index=True) if done is not None else m
    m.to_parquet(out)
    print(f"{len(m)} of {len(sample)} frames, {budget.used / 1e9:.2f} GB")


if __name__ == "__main__":
    import sys
    freeze() if "--freeze" in sys.argv else run()
