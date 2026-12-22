"""MegaDetector v5a results published by LILA for these images.

Two uses: the "stop for any animal" baseline, and the size of the animal in the
picture. MegaDetector was trained on Wellington Camera Traps and on part of the
New Zealand set, so its score here is not an independent test.
"""
import pandas as pd

from . import config as C
from .metadata import fetch, read_zipped_json


def run():
    m = pd.read_parquet(C.DATA / "manifest.parquet")
    rows = []
    for url, name, wct in ((C.MD_NZ, "md_nz.zip", False), (C.MD_WCT, "md_wct.zip", True)):
        raw = read_zipped_json(fetch(url, C.DATA / "meta" / name))
        cats = {k: v for k, v in raw["detection_categories"].items()}
        base = C.WCT_IMAGES if wct else C.NZ_IMAGES
        want = {u.removeprefix(base).lower(): i for u, i in zip(m.url, m.id) if u.startswith(base)}
        for im in raw["images"]:
            key = im["file"].replace("\\", "/").lower()
            i = want.get(key) or want.get(key.split("images/")[-1])
            if i is None:
                continue
            det = [d for d in im.get("detections") or [] if cats[d["category"]] == "animal"]
            best = max(det, key=lambda d: d["conf"], default=None)
            x, y, w, h = best["bbox"] if best else (None,) * 4
            rows.append(dict(id=i, md_conf=best["conf"] if best else 0.0,
                             box_x=x, box_y=y, box_w=w, box_h=h))
    out = pd.DataFrame(rows)
    out.to_parquet(C.DATA / "boxes.parquet")
    print(f"MegaDetector results found for {len(out)} of {len(m)} frames")


if __name__ == "__main__":
    run()
