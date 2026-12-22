"""Load both LILA metadata files into one table with one row per image."""
import io
import re
import urllib.request
import zipfile

import orjson
import pandas as pd

from . import config as C


def fetch(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def read_zipped_json(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        return orjson.loads(z.read(name))


def site_id(project, location):
    """One id per physical camera site.

    Wellington locations are a site number plus a letter (001a, 001b): the
    letters are treated as the same site. The same site is also written with
    and without a leading zero (0632, 632), found by scripts/check_leakage.py.
    Projects named like LR1/LR2 look like repeat surveys that reuse camera
    names, so their number is dropped too.
    """
    if project == "WCT":
        return "WCT_" + str(int(re.match(r"\d+", str(location)).group()))
    name = str(location).removeprefix(project + "_")
    name = re.sub(r"(?<!\d)0+(?=\d)", "", name)
    family = re.sub(r"\d$", "", project)
    return f"{family}_{name}"


def tidy(df):
    df = df[df.label.isin(C.LABEL_MAP)].copy()
    df["label"] = df.label.map(C.LABEL_MAP)
    df["time"] = pd.to_datetime(df.datetime, format="mixed", errors="coerce")
    df = df[df.time.notna()]
    pairs = df[["project", "location"]].drop_duplicates()
    pairs["site"] = [site_id(p, l) for p, l in pairs.itertuples(index=False)]
    return df.merge(pairs, on=["project", "location"])[
        ["project", "site", "label", "time", "file", "url"]]


def load_nz(raw):
    im = pd.DataFrame(raw["images"])
    im = im.rename(columns={"file_name": "file", "species": "label"})
    im = im[im.project.isin(C.NZ_PROJECTS) & ~im.project.isin(C.DROPPED_PROJECTS)]
    im = im[~im.location.str.contains("unknown", case=False)]
    im["url"] = C.NZ_IMAGES + im.file
    return tidy(im)


def load_wct(raw):
    cats = {c["id"]: c["name"] for c in raw["categories"]}
    im = pd.DataFrame(raw["images"]).rename(columns={"file_name": "file"})
    an = pd.DataFrame(raw["annotations"])[["image_id", "category_id"]]
    im = im.merge(an, left_on="id", right_on="image_id")
    im["label"] = im.category_id.map(cats)
    im["project"] = "WCT"
    im["url"] = C.WCT_IMAGES + im.file
    return tidy(im)


def load_all():
    out = C.DATA / "meta" / "frames.parquet"
    if not out.exists():
        nz = fetch(C.NZ_META, C.DATA / "meta" / "nz.json.zip")
        wct = fetch(C.WCT_META, C.DATA / "meta" / "wct.json.zip")
        df = pd.concat([load_nz(read_zipped_json(nz)), load_wct(read_zipped_json(wct))],
                       ignore_index=True)
        df.to_parquet(out)
    return pd.read_parquet(out)
