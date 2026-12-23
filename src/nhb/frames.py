"""Stored frames as grey arrays. Grey for all: a night camera has no colour,
and colour would only tell day pictures from night ones."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C

# The first network used 416 x 256. On the validation sites it missed three of four
# hedgehogs smaller than 10 % of the picture height.
W, H = 640, 384
# Above this the frame has real colour. See results/figures/night_check.png.
COLOUR_LIMIT = 3.0


def manifest():
    m = pd.read_parquet(C.DATA / "manifest.parquet")
    return m.assign(night=m.colour_spread < COLOUR_LIMIT)


def load(ids, size=(W, H), folder=None):
    folder = folder or C.DATA / "frames"

    def one(i):
        with Image.open(folder / f"{i}.jpg") as im:
            return np.asarray(im.convert("L").resize(size, Image.BILINEAR))
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(one, ids)))


def normalise(x):
    """uint8 (N, H, W) to float32 (N, 3, H, W) with ImageNet grey statistics."""
    x = (x.astype(np.float32) / 255 - 0.449) / 0.226
    return np.repeat(x[:, None], 3, axis=1)
