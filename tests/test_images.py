import io

import numpy as np
from PIL import Image

from nhb import config as C, download


def jpeg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=95)
    return b.getvalue()


def test_info_bars_are_gone():
    a = np.full((1000, 1600, 3), 90, np.uint8)
    a[:40] = 255
    a[920:] = 255
    im, size, _ = download.prepare(jpeg(a))
    assert size == (1600, 1000) and im.size == (C.STORE_W, C.STORE_H)
    assert np.asarray(im).max() < 110


def test_tinted_infrared_is_night_and_colour_is_day():
    rng = np.random.default_rng(0)
    grey = rng.integers(20, 200, (300, 480, 1)).repeat(3, 2)
    grey = np.asarray(Image.fromarray(grey.astype(np.uint8)).resize((960, 600)))
    tint = np.clip(grey.astype(int) + [12, 0, 18], 0, 255).astype(np.uint8)
    day = grey.copy()
    day[:, :400] = (day[:, :400] * [0.5, 1.0, 0.4]).astype(np.uint8)
    limit = 3.0
    for a, night in ((grey, True), (tint, True), (day, False)):
        assert (download.prepare(jpeg(a))[2] < limit) == night


def test_budget_stops_downloads():
    b = download.Budget(10)
    b.add(11)
    assert not b.left and download.get(None, b) is None
