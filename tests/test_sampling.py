import numpy as np
import pandas as pd

from nhb import config as C, metadata, sampling


def fake(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for project in ("WCT", "TGH", "EFH", "LR1", "LR2"):
        for s in range(12):
            loc = f"{s:03d}a" if project == "WCT" else f"{project}_CAM{s}"
            for label in (C.POSITIVE, *C.NEGATIVES):
                for k in range(int(rng.integers(1, 60))):
                    t = pd.Timestamp("2020-01-01") + pd.Timedelta(minutes=int(rng.integers(0, 60000)))
                    rows.append((project, metadata.site_id(project, loc), label, t, f"{project}{s}{label}{k}", "u"))
    return pd.DataFrame(rows, columns=["project", "site", "label", "time", "file", "url"])


def test_no_site_is_in_two_splits_and_held_out_project_is_alone():
    s = sampling.build(fake())
    assert s.groupby("site").split.nunique().max() == 1
    assert set(s[s.split == "heldout"].project) == {C.HELD_OUT_PROJECT}
    assert set(s[s.project == C.HELD_OUT_PROJECT].split) == {"heldout"}


def test_repeat_surveys_share_a_site():
    assert metadata.site_id("LR1", "LR1_EC093") == metadata.site_id("LR2", "LR2_EC093")
    assert metadata.site_id("WCT", "001a") == metadata.site_id("WCT", "001c")
    assert metadata.site_id("WCT", "0632") == metadata.site_id("WCT", "632")
    assert metadata.site_id("LR1", "LR1_EC047") == metadata.site_id("LR2", "LR2_EC47")
    assert metadata.site_id("LR1", "LR1_EC100") != metadata.site_id("LR1", "LR1_EC10")
    assert metadata.site_id("EFD", "EFD_X1") != metadata.site_id("EFH", "EFH_X1")


def test_caps_hold():
    s = sampling.build(fake())
    for (site, split, label), n in s.groupby(["site", "split", "label"]).size().items():
        pos, neg, empty = C.CAPS[split]
        assert n <= {C.POSITIVE: pos, "empty": empty}.get(label, neg)


def test_one_frame_per_event():
    t0 = pd.Timestamp("2020-01-01")
    burst = [("TGH", "TG_1", C.POSITIVE, t0 + pd.Timedelta(minutes=m), f"f{m}", "u") for m in (0, 1, 5, 14, 40)]
    df = pd.DataFrame(burst, columns=["project", "site", "label", "time", "file", "url"])
    assert len(sampling.pick_events(df, np.random.default_rng(0))) == 2


def test_sampling_is_repeatable():
    pd.testing.assert_frame_equal(sampling.build(fake()), sampling.build(fake()))


def test_loader_drops_copies_and_unknown_sites():
    im = [dict(location=l, file_name=f"{i}", datetime="2020-01-01 00:00:00", project=p, species="hedgehog")
          for i, (p, l) in enumerate([("WLG", "WLG_1"), ("TGH", "TGH_unknown"), ("TGH", "TGH_CAM1")])]
    assert list(metadata.load_nz({"images": im}).site) == ["TGH_CAM1"]
