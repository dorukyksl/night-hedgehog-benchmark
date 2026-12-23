"""Report, figures and label check on made-up data, without network or GPU."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from nhb import audit, config as C, frames


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    monkeypatch.setattr(C, "DATA", tmp_path / "data")
    monkeypatch.setattr(C, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(audit, "OUT", tmp_path / "audit.csv")
    (C.DATA / "frames").mkdir(parents=True)
    n = 900
    split = rng.choice(["train", "val", "test", "heldout", "fresh", "fresh_heldout"], n, p=[.2, .24, .16, .16, .12, .12])
    label = rng.choice([C.POSITIVE, *C.NEGATIVES], n)
    label[np.char.endswith(split, "heldout") & (label == "empty")] = "cat"
    m = pd.DataFrame(dict(id=[f"{i:05d}" for i in range(n)], split=split, label=label,
                          project=np.where(np.char.endswith(split, "heldout"), "EFH", np.where(rng.random(n) < 0.05, "TGH", "WCT")),
                          site=[f"{s}{k}" for s, k in zip(split, rng.integers(0, 12, n))],
                          colour_spread=rng.choice([0.0, 12.0], n, p=[0.85, 0.15])))
    m.to_parquet(C.DATA / "manifest.parquet")
    for i in m.id:
        Image.new("L", (32, 20), int(rng.integers(0, 255))).save(C.DATA / "frames" / f"{i}.jpg")
    hog = (label == C.POSITIVE).astype(float)
    for name, power in (("clip", 0.7), ("fp32", 2.5), ("int8", 2.4)):
        pd.DataFrame(dict(id=m.id, score=power * hog + rng.normal(size=n))).to_parquet(
            C.DATA / f"scores_{name}.parquet")
    pd.DataFrame(dict(id=m.id, md_conf=rng.random(n), box_x=0.1, box_y=0.1, box_w=0.2,
                      box_h=rng.uniform(0.05, 0.6, n))).to_parquet(C.DATA / "boxes.parquet")
    return m


def test_unknown_sites_are_never_evaluated(fake_data):
    m = frames.manifest().set_index("id")
    raw = fake_data.set_index("id")
    tgh = raw.project == "TGH"
    assert set(m.split[tgh]) == {"train", "left out"} and "left out" not in set(m.split[~tgh])
    assert set(m.split[(raw.split == "fresh") & ~tgh]) == {"test"} and set(m.split[raw.split == "fresh_heldout"]) == {"heldout"}
    assert (m.fresh == raw.split.str.startswith("fresh")).all()


def test_report_and_figures(fake_data, tmp_path, monkeypatch):
    from nhb import figures, report
    monkeypatch.setattr(report, "EARLIER", tmp_path / "earlier.csv")
    assert report.compare_networks() is None
    weak, strong = (pd.read_parquet(C.DATA / f"scores_{k}.parquet") for k in ("clip", "fp32"))
    pd.DataFrame(dict(id=weak.id, **{c: weak.score for net in ("first", "second") for c in report.NETWORKS[net]})
                 ).to_csv(report.EARLIER, index=False)
    for s in report.SEEDS:
        strong.to_parquet(C.DATA / f"scores_{s}.parquet")
    res = report.run()
    # The made-up earlier networks are weaker, and the unseen project has no empty pictures.
    vs = res["networks"]
    old, new = vs["hedgehog/test"]["first"], vs["hedgehog/test"]["third"]
    assert vs["hedgehog/test"]["third minus first"][2] < 0 and new["missed_at_equal_idle"] < old["missed_at_equal_idle"]
    assert vs["hedgehog/test"]["second minus first"] == [0, 0, 0]
    assert vs["hedgehog/both"]["hedgehogs"] == vs["hedgehog/test"]["hedgehogs"] + vs["hedgehog/heldout"]["hedgehogs"]
    assert 0 < vs["hedgehog/fresh both"]["hedgehogs"] < vs["hedgehog/both"]["hedgehogs"]
    # The same scores must give the same miss rate as the main table.
    assert new["missed"] == pytest.approx(res["hedgehog"]["fp32"]["0.05"]["test"]["miss"])
    assert old["missed"] == pytest.approx(res["hedgehog"]["clip"]["0.05"]["test"]["miss"])
    assert "idle" not in vs["animal/heldout"]["first"]
    good, bad = (res["hedgehog"][k]["0.05"]["test"]["miss"] for k in ("fp32", "clip"))
    assert good < bad
    # The unseen project has no empty pictures, so this must stay unmeasured.
    assert res["animal"]["fp32"]["0.05"]["heldout"]["idle"] is None
    assert "no empty pictures" in (C.RESULTS / "summary.md").read_text()
    assert res["checked_labels"] is None
    hog = fake_data[(fake_data.label == C.POSITIVE) & (fake_data.split == "test") & (fake_data.colour_spread < 3) & (fake_data.project != "TGH")]
    for i, a in zip(hog.id, ["no"] * 5 + ["yes"] * len(hog)):
        audit.save(i, a)
    chk = report.checked_labels()
    assert chk["hedgehog_label"]["no"] == 5
    boxes = pd.read_parquet(C.DATA / "boxes.parquet").set_index("id").md_conf
    nobody = int((boxes[hog.id[:5]] < 0.2).sum())
    assert chk["nobody_sees_an_animal"] == nobody
    assert chk["hedgehog"]["of"] == len(hog)
    assert chk["hedgehog"]["of_without_those"] == len(hog) - nobody
    figures.run()
    assert (C.RESULTS / "figures" / "tradeoff.png").stat().st_size > 10_000
    g = json.loads((C.RESULTS / "where_it_misses.json").read_text())
    assert all(r["ci"][0] <= r["miss"] <= r["ci"][1] for rows in g.values() for r in rows)


def test_label_check_page_saves_and_resumes(fake_data):
    audit.Handler.ids = tuple(audit.queue(decoys=20))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), audit.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    get = lambda p: urllib.request.urlopen(base + p).read()
    try:
        ids = json.loads(get("/todo"))["ids"]
        shown = fake_data.set_index("id").loc[ids]
        assert (shown.split.isin(["test", "heldout"]) & (shown.colour_spread < 3)).all()
        assert get(f"/img/{ids[0]}")[:2] == b"\xff\xd8"
        for v in ("no", "yes"):       # the later answer wins
            urllib.request.urlopen(base + "/answer", json.dumps({"id": ids[0], "answer": v}).encode())
        assert audit.answers() == {ids[0]: "yes"}
        assert json.loads(get("/todo"))["ids"] == ids[1:]
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/answer", json.dumps({"id": "../x", "answer": "yes"}).encode())
    finally:
        srv.shutdown()


def test_int8_weights_stay_in_7_bits():
    """With 8 bits the network breaks without an error on x86 CPUs that have AVX2 but no VNNI."""
    import onnx
    from nhb.quantize import INT8
    weights = [onnx.numpy_helper.to_array(t) for t in onnx.load(INT8).graph.initializer
               if t.data_type == onnx.TensorProto.INT8 and len(t.dims) > 1]
    assert len(weights) > 40
    assert max(np.abs(w.astype(int)).max() for w in weights) <= 64
