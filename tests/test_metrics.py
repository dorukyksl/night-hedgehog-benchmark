import numpy as np
import pandas as pd
import pytest

from nhb import config as C, metrics as M


def frame(rng, n=600, shift=1.5, sites=30):
    label = rng.choice([C.POSITIVE, *C.NEGATIVES], n)
    return pd.DataFrame(dict(label=label, site=rng.integers(0, sites, n),
                             score=rng.normal(size=n) + shift * (label == C.POSITIVE)))


def test_weights_follow_the_configured_mix():
    w = M.negative_weights(["empty"] * 30 + ["cat"] * 5 + ["rat"] * 2 + ["rabbit"] + ["possum"] * 9)
    assert w[:30].sum() == pytest.approx(0.5)
    assert w[30:35].sum() == pytest.approx(0.125)


def test_weights_without_empty_frames_still_sum_to_one():
    assert M.negative_weights(["cat", "cat", "rat"]).sum() == pytest.approx(1)


@pytest.mark.parametrize("idle", [0.01, 0.05, 0.1, 0.5])
def test_threshold_never_exceeds_the_target(idle):
    df = frame(np.random.default_rng(1))
    neg = df[df.label != C.POSITIVE]
    t = M.threshold_at(neg.score, M.negative_weights(neg.label), idle)
    assert M.idle_rate(df, t) <= idle + 1e-9


def test_threshold_with_ties_and_impossible_target():
    s = np.array([1.0, 1.0, 0.0, 0.0])
    w = np.full(4, 0.25)
    assert (s >= M.threshold_at(s, w, 0.4)).sum() == 0     # both ties or none
    assert (s >= M.threshold_at(s, w, 0.5)).sum() == 2


def test_perfect_and_useless_scores():
    df = frame(np.random.default_rng(2), shift=50)
    assert M.miss_rate(df, 20) == 0 and M.idle_rate(df, 20) == 0
    assert M.miss_rate(df, 1e9) == 1


def test_interval_contains_the_estimate_and_is_wider_with_few_sites():
    rng = np.random.default_rng(3)
    many, few = frame(rng, 2000, sites=200), None
    few = many.assign(site=many.site % 5, score=many.score + (many.site % 5) * 0.5)
    for df in (many, few):
        r = M.evaluate(df, 1.0)
        assert r["miss_ci"][0] <= r["miss"] <= r["miss_ci"][1]
        assert r["idle_ci"][0] <= r["idle"] <= r["idle_ci"][1]
    width = lambda d: np.subtract(*M.evaluate(d, 1.0)["miss_ci"][::-1])
    assert width(few) > width(many)


def test_animal_policy_ignores_other_animals():
    df = pd.DataFrame(dict(label=["empty"] * 4 + ["cat"] * 4, site=range(8), score=[0, 0, 0, 1, 1, 1, 1, 1]))
    assert M.idle_rate(df, 0.5, C.POLICIES["animal"]) == pytest.approx(0.25)
    assert M.idle_rate(df[4:], 0.5, C.POLICIES["animal"]) != M.idle_rate(df[4:], 0.5)
