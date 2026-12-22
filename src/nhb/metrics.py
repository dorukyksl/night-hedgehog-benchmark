"""Miss rate at a fixed idle-stop rate, with intervals from resampling camera sites.

A score is "how hedgehog-like is this picture"; the robot stops when the score
is at or above the threshold. All rates are per picture, not per hour of mowing.
"""
import numpy as np
import pandas as pd

from . import config as C


def negative_weights(labels, table=None):
    """Weight each negative frame so that the class mix matches the config,
    whatever the number of frames per class. Absent classes are left out."""
    table = table or C.NEGATIVE_WEIGHTS
    labels = pd.Series(np.asarray(labels))
    n = labels.map(labels.value_counts())
    w = (labels.map(table).fillna(0) / n).to_numpy(float)
    return w / w.sum() if w.sum() else w


def threshold_at(scores, weights, idle):
    """Lowest threshold whose weighted idle-stop rate is at most `idle`."""
    order = np.argsort(-np.asarray(scores))
    s, w = np.asarray(scores, float)[order], np.asarray(weights, float)[order]
    cum = np.cumsum(w) / w.sum()
    last = np.r_[s[1:] != s[:-1], True]        # tied scores fall together
    ok = last & (cum <= idle + 1e-12)
    if not ok.any():
        return float(np.nextafter(s[0], np.inf))
    k = np.flatnonzero(ok)[-1]
    return float(s[k]) if k == len(s) - 1 else float((s[k] + s[k + 1]) / 2)


def idle_rate(df, thr, table=None):
    neg = df[df.label.isin((table or C.NEGATIVE_WEIGHTS).keys())]
    if neg.empty:
        return np.nan
    return float((negative_weights(neg.label, table) * (neg.score.to_numpy() >= thr)).sum())


def miss_rate(df, thr):
    pos = df[df.label == C.POSITIVE]
    return float((pos.score < thr).mean()) if len(pos) else np.nan


def bootstrap(df, thr, stats, table=None, n=2000, seed=C.SEED):
    """95 % intervals. Whole camera sites are drawn with replacement; the
    threshold stays fixed, as it would on a robot."""
    rng = np.random.default_rng(seed)
    code, sites = pd.factorize(df.site)
    pos = (df.label == C.POSITIVE).to_numpy()
    hit = (df.score >= thr).to_numpy()
    k = len(sites)
    draws = rng.multinomial(k, np.full(k, 1 / k), size=n)

    def per_site(mask):
        return np.bincount(code, weights=mask.astype(float), minlength=k)

    out = {}
    if "miss" in stats:
        num, den = draws @ per_site(pos & ~hit), draws @ per_site(pos)
        out["miss"] = np.divide(num, den, out=np.full(n, np.nan), where=den > 0)
    if "idle" in stats:
        total, weight = np.zeros(n), np.zeros(n)
        for c, w in (table or C.NEGATIVE_WEIGHTS).items():
            m = (df.label == c).to_numpy()
            if not m.any():
                continue
            num, den = draws @ per_site(m & hit), draws @ per_site(m)
            total += np.divide(w * num, den, out=np.zeros(n), where=den > 0)
            weight += w * (den > 0)
        out["idle"] = np.divide(total, weight, out=np.full(n, np.nan), where=weight > 0)
    return {s: tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))
            if np.isfinite(v).any() else None for s, v in out.items()}


def evaluate(df, thr, table=None):
    ci = bootstrap(df, thr, ("miss", "idle"), table)
    idle = idle_rate(df, thr, table)
    pos = df[df.label == C.POSITIVE]
    return dict(miss=miss_rate(df, thr), miss_ci=ci["miss"],
                idle=None if np.isnan(idle) else idle,
                idle_ci=ci["idle"], n_hedgehog=int(len(pos)), sites=int(df.site.nunique()),
                idle_by_class={c: float((g.score >= thr).mean())
                               for c, g in df[df.label != C.POSITIVE].groupby("label")})


def curve(df, table=None, points=200):
    """Idle-stop rate against miss rate over all thresholds."""
    thr = np.unique(np.quantile(df.score, np.linspace(0, 1, points)))
    return pd.DataFrame([(idle_rate(df, t, table), miss_rate(df, t)) for t in thr], columns=["idle", "miss"])
