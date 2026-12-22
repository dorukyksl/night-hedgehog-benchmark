"""Look for the same picture, or nearly the same picture, on both sides of a split."""
import numpy as np

from nhb.frames import load, manifest

m = manifest()
print("identical files across splits:", int((m.groupby("sha256").split.nunique() > 1).sum()))
print("identical files in total:", int(m.sha256.duplicated().sum()))
x = load(m.id, size=(33, 32)).astype(np.int16)
bits = (x[:, :, 1:] > x[:, :, :-1]).reshape(len(m), -1).astype(np.float32)
same = bits @ bits.T + (1 - bits) @ (1 - bits).T
dist = 1 - same / bits.shape[1]
split = m.split.to_numpy()
np.fill_diagonal(dist, 1)
for a, b in (("train", "test"), ("train", "heldout"), ("train", "val"), ("val", "test")):
    d = dist[np.ix_(split == a, split == b)]
    print(f"{a}-{b}: closest pair differs in {d.min():.1%} of 1024 bits; pairs under 15 %: {(d < 0.15).sum()}")
inside = [dist[np.ix_(i, i)].min() for i in (np.flatnonzero(m.site == s) for s in m.site.unique()) if len(i) > 1]
print(f"for scale, closest pair within one site, median over sites: {np.median(inside):.1%}")
