"""Fine-tune the small network on the training sites.

The picture label is the main signal. Where MegaDetector published a box for a
training picture, the box also tells the network which cells hold the animal.
Boxes are not used on validation or test pictures. Training pictures labelled
hedgehog in which MegaDetector sees no animal are left out: a burst carries one
label, and some of its pictures were taken after the hedgehog had left.
"""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config as C, metrics
from .frames import H, W, load, manifest, normalise
from .net import GridNet, pool


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def box_masks(m, boxes, min_conf=0.3):
    """One coarse mask per picture: 1 inside the animal box. Boxes refer to the
    full picture, the stored one has its info bars cut off."""
    b = m[["id"]].merge(boxes, on="id", how="left")
    h, w = H // 4, W // 4
    out, known = np.zeros((len(b), h, w), np.uint8), np.zeros(len(b), bool)
    keep = 1 - C.CROP_TOP - C.CROP_BOTTOM
    for i, r in enumerate(b.itertuples()):
        if not r.md_conf >= min_conf:
            continue
        y0, y1 = ((r.box_y + d - C.CROP_TOP) / keep for d in (0, r.box_h))
        y0, y1 = np.clip([y0, y1], 0, 1) * h
        x0, x1 = np.clip([r.box_x, r.box_x + r.box_w], 0, 1) * w
        if y1 - y0 < 1 or x1 - x0 < 1:
            continue
        out[i, int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = 1
        known[i] = True
    return out, known


def augment(x, mask, rng):
    """Flip, zoom and shift (picture and mask together), then light, blur, noise."""
    n, dev = len(x), x.device
    u = lambda lo, hi: torch.tensor(rng.uniform(lo, hi, n), dtype=torch.float32, device=dev)
    zoom, flip = torch.exp(u(-0.45, 0.35)), torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = zoom * flip, zoom
    theta[:, 0, 2], theta[:, 1, 2] = u(-0.2, 0.2), u(-0.2, 0.2)
    grid = lambda t: F.affine_grid(theta, t.shape, align_corners=False)
    x = F.grid_sample(x, grid(x), padding_mode="border", align_corners=False)
    mask = F.grid_sample(mask, grid(mask), padding_mode="zeros", align_corners=False)
    v = lambda t: t.view(-1, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** v(torch.exp(u(-0.5, 0.5)))
    x = (x - 0.45) * v(u(0.7, 1.3)) + 0.45 + v(u(-0.12, 0.12))
    if rng.random() < 0.3:
        x = F.avg_pool2d(x, 3, 1, 1)
    return (x + torch.randn_like(x) * v(u(0, 0.05))).clamp(0, 1), mask


def loss_fn(cells, y, mask, known):
    target = y * 0.95 + 0.02
    whole = F.binary_cross_entropy_with_logits(pool(cells).squeeze(1), target)
    inside = F.adaptive_max_pool2d(mask, cells.shape[-2:]) > 0.5
    # The box must still be in view after the shift, otherwise say nothing.
    pos = (y > 0.5) & known & inside.flatten(1).any(1)
    neg = y < 0.5
    per_cell = F.binary_cross_entropy_with_logits(
        cells, (inside & pos.view(-1, 1, 1, 1)).float(), reduction="none")
    focus = (torch.sigmoid(cells.detach()) - inside.float() * pos.view(-1, 1, 1, 1)).abs() ** 2
    use = (pos | neg).view(-1, 1, 1, 1).float()
    return whole + 20 * (per_cell * focus * use).mean()


def predict(model, x, dev, batch=96):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(normalise(x[i:i + batch])).to(dev))
                               .squeeze(1).float().cpu().numpy() for i in range(0, len(x), batch)])


def val_miss(df, score):
    """Mean night miss rate over four operating points: steadier than one."""
    d = df.assign(score=score)
    d = d[d.night]
    neg = d[d.label != C.POSITIVE]
    w = metrics.negative_weights(neg.label)
    return float(np.mean([metrics.miss_rate(d, metrics.threshold_at(neg.score, w, q))
                          for q in (0.02, 0.05, 0.1, 0.2)]))


def average(ema, model, step):
    """Running mean of the weights, steadier than the weights of any one step."""
    d = min(0.995, (1 + step) / (10 + step))
    with torch.no_grad():
        for e, q in zip(ema.state_dict().values(), model.state_dict().values()):
            e.copy_(e * d + q * (1 - d) if e.dtype.is_floating_point else q)


def run(seed=0, epochs=16, batch=16, lr=7e-4, per_epoch=2070):
    torch.manual_seed(seed)
    rng, dev = np.random.default_rng(seed), device()
    m = manifest()
    boxes = pd.read_parquet(C.DATA / "boxes.parquet")
    tr, va = m[m.split == "train"], m[(m.split == "val") & m.night]
    seen = tr.id.map(boxes.set_index("id").md_conf) >= 0.2
    tr = tr[(tr.label != C.POSITIVE) | seen]
    xtr, xva = load(tr.id), load(va.id)
    masks, known = box_masks(tr, boxes)
    y = (tr.label == C.POSITIVE).to_numpy(np.float32)
    # Half hedgehog, half others in the mix the metric uses; night counts triple.
    p = np.where(y == 1, 1 / y.sum(), 0.0)
    p[y == 0] = metrics.negative_weights(tr.label[y == 0])
    p *= np.where(tr.night, 3.0, 1.0)
    p /= p.sum()
    model = GridNet().to(dev)
    ema = copy.deepcopy(model).eval()
    head = [q for n, q in model.named_parameters() if not n.startswith("body.")]
    opt = torch.optim.AdamW([{"params": model.body.parameters(), "lr": lr * 0.4},
                             {"params": head, "lr": lr}], weight_decay=0.02)
    per_epoch //= batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr * 0.4, lr], total_steps=epochs * per_epoch, pct_start=0.15)
    log, t0, step = [], time.time(), 0
    for ep in range(epochs):
        model.train()
        total = 0.0
        for b in rng.choice(len(tr), size=(per_epoch, batch), p=p):
            x = torch.from_numpy(xtr[b]).to(dev).float().unsqueeze(1) / 255
            k = torch.from_numpy(masks[b]).to(dev).float().unsqueeze(1)
            x, k = augment(x, k, rng)
            cells = model.cells(((x - 0.449) / 0.226).expand(-1, 3, -1, -1))
            loss = loss_fn(cells, torch.from_numpy(y[b]).to(dev), k, torch.from_numpy(known[b]).to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            average(ema, model, step)
            total += loss.detach()
        total = float(total)
        v = val_miss(va, predict(ema, xva, dev, 48))
        log.append(dict(epoch=ep, loss=total / per_epoch, val_miss=v))
        print(f"seed {seed} epoch {ep:2d} loss {total / per_epoch:.3f} val miss {v:.3f} {time.time() - t0:.0f} s", flush=True)
    # The last averaged weights count, not the best epoch: with 34 validation
    # sites the best epoch is partly luck.
    (C.DATA / "models").mkdir(exist_ok=True)
    torch.save({k: t.cpu() for k, t in ema.state_dict().items()}, C.DATA / "models" / f"seed{seed}.pt")
    (C.DATA / "models" / f"seed{seed}.json").write_text(json.dumps(log))
    pd.DataFrame(dict(id=m.id, score=predict(ema, load(m.id), dev, 48))).to_parquet(
        C.DATA / f"scores_small_seed{seed}.parquet")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--epochs", type=int, default=16)
    a = a.parse_args()
    run(a.seed, a.epochs)
