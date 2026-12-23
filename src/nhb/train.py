"""Fine-tune the small network on the training sites.

`--recipe final` is the reported network. It learns from the labels and from the mean
answer of five networks trained before it (`TEACHERS`). None of them saw validation or
test pictures. One network alone overlooks some clear hedgehogs by bad luck, and five
rarely overlook the same one. Only the final network runs on the robot.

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


# rounds: which draws of training pictures are used. The third one was added last.
RECIPES = {
    "base": dict(rounds=2),                                       # the second network
    "more": dict(rounds=3),
    "varied": dict(rounds=2, rot=35, glare=0.3, gamma=0.6),
    "final": dict(rounds=3, rot=20, glare=0.2, gamma=0.6, epochs=24, taught=True),
}
TEACHERS = ("base_seed0", "base_seed1", "base_seed2", "more_seed0", "varied_seed0")
THIRD_ROUND = 5343          # first picture number of the third draw
NO_SITE = ("TGH_unknown", 0.4)          # many alike pictures from few cameras, so drawn less often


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


def augment(x, mask, rng, rot=0, glare=0.0, gamma=0.5):
    """Flip, zoom, shift and turn (picture and mask together), then light, blur, noise."""
    n, dev = len(x), x.device
    u = lambda lo, hi: torch.tensor(rng.uniform(lo, hi, n), dtype=torch.float32, device=dev)
    zoom, flip = torch.exp(u(-0.45, 0.35)), torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = zoom * flip, zoom
    theta[:, 0, 2], theta[:, 1, 2] = u(-0.2, 0.2), u(-0.2, 0.2)
    if rot:         # animals are seen from the side and from above
        t = u(-rot, rot) * np.pi / 180 * (u(0, 1) < 0.7)
        c, s, q = torch.cos(t), torch.sin(t), H / W
        theta[:, 0, 0], theta[:, 0, 1] = zoom * flip * c, -zoom * s * q
        theta[:, 1, 0], theta[:, 1, 1] = zoom * flip * s / q, zoom * c
    grid = lambda t: F.affine_grid(theta, t.shape, align_corners=False)
    x = F.grid_sample(x, grid(x), padding_mode="border", align_corners=False)
    mask = F.grid_sample(mask, grid(mask), padding_mode="zeros", align_corners=False)
    v = lambda t: t.view(-1, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** v(torch.exp(u(-gamma, gamma)))
    if glare:       # the infrared flash washes out a round patch
        yy, xx = torch.meshgrid(torch.linspace(-H / W, H / W, x.shape[2], device=dev),
                                torch.linspace(-1, 1, x.shape[3], device=dev), indexing="ij")
        w = lambda t: t.view(-1, 1, 1)
        r2 = (xx[None] - w(u(-0.8, 0.8))) ** 2 + (yy[None] - w(u(-0.5, 0.5))) ** 2
        x = (x + v((u(0, 1) < glare).float()) * v(u(0.15, 0.5))
             * torch.exp(-r2 / (2 * w(u(0.2, 0.7)) ** 2)).unsqueeze(1)).clamp(0, 1)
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


def follow(cells, x, teachers):
    """Distance to the teachers' mean cell scores for the very same changed picture.
    Cells in which somebody sees a hedgehog count most."""
    with torch.no_grad():
        half = next(teachers[0].parameters()).dtype
        t = torch.stack([g.cells(x.to(half)).float() for g in teachers]).mean(0).clamp(-7, 7)
    c = cells.clamp(min=-7)
    w = 0.02 + torch.maximum(torch.sigmoid(t), torch.sigmoid(c.detach()))
    per_picture = (w * (c - t) ** 2).flatten(1).sum(1) / w.flatten(1).sum(1)
    return per_picture.mean() + F.smooth_l1_loss(pool(cells), pool(t))


def restore(name, dev):
    model = GridNet(pretrained=False)
    model.load_state_dict(torch.load(C.DATA / "models" / f"{name}.pt", weights_only=True, map_location="cpu"))
    return model.to(dev).eval()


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


def draw_weights(tr, y, rounds):
    """Half hedgehog, half others in the mix the metric uses; night counts triple."""
    p = np.where(y == 1, 1 / float(y.sum()), 0.0)
    p[y == 0] = metrics.negative_weights(tr.label[y == 0])
    p *= np.where(tr.night, 3.0, 1.0)
    if rounds < 3:
        return p / p.sum()
    p *= np.where(tr.site == NO_SITE[0], NO_SITE[1], 1.0)
    for k in (y == 1, y == 0):
        p[k] /= p[k].sum() * 2
    return p


def run(recipe="final", seed=0, epochs=16, batch=16, lr=7e-4, per_epoch=2070, rounds=3, taught=False, **light):
    torch.manual_seed(seed)
    rng, dev = np.random.default_rng(seed), device()
    m = manifest()
    boxes = pd.read_parquet(C.DATA / "boxes.parquet")
    tr, va = m[m.split == "train"], m[(m.split == "val") & m.night]
    seen = tr.id.map(boxes.set_index("id").md_conf) >= 0.2
    tr = tr[((tr.label != C.POSITIVE) | seen) & ((rounds == 3) | (tr.id.astype(int) < THIRD_ROUND))]
    xtr, xva = load(tr.id), load(va.id)
    masks, known = box_masks(tr, boxes)
    y = (tr.label == C.POSITIVE).to_numpy(np.float32)
    p = draw_weights(tr, y, rounds)
    model = GridNet().to(dev)
    ema = copy.deepcopy(model).eval()
    head = [q for n, q in model.named_parameters() if not n.startswith("body.")]
    opt = torch.optim.AdamW([{"params": model.body.parameters(), "lr": lr * 0.4},
                             {"params": head, "lr": lr}], weight_decay=0.02)
    per_epoch //= batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr * 0.4, lr], total_steps=epochs * per_epoch, pct_start=0.15)
    teachers = [restore(name, dev) for name in TEACHERS] if taught else []
    if dev != "cpu":
        teachers = [g.half() for g in teachers]
    log, t0, step = [], time.time(), 0
    for ep in range(epochs):
        model.train()
        total = 0.0
        for b in rng.choice(len(tr), size=(per_epoch, batch), p=p):
            x = torch.from_numpy(xtr[b]).to(dev).float().unsqueeze(1) / 255
            k = torch.from_numpy(masks[b]).to(dev).float().unsqueeze(1)
            x, k = augment(x, k, rng, **light)
            # Two pictures on top of each other: only the teachers can say what is in them.
            blend = taught and rng.random() < 0.3
            if blend:
                part = float(rng.uniform(0.3, 0.7))
                x = x * part + x.roll(1, 0) * (1 - part)
            x = ((x - 0.449) / 0.226).expand(-1, 3, -1, -1)
            cells = model.cells(x)
            if blend:
                loss = follow(cells, x, teachers)
            else:
                loss = loss_fn(cells, torch.from_numpy(y[b]).to(dev), k, torch.from_numpy(known[b]).to(dev))
                if taught:
                    loss = 0.3 * loss + follow(cells, x, teachers)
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
        print(f"{recipe} seed {seed} epoch {ep:2d} loss {total / per_epoch:.3f} val miss {v:.3f} {time.time() - t0:.0f} s", flush=True)
    # The last averaged weights count, not the best epoch: with 34 validation
    # sites the best epoch is partly luck.
    out = C.DATA / "models" / f"{recipe}_seed{seed}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({k: t.cpu() for k, t in ema.state_dict().items()}, out)
    out.with_suffix(".json").write_text(json.dumps(log))


def score(seed):
    """Scores of the final network for every picture."""
    m, dev = manifest(), device()
    pd.DataFrame(dict(id=m.id, score=predict(restore(f"final_seed{seed}", dev), load(m.id), dev, 48))).to_parquet(
        C.DATA / f"scores_small_seed{seed}.parquet")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--recipe", choices=RECIPES, default="final")
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    run(a.recipe, a.seed, **RECIPES[a.recipe])
    if a.recipe == "final":
        score(a.seed)
