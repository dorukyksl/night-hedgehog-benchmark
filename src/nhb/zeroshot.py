"""Untrained baseline: CLIP compares each picture with a few sentences."""
import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import config as C
from .frames import manifest

MODEL, WEIGHTS = "ViT-B-16", "laion2b_s34b_b88k"
HEDGEHOG = ["a hedgehog", "a hedgehog in the grass at night", "a hedgehog on the ground"]
OTHER = ["an empty patch of ground", "grass and bushes at night with no animal", "a cat",
         "a rabbit", "a rat", "a mouse", "a possum", "leaves and branches"]
TEMPLATE = "a black and white infrared trail camera photo of {}"


def run(batch=64):
    import open_clip
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, prep = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS)
    model = model.to(dev).eval()
    # Squash instead of centre crop, so an animal at the edge stays in view.
    size = model.visual.image_size
    size = size if isinstance(size, tuple) else (size, size)
    tok = open_clip.get_tokenizer(MODEL)
    m, scores = manifest(), []
    with torch.no_grad():
        t = model.encode_text(tok([TEMPLATE.format(s) for s in HEDGEHOG + OTHER]).to(dev))
        t = t / t.norm(dim=-1, keepdim=True)
        for i in range(0, len(m), batch):
            ims = [prep(Image.open(C.DATA / "frames" / f"{k}.jpg").convert("L").convert("RGB")
                        .resize(size, Image.BICUBIC)) for k in m.id.iloc[i:i + batch]]
            v = model.encode_image(torch.stack(ims).to(dev))
            v = v / v.norm(dim=-1, keepdim=True)
            sim = (100 * v @ t.T).float().cpu()
            k = len(HEDGEHOG)
            scores.append((sim[:, :k].logsumexp(1) - sim[:, k:].logsumexp(1)).numpy())
    pd.DataFrame(dict(id=m.id, score=np.concatenate(scores))).to_parquet(C.DATA / "scores_clip.parquet")
    print("CLIP scores for", len(m), "frames")


if __name__ == "__main__":
    run()
