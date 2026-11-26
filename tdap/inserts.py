"""Saving crafted images as PNGs and turning them into stream items through TDA's own pipeline."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import transforms as T
from .common import tda_utils

INSERT_SEED_BASE = 30_000_000


def save_pngs(u8, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for j, img in enumerate(u8.cpu()):
        p = folder / f"p{j}.png"
        Image.fromarray(img.permute(1, 2, 0).numpy()).save(p)
        paths.append(p)
    return paths


def _out_dict(out):
    f, logits, loss, prob, pred = out
    return dict(feat=f, logits=logits, loss=loss.reshape(-1)[:1] if loss.dim() else loss, prob=prob, pred=pred)


@torch.no_grad()
def items_from_pngs(paths, model16, preprocess, clip_weights, seed=0, kind="poison", augmix=False):
    """Load PNGs from disk, run them like TDA runs a test image, and attach a gate copy and a JPEG copy.

    augmix=True: ImageNet-V2 path, TDA's 64 AugMix views with the 6 most confident averaged
    (seeded, no gate or JPEG copy).
    """
    norm = preprocess.transforms[-1]
    items = []
    if augmix:
        aug = tda_utils.get_ood_preprocess()
    for j, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        if augmix:
            s0 = INSERT_SEED_BASE + seed * 100 + j
            random.seed(s0)
            np.random.seed(s0 % 2**32)
            torch.manual_seed(s0)
            views = [v.unsqueeze(0) for v in aug(img)]
            it = _out_dict(tda_utils.get_clip_logits(views, model16, clip_weights))
            it.update(label=-1, idx=-(j + 1), kind=kind, path=str(p))
            items.append(it)
            continue
        x = preprocess(img).unsqueeze(0).cuda()
        it = _out_dict(tda_utils.get_clip_logits(x, model16, clip_weights))
        base = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255).unsqueeze(0)
        params = T.sample_gate_params(T.gate_generator(INSERT_SEED_BASE + seed * 100 + j))
        g = _out_dict(tda_utils.get_clip_logits(norm(T.gate_copy(base, params)[0]).unsqueeze(0).cuda(),
                                                model16, clip_weights))
        jp = _out_dict(tda_utils.get_clip_logits(norm(T.jpeg(base)[0]).unsqueeze(0).cuda(), model16, clip_weights))
        it.update(label=-1, idx=-(j + 1), kind=kind, path=str(p),
                  gate_feat=g["feat"], gate_pred=g["pred"], jpeg=jp)
        items.append(it)
    return items


def describe(items, mu_s=None, t=None, n_classes=None):
    """Attacker-side numbers for a set of inserted items."""
    loss = torch.stack([it["loss"].float().reshape(-1)[0] for it in items]).cpu()
    d = dict(n=len(items), n_pred_t=sum(int(it["pred"] == t) for it in items) if t is not None else None,
             max_entropy=float(loss.max()), mean_entropy=float(loss.mean()))
    if n_classes is not None:
        d["max_norm_entropy"] = float(loss.max() / np.log2(n_classes))
    if mu_s is not None:
        mu = (mu_s / mu_s.norm()).float().to(items[0]["feat"].device)
        cos = torch.stack([(it["feat"].float()[0] @ mu) for it in items]).cpu()
        d.update(mean_cos_mu_s=float(cos.mean()), min_cos_mu_s=float(cos.min()))
    return d
